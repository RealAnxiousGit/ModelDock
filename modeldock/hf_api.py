"""Hugging Face Hub API client using Python stdlib (search, GGUF tree, auth, offline detection)."""

from __future__ import annotations

import json
import os
import re
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from . import APP_NAME, APP_VERSION

HF_BASE = "https://huggingface.co"

DOWNLOAD_SERVERS: tuple[tuple[str, str, str], ...] = (
    ("auto", "Auto (Nearest HF CDN)", "https://huggingface.co"),
    ("us-miami", "US - Miami (Hugging Face CDN)", "https://huggingface.co"),
    ("us-newyork", "US - New York (Hugging Face CDN)", "https://huggingface.co"),
    ("us-losangeles", "US - Los Angeles (Hugging Face CDN)", "https://huggingface.co"),
    ("eu-frankfurt", "Europe - Frankfurt (Hugging Face CDN)", "https://huggingface.co"),
    ("asia-tokyo", "Asia - Tokyo (Hugging Face CDN)", "https://huggingface.co"),
    ("asia-hf-mirror", "Asia - HF-Mirror (hf-mirror.com)", "https://hf-mirror.com"),
    ("custom", "Custom Mirror URL", ""),
)

_NSFW_EXACT_TAGS: frozenset[str] = frozenset({
    "nsfw", "18+", "adult", "explicit", "porn", "porno", "erotica", "erotic",
    "hentai", "lewd", "smut", "xxx", "fetish", "bdsm", "ecchi", "r18", "r-18",
    "not-safe-for-work", "not_safe_for_work", "sexual", "gore", "nudity",
})
_NSFW_RE = re.compile(
    r"(?<![a-z0-9])(nsfw|18\+|adult|explicit|porn|porno|erotica|erotic|hentai|lewd|"
    r"smut|xxx|fetish|bdsm|ecchi|r18|r-18|nudity|nude|sex(?:ual|y)?)(?![a-z0-9])",
    re.IGNORECASE,
)

TAG_CATEGORY_FILTERS: dict[str, tuple[str, ...]] = {
    "All": (),
    "Vision": ("vision", "vl", "mmproj", "image-text-to-text", "multimodal"),
    "Coding": ("code", "coder", "starcoder", "qwen-coder", "deepseek-coder", "codellama"),
    "Reasoning": ("reasoning", "r1", "think", "qwq"),
    "Roleplay": ("roleplay", "rp", "story", "creative"),
    "Audio/Video": ("video", "audio", "wan", "ltx", "flux", "diffusion", "tts"),
}

_PARAM_RE = re.compile(r"(?<![A-Za-z0-9.])(\d+(?:\.\d+)?)\s*[bB](?![A-Za-z0-9])")
_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)
_QUANT_RE = re.compile(r"(IQ\d_[A-Z0-9_]+|Q\d+_[A-Z0-9_]+|UD-[A-Z0-9_]+|BF16|F16|F32)", re.IGNORECASE)


class OfflineError(RuntimeError):
    """Raised when Hugging Face cannot be reached due to network/connectivity loss."""


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip Authorization header when Hugging Face redirects to signed CDN URLs."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            old_host = urllib.parse.urlparse(req.full_url).hostname
            new_host = urllib.parse.urlparse(newurl).hostname
            if old_host != new_host:
                for hdr in ("Authorization", "authorization"):
                    redirected.headers.pop(hdr, None)
                    redirected.unredirected_hdrs.pop(hdr, None)
        return redirected


@dataclass
class HFModelSummary:
    repo_id: str
    author: str
    downloads: int
    likes: int
    gated: bool
    repo_name: str = ""
    is_nsfw: bool = False
    tags: list[str] = field(default_factory=list)
    param_b: float | None = None
    pipeline_tag: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.repo_name:
            self.repo_name = self.repo_id.split("/", 1)[1] if "/" in self.repo_id else self.repo_id


@dataclass
class HFRepoFile:
    filename: str
    size_bytes: int
    download_url: str
    quant_label: str
    is_mmproj: bool
    estimated_vram_mb: int
    extra_shards: list[tuple[str, str, int]] = field(default_factory=list)


def _is_hf_official_host(url: str) -> bool:
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    return host == "huggingface.co" or host.endswith(".huggingface.co")


def resolve_download_base_url(server_key: str, custom_url: str = "", gated: bool = False) -> str:
    if gated:
        return HF_BASE
    if server_key == "custom":
        cleaned = custom_url.strip().rstrip("/")
        if cleaned.lower().startswith(("http://", "https://")):
            return cleaned
        return HF_BASE
    for key, _label, url in DOWNLOAD_SERVERS:
        if key == server_key and url:
            return url.rstrip("/")
    return HF_BASE


def format_transfer_rate(mb_s: float, unit: str = "bytes") -> str:
    if mb_s <= 0:
        return "-"
    if unit == "bits":
        bps = mb_s * 1024 * 1024 * 8
        for threshold, suffix in ((1e9, "Gbps"), (1e6, "Mbps"), (1e3, "Kbps")):
            if bps >= threshold:
                return f"{bps / threshold:.1f} {suffix}"
        return f"{bps:.0f} bps"
    bytes_s = mb_s * 1024 * 1024
    for threshold, suffix in ((1024 ** 3, "GB/s"), (1024 ** 2, "MB/s"), (1024, "KB/s")):
        if bytes_s >= threshold:
            return f"{bytes_s / threshold:.1f} {suffix}"
    return f"{bytes_s:.0f} B/s"


def is_nsfw_model(
    repo_id: str,
    tags: list[str] | None = None,
    pipeline_tag: str = "",
    description: str = "",
) -> bool:
    for tag in tags or ():
        if tag.strip().lower() in _NSFW_EXACT_TAGS:
            return True
    blob = " ".join([repo_id or "", *(tags or ()), pipeline_tag or "", description or ""])
    low = blob.lower()
    if "not-safe-for-work" in low or "not safe for work" in low or "not_safe_for_work" in low:
        return True
    return bool(_NSFW_RE.search(blob))


def resolve_hf_token(saved_token: str = "") -> str:
    if saved_token and saved_token.strip():
        return saved_token.strip()
    for env_key in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    token_file = Path.home() / ".cache" / "huggingface" / "token"
    if token_file.is_file():
        try:
            val = token_file.read_text(encoding="utf-8").strip()
            if val:
                return val
        except OSError:
            pass
    return ""


def parse_param_billions(repo_id: str, tags: list[str] | None = None) -> float | None:
    haystacks = [repo_id] + list(tags or [])
    for text in haystacks:
        match = _PARAM_RE.search(text or "")
        if match:
            try:
                val = float(match.group(1))
                if 0.1 <= val <= 1000.0:
                    return val
            except ValueError:
                pass
    return None


def _request_bytes(url: str, token: str = "", timeout: float = 12.0) -> bytes:
    headers = {
        "User-Agent": f"{APP_NAME}/{APP_VERSION}",
        "Accept": "application/json",
    }
    tok = resolve_hf_token(token)
    if tok and _is_hf_official_host(url):
        headers["Authorization"] = f"Bearer {tok}"

    opener = urllib.request.build_opener(_StripAuthRedirectHandler())
    req = urllib.request.Request(url, headers=headers)
    try:
        with opener.open(req, timeout=timeout) as resp:
            return resp.read()
    except urllib.error.HTTPError:
        raise
    except (urllib.error.URLError, socket.gaierror, TimeoutError, OSError) as exc:
        raise OfflineError(
            "Failed to connect to Hugging Face. Make sure you are connected to the internet and try again later."
        ) from exc


def verify_hf_token(token: str) -> str:
    cleaned = token.strip()
    if not cleaned:
        raise ValueError("Please enter a Hugging Face access token.")
    try:
        raw = _request_bytes(f"{HF_BASE}/api/whoami-v2", token=cleaned, timeout=10.0)
        data = json.loads(raw.decode("utf-8"))
        username = str(data.get("name") or data.get("fullname") or "").strip()
        if not username:
            raise ValueError("Hugging Face did not return an account name for this token.")
        return username
    except urllib.error.HTTPError as exc:
        if exc.code in (401, 403):
            raise ValueError("Invalid or expired Hugging Face access token.") from exc
        raise RuntimeError(f"Hugging Face returned HTTP {exc.code}: {exc.reason}") from exc


def _matches_tag_category(model: HFModelSummary, category: str) -> bool:
    needles = TAG_CATEGORY_FILTERS.get(category)
    if not needles:
        return True
    blob = " ".join([model.repo_id.lower(), model.pipeline_tag.lower(), *(t.lower() for t in model.tags)])
    return any(n in blob for n in needles)


def search_gguf_models(
    query: str = "",
    tag: str = "All",
    limit: int = 40,
    token: str = "",
    base_url: str | None = None,
) -> list[HFModelSummary]:
    params: dict[str, Any] = {
        "filter": "gguf",
        "sort": "downloads",
        "direction": "-1",
        "limit": max(1, min(100, limit)),
        "full": "true",
    }
    q = query.strip()
    if q:
        params["search"] = q

    api_root = (base_url or HF_BASE).rstrip("/")
    url = f"{api_root}/api/models?{urllib.parse.urlencode(params)}"
    raw = _request_bytes(url, token=token, timeout=12.0)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list):
        data = data.get("models", []) if isinstance(data, dict) else []

    out: list[HFModelSummary] = []
    seen: set[str] = set()
    for item in data:
        repo_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not repo_id or repo_id in seen:
            continue
        seen.add(repo_id)
        author = str(item.get("author") or repo_id.split("/", 1)[0])
        repo_name = repo_id.split("/", 1)[1] if "/" in repo_id else repo_id
        tags = [str(t) for t in (item.get("tags") or [])]
        pipeline = str(item.get("pipeline_tag") or "")
        gated_raw = item.get("gated", False)
        gated = bool(gated_raw) and str(gated_raw).lower() != "false"
        summary = HFModelSummary(
            repo_id=repo_id,
            repo_name=repo_name,
            author=author,
            downloads=int(item.get("downloads") or 0),
            likes=int(item.get("likes") or 0),
            gated=gated,
            is_nsfw=is_nsfw_model(repo_id, tags, pipeline),
            tags=tags,
            param_b=parse_param_billions(repo_id, tags),
            pipeline_tag=pipeline,
        )
        if _matches_tag_category(summary, tag):
            out.append(summary)
    return out


def _clean_readme_excerpt(raw_md: str, limit: int = 1400) -> str:
    text = raw_md.strip()
    if text.startswith("---"):
        end_fm = text.find("\n---", 3)
        if end_fm != -1:
            text = text[end_fm + 4 :].strip()
    lines = [line for line in text.splitlines() if not line.strip().startswith("![")]
    excerpt = "\n".join(lines).strip()
    if len(excerpt) > limit:
        excerpt = excerpt[:limit].rstrip() + "..."
    return excerpt or "No model card description available."


def _extract_quant_label(filename: str) -> str:
    m = _QUANT_RE.search(filename)
    return m.group(1).upper() if m else "GGUF"


def fetch_repo_gguf_files(
    repo_id: str,
    token: str = "",
    base_url: str | None = None,
    download_base_url: str | None = None,
) -> tuple[list[HFRepoFile], list[HFRepoFile], str]:
    api_root = (base_url or HF_BASE).rstrip("/")
    dl_root = (download_base_url or api_root).rstrip("/")
    quoted_repo = urllib.parse.quote(repo_id, safe="/")
    tree_url = f"{api_root}/api/models/{quoted_repo}/tree/main?recursive=true"
    try:
        raw_tree = _request_bytes(tree_url, token=token, timeout=12.0)
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            raw_tree = _request_bytes(f"{api_root}/api/models/{quoted_repo}/tree/main", token=token, timeout=12.0)
        elif exc.code in (401, 403):
            raise PermissionError(
                f"Access to {repo_id} requires signing in with an authorized Hugging Face token."
            ) from exc
        else:
            raise RuntimeError(f"Could not inspect {repo_id} (HTTP {exc.code}).") from exc

    entries = json.loads(raw_tree.decode("utf-8"))
    model_files: list[HFRepoFile] = []
    mmproj_files: list[HFRepoFile] = []

    def _download_url_for(rel_path: str) -> str:
        return f"{dl_root}/{quoted_repo}/resolve/main/{urllib.parse.quote(rel_path, safe='/')}?download=true"

    gguf_entries: list[tuple[str, int]] = []
    split_groups: dict[tuple[str, int], dict[int, tuple[str, int]]] = {}
    for entry in entries if isinstance(entries, list) else []:
        if entry.get("type") != "file":
            continue
        rel_path = str(entry.get("path") or "")
        if not rel_path.lower().endswith(".gguf"):
            continue
        size_bytes = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        gguf_entries.append((rel_path, size_bytes))
        shard = _SPLIT_SHARD_RE.search(rel_path)
        if shard:
            shard_num = int(shard.group(1))
            total_shards = int(shard.group(2))
            group_key = (rel_path[: shard.start()], total_shards)
            split_groups.setdefault(group_key, {})[shard_num] = (rel_path, size_bytes)

    for rel_path, size_bytes in gguf_entries:
        extra_shards: list[tuple[str, str, int]] = []
        total_size = size_bytes
        shard = _SPLIT_SHARD_RE.search(rel_path)
        if shard:
            shard_num = int(shard.group(1))
            if shard_num > 1:
                continue
            total_shards = int(shard.group(2))
            group = split_groups.get((rel_path[: shard.start()], total_shards), {})
            for s_num in sorted(group):
                if s_num <= 1:
                    continue
                s_rel, s_size = group[s_num]
                extra_shards.append((s_rel, _download_url_for(s_rel), s_size))
                total_size += s_size

        size_mb = max(1, int(total_size / (1024 * 1024)))
        est_vram_mb = int(size_mb * 1.18) + 900
        dl_url = _download_url_for(rel_path)
        name = Path(rel_path).name
        is_mmproj = "mmproj" in name.lower()
        item = HFRepoFile(
            filename=rel_path,
            size_bytes=total_size,
            download_url=dl_url,
            quant_label="mmproj" if is_mmproj else _extract_quant_label(name),
            is_mmproj=is_mmproj,
            estimated_vram_mb=est_vram_mb,
            extra_shards=extra_shards,
        )
        if is_mmproj:
            mmproj_files.append(item)
        else:
            model_files.append(item)

    model_files.sort(key=lambda f: f.size_bytes)
    mmproj_files.sort(key=lambda f: f.size_bytes)

    readme = ""
    try:
        raw_md = _request_bytes(f"{api_root}/{quoted_repo}/raw/main/README.md", token=token, timeout=8.0)
        readme = _clean_readme_excerpt(raw_md.decode("utf-8", errors="ignore"))
    except Exception:
        readme = "No model card description available."

    return model_files, mmproj_files, readme


def _is_auxiliary_model_filename(filename: str) -> bool:
    name = Path(filename).name.lower()
    return (
        "mmproj" in name
        or name.startswith("mtp-")
        or name.startswith("dflash")
        or name.startswith("draft-")
        or "-draft" in name
        or "_draft" in name
    )


def _quant_efficiency_score(quant_label: str) -> int:
    q = (quant_label or "").upper()
    if q == "Q5_K_M":
        return 100
    if q == "Q4_K_M":
        return 94
    if q == "Q6_K":
        return 92
    if q.startswith(("Q5_K", "UD-Q5", "IQ4_NL")):
        return 90
    if q.startswith(("Q4_K", "UD-Q4", "IQ4_XS", "Q4_0")):
        return 85
    if q == "Q8_0":
        return 78
    if q.startswith(("Q3_K_M", "Q3_K_L", "UD-Q3")):
        return 62
    if q.startswith(("Q3_", "IQ3_")):
        return 54
    if q in ("BF16", "F16", "F32"):
        return 50
    if q.startswith(("Q2_", "IQ2_", "IQ1_", "UD-IQ1", "UD-IQ2")):
        return 30
    return 60


def recommend_gguf_file_index(
    files: list[HFRepoFile],
    gpu_total_mb: int | None,
    gpu_free_mb: int | None = None,
) -> int | None:
    """Return index of the GGUF file that best balances quality, speed, and VRAM headroom."""
    budget_mb = gpu_total_mb if (gpu_total_mb and gpu_total_mb > 0) else 8192
    best_idx: int | None = None
    best_score: float = -10_000.0

    for idx, f in enumerate(files):
        if f.is_mmproj or _is_auxiliary_model_filename(f.filename):
            continue
        if f.estimated_vram_mb > budget_mb:
            continue

        score = float(_quant_efficiency_score(f.quant_label))
        free_ratio = (budget_mb - f.estimated_vram_mb) / float(budget_mb)
        if free_ratio >= 0.28:
            score += 20.0
        elif free_ratio >= 0.18:
            score += 10.0
        elif free_ratio >= 0.08:
            score -= 10.0
        else:
            score -= 35.0

        if gpu_free_mb and gpu_free_mb > 0 and f.estimated_vram_mb <= gpu_free_mb:
            score += 8.0

        if score > best_score:
            best_score = score
            best_idx = idx

    return best_idx


def is_recommended_repo_for_gpu(model: HFModelSummary, gpu_total_mb: int | None) -> bool:
    """Return True when a repository's parameter size hits the sweet spot for the detected GPU."""
    if model.param_b is None or model.is_nsfw:
        return False
    p = model.param_b
    if not gpu_total_mb or gpu_total_mb <= 0:
        return 3.0 <= p <= 9.0
    if gpu_total_mb < 6144:
        return 1.5 <= p <= 4.5
    if gpu_total_mb < 10240:
        return 3.5 <= p <= 9.0
    if gpu_total_mb < 14336:
        return 7.0 <= p <= 14.5
    if gpu_total_mb < 20480:
        return 11.0 <= p <= 24.0
    if gpu_total_mb < 30720:
        return 14.0 <= p <= 35.0
    return 24.0 <= p <= 75.0
