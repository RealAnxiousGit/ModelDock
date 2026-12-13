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
    tags: list[str] = field(default_factory=list)
    param_b: float | None = None
    pipeline_tag: str = ""
    description: str = ""


@dataclass
class HFRepoFile:
    filename: str
    size_bytes: int
    download_url: str
    quant_label: str
    is_mmproj: bool
    estimated_vram_mb: int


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
    if tok:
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

    url = f"{HF_BASE}/api/models?{urllib.parse.urlencode(params)}"
    raw = _request_bytes(url, token=token, timeout=12.0)
    data = json.loads(raw.decode("utf-8"))
    if not isinstance(data, list):
        data = data.get("models", []) if isinstance(data, dict) else []

    out: list[HFModelSummary] = []
    for item in data:
        repo_id = str(item.get("id") or item.get("modelId") or "").strip()
        if not repo_id:
            continue
        author = str(item.get("author") or repo_id.split("/", 1)[0])
        tags = [str(t) for t in (item.get("tags") or [])]
        gated_raw = item.get("gated", False)
        gated = bool(gated_raw) and str(gated_raw).lower() != "false"
        summary = HFModelSummary(
            repo_id=repo_id,
            author=author,
            downloads=int(item.get("downloads") or 0),
            likes=int(item.get("likes") or 0),
            gated=gated,
            tags=tags,
            param_b=parse_param_billions(repo_id, tags),
            pipeline_tag=str(item.get("pipeline_tag") or ""),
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


def fetch_repo_gguf_files(repo_id: str, token: str = "") -> tuple[list[HFRepoFile], list[HFRepoFile], str]:
    quoted_repo = urllib.parse.quote(repo_id, safe="/")
    tree_url = f"{HF_BASE}/api/models/{quoted_repo}/tree/main?recursive=true"
    try:
        raw_tree = _request_bytes(tree_url, token=token, timeout=12.0)
    except urllib.error.HTTPError as exc:
        if exc.code == 400:
            raw_tree = _request_bytes(f"{HF_BASE}/api/models/{quoted_repo}/tree/main", token=token, timeout=12.0)
        elif exc.code in (401, 403):
            raise PermissionError(
                f"Access to {repo_id} requires signing in with an authorized Hugging Face token."
            ) from exc
        else:
            raise RuntimeError(f"Could not inspect {repo_id} (HTTP {exc.code}).") from exc

    entries = json.loads(raw_tree.decode("utf-8"))
    model_files: list[HFRepoFile] = []
    mmproj_files: list[HFRepoFile] = []

    for entry in entries if isinstance(entries, list) else []:
        if entry.get("type") != "file":
            continue
        rel_path = str(entry.get("path") or "")
        if not rel_path.lower().endswith(".gguf"):
            continue
        # Skip secondary split shards (> part 00001) to avoid broken single-file downloads.
        shard = _SPLIT_SHARD_RE.search(rel_path)
        if shard and int(shard.group(1)) > 1:
            continue

        size_bytes = int(entry.get("size") or (entry.get("lfs") or {}).get("size") or 0)
        size_mb = max(1, int(size_bytes / (1024 * 1024)))
        est_vram_mb = int(size_mb * 1.18) + 900
        dl_url = f"{HF_BASE}/{quoted_repo}/resolve/main/{urllib.parse.quote(rel_path, safe='/')}?download=true"
        name = Path(rel_path).name
        is_mmproj = "mmproj" in name.lower()
        item = HFRepoFile(
            filename=rel_path,
            size_bytes=size_bytes,
            download_url=dl_url,
            quant_label="mmproj" if is_mmproj else _extract_quant_label(name),
            is_mmproj=is_mmproj,
            estimated_vram_mb=est_vram_mb,
        )
        if is_mmproj:
            mmproj_files.append(item)
        else:
            model_files.append(item)

    model_files.sort(key=lambda f: f.size_bytes)
    mmproj_files.sort(key=lambda f: f.size_bytes)

    readme = ""
    try:
        raw_md = _request_bytes(f"{HF_BASE}/{quoted_repo}/raw/main/README.md", token=token, timeout=8.0)
        readme = _clean_readme_excerpt(raw_md.decode("utf-8", errors="ignore"))
    except Exception:
        readme = "No model card description available."

    return model_files, mmproj_files, readme
