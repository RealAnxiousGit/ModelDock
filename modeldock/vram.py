"""Live NVIDIA VRAM monitoring, requirement estimation, and status-dot logic."""

from __future__ import annotations

import json
import re
import subprocess
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from .config import ModelEntry

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


@dataclass
class GpuStats:
    name: str
    total_mb: int
    used_mb: int
    free_mb: int
    temp_c: int
    utilization_pct: int


@dataclass
class ContextUsage:
    used_tokens: int
    max_tokens: int

    @property
    def ratio(self) -> float:
        if self.max_tokens <= 0:
            return 0.0
        return min(1.0, self.used_tokens / self.max_tokens)


@dataclass
class StatusIndicator:
    color: str  # "green" | "yellow" | "red"
    headline: str
    detail: str
    required_vram_mb: int
    free_vram_mb: int | None
    context_ratio: float | None = None


def query_gpu_stats() -> GpuStats | None:
    try:
        proc = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,memory.used,memory.free,temperature.gpu,utilization.gpu",
                "--format=csv,noheader,nounits",
            ],
            capture_output=True,
            text=True,
            timeout=4,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return None
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",")]
        return GpuStats(
            name=parts[0],
            total_mb=int(float(parts[1])),
            used_mb=int(float(parts[2])),
            free_mb=int(float(parts[3])),
            temp_c=int(float(parts[4])),
            utilization_pct=int(float(parts[5])),
        )
    except Exception:
        return None


_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _gguf_total_size_bytes(path: Path) -> int:
    """Return total byte size across all shards if `path` is a split GGUF."""
    match = _SPLIT_SHARD_RE.search(path.name)
    if match:
        total_shards = int(match.group(2))
        if total_shards > 1:
            prefix = path.name[: match.start()]
            total = 0
            for idx in range(1, total_shards + 1):
                candidate = path.parent / f"{prefix}-{idx:05d}-of-{total_shards:05d}.gguf"
                if candidate.is_file():
                    total += candidate.stat().st_size
            if total > 0:
                return total
    return path.stat().st_size


def estimate_required_vram_mb(
    model: ModelEntry,
    context_tokens: int,
    low_vram_mode: bool = False,
    safety_buffer_mb: int = 600,
) -> int:
    if model.kind != "llama-cpp":
        base = model.estimated_vram_mb if model.estimated_vram_mb > 0 else 6144
        return base + safety_buffer_mb

    if model.estimated_vram_mb > 0 and not low_vram_mode:
        return model.estimated_vram_mb + safety_buffer_mb

    file_mb = 6400
    if model.path and Path(model.path).is_file():
        file_mb = int(_gguf_total_size_bytes(Path(model.path)) / (1024 * 1024))

    # Partial GPU offload in low-VRAM mode scales weight footprint by offloaded layer ratio.
    if low_vram_mode:
        ratio = max(0.25, min(0.85, model.low_vram_layers / 48.0))
        weights_mb = int(file_mb * ratio)
    else:
        weights_mb = file_mb

    # KV cache scales with both context length and model size (~6.4 GB file as 1.0x baseline).
    # Quantized KV cache requires Flash Attention; disabling FA forces f16 KV + extra workspace.
    model_scale = max(0.35, min(2.5, file_mb / 6400.0))
    eff_k = model.cache_type_k if model.flash_attn else "f16"
    eff_v = model.cache_type_v if model.flash_attn else "f16"
    per_8k_k = 160 if eff_k == "q4_0" else (290 if eff_k == "q8_0" else 550)
    per_8k_v = 160 if eff_v == "q4_0" else (290 if eff_v == "q8_0" else 550)
    kv_mb = int((max(2048, context_tokens) / 8192.0) * (per_8k_k + per_8k_v) * model_scale)

    extras_mb = 0
    if model.use_vision and model.mmproj_path:
        extras_mb += 260
    if model.use_mtp and model.mtp_draft_path and not low_vram_mode:
        extras_mb += 300

    fa_penalty_mb = 0 if model.flash_attn else 400
    compute_overhead_mb = (480 if low_vram_mode else 720) + fa_penalty_mb
    return weights_mb + kv_mb + extras_mb + compute_overhead_mb + safety_buffer_mb


def query_llama_context_usage(host: str, port: int) -> ContextUsage | None:
    return query_llama_context_usage_url(f"http://{host}:{port}")


def query_llama_context_usage_url(endpoint: str) -> ContextUsage | None:
    if not endpoint:
        return None
    url = f"{endpoint.rstrip('/')}/slots"
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=1.5) as resp:
            if resp.status != 200:
                return None
            slots = json.loads(resp.read().decode("utf-8"))
        if not isinstance(slots, list) or not slots:
            return None
        slot = slots[0]
        n_ctx = int(slot.get("n_ctx", 0) or 0)
        used = 0
        next_tok = slot.get("next_token")
        if isinstance(next_tok, list) and next_tok:
            used = int(next_tok[0].get("n_decoded", 0) or 0) + int(slot.get("n_past", 0) or 0)
        elif isinstance(next_tok, dict):
            used = int(next_tok.get("n_decoded", 0) or 0) + int(slot.get("n_past", 0) or 0)
        else:
            used = int(slot.get("n_past", 0) or 0)
        if n_ctx > 0:
            return ContextUsage(used_tokens=used, max_tokens=n_ctx)
    except Exception:
        return None
    return None


def compute_status_indicator(
    *,
    gpu: GpuStats | None,
    model: ModelEntry | None,
    context_tokens: int,
    low_vram_mode: bool,
    safety_buffer_mb: int,
    is_running: bool,
    context_usage: ContextUsage | None,
    context_warn_ratio: float = 0.75,
) -> StatusIndicator:
    if model is None:
        return StatusIndicator(
            color="red",
            headline="No model selected",
            detail="Import or select a local model to check VRAM readiness.",
            required_vram_mb=0,
            free_vram_mb=gpu.free_mb if gpu else None,
        )

    req_mb = estimate_required_vram_mb(model, context_tokens, low_vram_mode, safety_buffer_mb)
    free_mb = gpu.free_mb if gpu else None

    if is_running:
        if context_usage and context_usage.ratio >= context_warn_ratio:
            pct = int(round(context_usage.ratio * 100))
            return StatusIndicator(
                color="yellow",
                headline=f"Context {pct}% full",
                detail=f"Running {model.name}: {context_usage.used_tokens:,} / {context_usage.max_tokens:,} tokens used.",
                required_vram_mb=req_mb,
                free_vram_mb=free_mb,
                context_ratio=context_usage.ratio,
            )
        ctx_text = (
            f"Context: {context_usage.used_tokens:,} / {context_usage.max_tokens:,} tokens"
            if context_usage
            else f"Context ready ({context_tokens:,} tokens)"
        )
        vram_text = f" | GPU free: {free_mb / 1024:.1f} GB" if free_mb is not None else ""
        return StatusIndicator(
            color="green",
            headline="Running",
            detail=f"{model.name} active. {ctx_text}{vram_text}",
            required_vram_mb=req_mb,
            free_vram_mb=free_mb,
            context_ratio=context_usage.ratio if context_usage else 0.0,
        )

    if free_mb is None:
        return StatusIndicator(
            color="red",
            headline="GPU unavailable",
            detail="nvidia-smi did not report an NVIDIA GPU.",
            required_vram_mb=req_mb,
            free_vram_mb=None,
        )

    if free_mb < req_mb:
        return StatusIndicator(
            color="red",
            headline="Insufficient VRAM",
            detail=f"{free_mb / 1024:.1f} GB free, needs ~{req_mb / 1024:.1f} GB. Enable Low-VRAM mode, lower context, or close GPU apps.",
            required_vram_mb=req_mb,
            free_vram_mb=free_mb,
        )

    return StatusIndicator(
        color="green",
        headline="Ready to start",
        detail=f"{free_mb / 1024:.1f} GB VRAM free (needs ~{req_mb / 1024:.1f} GB).",
        required_vram_mb=req_mb,
        free_vram_mb=free_mb,
    )
