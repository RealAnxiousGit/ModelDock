"""Local model server lifecycle manager with persistent background detection."""

from __future__ import annotations

import json
import os
import re
import shlex
import socket
import subprocess
import time
import urllib.parse
import urllib.request
import webbrowser
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import (
    AppSettings,
    ModelEntry,
    app_base_dir,
    cache_dir,
    config_dir,
    detect_preferred_gui,
    logs_dir,
    state_dir,
)

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)
CREATE_NEW_PROCESS_GROUP = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
DETACHED_PROCESS = getattr(subprocess, "DETACHED_PROCESS", 0)


@dataclass
class RunningState:
    running: bool
    healthy: bool
    pid: int | None = None
    model_id: str | None = None
    model_name: str | None = None
    context_tokens: int | None = None
    low_vram_mode: bool = False
    endpoint: str = ""
    kind: str = "llama-cpp"


def shared_state_file() -> Path:
    return state_dir() / "server.json"


def log_files() -> tuple[Path, Path]:
    base = logs_dir()
    return base / "llama-server.log", base / "llama-server.err.log"


def _pid_alive(pid: int | None) -> bool:
    if not pid or pid <= 0:
        return False
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", f"PID eq {pid}", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        return f'"{pid}"' in proc.stdout
    except Exception:
        return False


def _find_llama_server_pid() -> int | None:
    try:
        proc = subprocess.run(
            ["tasklist", "/FI", "IMAGENAME eq llama-server.exe", "/FO", "CSV", "/NH"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        for line in proc.stdout.splitlines():
            if "llama-server.exe" in line.lower():
                parts = [p.strip('"') for p in line.split(",")]
                if len(parts) >= 2 and parts[1].isdigit():
                    return int(parts[1])
    except Exception:
        pass
    return None


def _http_healthy(url: str, timeout: float = 1.5) -> bool:
    if not url:
        return False
    try:
        req = urllib.request.Request(url, headers={"Accept": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            if resp.status != 200:
                return False
            body = resp.read().decode("utf-8", errors="ignore")
            if url.endswith("/health"):
                try:
                    return json.loads(body).get("status") == "ok"
                except Exception:
                    return True
            return True
    except Exception:
        return False


def _port_open(host: str, port: int, timeout: float = 0.6) -> bool:
    try:
        with socket.create_connection((host, port), timeout=timeout):
            return True
    except OSError:
        return False


def _safe_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def read_running_state(settings: AppSettings) -> RunningState:
    state_path = shared_state_file()
    saved: dict[str, Any] = {}
    if state_path.is_file():
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
        except Exception:
            saved = {}

    pid = saved.get("pid")
    if isinstance(pid, int) and _pid_alive(pid):
        port = _safe_int(saved.get("port"), settings.default_port)
        endpoint = saved.get("endpoint") or f"http://{settings.default_host}:{port}"
        health_url = saved.get("healthUrl") or f"{endpoint}/health"
        healthy = _http_healthy(health_url) or _port_open(settings.default_host, port)
        return RunningState(
            running=True,
            healthy=healthy,
            pid=pid,
            model_id=saved.get("modelId"),
            model_name=saved.get("modelName") or saved.get("profile") or "Local Model",
            context_tokens=saved.get("contextTokens"),
            low_vram_mode=bool(saved.get("lowVramMode") or saved.get("profile") == "low-vram"),
            endpoint=endpoint,
            kind=saved.get("kind", "llama-cpp"),
        )

    # Detect an externally launched llama-server (e.g., via batch script or Antigravity MCP).
    ext_pid = _find_llama_server_pid()
    if ext_pid:
        endpoint = f"http://{settings.default_host}:{settings.default_port}"
        healthy = _http_healthy(f"{endpoint}/health")
        return RunningState(
            running=True,
            healthy=healthy,
            pid=ext_pid,
            model_id=saved.get("modelId"),
            model_name=saved.get("modelName") or saved.get("profile") or "llama-server (external)",
            context_tokens=saved.get("contextTokens"),
            low_vram_mode=saved.get("profile") == "low-vram",
            endpoint=endpoint,
            kind="llama-cpp",
        )

    return RunningState(running=False, healthy=False)


def build_llama_args(
    model: ModelEntry,
    settings: AppSettings,
    context_tokens: int,
    low_vram_mode: bool,
) -> list[str]:
    ngl = model.low_vram_layers if low_vram_mode else model.n_gpu_layers
    batch = 1024 if low_vram_mode else 2048
    ubatch = 512
    # llama.cpp requires Flash Attention for quantized KV caches; fall back to f16 if FA is off.
    cache_k = model.cache_type_k if model.flash_attn else "f16"
    cache_v = model.cache_type_v if model.flash_attn else "f16"
    port = model.port or settings.default_port
    threads = settings.threads if settings.threads > 0 else max(4, (os.cpu_count() or 8) // 2)
    alias = model.alias.strip() or model.name

    args = [
        settings.llama_server_path,
        "-m", model.path,
        "--alias", alias,
        "--host", settings.default_host,
        "--port", str(port),
        "-ngl", str(ngl),
        "-c", str(context_tokens),
        "-b", str(batch),
        "-ub", str(ubatch),
        "-t", str(threads),
        "-fa", "on" if model.flash_attn else "off",
        "-ctk", cache_k,
        "-ctv", cache_v,
        "--parallel", "1",
        "--jinja",
        "--metrics",
    ]
    if model.use_vision and model.mmproj_path and Path(model.mmproj_path).is_file():
        args.extend(["--mmproj", model.mmproj_path])
    if model.use_mtp and not low_vram_mode and model.mtp_draft_path and Path(model.mtp_draft_path).is_file():
        args.extend(["--model-draft", model.mtp_draft_path, "--spec-type", "draft-mtp", "--spec-draft-n-max", "4"])
    if model.extra_args.strip():
        args.extend(shlex.split(model.extra_args, posix=False))
    return args


_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _missing_split_shards(model_path: Path) -> list[str]:
    """Return missing sibling split-GGUF filenames when `model_path` is sharded."""
    match = _SPLIT_SHARD_RE.search(model_path.name)
    if not match:
        return []
    total_shards = int(match.group(2))
    if total_shards <= 1:
        return []
    prefix = model_path.name[: match.start()]
    missing: list[str] = []
    for idx in range(1, total_shards + 1):
        shard_name = f"{prefix}-{idx:05d}-of-{total_shards:05d}.gguf"
        if not (model_path.parent / shard_name).is_file():
            missing.append(shard_name)
    return missing


def start_model_server(
    model: ModelEntry,
    settings: AppSettings,
    context_tokens: int,
    low_vram_mode: bool = False,
    wait_seconds: float = 45.0,
) -> RunningState:
    stop_model_server(settings)

    state_path = shared_state_file()
    state_path.parent.mkdir(parents=True, exist_ok=True)
    out_log, err_log = log_files()

    env = os.environ.copy()
    cuda_cache = cache_dir() / "cuda-cache"
    cuda_cache.mkdir(parents=True, exist_ok=True)
    env["CUDA_CACHE_PATH"] = str(cuda_cache)
    env["CUDA_CACHE_MAXSIZE"] = "2147483648"

    port = model.port or settings.default_port
    endpoint = f"http://{settings.default_host}:{port}"

    if model.kind == "llama-cpp":
        if not settings.llama_server_path or not Path(settings.llama_server_path).is_file():
            raise FileNotFoundError(
                f"llama-server.exe not found: {settings.llama_server_path or '(not configured in Preferences)'}"
            )
        if not Path(model.path).is_file():
            raise FileNotFoundError(f"Model file not found: {model.path}")
        missing_shards = _missing_split_shards(Path(model.path))
        if missing_shards:
            raise FileNotFoundError(
                f"Missing split GGUF shard(s): {', '.join(missing_shards)}. "
                f"Re-download the model or place all shards in {Path(model.path).parent}."
            )
        cmd = build_llama_args(model, settings, context_tokens, low_vram_mode)
        cwd = str(Path(model.path).parent if Path(model.path).parent.is_dir() else config_dir())
        health_url = f"{endpoint}/health"
    else:
        if not model.launch_command.strip():
            raise ValueError(f"No launch command configured for {model.name}. Open Models -> Model Settings.")
        cmd = shlex.split(model.launch_command, posix=False)
        fallback_cwd = Path(model.path).parent if model.path and Path(model.path).parent.is_dir() else config_dir()
        cwd = model.working_dir or str(fallback_cwd)
        health_url = model.health_url.strip() or endpoint

    with out_log.open("wb") as fout, err_log.open("wb") as ferr:
        proc = subprocess.Popen(
            cmd,
            cwd=cwd,
            env=env,
            stdout=fout,
            stderr=ferr,
            creationflags=CREATE_NO_WINDOW | CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
        )

    profile_name = "low-vram" if low_vram_mode else ("full-gpu-64k" if context_tokens >= 65536 else "full-gpu")
    state_payload = {
        "pid": proc.pid,
        "modelId": model.id,
        "modelName": model.name,
        "kind": model.kind,
        "profile": profile_name,
        "contextTokens": context_tokens,
        "lowVramMode": low_vram_mode,
        "port": port,
        "endpoint": endpoint,
        "healthUrl": health_url,
        "vision": model.use_vision and bool(model.mmproj_path),
        "mtp": model.use_mtp and not low_vram_mode and bool(model.mtp_draft_path),
        "startedAt": datetime.now(timezone.utc).isoformat(),
    }
    state_path.write_text(json.dumps(state_payload, indent=2), encoding="utf-8")

    deadline = time.monotonic() + wait_seconds
    healthy = False
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            tail = ""
            if err_log.is_file():
                lines = err_log.read_text(encoding="utf-8", errors="ignore").splitlines()
                tail = "\n".join(lines[-15:])
            raise RuntimeError(f"Server exited early (code {proc.returncode}).\n{tail}".strip())
        if _http_healthy(health_url) or (model.kind != "llama-cpp" and _port_open(settings.default_host, port)):
            healthy = True
            break
        time.sleep(0.5)

    return RunningState(
        running=True,
        healthy=healthy,
        pid=proc.pid,
        model_id=model.id,
        model_name=model.name,
        context_tokens=context_tokens,
        low_vram_mode=low_vram_mode,
        endpoint=endpoint,
        kind=model.kind,
    )


def stop_model_server(settings: AppSettings) -> None:
    state_path = shared_state_file()
    pids: set[int] = set()
    if state_path.is_file():
        try:
            saved = json.loads(state_path.read_text(encoding="utf-8"))
            if isinstance(saved.get("pid"), int):
                pids.add(saved["pid"])
        except Exception:
            pass
        try:
            state_path.unlink()
        except OSError:
            pass

    ext = _find_llama_server_pid()
    if ext:
        pids.add(ext)

    for pid in pids:
        subprocess.run(
            ["taskkill", "/PID", str(pid), "/T", "/F"],
            capture_output=True,
            timeout=5,
            creationflags=CREATE_NO_WINDOW,
        )
    if pids:
        time.sleep(0.4)


def _launch_gui_target(target_path: Path, extra_args: list[str] | None = None) -> None:
    """Launch a local GUI script or executable detached without inheriting stdio pipes."""
    args = list(extra_args or [])
    suffix = target_path.suffix.lower()
    if suffix in {".bat", ".cmd"}:
        subprocess.Popen(
            ["cmd.exe", "/c", str(target_path), *args],
            cwd=str(target_path.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_NO_WINDOW,
        )
        return
    if suffix == ".ps1":
        subprocess.Popen(
            ["powershell.exe", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(target_path), *args],
            cwd=str(target_path.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_NO_WINDOW,
        )
        return
    if target_path.name.lower() in {"open-webui.exe", "open-webui"}:
        sibling_py = target_path.with_name("python.exe")
        cmd = (
            [str(sibling_py), "-c", "import sys; from open_webui import app; sys.exit(app())", "serve", *args]
            if sibling_py.is_file()
            else [str(target_path), "serve", *args]
        )
        subprocess.Popen(
            cmd,
            cwd=str(target_path.parent),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS | CREATE_NO_WINDOW,
        )
        return
    subprocess.Popen(
        [str(target_path), *args],
        cwd=str(target_path.parent),
        stdin=subprocess.DEVNULL,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        creationflags=CREATE_NEW_PROCESS_GROUP | DETACHED_PROCESS,
    )


def open_web_gui(settings: AppSettings, model: ModelEntry | None = None) -> None:
    if model and model.web_ui_url.strip():
        override = model.web_ui_url.strip()
        if override.lower().startswith(("http://", "https://")):
            parsed_ov = urllib.parse.urlparse(override)
            ov_host = parsed_ov.hostname or "127.0.0.1"
            ov_port = parsed_ov.port or (443 if parsed_ov.scheme == "https" else 80)
            if ov_host in {"127.0.0.1", "localhost"} and not _port_open(ov_host, ov_port):
                det_gui, det_url = detect_preferred_gui()
                if det_gui and Path(det_gui).is_file() and det_url.rstrip("/") == override.rstrip("/"):
                    _launch_gui_target(Path(det_gui))
                    return
            webbrowser.open(override)
            return
        override_path = Path(override.strip('"').strip("'"))
        if override_path.is_file():
            _launch_gui_target(override_path)
            return
        webbrowser.open(override)
        return

    gui_target = settings.preferred_gui.strip()
    default_url = f"http://{settings.default_host}:{model.port if model else settings.default_port}"
    gui_url = settings.preferred_gui_url.strip() or default_url

    if gui_target.lower().startswith(("http://", "https://")):
        webbrowser.open(gui_target)
        return

    if gui_target:
        direct_path = Path(gui_target.strip('"').strip("'"))
        cmd_parts: list[str] | None = None
        if direct_path.is_file():
            cmd_parts = [str(direct_path)]
        else:
            try:
                gui_parts = shlex.split(gui_target, posix=False)
            except ValueError:
                gui_parts = []
            if gui_parts:
                candidate = Path(gui_parts[0].strip('"').strip("'"))
                if candidate.is_file():
                    cmd_parts = [str(candidate), *gui_parts[1:]]
        if cmd_parts:
            target_path = Path(cmd_parts[0])
            if target_path.suffix.lower() == ".exe" and target_path.name.lower() != "open-webui.exe":
                _launch_gui_target(target_path, cmd_parts[1:])
                return

    # If the configured Web UI URL is already listening locally, open it directly in the browser.
    parsed = urllib.parse.urlparse(gui_url)
    ui_host = parsed.hostname or "127.0.0.1"
    ui_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    if ui_host in {"127.0.0.1", "localhost"} and _port_open(ui_host, ui_port):
        webbrowser.open(gui_url)
        return

    if gui_target and Path(gui_target).is_file():
        _launch_gui_target(Path(gui_target))
        return

    webbrowser.open(gui_url)
