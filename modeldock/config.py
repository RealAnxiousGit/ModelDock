"""Persistent configuration and model-agnostic local AI registry."""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import uuid
import winreg
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from . import DEFAULT_REPO

DEFAULT_WEB_GUI_URL = "http://127.0.0.1:8080"
DATA_DIR_REG_PATH = r"Software\ModelDock"
DATA_DIR_SIDECAR_NAME = "modeldock-data-dir.txt"

CONTEXT_OPTIONS: tuple[tuple[str, int], ...] = (
    ("8K", 8192),
    ("12K", 12288),
    ("16K", 16384),
    ("32K", 32768),
    ("64K", 65536),
    ("128K", 131072),
)

MODEL_KINDS: tuple[str, ...] = ("llama-cpp", "video-gen", "image-gen", "custom-server")
KV_CACHE_TYPES: tuple[str, ...] = ("f16", "q8_0", "q4_0")


def app_base_dir() -> Path:
    if getattr(sys, "frozen", False):
        return Path(sys.executable).resolve().parent
    return Path(__file__).resolve().parent.parent


def custom_data_dir() -> Path | None:
    env_dir = os.environ.get("MODELDOCK_DATA_DIR", "").strip()
    if env_dir:
        return Path(env_dir).expanduser()

    sidecar = app_base_dir() / DATA_DIR_SIDECAR_NAME
    if sidecar.is_file():
        try:
            for line in sidecar.read_text(encoding="utf-8", errors="ignore").splitlines():
                cleaned = line.strip()
                if cleaned and not cleaned.startswith("#"):
                    return Path(cleaned).expanduser()
        except OSError:
            pass

    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, DATA_DIR_REG_PATH, 0, winreg.KEY_READ) as key:
            val, _typ = winreg.QueryValueEx(key, "DataDir")
            cleaned = str(val or "").strip()
            if cleaned:
                return Path(cleaned).expanduser()
    except OSError:
        pass
    return None


def set_custom_data_dir(new_dir: Path | None) -> None:
    val = str(new_dir) if new_dir else ""
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, DATA_DIR_REG_PATH) as key:
        if val:
            winreg.SetValueEx(key, "DataDir", 0, winreg.REG_SZ, val)
        else:
            try:
                winreg.DeleteValue(key, "DataDir")
            except FileNotFoundError:
                pass

    sidecar = app_base_dir() / DATA_DIR_SIDECAR_NAME
    if sidecar.is_file() or getattr(sys, "frozen", False):
        if val:
            sidecar.write_text(val + "\n", encoding="utf-8")
        elif sidecar.is_file():
            sidecar.unlink()


def data_dir() -> Path:
    custom = custom_data_dir()
    if custom is not None:
        path = custom
    else:
        appdata = os.environ.get("APPDATA")
        base = Path(appdata) if appdata else (Path.home() / "AppData" / "Roaming")
        path = base / "ModelDock"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def config_dir() -> Path:
    return data_dir()


def state_dir() -> Path:
    path = data_dir() / "state"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def logs_dir() -> Path:
    path = data_dir() / "logs"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def cache_dir() -> Path:
    path = data_dir() / "cache"
    try:
        path.mkdir(parents=True, exist_ok=True)
    except OSError:
        pass
    return path


def config_file() -> Path:
    return config_dir() / "config.json"


def default_sync_dir() -> Path:
    return data_dir() / "synced-context"


def default_downloads_dir() -> Path:
    custom = custom_data_dir()
    if custom is not None:
        return custom / "instances"
    return Path.home() / "Documents" / "ModelDock" / "instances"


def detect_preferred_gui() -> tuple[str, str]:
    base = app_base_dir()
    droot = data_dir()
    candidates = [
        droot / "gui" / "Start-OpenWebUI.bat",
        droot / "Start-OpenWebUI.bat",
        droot / "gui" / "open-webui" / ".venv" / "Scripts" / "open-webui.exe",
        base / "Start-OpenWebUI.bat",
        base.parent / "Start-OpenWebUI.bat",
        base / "open-webui" / ".venv" / "Scripts" / "open-webui.exe",
        base.parent / "open-webui" / ".venv" / "Scripts" / "open-webui.exe",
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate.resolve()), "http://127.0.0.1:3080"
    on_path = shutil.which("open-webui") or shutil.which("open-webui.exe")
    if on_path:
        return str(Path(on_path).resolve()), "http://127.0.0.1:3080"
    return "", DEFAULT_WEB_GUI_URL


def detect_llama_server_path() -> str:
    on_path = shutil.which("llama-server") or shutil.which("llama-server.exe")
    if on_path:
        return str(Path(on_path).resolve())

    base = app_base_dir()
    droot = data_dir()
    candidates = [
        droot / "bin" / "llama-cpp" / "llama-server.exe",
        droot / "llama-server.exe",
        base / "bin" / "llama-cpp" / "llama-server.exe",
        base / "llama-server.exe",
        base.parent / "bin" / "llama-cpp" / "llama-server.exe",
        Path(os.environ.get("LOCALAPPDATA", "")) / "llama.cpp" / "llama-server.exe",
        Path("C:/Program Files/llama.cpp/llama-server.exe"),
    ]
    inst_dir = droot / "instances"
    if inst_dir.is_dir():
        try:
            candidates.extend(sorted(inst_dir.glob("*/bin/llama-cpp/llama-server.exe")))
        except OSError:
            pass
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    return ""


def default_models_dirs() -> list[Path]:
    base = app_base_dir()
    home = Path.home()
    candidates = [
        default_downloads_dir(),
        base / "models",
        base.parent / "models",
        home / "models",
        home / "Documents" / "AI" / "models",
        home / ".cache" / "lm-studio" / "models",
    ]
    seen: set[str] = set()
    result: list[Path] = []
    for path in candidates:
        if not path.is_dir():
            continue
        norm = os.path.normcase(os.path.abspath(str(path)))
        if norm not in seen:
            seen.add(norm)
            result.append(path)
    return result


@dataclass
class ModelEntry:
    id: str
    name: str
    kind: str = "llama-cpp"
    path: str = ""
    alias: str = ""
    mmproj_path: str = ""
    mtp_draft_path: str = ""
    default_context: int = 32768
    n_gpu_layers: int = 99
    low_vram_layers: int = 22
    flash_attn: bool = True
    cache_type_k: str = "q8_0"
    cache_type_v: str = "q8_0"
    use_vision: bool = True
    use_mtp: bool = True
    extra_args: str = ""
    # Fields for video-gen, image-gen, or custom local AI servers.
    launch_command: str = ""
    working_dir: str = ""
    port: int = 8080
    health_url: str = ""
    web_ui_url: str = ""
    estimated_vram_mb: int = 0

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ModelEntry:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if not filtered.get("id"):
            filtered["id"] = str(uuid.uuid4())
        if not filtered.get("name"):
            filtered["name"] = Path(filtered.get("path", "Model")).stem or "Unnamed Model"
        return cls(**filtered)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AppSettings:
    language: str = "auto"
    theme: str = "system"
    start_on_boot: bool = False
    start_minimized: bool = False
    minimize_to_tray: bool = True
    check_updates_on_startup: bool = True
    open_gui_on_start: bool = True
    preferred_gui: str = field(default_factory=lambda: detect_preferred_gui()[0])
    preferred_gui_url: str = field(default_factory=lambda: detect_preferred_gui()[1])
    llama_server_path: str = field(default_factory=detect_llama_server_path)
    downloads_dir: str = field(default_factory=lambda: str(default_downloads_dir()))
    download_server: str = "auto"
    custom_download_mirror: str = ""
    download_rate_unit: str = "bytes"
    download_min_bandwidth_mb_s: float = 0.0
    download_max_bandwidth_mb_s: float = 0.0
    prompt_download_location: bool = False
    show_nsfw_models: bool = False
    hf_token: str = ""
    hf_username: str = ""
    default_host: str = "127.0.0.1"
    default_port: int = 8080
    threads: int = 0
    vram_safety_buffer_mb: int = 600
    context_warn_ratio: float = 0.75
    github_repo: str = DEFAULT_REPO
    github_token: str = ""
    sync_root: str = field(default_factory=lambda: str(default_sync_dir()))
    last_selected_model_id: str = ""
    last_selected_context: int = 32768
    use_low_vram_mode: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AppSettings:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        return cls(**{k: v for k, v in data.items() if k in valid})

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass
class AppConfig:
    settings: AppSettings = field(default_factory=AppSettings)
    models: list[ModelEntry] = field(default_factory=list)


def _pair_companion_files(gguf: Path) -> tuple[str, str]:
    """Auto-detect matching mmproj or speculative draft GGUFs in the same directory."""
    parent = gguf.parent
    mmproj_path = ""
    draft_path = ""
    try:
        mmprojs = sorted(parent.glob("mmproj*.gguf"))
        if len(mmprojs) == 1:
            mmproj_path = str(mmprojs[0])
        elif len(mmprojs) > 1:
            stem_tokens = {tok for tok in gguf.stem.lower().replace("_", "-").split("-") if len(tok) >= 3}
            for cand in mmprojs:
                if any(tok in cand.stem.lower() for tok in stem_tokens):
                    mmproj_path = str(cand)
                    break

        drafts = sorted(
            p for p in parent.glob("*.gguf")
            if p != gguf and (p.name.lower().startswith("mtp-") or "draft" in p.name.lower())
        )
        if len(drafts) == 1:
            draft_path = str(drafts[0])
        elif len(drafts) > 1:
            stem_tokens = {tok for tok in gguf.stem.lower().replace("_", "-").split("-") if len(tok) >= 3}
            for cand in drafts:
                if any(tok in cand.stem.lower() for tok in stem_tokens):
                    draft_path = str(cand)
                    break
    except OSError:
        pass
    return mmproj_path, draft_path


_SPLIT_SHARD_RE = re.compile(r"-(\d{5})-of-(\d{5})\.gguf$", re.IGNORECASE)


def _is_auxiliary_gguf(name: str) -> bool:
    low = name.lower()
    if low.startswith("mmproj") or low.startswith("mtp-") or "-draft" in low or "_draft" in low:
        return True
    shard = _SPLIT_SHARD_RE.search(name)
    return bool(shard and int(shard.group(1)) > 1)


def _discover_default_models(search_dirs: list[Path] | None = None, default_port: int = 8080) -> list[ModelEntry]:
    roots = search_dirs if search_dirs is not None else default_models_dirs()
    found: list[ModelEntry] = []
    seen: set[str] = set()

    for models_dir in roots:
        if not models_dir.is_dir():
            continue
        try:
            ggufs = sorted(models_dir.rglob("*.gguf"))
        except OSError:
            continue
        for gguf in ggufs:
            if _is_auxiliary_gguf(gguf.name):
                continue
            norm = os.path.normcase(os.path.abspath(str(gguf)))
            if norm in seen:
                continue
            seen.add(norm)
            mmproj, draft = _pair_companion_files(gguf)
            found.append(
                ModelEntry(
                    id=str(uuid.uuid4()),
                    name=gguf.stem,
                    kind="llama-cpp",
                    path=str(gguf),
                    mmproj_path=mmproj,
                    mtp_draft_path=draft,
                    default_context=32768,
                    n_gpu_layers=99,
                    low_vram_layers=22,
                    flash_attn=True,
                    cache_type_k="q8_0",
                    cache_type_v="q8_0",
                    use_vision=bool(mmproj),
                    use_mtp=bool(draft),
                    port=default_port,
                )
            )
    return found


def load_config(path: Path | None = None) -> AppConfig:
    target = path or config_file()
    if target.is_file():
        try:
            raw = json.loads(target.read_text(encoding="utf-8"))
            settings = AppSettings.from_dict(raw.get("settings", {}))
            if not settings.llama_server_path:
                settings.llama_server_path = detect_llama_server_path()
            models = [ModelEntry.from_dict(m) for m in raw.get("models", [])]
            cfg = AppConfig(settings=settings, models=models)
            return cfg
        except Exception:
            pass

    settings = AppSettings()
    cfg = AppConfig(settings=settings, models=_discover_default_models(default_port=settings.default_port))
    if cfg.models and not cfg.settings.last_selected_model_id:
        cfg.settings.last_selected_model_id = cfg.models[0].id
    try:
        save_config(cfg, target)
    except OSError:
        pass
    return cfg


def save_config(cfg: AppConfig, path: Path | None = None) -> None:
    target = path or config_file()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "settings": cfg.settings.to_dict(),
        "models": [m.to_dict() for m in cfg.models],
    }
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    tmp.replace(target)


def scan_additional_gguf_models(cfg: AppConfig, search_dirs: list[Path] | None = None) -> int:
    roots = list(search_dirs) if search_dirs is not None else default_models_dirs()
    if search_dirs is None and cfg.settings.downloads_dir:
        dl = Path(cfg.settings.downloads_dir)
        if dl.is_dir() and dl not in roots:
            roots.insert(0, dl)
    known_paths = {os.path.normcase(os.path.abspath(m.path)) for m in cfg.models if m.path}
    added = 0
    for entry in _discover_default_models(search_dirs=roots, default_port=cfg.settings.default_port):
        norm = os.path.normcase(os.path.abspath(entry.path))
        if norm in known_paths:
            continue
        cfg.models.append(entry)
        known_paths.add(norm)
        added += 1
    return added
