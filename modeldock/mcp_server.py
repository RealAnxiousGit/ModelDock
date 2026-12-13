"""Headless stdio MCP server ('ModelDock-Tools') for AI-assisted tuning and control."""

from __future__ import annotations

import ctypes
import json
import msvcrt
import os
import sys
from pathlib import Path
from typing import Any, BinaryIO

from . import APP_NAME, APP_VERSION
from .config import (
    AppConfig,
    CONTEXT_OPTIONS,
    KV_CACHE_TYPES,
    ModelEntry,
    load_config,
    save_config,
)
from .runner import read_running_state, start_model_server, stop_model_server
from .vram import (
    compute_status_indicator,
    estimate_required_vram_mb,
    query_gpu_stats,
    query_llama_context_usage_url,
)

MCP_SERVER_NAME = "ModelDock-Tools"
PROTOCOL_VERSION = "2024-11-05"

TOOLS_SPEC: list[dict[str, Any]] = [
    {
        "name": "modeldock_get_status",
        "description": (
            "Read live GPU VRAM/temperature/utilization, currently running model server state, "
            "active context fill ratio, and per-model VRAM readiness."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "modeldock_list_models",
        "description": (
            "List all models configured in ModelDock with their paths, context size, Flash Attention, "
            "KV cache types, GPU layers, and ports."
        ),
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "modeldock_update_model",
        "description": (
            "Update settings for a configured model (by model_id or name substring), including "
            "default_context, flash_attn, cache_type_k, cache_type_v, n_gpu_layers, low_vram_layers, "
            "use_vision, use_mtp, extra_args, port, estimated_vram_mb, launch_command, or web_ui_url."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "Model ID or case-insensitive name match."},
                "alias": {"type": "string", "description": "Optional OpenAI API model alias (--alias)."},
                "default_context": {"type": "integer", "description": "Context window in tokens (e.g. 8192..131072)."},
                "flash_attn": {"type": "boolean", "description": "Enable or disable Flash Attention (-fa on/off)."},
                "cache_type_k": {"type": "string", "enum": list(KV_CACHE_TYPES)},
                "cache_type_v": {"type": "string", "enum": list(KV_CACHE_TYPES)},
                "n_gpu_layers": {"type": "integer"},
                "low_vram_layers": {"type": "integer"},
                "use_vision": {"type": "boolean"},
                "use_mtp": {"type": "boolean"},
                "extra_args": {"type": "string"},
                "port": {"type": "integer"},
                "estimated_vram_mb": {"type": "integer"},
                "launch_command": {"type": "string"},
                "web_ui_url": {"type": "string"},
            },
            "required": ["model_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "modeldock_get_preferences",
        "description": "Read ModelDock global preferences (redacting any saved GitHub token).",
        "inputSchema": {"type": "object", "properties": {}, "additionalProperties": False},
    },
    {
        "name": "modeldock_update_preferences",
        "description": (
            "Modify ModelDock global preferences such as use_low_vram_mode, last_selected_context, "
            "vram_safety_buffer_mb, context_warn_ratio, open_gui_on_start, preferred_gui, "
            "preferred_gui_url, default_port, or check_updates_on_startup."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "use_low_vram_mode": {"type": "boolean"},
                "theme": {"type": "string", "enum": ["system", "light", "dark"]},
                "last_selected_context": {"type": "integer"},
                "vram_safety_buffer_mb": {"type": "integer"},
                "context_warn_ratio": {"type": "number"},
                "open_gui_on_start": {"type": "boolean"},
                "preferred_gui": {"type": "string"},
                "preferred_gui_url": {"type": "string"},
                "default_port": {"type": "integer"},
                "check_updates_on_startup": {"type": "boolean"},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "modeldock_optimize_for_gpu",
        "description": (
            "Inspect the user's live NVIDIA GPU VRAM and compute optimal Flash Attention, KV Cache, "
            "context window, and GPU layer offload settings for a model. Set apply=true to save them."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "model_id": {"type": "string", "description": "Optional model ID or name; defaults to selected/first model."},
                "target_mode": {
                    "type": "string",
                    "enum": ["balanced", "max_context", "low_vram"],
                    "description": "Optimization goal (default: balanced).",
                },
                "apply": {"type": "boolean", "description": "Persist the recommended settings to ModelDock config."},
            },
            "additionalProperties": False,
        },
    },
    {
        "name": "modeldock_control_server",
        "description": "Start, stop, or restart a local model server managed by ModelDock.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "action": {"type": "string", "enum": ["start", "stop", "restart"]},
                "model_id": {"type": "string", "description": "Model ID or name (defaults to selected/first model)."},
                "context_tokens": {"type": "integer", "description": "Optional context override."},
                "low_vram_mode": {"type": "boolean", "description": "Optional Low-VRAM override."},
            },
            "required": ["action"],
            "additionalProperties": False,
        },
    },
]


def resolve_mcp_command() -> tuple[str, list[str]]:
    if getattr(sys, "frozen", False):
        return str(Path(sys.executable).resolve()), ["--mcp"]
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    for candidate in (main_py.parent / "dist" / f"{APP_NAME}.exe", main_py.parent.parent / f"{APP_NAME}.exe"):
        if candidate.is_file():
            return str(candidate.resolve()), ["--mcp"]
    return str(Path(sys.executable).resolve()), [str(main_py), "--mcp"]


def build_mcp_config_dict() -> dict[str, Any]:
    command, args = resolve_mcp_command()
    return {
        "mcpServers": {
            MCP_SERVER_NAME: {
                "command": command,
                "args": args,
            }
        }
    }


def build_mcp_config_json() -> str:
    return json.dumps(build_mcp_config_dict(), indent=2)


def _find_model(cfg: AppConfig, model_id: str | None) -> ModelEntry | None:
    if not cfg.models:
        return None
    if model_id:
        needle = model_id.strip().lower()
        for m in cfg.models:
            if m.id.lower() == needle:
                return m
        for m in cfg.models:
            if needle in m.name.lower():
                return m
        return None
    if cfg.settings.last_selected_model_id:
        for m in cfg.models:
            if m.id == cfg.settings.last_selected_model_id:
                return m
    return cfg.models[0]


def _optimize_settings(cfg: AppConfig, model: ModelEntry, target_mode: str) -> dict[str, Any]:
    gpu = query_gpu_stats()
    total_mb = gpu.total_mb if gpu else 8192
    free_mb = gpu.free_mb if gpu else int(total_mb * 0.85)
    buf = cfg.settings.vram_safety_buffer_mb

    if model.kind != "llama-cpp":
        est = estimate_required_vram_mb(model, 0, False, buf)
        return {
            "gpu": gpu.__dict__ if gpu else None,
            "model_id": model.id,
            "model_name": model.name,
            "recommended": {"estimated_vram_mb": model.estimated_vram_mb},
            "estimated_required_vram_mb": est,
            "fits_current_free_vram": free_mb >= est,
            "notes": "Non-llama.cpp model; adjust estimated_vram_mb or launch_command arguments as needed.",
        }

    # Always enable Flash Attention so quantized KV caches work at full speed.
    rec_fa = True
    rec_low_vram = target_mode == "low_vram"

    if target_mode == "low_vram":
        rec_k, rec_v = "q8_0", "q8_0"
        rec_ctx = 16384
        rec_ngl = model.n_gpu_layers
        rec_low_layers = min(model.low_vram_layers, 22)
    elif target_mode == "max_context":
        rec_k, rec_v = "q4_0", "q4_0"
        rec_ngl = 99
        rec_low_layers = model.low_vram_layers
        rec_ctx = 32768
        for _label, ctx in reversed(CONTEXT_OPTIONS):
            probe = ModelEntry.from_dict(model.to_dict())
            probe.flash_attn = True
            probe.cache_type_k = rec_k
            probe.cache_type_v = rec_v
            if estimate_required_vram_mb(probe, ctx, False, buf) <= max(free_mb, int(total_mb * 0.90)):
                rec_ctx = ctx
                break
    else:
        # Balanced: prioritize q8_0 KV quality + full GPU offload; fall back to q4_0 or lower ctx if VRAM is tight.
        rec_ngl = 99
        rec_low_layers = model.low_vram_layers
        rec_k, rec_v = "q8_0", "q8_0"
        rec_ctx = 32768
        budget = max(free_mb, int(total_mb * 0.88))
        candidates = [
            (32768, "q8_0", False),
            (65536, "q4_0", False),
            (16384, "q8_0", False),
            (16384, "q4_0", False),
            (12288, "q8_0", True),
        ]
        chosen = candidates[-1]
        for ctx, kv, low in candidates:
            probe = ModelEntry.from_dict(model.to_dict())
            probe.flash_attn = True
            probe.cache_type_k = kv
            probe.cache_type_v = kv
            if estimate_required_vram_mb(probe, ctx, low, buf) <= budget:
                chosen = (ctx, kv, low)
                break
        rec_ctx, rec_k, rec_low_vram = chosen
        rec_v = rec_k

    probe = ModelEntry.from_dict(model.to_dict())
    probe.flash_attn = rec_fa
    probe.cache_type_k = rec_k
    probe.cache_type_v = rec_v
    probe.n_gpu_layers = rec_ngl
    probe.low_vram_layers = rec_low_layers
    est_mb = estimate_required_vram_mb(probe, rec_ctx, rec_low_vram, buf)

    return {
        "gpu": gpu.__dict__ if gpu else None,
        "model_id": model.id,
        "model_name": model.name,
        "target_mode": target_mode,
        "recommended": {
            "flash_attn": rec_fa,
            "cache_type_k": rec_k,
            "cache_type_v": rec_v,
            "default_context": rec_ctx,
            "n_gpu_layers": rec_ngl,
            "low_vram_layers": rec_low_layers,
            "use_low_vram_mode": rec_low_vram,
        },
        "estimated_required_vram_mb": est_mb,
        "fits_current_free_vram": free_mb >= est_mb,
    }


def dispatch_tool(name: str, args: dict[str, Any], config_path: Path | None = None) -> dict[str, Any]:
    cfg = load_config(config_path)

    if name == "modeldock_get_status":
        gpu = query_gpu_stats()
        running = read_running_state(cfg.settings)
        ctx_usage = (
            query_llama_context_usage_url(running.endpoint)
            if running.running and running.kind == "llama-cpp"
            else None
        )
        selected = _find_model(cfg, None)
        indicator = compute_status_indicator(
            gpu=gpu,
            model=selected,
            context_tokens=cfg.settings.last_selected_context,
            low_vram_mode=cfg.settings.use_low_vram_mode,
            safety_buffer_mb=cfg.settings.vram_safety_buffer_mb,
            is_running=running.running,
            context_usage=ctx_usage,
            context_warn_ratio=cfg.settings.context_warn_ratio,
        )
        models_summary = []
        for m in cfg.models:
            est = estimate_required_vram_mb(
                m,
                m.default_context,
                cfg.settings.use_low_vram_mode,
                cfg.settings.vram_safety_buffer_mb,
            )
            models_summary.append(
                {
                    "id": m.id,
                    "name": m.name,
                    "kind": m.kind,
                    "default_context": m.default_context,
                    "flash_attn": m.flash_attn,
                    "cache_type_k": m.cache_type_k,
                    "cache_type_v": m.cache_type_v,
                    "estimated_vram_mb": est,
                    "fits_free_vram": bool(gpu and gpu.free_mb >= est),
                }
            )
        return {
            "app": f"{APP_NAME} v{APP_VERSION}",
            "gpu": gpu.__dict__ if gpu else None,
            "running": running.__dict__,
            "context_usage": (
                {
                    "used_tokens": ctx_usage.used_tokens,
                    "max_tokens": ctx_usage.max_tokens,
                    "ratio": round(ctx_usage.ratio, 4),
                }
                if ctx_usage
                else None
            ),
            "indicator": indicator.__dict__,
            "models": models_summary,
        }

    if name == "modeldock_list_models":
        return {
            "selected_model_id": cfg.settings.last_selected_model_id,
            "models": [m.to_dict() for m in cfg.models],
        }

    if name == "modeldock_update_model":
        model = _find_model(cfg, args.get("model_id"))
        if not model:
            raise ValueError(f"Model not found: {args.get('model_id')}")
        editable = (
            "alias",
            "default_context",
            "flash_attn",
            "cache_type_k",
            "cache_type_v",
            "n_gpu_layers",
            "low_vram_layers",
            "use_vision",
            "use_mtp",
            "extra_args",
            "port",
            "estimated_vram_mb",
            "launch_command",
            "web_ui_url",
        )
        changed: dict[str, Any] = {}
        for field_name in editable:
            if field_name not in args or args[field_name] is None:
                continue
            val = args[field_name]
            if field_name in ("cache_type_k", "cache_type_v") and val not in KV_CACHE_TYPES:
                raise ValueError(f"{field_name} must be one of {KV_CACHE_TYPES}")
            if field_name == "default_context" and int(val) < 1024:
                raise ValueError("default_context must be >= 1024")
            if field_name == "port" and not (1 <= int(val) <= 65535):
                raise ValueError("port must be between 1 and 65535")
            setattr(model, field_name, val)
            changed[field_name] = val

        if "default_context" in changed and model.id == cfg.settings.last_selected_model_id:
            cfg.settings.last_selected_context = model.default_context
        save_config(cfg, config_path)
        est = estimate_required_vram_mb(
            model,
            model.default_context,
            cfg.settings.use_low_vram_mode,
            cfg.settings.vram_safety_buffer_mb,
        )
        return {"updated_fields": changed, "model": model.to_dict(), "estimated_vram_mb": est}

    if name == "modeldock_get_preferences":
        data = cfg.settings.to_dict()
        data["github_token"] = "***" if data.get("github_token") else ""
        data["hf_token"] = "***" if data.get("hf_token") else ""
        return data

    if name == "modeldock_update_preferences":
        editable = (
            "use_low_vram_mode",
            "theme",
            "last_selected_context",
            "vram_safety_buffer_mb",
            "context_warn_ratio",
            "open_gui_on_start",
            "preferred_gui",
            "preferred_gui_url",
            "default_port",
            "check_updates_on_startup",
        )
        changed = {}
        for field_name in editable:
            if field_name not in args or args[field_name] is None:
                continue
            val = args[field_name]
            if field_name == "context_warn_ratio" and not (0.1 <= float(val) <= 0.99):
                raise ValueError("context_warn_ratio must be between 0.1 and 0.99")
            setattr(cfg.settings, field_name, val)
            changed[field_name] = val
        save_config(cfg, config_path)
        data = cfg.settings.to_dict()
        data["github_token"] = "***" if data.get("github_token") else ""
        data["hf_token"] = "***" if data.get("hf_token") else ""
        return {"updated_fields": changed, "preferences": data}

    if name == "modeldock_optimize_for_gpu":
        model = _find_model(cfg, args.get("model_id"))
        if not model:
            raise ValueError("No matching model configured in ModelDock.")
        target_mode = str(args.get("target_mode") or "balanced")
        plan = _optimize_settings(cfg, model, target_mode)
        if args.get("apply"):
            rec = plan["recommended"]
            if model.kind == "llama-cpp":
                model.flash_attn = bool(rec["flash_attn"])
                model.cache_type_k = str(rec["cache_type_k"])
                model.cache_type_v = str(rec["cache_type_v"])
                model.default_context = int(rec["default_context"])
                model.n_gpu_layers = int(rec["n_gpu_layers"])
                model.low_vram_layers = int(rec["low_vram_layers"])
                cfg.settings.last_selected_model_id = model.id
                cfg.settings.last_selected_context = model.default_context
                cfg.settings.use_low_vram_mode = bool(rec["use_low_vram_mode"])
                save_config(cfg, config_path)
            plan["applied"] = True
        else:
            plan["applied"] = False
        return plan

    if name == "modeldock_control_server":
        action = str(args.get("action") or "").lower()
        if action == "stop":
            stop_model_server(cfg.settings)
            return {"action": "stop", "running": read_running_state(cfg.settings).__dict__}
        if action in ("start", "restart"):
            model = _find_model(cfg, args.get("model_id"))
            if not model:
                raise ValueError("No matching model found to start.")
            ctx = int(args.get("context_tokens") or model.default_context)
            low = (
                bool(args["low_vram_mode"])
                if "low_vram_mode" in args and args["low_vram_mode"] is not None
                else cfg.settings.use_low_vram_mode
            )
            state = start_model_server(model, cfg.settings, ctx, low_vram_mode=low)
            return {"action": action, "running": state.__dict__}
        raise ValueError(f"Unsupported action: {action}")

    raise ValueError(f"Unknown tool: {name}")


def handle_rpc_request(msg: dict[str, Any], config_path: Path | None = None) -> dict[str, Any] | None:
    req_id = msg.get("id")
    method = msg.get("method", "")
    params = msg.get("params") or {}

    if method == "notifications/initialized" or (req_id is None and method.startswith("notifications/")):
        return None

    try:
        if method == "initialize":
            result = {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": {"name": MCP_SERVER_NAME, "version": APP_VERSION},
            }
        elif method == "ping":
            result = {}
        elif method == "tools/list":
            result = {"tools": TOOLS_SPEC}
        elif method == "tools/call":
            tool_name = str(params.get("name") or "")
            tool_args = params.get("arguments") or {}
            payload = dispatch_tool(tool_name, tool_args, config_path=config_path)
            result = {
                "content": [{"type": "text", "text": json.dumps(payload, indent=2)}],
                "isError": False,
            }
        else:
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "error": {"code": -32601, "message": f"Method not found: {method}"},
            }
        return {"jsonrpc": "2.0", "id": req_id, "result": result}
    except Exception as exc:
        if method == "tools/call":
            return {
                "jsonrpc": "2.0",
                "id": req_id,
                "result": {
                    "content": [{"type": "text", "text": str(exc)}],
                    "isError": True,
                },
            }
        return {
            "jsonrpc": "2.0",
            "id": req_id,
            "error": {"code": -32603, "message": str(exc)},
        }


def _open_stdio_streams() -> tuple[BinaryIO, BinaryIO]:
    """Ensure binary stdin/stdout streams exist even inside a PyInstaller --windowed GUI binary."""
    in_stream = getattr(sys.stdin, "buffer", None) if sys.stdin is not None else None
    out_stream = getattr(sys.stdout, "buffer", None) if sys.stdout is not None else None

    if in_stream is None:
        h_in = ctypes.windll.kernel32.GetStdHandle(-10)
        fd_in = msvcrt.open_osfhandle(h_in, os.O_RDONLY | os.O_BINARY)
        in_stream = os.fdopen(fd_in, "rb", buffering=0)
    if out_stream is None:
        h_out = ctypes.windll.kernel32.GetStdHandle(-11)
        fd_out = msvcrt.open_osfhandle(h_out, os.O_WRONLY | os.O_BINARY)
        out_stream = os.fdopen(fd_out, "wb", buffering=0)
    return in_stream, out_stream


def run_stdio_server(config_path: Path | None = None) -> None:
    in_stream, out_stream = _open_stdio_streams()
    buf = b""
    while True:
        chunk = in_stream.read(4096) if hasattr(in_stream, "read") else b""
        if not chunk:
            break
        buf += chunk
        while b"\n" in buf:
            raw_line, buf = buf.split(b"\n", 1)
            line = raw_line.decode("utf-8", errors="ignore").strip()
            if not line:
                continue
            try:
                msg = json.loads(line)
            except json.JSONDecodeError as exc:
                err = {
                    "jsonrpc": "2.0",
                    "id": None,
                    "error": {"code": -32700, "message": f"Parse error: {exc}"},
                }
                out_stream.write((json.dumps(err) + "\n").encode("utf-8"))
                out_stream.flush()
                continue

            resp = handle_rpc_request(msg, config_path=config_path)
            if resp is not None:
                out_stream.write((json.dumps(resp) + "\n").encode("utf-8"))
                out_stream.flush()
