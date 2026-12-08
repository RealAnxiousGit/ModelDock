"""Behavioral tests for ModelDock core modules, MCP tools, and i18n coverage."""

from __future__ import annotations

import ast
import json
import tempfile
import unittest
from pathlib import Path

from modeldock import i18n
from modeldock.agent_importer import DiscoveredAsset, import_assets, scan_agent_assets
from modeldock.config import (
    AppConfig,
    AppSettings,
    ModelEntry,
    _discover_default_models,
    load_config,
    save_config,
)
from modeldock.mcp_server import MCP_SERVER_NAME, build_mcp_config_dict, build_mcp_config_json, handle_rpc_request
from modeldock.runner import build_llama_args
from modeldock.ui.motion import _ease_out_cubic
from modeldock.updater import is_newer_version, parse_semver
from modeldock.vram import (
    ContextUsage,
    GpuStats,
    compute_status_indicator,
    estimate_required_vram_mb,
)

REPO_ROOT = Path(__file__).resolve().parent.parent


def _collect_marked_strings() -> set[str]:
    strings: set[str] = set()
    for py_file in (REPO_ROOT / "modeldock").rglob("*.py"):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in {"tr", "trf", "n_"}:
                if node.args and isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, str):
                    strings.add(node.args[0].value)
    return strings


class TestModelDockCore(unittest.TestCase):
    def test_config_roundtrip_and_video_model(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg = AppConfig()
            cfg.models = [
                ModelEntry(id="sample-llm", name="Sample 12B Q4", kind="llama-cpp", path="C:\\models\\sample-12b.gguf"),
                ModelEntry(
                    id="sample-video",
                    name="Local Video Model",
                    kind="video-gen",
                    launch_command="python server.py",
                    port=8188,
                    web_ui_url="http://127.0.0.1:8188",
                    estimated_vram_mb=8192,
                ),
            ]
            save_config(cfg, cfg_path)
            reloaded = load_config(cfg_path)
            self.assertEqual(len(reloaded.models), 2)
            self.assertEqual(reloaded.models[1].kind, "video-gen")
            self.assertEqual(reloaded.models[1].port, 8188)

    def test_generic_gguf_discovery_and_companion_pairing(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = Path(tmp) / "models"
            models_dir.mkdir()
            (models_dir / "llama-3.2-vision-q4.gguf").write_bytes(b"\x00" * 16)
            (models_dir / "mmproj-f16.gguf").write_bytes(b"\x00" * 16)
            (models_dir / "mtp-draft.gguf").write_bytes(b"\x00" * 16)

            discovered = _discover_default_models(search_dirs=[models_dir])
            self.assertEqual(len(discovered), 1)
            entry = discovered[0]
            self.assertEqual(entry.name, "llama-3.2-vision-q4")
            self.assertTrue(entry.mmproj_path.endswith("mmproj-f16.gguf"))
            self.assertTrue(entry.mtp_draft_path.endswith("mtp-draft.gguf"))
            self.assertTrue(entry.use_vision)
            self.assertTrue(entry.use_mtp)

    def test_vram_status_green_red_yellow(self) -> None:
        model = ModelEntry(id="m", name="Sample 12B", kind="llama-cpp", estimated_vram_mb=8500)
        low_gpu = GpuStats("12GB GPU", 12288, 7000, 5288, 45, 10)
        free_gpu = GpuStats("12GB GPU", 12288, 1500, 10788, 38, 2)

        red = compute_status_indicator(
            gpu=low_gpu, model=model, context_tokens=32768, low_vram_mode=False,
            safety_buffer_mb=600, is_running=False, context_usage=None,
        )
        self.assertEqual(red.color, "red")

        green = compute_status_indicator(
            gpu=free_gpu, model=model, context_tokens=32768, low_vram_mode=False,
            safety_buffer_mb=600, is_running=False, context_usage=None,
        )
        self.assertEqual(green.color, "green")

        yellow = compute_status_indicator(
            gpu=low_gpu, model=model, context_tokens=32768, low_vram_mode=False,
            safety_buffer_mb=600, is_running=True,
            context_usage=ContextUsage(used_tokens=26000, max_tokens=32768),
            context_warn_ratio=0.75,
        )
        self.assertEqual(yellow.color, "yellow")

        running_green = compute_status_indicator(
            gpu=low_gpu, model=model, context_tokens=32768, low_vram_mode=False,
            safety_buffer_mb=600, is_running=True,
            context_usage=ContextUsage(used_tokens=4000, max_tokens=32768),
            context_warn_ratio=0.75,
        )
        self.assertEqual(running_green.color, "green")

    def test_video_model_vram_estimate(self) -> None:
        vid = ModelEntry(id="v", name="Video Generator", kind="video-gen", estimated_vram_mb=9000)
        self.assertEqual(estimate_required_vram_mb(vid, 0, False, 500), 9500)

    def test_flash_attention_and_kv_cache_args_and_vram(self) -> None:
        settings = AppSettings(llama_server_path="C:\\bin\\llama-server.exe")
        m_fa_q4 = ModelEntry(
            id="m1", name="Sample LLM", alias="my-local-llm", path="C:\\models\\sample.gguf",
            flash_attn=True, cache_type_k="q4_0", cache_type_v="q4_0",
        )
        m_fa_q8 = ModelEntry(
            id="m2", name="Sample LLM", path="C:\\models\\sample.gguf",
            flash_attn=True, cache_type_k="q8_0", cache_type_v="q8_0",
        )
        m_no_fa = ModelEntry(
            id="m3", name="Sample LLM", path="C:\\models\\sample.gguf",
            flash_attn=False, cache_type_k="q4_0", cache_type_v="q4_0",
        )

        args_on = build_llama_args(m_fa_q4, settings, 32768, False)
        self.assertEqual(args_on[args_on.index("--alias") + 1], "my-local-llm")
        self.assertEqual(args_on[args_on.index("-fa") + 1], "on")
        self.assertEqual(args_on[args_on.index("-ctk") + 1], "q4_0")
        self.assertEqual(args_on[args_on.index("-ctv") + 1], "q4_0")

        # When Flash Attention is off, quantized KV must fall back to f16 to prevent llama-server failure.
        args_off = build_llama_args(m_no_fa, settings, 32768, False)
        self.assertEqual(args_off[args_off.index("-fa") + 1], "off")
        self.assertEqual(args_off[args_off.index("-ctk") + 1], "f16")
        self.assertEqual(args_off[args_off.index("-ctv") + 1], "f16")

        v_q4 = estimate_required_vram_mb(m_fa_q4, 32768, False, 600)
        v_q8 = estimate_required_vram_mb(m_fa_q8, 32768, False, 600)
        v_no_fa = estimate_required_vram_mb(m_no_fa, 32768, False, 600)
        self.assertLess(v_q4, v_q8)
        self.assertLess(v_q8, v_no_fa)

    def test_mcp_server_rpc_and_config_snippet(self) -> None:
        cfg_dict = build_mcp_config_dict()
        self.assertIn(MCP_SERVER_NAME, cfg_dict["mcpServers"])
        self.assertIn("--mcp", cfg_dict["mcpServers"][MCP_SERVER_NAME]["args"])
        parsed = json.loads(build_mcp_config_json())
        self.assertEqual(parsed, cfg_dict)

        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg = AppConfig()
            cfg.models = [
                ModelEntry(
                    id="test-llm",
                    name="Test LLM",
                    path="C:\\models\\test.gguf",
                    default_context=32768,
                    flash_attn=True,
                    cache_type_k="q8_0",
                    cache_type_v="q8_0",
                )
            ]
            save_config(cfg, cfg_path)

            init_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 1, "method": "initialize"}, cfg_path)
            self.assertEqual(init_resp["result"]["serverInfo"]["name"], MCP_SERVER_NAME)

            list_resp = handle_rpc_request({"jsonrpc": "2.0", "id": 2, "method": "tools/list"}, cfg_path)
            tool_names = {t["name"] for t in list_resp["result"]["tools"]}
            self.assertIn("modeldock_update_model", tool_names)
            self.assertIn("modeldock_optimize_for_gpu", tool_names)

            upd_resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 3,
                    "method": "tools/call",
                    "params": {
                        "name": "modeldock_update_model",
                        "arguments": {
                            "model_id": "test-llm",
                            "alias": "custom-alias",
                            "flash_attn": False,
                            "cache_type_k": "f16",
                            "cache_type_v": "f16",
                            "default_context": 16384,
                        },
                    },
                },
                cfg_path,
            )
            self.assertFalse(upd_resp["result"]["isError"])
            reloaded = load_config(cfg_path)
            self.assertEqual(reloaded.models[0].alias, "custom-alias")
            self.assertFalse(reloaded.models[0].flash_attn)
            self.assertEqual(reloaded.models[0].cache_type_k, "f16")
            self.assertEqual(reloaded.models[0].default_context, 16384)

            opt_resp = handle_rpc_request(
                {
                    "jsonrpc": "2.0",
                    "id": 4,
                    "method": "tools/call",
                    "params": {
                        "name": "modeldock_optimize_for_gpu",
                        "arguments": {"model_id": "test-llm", "target_mode": "balanced", "apply": True},
                    },
                },
                cfg_path,
            )
            self.assertFalse(opt_resp["result"]["isError"])
            opt_data = json.loads(opt_resp["result"]["content"][0]["text"])
            self.assertTrue(opt_data["applied"])
            self.assertTrue(opt_data["recommended"]["flash_attn"])

    def test_updater_semver(self) -> None:
        self.assertEqual(parse_semver("v1.2.3"), (1, 2, 3))
        self.assertTrue(is_newer_version("v1.0.1", "1.0.0"))
        self.assertTrue(is_newer_version("2.0.0", "1.9.9"))
        self.assertFalse(is_newer_version("v1.0.0", "1.0.0"))
        self.assertFalse(is_newer_version("0.9.9", "1.0.0"))

    def test_ease_out_cubic_bounds(self) -> None:
        self.assertEqual(_ease_out_cubic(0.0), 0.0)
        self.assertEqual(_ease_out_cubic(1.0), 1.0)
        self.assertGreater(_ease_out_cubic(0.5), 0.5)

    def test_agent_importer_roundtrip(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            src_root = Path(tmp) / "src"
            skill_dir = src_root / "my-skill"
            skill_dir.mkdir(parents=True)
            (skill_dir / "SKILL.md").write_text("---\nname: my-skill\n---\nHello", encoding="utf-8")
            rule_file = src_root / "rules.md"
            rule_file.write_text("# Rule\n", encoding="utf-8")

            sync_dest = Path(tmp) / "sync"
            counts = import_assets(
                [
                    DiscoveredAsset("skill", "my-skill", skill_dir, "antigravity"),
                    DiscoveredAsset("rule", "rules.md", rule_file, "antigravity"),
                ],
                sync_dest,
            )
            self.assertEqual(counts["skill"], 1)
            self.assertEqual(counts["rule"], 1)
            self.assertTrue((sync_dest / "skills" / "my-skill" / "SKILL.md").is_file())
            self.assertTrue((sync_dest / "INDEX.md").is_file())
            self.assertIsInstance(scan_agent_assets("antigravity"), list)

    def test_i18n_trf_and_every_string_translated(self) -> None:
        marked = _collect_marked_strings()
        self.assertGreater(len(marked), 40)
        for lang in i18n.ALL_LANGS:
            if lang.code == "en":
                continue
            lang_file = REPO_ROOT / "lang" / f"{lang.code}.txt"
            self.assertTrue(lang_file.is_file(), f"Missing language file: {lang_file}")
            table = i18n.parse_lang_source(lang_file.read_text(encoding="utf-8"))
            missing = sorted(s for s in marked if s not in table)
            self.assertEqual(missing, [], f"{lang.code}.txt missing keys: {missing[:5]}")

        i18n.set_language("es")
        self.assertNotEqual(i18n.tr("Start"), "Start")
        self.assertIn("ModelDock", i18n.trf("{0} will restart now", "ModelDock"))
        i18n.set_language("en")


if __name__ == "__main__":
    unittest.main()
