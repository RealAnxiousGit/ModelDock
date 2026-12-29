"""Behavioral tests for ModelDock core modules, Win32 tray, resumable downloader, MCP tools, and i18n."""

from __future__ import annotations

import ast
import hashlib
import json
import tempfile
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from modeldock import i18n
from modeldock.agent_importer import DiscoveredAsset, import_assets, scan_agent_assets
from modeldock.config import (
    AppConfig,
    AppSettings,
    ModelEntry,
    _discover_default_models,
    _is_auxiliary_gguf,
    load_config,
    save_config,
)
from modeldock.downloader import DownloadManager
from modeldock.hf_api import (
    DOWNLOAD_SERVERS,
    HFModelSummary,
    HFRepoFile,
    OfflineError,
    fetch_repo_gguf_files,
    format_transfer_rate,
    is_nsfw_model,
    is_recommended_repo_for_gpu,
    parse_param_billions,
    recommend_gguf_file_index,
    resolve_download_base_url,
    search_gguf_models,
)
from modeldock.mcp_server import MCP_SERVER_NAME, build_mcp_config_dict, build_mcp_config_json, handle_rpc_request
from modeldock.runner import build_llama_args, open_web_gui, start_model_server
from modeldock.tray import CMD_EXIT, CMD_OPEN, build_tray_hmenu, destroy_hmenu, inspect_hmenu_items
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
            cfg.settings.start_minimized = True
            cfg.settings.minimize_to_tray = True
            cfg.settings.hf_username = "tester"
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
            self.assertTrue(reloaded.settings.start_minimized)
            self.assertEqual(reloaded.settings.hf_username, "tester")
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

    def test_tray_hmenu_items_and_dividers(self) -> None:
        i18n.set_language("en")
        hmenu_stopped = build_tray_hmenu(is_running=False)
        try:
            items = inspect_hmenu_items(hmenu_stopped)
        finally:
            destroy_hmenu(hmenu_stopped)

        labels = [lbl if not sep else "---" for lbl, sep, _cid in items]
        self.assertEqual(
            labels,
            [
                "Open ModelDock",
                "---",
                "Start Server",
                "Open WebUI",
                "Download Models Online...",
                "---",
                "Check for Updates",
                "Preferences",
                "About",
                "Exit",
            ],
        )
        self.assertEqual(items[0][2], CMD_OPEN)
        self.assertEqual(items[-1][2], CMD_EXIT)

        hmenu_running = build_tray_hmenu(is_running=True)
        try:
            running_items = inspect_hmenu_items(hmenu_running)
        finally:
            destroy_hmenu(hmenu_running)
        self.assertEqual(running_items[2][0], "Stop Server")

    def test_hf_param_parsing_and_offline_error(self) -> None:
        self.assertEqual(parse_param_billions("unsloth/Sample-12B-GGUF"), 12.0)
        self.assertEqual(parse_param_billions("org/Model-3.8B-Instruct-GGUF"), 3.8)
        self.assertIsNone(parse_param_billions("org/embedding-model"))

        # Unreachable local port / closed endpoint raises OfflineError deterministically.
        from modeldock import hf_api

        orig_base = hf_api.HF_BASE
        hf_api.HF_BASE = "http://127.0.0.1:9"
        try:
            with self.assertRaises(OfflineError):
                search_gguf_models("qwen", limit=5)
        finally:
            hf_api.HF_BASE = orig_base

    def test_downloader_resumable_range_and_persistence(self) -> None:
        payload = (b"MODELDOCK_RANGE_TEST_CHUNK_" * 80000)  # ~2.16 MB
        expected_hash = hashlib.sha256(payload).hexdigest()

        class RangeHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                start = 0
                if rng and rng.startswith("bytes="):
                    start = int(rng.split("=", 1)[1].split("-", 1)[0] or 0)
                chunk = payload[start:]
                if start > 0:
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                pos = 0
                step = 65536
                while pos < len(chunk):
                    try:
                        self.wfile.write(chunk[pos : pos + step])
                        self.wfile.flush()
                    except OSError:
                        return
                    pos += step
                    time.sleep(0.015)

            def log_message(self, format: str, *args) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        srv_thread = threading.Thread(target=server.serve_forever, daemon=True)
        srv_thread.start()
        url = f"http://127.0.0.1:{server.server_port}/test-model.gguf"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                state_path = tmp_path / "downloads.json"
                dest = tmp_path / "test-model.gguf"
                done_evt = threading.Event()

                mgr = DownloadManager(state_file=state_path)
                task = mgr.start_download(
                    repo_id="local/test",
                    filename="test-model.gguf",
                    url=url,
                    dest_path=dest,
                    total_bytes=len(payload),
                )
                time.sleep(0.09)
                mgr.pause(task.task_id)
                deadline = time.monotonic() + 3.0
                while time.monotonic() < deadline:
                    cur = mgr.get_task(task.task_id)
                    if cur and cur.status == "paused":
                        break
                    time.sleep(0.02)

                part = Path(str(dest) + ".part")
                self.assertTrue(part.is_file())
                paused_bytes = part.stat().st_size
                self.assertGreater(paused_bytes, 0)
                self.assertLess(paused_bytes, len(payload))

                # Recreate DownloadManager from disk state to verify cross-restart persistence.
                mgr2 = DownloadManager(state_file=state_path, on_complete=lambda _t: done_evt.set())
                mgr2.resume(task.task_id)
                self.assertTrue(done_evt.wait(timeout=10.0), "Resumed download did not finish in time")
                self.assertTrue(dest.is_file())
                self.assertFalse(part.is_file())
                self.assertEqual(hashlib.sha256(dest.read_bytes()).hexdigest(), expected_hash)
        finally:
            server.shutdown()
            server.server_close()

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

    def test_nsfw_filter_detection_and_false_positives(self) -> None:
        self.assertTrue(is_nsfw_model("user/My-NSFW-Model-GGUF"))
        self.assertTrue(is_nsfw_model("user/Some-Model-18+-GGUF"))
        self.assertTrue(is_nsfw_model("user/CleanRepo", tags=["explicit", "gguf"]))
        self.assertTrue(is_nsfw_model("user/adult-chat-7b-GGUF"))
        self.assertTrue(is_nsfw_model("user/Hentai-Story-GGUF"))
        self.assertFalse(is_nsfw_model("user/Sussex-Poetry-7B-GGUF"))
        self.assertFalse(is_nsfw_model("user/Unisex-Fashion-Classifier-GGUF"))
        self.assertFalse(is_nsfw_model("Qwen/Qwen2.5-0.5B-Instruct-GGUF", tags=["text-generation", "gguf"]))

    def test_download_server_resolution_and_rate_formatting(self) -> None:
        self.assertEqual(resolve_download_base_url("auto"), "https://huggingface.co")
        self.assertEqual(resolve_download_base_url("us-miami"), "https://huggingface.co")
        self.assertEqual(resolve_download_base_url("asia-hf-mirror"), "https://hf-mirror.com")
        self.assertEqual(resolve_download_base_url("asia-hf-mirror", gated=True), "https://huggingface.co")
        self.assertEqual(
            resolve_download_base_url("custom", "https://mirror.example.org/hf/"),
            "https://mirror.example.org/hf",
        )
        self.assertEqual(format_transfer_rate(0.0, "bytes"), "-")
        self.assertEqual(format_transfer_rate(12.5, "bytes"), "12.5 MB/s")
        self.assertEqual(format_transfer_rate(0.25, "bytes"), "256.0 KB/s")
        self.assertIn("Mbps", format_transfer_rate(1.0, "bits"))
        self.assertIn("Gbps", format_transfer_rate(200.0, "bits"))

    def test_downloader_max_bandwidth_throttle_and_min_bandwidth_reconnect(self) -> None:
        payload = (b"BW_TEST_BLOCK_" * 40000)  # ~560 KB
        expected_hash = hashlib.sha256(payload).hexdigest()
        hits = {"primary": 0, "fallback": 0}

        class ThrottleHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                is_fallback = self.path.startswith("/fallback")
                hits["fallback" if is_fallback else "primary"] += 1
                rng = self.headers.get("Range")
                start = int(rng.split("=", 1)[1].split("-", 1)[0]) if (rng and rng.startswith("bytes=")) else 0
                chunk = payload[start:]
                if start > 0:
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(payload)-1}/{len(payload)}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                pos = 0
                step = 32768
                while pos < len(chunk):
                    try:
                        self.wfile.write(chunk[pos : pos + step])
                        self.wfile.flush()
                    except OSError:
                        return
                    pos += step
                    if not is_fallback:
                        time.sleep(0.08)

            def log_message(self, format: str, *args) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), ThrottleHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        primary_url = f"http://127.0.0.1:{server.server_port}/primary.gguf"
        fallback_url = f"http://127.0.0.1:{server.server_port}/fallback.gguf"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                done_evt = threading.Event()
                mgr = DownloadManager(state_file=tmp_path / "dl.json", on_complete=lambda _t: done_evt.set())
                mgr.MIN_BW_GRACE_SECONDS = 0.25
                mgr.set_bandwidth_limits(min_mb_s=5.0, max_mb_s=0.0)
                dest = tmp_path / "model.gguf"
                mgr.start_download(
                    repo_id="local/bw",
                    filename="model.gguf",
                    url=primary_url,
                    fallback_url=fallback_url,
                    dest_path=dest,
                    total_bytes=len(payload),
                )
                self.assertTrue(done_evt.wait(timeout=15.0))
                self.assertGreaterEqual(hits["fallback"], 1)
                self.assertEqual(hashlib.sha256(dest.read_bytes()).hexdigest(), expected_hash)

                # Verify max-bandwidth throttle paces fast transfers near the configured cap.
                done_throttle = threading.Event()
                mgr2 = DownloadManager(state_file=tmp_path / "dl2.json", on_complete=lambda _t: done_throttle.set())
                mgr2.set_bandwidth_limits(min_mb_s=0.0, max_mb_s=0.45)
                dest2 = tmp_path / "model2.gguf"
                t0 = time.monotonic()
                mgr2.start_download(
                    repo_id="local/bw2",
                    filename="model2.gguf",
                    url=fallback_url,
                    dest_path=dest2,
                    total_bytes=len(payload),
                )
                self.assertTrue(done_throttle.wait(timeout=15.0))
                elapsed = time.monotonic() - t0
                self.assertGreaterEqual(elapsed, 0.75)
                self.assertEqual(hashlib.sha256(dest2.read_bytes()).hexdigest(), expected_hash)
        finally:
            server.shutdown()
            server.server_close()

    def test_downloader_416_stale_part_recovery(self) -> None:
        payload = b"REAL_PAYLOAD_CONTENT_12345" * 100
        expected_hash = hashlib.sha256(payload).hexdigest()

        class Stale416Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                rng = self.headers.get("Range")
                if rng:
                    start = int(rng.split("=", 1)[1].split("-", 1)[0])
                    if start >= len(payload):
                        self.send_response(416)
                        self.send_header("Content-Range", f"bytes */{len(payload)}")
                        self.end_headers()
                        return
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

            def log_message(self, format: str, *args) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), Stale416Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_port}/model.gguf"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                dest = tmp_path / "model.gguf"
                part = Path(str(dest) + ".part")
                part.write_bytes(b"X" * (len(payload) + 500))
                done_evt = threading.Event()
                mgr = DownloadManager(state_file=tmp_path / "dl.json", on_complete=lambda _t: done_evt.set())
                mgr.start_download(
                    repo_id="local/416",
                    filename="model.gguf",
                    url=url,
                    dest_path=dest,
                    total_bytes=len(payload),
                )
                self.assertTrue(done_evt.wait(timeout=10.0))
                self.assertEqual(hashlib.sha256(dest.read_bytes()).hexdigest(), expected_hash)
        finally:
            server.shutdown()
            server.server_close()

    def test_mcp_redacts_both_github_and_hf_tokens(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "config.json"
            cfg = AppConfig()
            cfg.settings.github_token = "ghp_secret_123"
            cfg.settings.hf_token = "hf_secret_456"
            save_config(cfg, cfg_path)

            resp = handle_rpc_request(
                {"jsonrpc": "2.0", "id": 10, "method": "tools/call", "params": {"name": "modeldock_get_preferences", "arguments": {}}},
                cfg_path,
            )
            prefs = json.loads(resp["result"]["content"][0]["text"])
            self.assertEqual(prefs["github_token"], "***")
            self.assertEqual(prefs["hf_token"], "***")

    def test_standalone_tray_dialog_leaves_main_window_hidden(self) -> None:
        from modeldock.ui.main_window import MainWindow

        cfg = AppConfig()
        cfg.settings.start_minimized = True
        cfg.settings.check_updates_on_startup = False
        app = MainWindow.__new__(MainWindow)
        # Lightweight verification via Tk root + PreferencesDialog standalone chrome.
        import tkinter as tk
        from modeldock.ui.dialogs import PreferencesDialog

        root = tk.Tk()
        root.withdraw()
        try:
            dlg = PreferencesDialog(root, cfg, on_applied=lambda _b: None, on_trigger_update=lambda _r: None)
            dlg.update()
            self.assertEqual(root.state(), "withdrawn")
            self.assertEqual(dlg.wm_transient(), "")
            dlg.destroy()
        finally:
            root.destroy()
            del app

    def test_recommend_gguf_and_repo_star_selection(self) -> None:
        files_9b = [
            HFRepoFile("dflash-9B-Q4_K_M.gguf", 240_000_000, "u0", "Q4_K_M", False, 1100),
            HFRepoFile("Sample-9B-Q3_K_S.gguf", 4_200_000_000, "u1", "Q3_K_S", False, 5700),
            HFRepoFile("Sample-9B-Q4_K_M.gguf", 5_600_000_000, "u2", "Q4_K_M", False, 7200),
            HFRepoFile("Sample-9B-Q5_K_M.gguf", 6_400_000_000, "u3", "Q5_K_M", False, 8192),
            HFRepoFile("Sample-9B-Q6_K.gguf", 7_300_000_000, "u4", "Q6_K", False, 9200),
            HFRepoFile("Sample-9B-Q8_0.gguf", 9_500_000_000, "u5", "Q8_0", False, 11500),
            HFRepoFile("mmproj-F16.gguf", 900_000_000, "u6", "mmproj", True, 1800),
        ]
        # 12 GB GPU with ~10 GB free should star Q5_K_M (index 3) and ignore auxiliary dflash/mmproj.
        self.assertEqual(recommend_gguf_file_index(files_9b, gpu_total_mb=12227, gpu_free_mb=10200), 3)

        files_12b = [
            HFRepoFile("Sample-12B-Q3_K_M.gguf", 5_900_000_000, "u1", "Q3_K_M", False, 7500),
            HFRepoFile("Sample-12B-Q4_K_M.gguf", 7_300_000_000, "u2", "Q4_K_M", False, 9200),
            HFRepoFile("Sample-12B-Q5_K_M.gguf", 8_500_000_000, "u3", "Q5_K_M", False, 10800),
        ]
        # On 12 GB GPU for a 12B model, Q4_K_M gives better headroom than tight Q5_K_M.
        self.assertEqual(recommend_gguf_file_index(files_12b, gpu_total_mb=12227, gpu_free_mb=10000), 1)
        self.assertIsNone(recommend_gguf_file_index(files_12b, gpu_total_mb=4096, gpu_free_mb=3500))

        m_9b = HFModelSummary("org/Model-9B-GGUF", "org", 1000, 10, False, param_b=9.0, is_nsfw=False)
        m_35b = HFModelSummary("org/Model-35B-GGUF", "org", 1000, 10, False, param_b=35.0, is_nsfw=False)
        m_nsfw = HFModelSummary("org/Model-9B-NSFW-GGUF", "org", 1000, 10, False, param_b=9.0, is_nsfw=True)
        self.assertTrue(is_recommended_repo_for_gpu(m_9b, 12227))
        self.assertFalse(is_recommended_repo_for_gpu(m_35b, 12227))
        self.assertTrue(is_recommended_repo_for_gpu(m_35b, 24576))
        self.assertFalse(is_recommended_repo_for_gpu(m_nsfw, 12227))

    def test_theme_resolution_and_wcag_contrast(self) -> None:
        from modeldock.ui.theme import DARK_PALETTE, LIGHT_PALETTE, detect_windows_theme, palette_for_mode, resolve_theme

        def rel_lum(hex_color: str) -> float:
            h = hex_color.lstrip("#")
            rgb = [int(h[i : i + 2], 16) / 255.0 for i in (0, 2, 4)]
            lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
            return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]

        def contrast(c1: str, c2: str) -> float:
            l1, l2 = rel_lum(c1), rel_lum(c2)
            return (max(l1, l2) + 0.05) / (min(l1, l2) + 0.05)

        self.assertEqual(resolve_theme("light"), "light")
        self.assertEqual(resolve_theme("dark"), "dark")
        self.assertEqual(resolve_theme("system"), detect_windows_theme())
        self.assertTrue(palette_for_mode("dark").is_dark)
        self.assertFalse(palette_for_mode("light").is_dark)

        for pal in (LIGHT_PALETTE, DARK_PALETTE):
            self.assertGreaterEqual(contrast(pal.fg, pal.bg), 4.5)
            self.assertGreaterEqual(contrast(pal.fg, pal.surface), 4.5)
            self.assertGreaterEqual(contrast(pal.fg_muted, pal.bg), 4.5)
            self.assertGreaterEqual(contrast(pal.accent_fg, pal.accent), 4.5)

        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "cfg.json"
            cfg = AppConfig()
            cfg.settings.theme = "dark"
            save_config(cfg, p)
            self.assertEqual(load_config(p).settings.theme, "dark")

    def test_custom_data_dir_routes_config_state_logs_and_downloads(self) -> None:
        import os
        from modeldock import config as cfg_mod, runner as run_mod

        with tempfile.TemporaryDirectory() as tmp:
            custom_root = Path(tmp) / "CustomModelDock"
            old_env = os.environ.get("MODELDOCK_DATA_DIR")
            os.environ["MODELDOCK_DATA_DIR"] = str(custom_root)
            try:
                self.assertEqual(cfg_mod.data_dir(), custom_root)
                self.assertEqual(cfg_mod.config_dir(), custom_root)
                self.assertEqual(cfg_mod.config_file(), custom_root / "config.json")
                self.assertEqual(cfg_mod.default_downloads_dir(), custom_root / "instances")
                self.assertEqual(run_mod.shared_state_file(), custom_root / "state" / "server.json")
                self.assertEqual(
                    run_mod.log_files(),
                    (custom_root / "logs" / "llama-server.log", custom_root / "logs" / "llama-server.err.log"),
                )
                mgr = DownloadManager()
                self.assertEqual(mgr._state_file, custom_root / "downloads.json")
            finally:
                if old_env is None:
                    os.environ.pop("MODELDOCK_DATA_DIR", None)
                else:
                    os.environ["MODELDOCK_DATA_DIR"] = old_env

    def test_shortcut_app_user_model_id_roundtrip(self) -> None:
        import sys
        from modeldock.win32 import APP_USER_MODEL_ID, read_shortcut_app_id, write_shortcut_app_id

        with tempfile.TemporaryDirectory() as tmp:
            lnk = Path(tmp) / "ModelDockTest.lnk"
            exe = Path(sys.executable).resolve()
            ok = write_shortcut_app_id(
                lnk,
                app_id=APP_USER_MODEL_ID,
                target_path=exe,
                working_dir=exe.parent,
                icon_location=f"{exe},0",
                description="Test shortcut",
            )
            self.assertTrue(ok)
            self.assertTrue(lnk.is_file())
            self.assertEqual(read_shortcut_app_id(lnk), APP_USER_MODEL_ID)

    def test_split_gguf_grouping_and_combined_vram(self) -> None:
        from unittest.mock import patch
        from modeldock import hf_api

        shard1_bytes = 3_990_000_000
        shard2_bytes = 1_450_000_000
        tree_payload = json.dumps([
            {"type": "file", "path": "sample-coder-q5_k_m-00002-of-00002.gguf", "size": shard2_bytes},
            {"type": "file", "path": "sample-coder-q5_k_m-00001-of-00002.gguf", "size": shard1_bytes},
            {"type": "file", "path": "sample-coder-q4_k_m.gguf", "size": 4_680_000_000},
        ]).encode("utf-8")

        def fake_request(url: str, token: str = "", timeout: float = 12.0) -> bytes:
            if "/tree/" in url:
                return tree_payload
            return b"Sample coder model card"

        with patch.object(hf_api, "_request_bytes", side_effect=fake_request):
            files, mmprojs, _readme = fetch_repo_gguf_files("sample-org/Sample-Coder-GGUF")

        self.assertEqual(mmprojs, [])
        self.assertEqual(len(files), 2)
        split_entry = next(f for f in files if "00001-of-00002" in f.filename)
        expected_total = shard1_bytes + shard2_bytes
        self.assertEqual(split_entry.size_bytes, expected_total)
        self.assertEqual(len(split_entry.extra_shards), 1)
        self.assertEqual(split_entry.extra_shards[0][0], "sample-coder-q5_k_m-00002-of-00002.gguf")
        self.assertEqual(split_entry.extra_shards[0][2], shard2_bytes)
        expected_mb = int(int(expected_total / (1024 * 1024)) * 1.18) + 900
        self.assertEqual(split_entry.estimated_vram_mb, expected_mb)

    def test_split_gguf_multishard_download_completion(self) -> None:
        shard1 = b"SHARD_ONE_DATA_" * 8000
        shard2 = b"SHARD_TWO_DATA_" * 6000
        h1 = hashlib.sha256(shard1).hexdigest()
        h2 = hashlib.sha256(shard2).hexdigest()

        class ShardHandler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                body = shard1 if self.path.endswith("00001-of-00002.gguf") else shard2
                rng = self.headers.get("Range")
                start = int(rng.split("=", 1)[1].split("-", 1)[0]) if (rng and rng.startswith("bytes=")) else 0
                chunk = body[start:]
                if start > 0:
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{len(body)-1}/{len(body)}")
                else:
                    self.send_response(200)
                self.send_header("Content-Length", str(len(chunk)))
                self.end_headers()
                self.wfile.write(chunk)

            def log_message(self, format: str, *args) -> None:
                return

        server = ThreadingHTTPServer(("127.0.0.1", 0), ShardHandler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        base = f"http://127.0.0.1:{server.server_port}"

        try:
            with tempfile.TemporaryDirectory() as tmp:
                tmp_path = Path(tmp)
                done_evt = threading.Event()
                mgr = DownloadManager(state_file=tmp_path / "dl.json", on_complete=lambda _t: done_evt.set())
                d1 = tmp_path / "sample-00001-of-00002.gguf"
                d2 = tmp_path / "sample-00002-of-00002.gguf"
                total = len(shard1) + len(shard2)
                task = mgr.start_download(
                    repo_id="sample/split",
                    filename="sample-00001-of-00002.gguf",
                    url=f"{base}/sample-00001-of-00002.gguf",
                    dest_path=d1,
                    total_bytes=total,
                    extra_files=[{
                        "url": f"{base}/sample-00002-of-00002.gguf",
                        "fallback_url": "",
                        "dest_path": str(d2),
                        "total_bytes": len(shard2),
                    }],
                )
                self.assertTrue(done_evt.wait(timeout=10.0))
                finished = mgr.get_task(task.task_id)
                self.assertIsNotNone(finished)
                self.assertEqual(finished.status, "completed")
                self.assertEqual(finished.bytes_downloaded, total)
                self.assertEqual(finished.total_bytes, total)
                self.assertEqual(hashlib.sha256(d1.read_bytes()).hexdigest(), h1)
                self.assertEqual(hashlib.sha256(d2.read_bytes()).hexdigest(), h2)
        finally:
            server.shutdown()
            server.server_close()

    def test_split_gguf_discovery_vram_and_missing_shard_error(self) -> None:
        self.assertFalse(_is_auxiliary_gguf("sample-00001-of-00002.gguf"))
        self.assertTrue(_is_auxiliary_gguf("sample-00002-of-00002.gguf"))

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            fake_server = root / "llama-server.exe"
            fake_server.write_bytes(b"")
            p1 = root / "coder-q5-00001-of-00002.gguf"
            p2 = root / "coder-q5-00002-of-00002.gguf"
            p1.write_bytes(b"\x00" * (10 * 1024 * 1024))

            cfg = AppConfig()
            cfg.settings.llama_server_path = str(fake_server)
            entry = ModelEntry(id="split-coder", name="Split Coder", kind="llama-cpp", path=str(p1))

            with self.assertRaises(FileNotFoundError) as ctx:
                start_model_server(entry, cfg.settings, 32768)
            self.assertIn("coder-q5-00002-of-00002.gguf", str(ctx.exception))

            vram_one = estimate_required_vram_mb(entry, 32768, low_vram_mode=False, safety_buffer_mb=600)
            p2.write_bytes(b"\x00" * (20 * 1024 * 1024))
            vram_two = estimate_required_vram_mb(entry, 32768, low_vram_mode=False, safety_buffer_mb=600)
            self.assertGreater(vram_two, vram_one + 15)

    def test_open_web_gui_launches_desktop_exe_even_when_server_port_open(self) -> None:
        import socket
        from unittest.mock import patch

        class QuietHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        port = srv.server_port
        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dummy_exe = root / "Editor.exe"
                dummy_exe.write_bytes(b"")
                dummy_bat = root / "launch.bat"
                dummy_bat.write_text("@echo off\n", encoding="utf-8")

                settings_exe = AppSettings(preferred_gui=str(dummy_exe), preferred_gui_url="", default_port=port)
                with patch("subprocess.Popen") as mock_popen, patch("webbrowser.open") as mock_browser:
                    open_web_gui(settings_exe)
                    mock_popen.assert_called_once()
                    self.assertEqual(mock_popen.call_args[0][0], [str(dummy_exe)])
                    mock_browser.assert_not_called()

                settings_exe_with_url = AppSettings(
                    preferred_gui=str(dummy_exe),
                    preferred_gui_url=f"http://127.0.0.1:{port}",
                    default_port=port,
                )
                with patch("subprocess.Popen") as mock_popen, patch("webbrowser.open") as mock_browser:
                    open_web_gui(settings_exe_with_url)
                    mock_popen.assert_called_once()
                    self.assertEqual(mock_popen.call_args[0][0], [str(dummy_exe)])
                    mock_browser.assert_not_called()

                settings_exe_with_flags = AppSettings(
                    preferred_gui=f'"{dummy_exe}" --classic',
                    preferred_gui_url="",
                    default_port=port,
                )
                with patch("subprocess.Popen") as mock_popen, patch("webbrowser.open") as mock_browser:
                    open_web_gui(settings_exe_with_flags)
                    mock_popen.assert_called_once()
                    self.assertEqual(mock_popen.call_args[0][0], [str(dummy_exe), "--classic"])
                    mock_browser.assert_not_called()

                settings_bat = AppSettings(
                    preferred_gui=str(dummy_bat),
                    preferred_gui_url=f"http://127.0.0.1:{port}",
                    default_port=port,
                )
                with patch("subprocess.Popen") as mock_popen, patch("webbrowser.open") as mock_browser:
                    open_web_gui(settings_bat)
                    mock_browser.assert_called_once_with(f"http://127.0.0.1:{port}")
                    mock_popen.assert_not_called()
        finally:
            srv.shutdown()
            srv.server_close()

    def test_per_model_web_ui_url_autostarts_local_gui_launcher(self) -> None:
        import socket
        from unittest.mock import patch

        class QuietHandler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args) -> None:
                return

        srv = ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        open_port = srv.server_port

        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]
        sock.close()

        try:
            with tempfile.TemporaryDirectory() as tmp:
                root = Path(tmp)
                dummy_exe = root / "Editor.exe"
                dummy_exe.write_bytes(b"")
                dummy_bat = root / "Start-WebUI.bat"
                dummy_bat.write_text("@echo off\n", encoding="utf-8")

                settings = AppSettings(preferred_gui=f'"{dummy_exe}" --classic', preferred_gui_url="")
                closed_model = ModelEntry(
                    id="chat-model",
                    name="Chat Model",
                    web_ui_url=f"http://127.0.0.1:{closed_port}",
                )
                with (
                    patch("modeldock.runner.detect_preferred_gui", return_value=(str(dummy_bat), f"http://127.0.0.1:{closed_port}")),
                    patch("subprocess.Popen") as mock_popen,
                    patch("webbrowser.open") as mock_browser,
                ):
                    open_web_gui(settings, closed_model)
                    mock_popen.assert_called_once()
                    self.assertEqual(mock_popen.call_args[0][0], ["cmd.exe", "/c", str(dummy_bat)])
                    mock_browser.assert_not_called()

                open_model = ModelEntry(
                    id="chat-model-open",
                    name="Chat Model",
                    web_ui_url=f"http://127.0.0.1:{open_port}",
                )
                with (
                    patch("modeldock.runner.detect_preferred_gui", return_value=(str(dummy_bat), f"http://127.0.0.1:{open_port}")),
                    patch("subprocess.Popen") as mock_popen,
                    patch("webbrowser.open") as mock_browser,
                ):
                    open_web_gui(settings, open_model)
                    mock_browser.assert_called_once_with(f"http://127.0.0.1:{open_port}")
                    mock_popen.assert_not_called()
        finally:
            srv.shutdown()
            srv.server_close()


if __name__ == "__main__":
    unittest.main()
