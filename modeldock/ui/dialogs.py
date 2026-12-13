"""Native Win32 modal dialogs for ModelDock."""

from __future__ import annotations

import threading
import tkinter as tk
import uuid
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Callable

from .. import APP_NAME, APP_VERSION
from ..agent_importer import AGENT_SOURCES, DiscoveredAsset, import_assets, scan_agent_assets
from ..config import AppConfig, CONTEXT_OPTIONS, KV_CACHE_TYPES, MODEL_KINDS, ModelEntry, default_downloads_dir
from ..hf_api import verify_hf_token
from ..i18n import ALL_LANGS, from_code, system_default, tr, trf
from ..mcp_server import MCP_SERVER_NAME, build_mcp_config_json
from ..runner import log_files
from ..updater import UpdateCheckResult, apply_update_and_restart, check_for_updates, download_and_stage_update
from ..vram import query_gpu_stats
from ..win32 import (
    MB_ICONERROR,
    MB_ICONINFORMATION,
    MB_OK,
    copy_text_to_clipboard,
    is_startup_enabled,
    message_box,
    set_startup_enabled,
)
from .icons import asset_icon_path
from .motion import apply_win11_chrome, fade_in_window, fade_out_and_destroy


def _apply_dialog_chrome(win: tk.Toplevel, parent: tk.Misc, title: str, width: int, height: int) -> None:
    win.withdraw()
    win.title(title)
    win.transient(parent)
    win.grab_set()
    win.resizable(True, True)
    ico = asset_icon_path()
    if ico.is_file():
        try:
            win.iconbitmap(str(ico))
        except Exception:
            pass
    win.update_idletasks()
    px = parent.winfo_rootx() + max(20, (parent.winfo_width() - width) // 2)
    py = parent.winfo_rooty() + max(20, (parent.winfo_height() - height) // 2)
    win.geometry(f"{width}x{height}+{px}+{py}")
    close_fn = lambda _e=None: fade_out_and_destroy(win, duration_ms=105)
    win.bind("<Escape>", close_fn)
    win.protocol("WM_DELETE_WINDOW", close_fn)


def _reveal_dialog(win: tk.Toplevel) -> None:
    apply_win11_chrome(win)
    try:
        win.attributes("-alpha", 0.0)
    except Exception:
        pass
    win.deiconify()
    win.focus_set()
    fade_in_window(win, duration_ms=155)


class ModelEditorDialog(tk.Toplevel):
    """Import a new model or edit per-model settings (GGUF LLM or Video/Custom server)."""

    def __init__(
        self,
        parent: tk.Misc,
        default_port: int,
        existing: ModelEntry | None = None,
        on_save: Callable[[ModelEntry], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._existing = existing
        self._on_save = on_save
        title = tr("Model Settings") if existing else tr("Import Model")
        _apply_dialog_chrome(self, parent, title, 580, 575)

        self.var_name = tk.StringVar(value=existing.name if existing else "")
        self.var_kind = tk.StringVar(value=existing.kind if existing else "llama-cpp")
        self.var_path = tk.StringVar(value=existing.path if existing else "")
        self.var_alias = tk.StringVar(value=existing.alias if existing else "")
        self.var_mmproj = tk.StringVar(value=existing.mmproj_path if existing else "")
        self.var_mtp = tk.StringVar(value=existing.mtp_draft_path if existing else "")
        self.var_ctx = tk.StringVar(value=self._ctx_label(existing.default_context if existing else 32768))
        self.var_ngl = tk.StringVar(value=str(existing.n_gpu_layers if existing else 99))
        self.var_low_ngl = tk.StringVar(value=str(existing.low_vram_layers if existing else 22))
        self.var_flash_attn = tk.BooleanVar(value=existing.flash_attn if existing else True)
        self.var_cache_k = tk.StringVar(value=existing.cache_type_k if existing else "q8_0")
        self.var_cache_v = tk.StringVar(value=existing.cache_type_v if existing else "q8_0")
        self.var_vision = tk.BooleanVar(value=existing.use_vision if existing else True)
        self.var_mtp_on = tk.BooleanVar(value=existing.use_mtp if existing else True)
        self.var_extra = tk.StringVar(value=existing.extra_args if existing else "")
        self.var_launch = tk.StringVar(value=existing.launch_command if existing else "")
        self.var_workdir = tk.StringVar(value=existing.working_dir if existing else "")
        self.var_port = tk.StringVar(value=str(existing.port if existing else default_port))
        self.var_health = tk.StringVar(value=existing.health_url if existing else "")
        self.var_webui = tk.StringVar(value=existing.web_ui_url if existing else "")
        self.var_vram = tk.StringVar(value=str(existing.estimated_vram_mb if existing else 0))

        self._build_ui()
        self._toggle_kind_fields()
        _reveal_dialog(self)

    @staticmethod
    def _ctx_label(tokens: int) -> str:
        for label, val in CONTEXT_OPTIONS:
            if val == tokens:
                return label
        return "32K"

    def _build_ui(self) -> None:
        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        row = 0
        ttk.Label(frame, text=tr("Model Name:")).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self.var_name).grid(row=row, column=1, columnspan=2, sticky="ew", pady=4)

        row += 1
        ttk.Label(frame, text=tr("Model Type:")).grid(row=row, column=0, sticky="w", pady=4)
        kind_cb = ttk.Combobox(frame, textvariable=self.var_kind, values=list(MODEL_KINDS), state="readonly")
        kind_cb.grid(row=row, column=1, columnspan=2, sticky="ew", pady=4)
        kind_cb.bind("<<ComboboxSelected>>", lambda _e: self._toggle_kind_fields())

        row += 1
        ttk.Label(frame, text=tr("Model File / Folder:")).grid(row=row, column=0, sticky="w", pady=4)
        ttk.Entry(frame, textvariable=self.var_path).grid(row=row, column=1, sticky="ew", pady=4, padx=(0, 6))
        browse_box = ttk.Frame(frame)
        browse_box.grid(row=row, column=2, sticky="e", pady=4)
        ttk.Button(browse_box, text=tr("File..."), width=8, command=self._pick_model_file).pack(side="left", padx=(0, 4))
        ttk.Button(browse_box, text=tr("Folder..."), width=8, command=self._pick_model_folder).pack(side="left")

        # llama.cpp GGUF options
        row += 1
        self.llama_group = ttk.LabelFrame(frame, text=tr("llama.cpp (GGUF) Settings"), padding=8)
        self.llama_group.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        self.llama_group.columnconfigure(1, weight=1)

        ttk.Label(self.llama_group, text=tr("Vision Projector (mmproj):")).grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(self.llama_group, textvariable=self.var_mmproj).grid(row=0, column=1, sticky="ew", pady=3, padx=(0, 6))
        ttk.Button(self.llama_group, text=tr("Browse..."), command=lambda: self._pick_gguf(self.var_mmproj)).grid(row=0, column=2, pady=3)

        ttk.Label(self.llama_group, text=tr("MTP Drafter (optional):")).grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(self.llama_group, textvariable=self.var_mtp).grid(row=1, column=1, sticky="ew", pady=3, padx=(0, 6))
        ttk.Button(self.llama_group, text=tr("Browse..."), command=lambda: self._pick_gguf(self.var_mtp)).grid(row=1, column=2, pady=3)

        sub = ttk.Frame(self.llama_group)
        sub.grid(row=2, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Label(sub, text=tr("Default Context:")).pack(side="left")
        ttk.Combobox(sub, textvariable=self.var_ctx, values=[c[0] for c in CONTEXT_OPTIONS], state="readonly", width=7).pack(side="left", padx=(4, 12))
        ttk.Label(sub, text=tr("GPU Layers:")).pack(side="left")
        ttk.Entry(sub, textvariable=self.var_ngl, width=5).pack(side="left", padx=(4, 12))
        ttk.Label(sub, text=tr("Low-VRAM Layers:")).pack(side="left")
        ttk.Entry(sub, textvariable=self.var_low_ngl, width=5).pack(side="left", padx=(4, 0))

        kv_row = ttk.Frame(self.llama_group)
        kv_row.grid(row=3, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Checkbutton(
            kv_row,
            text=tr("Flash Attention"),
            variable=self.var_flash_attn,
            command=self._sync_kv_state,
        ).pack(side="left", padx=(0, 14))
        ttk.Label(kv_row, text=tr("KV Cache K:")).pack(side="left")
        self.cb_cache_k = ttk.Combobox(
            kv_row,
            textvariable=self.var_cache_k,
            values=list(KV_CACHE_TYPES),
            state="readonly",
            width=7,
        )
        self.cb_cache_k.pack(side="left", padx=(4, 12))
        ttk.Label(kv_row, text=tr("KV Cache V:")).pack(side="left")
        self.cb_cache_v = ttk.Combobox(
            kv_row,
            textvariable=self.var_cache_v,
            values=list(KV_CACHE_TYPES),
            state="readonly",
            width=7,
        )
        self.cb_cache_v.pack(side="left", padx=(4, 0))

        checks = ttk.Frame(self.llama_group)
        checks.grid(row=4, column=0, columnspan=3, sticky="w", pady=2)
        ttk.Checkbutton(checks, text=tr("Enable Vision Projector"), variable=self.var_vision).pack(side="left", padx=(0, 14))
        ttk.Checkbutton(checks, text=tr("Enable MTP Speculative Drafter"), variable=self.var_mtp_on).pack(side="left")

        ttk.Label(self.llama_group, text=tr("API Alias (optional):")).grid(row=5, column=0, sticky="w", pady=3)
        ttk.Entry(self.llama_group, textvariable=self.var_alias).grid(row=5, column=1, columnspan=2, sticky="ew", pady=3)

        ttk.Label(self.llama_group, text=tr("Custom CLI Flags:")).grid(row=6, column=0, sticky="w", pady=3)
        ttk.Entry(self.llama_group, textvariable=self.var_extra).grid(row=6, column=1, columnspan=2, sticky="ew", pady=3)
        self._sync_kv_state()

        # Video / Image / Custom server options
        row += 1
        self.custom_group = ttk.LabelFrame(frame, text=tr("Video / Image / Custom Server Settings"), padding=8)
        self.custom_group.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(8, 4))
        self.custom_group.columnconfigure(1, weight=1)

        ttk.Label(self.custom_group, text=tr("Launch Command:")).grid(row=0, column=0, sticky="w", pady=3)
        ttk.Entry(self.custom_group, textvariable=self.var_launch).grid(row=0, column=1, columnspan=2, sticky="ew", pady=3)

        ttk.Label(self.custom_group, text=tr("Working Directory:")).grid(row=1, column=0, sticky="w", pady=3)
        ttk.Entry(self.custom_group, textvariable=self.var_workdir).grid(row=1, column=1, sticky="ew", pady=3, padx=(0, 6))
        ttk.Button(self.custom_group, text=tr("Browse..."), command=self._pick_workdir).grid(row=1, column=2, pady=3)

        ttk.Label(self.custom_group, text=tr("Health Check URL:")).grid(row=2, column=0, sticky="w", pady=3)
        ttk.Entry(self.custom_group, textvariable=self.var_health).grid(row=2, column=1, columnspan=2, sticky="ew", pady=3)

        # Shared network & VRAM settings
        row += 1
        net = ttk.Frame(frame)
        net.grid(row=row, column=0, columnspan=3, sticky="ew", pady=(6, 4))
        ttk.Label(net, text=tr("Port:")).pack(side="left")
        ttk.Entry(net, textvariable=self.var_port, width=7).pack(side="left", padx=(4, 12))
        ttk.Label(net, text=tr("Est. VRAM (MB, 0=auto):")).pack(side="left")
        ttk.Entry(net, textvariable=self.var_vram, width=8).pack(side="left", padx=(4, 12))
        ttk.Label(net, text=tr("Model Web UI URL:")).pack(side="left")
        ttk.Entry(net, textvariable=self.var_webui).pack(side="left", fill="x", expand=True, padx=(4, 0))

        # Action buttons
        row += 1
        btns = ttk.Frame(frame)
        btns.grid(row=row, column=0, columnspan=3, sticky="e", pady=(12, 0))
        ttk.Button(btns, text=tr("Save"), width=10, command=self._save).pack(side="left", padx=(0, 6))
        ttk.Button(btns, text=tr("Cancel"), width=10, command=lambda: fade_out_and_destroy(self, 105)).pack(side="left")

    def _sync_kv_state(self) -> None:
        state = "readonly" if self.var_flash_attn.get() else "disabled"
        self.cb_cache_k.configure(state=state)
        self.cb_cache_v.configure(state=state)

    def _toggle_kind_fields(self) -> None:
        is_llama = self.var_kind.get() == "llama-cpp"
        if is_llama:
            self.llama_group.grid()
            self.custom_group.grid_remove()
        else:
            self.llama_group.grid_remove()
            self.custom_group.grid()

    def _pick_model_file(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title=tr("Select Local Model File"),
            filetypes=[
                ("GGUF Models", "*.gguf"),
                ("Scripts / Executables", "*.bat;*.cmd;*.ps1;*.exe;*.py"),
                ("All Files", "*.*"),
            ],
        )
        if not path:
            return
        self.var_path.set(path)
        p = Path(path)
        if not self.var_name.get().strip():
            self.var_name.set(p.stem)
        if p.suffix.lower() != ".gguf" and self.var_kind.get() == "llama-cpp":
            self.var_kind.set("custom-server")
            self._toggle_kind_fields()
            if not self.var_launch.get().strip():
                self.var_launch.set(f'"{path}"')
                self.var_workdir.set(str(p.parent))

    def _pick_model_folder(self) -> None:
        folder = filedialog.askdirectory(parent=self, title=tr("Select Local Model Directory"))
        if not folder:
            return
        p = Path(folder)
        ggufs = [g for g in sorted(p.glob("*.gguf")) if not g.name.lower().startswith(("mmproj", "mtp-"))]
        if ggufs:
            self.var_kind.set("llama-cpp")
            self.var_path.set(str(ggufs[0]))
            if not self.var_name.get().strip():
                self.var_name.set(ggufs[0].stem)
            mm = next((g for g in p.glob("mmproj*.gguf")), None)
            if mm:
                self.var_mmproj.set(str(mm))
        else:
            self.var_kind.set("video-gen")
            self.var_path.set(folder)
            self.var_workdir.set(folder)
            if not self.var_name.get().strip():
                self.var_name.set(p.name)
        self._toggle_kind_fields()

    def _pick_gguf(self, target_var: tk.StringVar) -> None:
        path = filedialog.askopenfilename(parent=self, title=tr("Select GGUF File"), filetypes=[("GGUF", "*.gguf"), ("All Files", "*.*")])
        if path:
            target_var.set(path)

    def _pick_workdir(self) -> None:
        folder = filedialog.askdirectory(parent=self, title=tr("Select Working Directory"))
        if folder:
            self.var_workdir.set(folder)

    def _save(self) -> None:
        name = self.var_name.get().strip()
        if not name:
            message_box(APP_NAME, tr("Please enter a model name."), MB_OK | MB_ICONERROR, self.winfo_id())
            return
        kind = self.var_kind.get()
        if kind == "llama-cpp" and not self.var_path.get().strip():
            message_box(APP_NAME, tr("Please select a GGUF model file."), MB_OK | MB_ICONERROR, self.winfo_id())
            return
        if kind != "llama-cpp" and not self.var_launch.get().strip():
            message_box(APP_NAME, tr("Please specify a launch command for this model server."), MB_OK | MB_ICONERROR, self.winfo_id())
            return

        ctx_tokens = dict(CONTEXT_OPTIONS).get(self.var_ctx.get(), 32768)
        try:
            ngl = int(self.var_ngl.get() or 99)
            low_ngl = int(self.var_low_ngl.get() or 22)
            port = int(self.var_port.get() or 8080)
            est_vram = int(self.var_vram.get() or 0)
        except ValueError:
            message_box(APP_NAME, tr("Numeric fields (layers, port, VRAM) must be whole numbers."), MB_OK | MB_ICONERROR, self.winfo_id())
            return

        entry = ModelEntry(
            id=self._existing.id if self._existing else str(uuid.uuid4()),
            name=name,
            kind=kind,
            path=self.var_path.get().strip(),
            alias=self.var_alias.get().strip(),
            mmproj_path=self.var_mmproj.get().strip(),
            mtp_draft_path=self.var_mtp.get().strip(),
            default_context=ctx_tokens,
            n_gpu_layers=ngl,
            low_vram_layers=low_ngl,
            flash_attn=self.var_flash_attn.get(),
            cache_type_k=self.var_cache_k.get() if self.var_cache_k.get() in KV_CACHE_TYPES else "q8_0",
            cache_type_v=self.var_cache_v.get() if self.var_cache_v.get() in KV_CACHE_TYPES else "q8_0",
            use_vision=self.var_vision.get(),
            use_mtp=self.var_mtp_on.get(),
            extra_args=self.var_extra.get().strip(),
            launch_command=self.var_launch.get().strip(),
            working_dir=self.var_workdir.get().strip(),
            port=port,
            health_url=self.var_health.get().strip(),
            web_ui_url=self.var_webui.get().strip(),
            estimated_vram_mb=est_vram,
        )
        if self._on_save:
            self._on_save(entry)
        fade_out_and_destroy(self, 105)


class PreferencesDialog(tk.Toplevel):
    """Native Win32 Preferences dialog (Language, Boot, Updates, Preferred GUI, Server Defaults)."""

    def __init__(
        self,
        parent: tk.Misc,
        cfg: AppConfig,
        on_applied: Callable[[bool], None],
        on_trigger_update: Callable[[UpdateCheckResult], None],
    ) -> None:
        super().__init__(parent)
        self._cfg = cfg
        self._on_applied = on_applied
        self._on_trigger_update = on_trigger_update
        _apply_dialog_chrome(self, parent, tr("Preferences"), 580, 595)

        s = cfg.settings
        lang_labels = [tr("System Default")] + [l.native_name for l in ALL_LANGS]
        self._lang_map = {tr("System Default"): "auto", **{l.native_name: l.code for l in ALL_LANGS}}
        current_lang_label = tr("System Default")
        if s.language != "auto":
            matched = from_code(s.language)
            if matched:
                current_lang_label = matched.native_name

        self.var_lang = tk.StringVar(value=current_lang_label)
        self.var_boot = tk.BooleanVar(value=is_startup_enabled() or s.start_on_boot)
        self.var_start_min = tk.BooleanVar(value=s.start_minimized)
        self.var_min_tray = tk.BooleanVar(value=s.minimize_to_tray)
        self.var_auto_update = tk.BooleanVar(value=s.check_updates_on_startup)
        self.var_gui_path = tk.StringVar(value=s.preferred_gui)
        self.var_gui_url = tk.StringVar(value=s.preferred_gui_url)
        self.var_dl_dir = tk.StringVar(value=s.downloads_dir or str(default_downloads_dir()))
        self.var_llama_exe = tk.StringVar(value=s.llama_server_path)
        self.var_host = tk.StringVar(value=s.default_host)
        self.var_port = tk.StringVar(value=str(s.default_port))
        self.var_vram_buf = tk.StringVar(value=str(s.vram_safety_buffer_mb))
        self.var_repo = tk.StringVar(value=s.github_repo)
        self.var_token = tk.StringVar(value=s.github_token)

        self._build_ui(lang_labels)
        _reveal_dialog(self)

    def _build_ui(self, lang_labels: list[str]) -> None:
        nb = ttk.Notebook(self)
        nb.pack(fill="both", expand=True, padx=10, pady=(10, 6))

        # Tab 1: General & Updates
        tab_gen = ttk.Frame(nb, padding=12)
        tab_gen.columnconfigure(1, weight=1)
        nb.add(tab_gen, text=tr("General"))

        ttk.Label(tab_gen, text=tr("Language:")).grid(row=0, column=0, sticky="w", pady=5)
        ttk.Combobox(tab_gen, textvariable=self.var_lang, values=lang_labels, state="readonly").grid(row=0, column=1, columnspan=2, sticky="ew", pady=5)

        ttk.Checkbutton(tab_gen, text=tr("Start on system boot"), variable=self.var_boot).grid(row=1, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Checkbutton(tab_gen, text=tr("Start minimized to system tray"), variable=self.var_start_min).grid(row=2, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Checkbutton(tab_gen, text=tr("Close button (X) minimizes to system tray"), variable=self.var_min_tray).grid(row=3, column=0, columnspan=3, sticky="w", pady=4)
        ttk.Checkbutton(tab_gen, text=tr("Check for updates on startup"), variable=self.var_auto_update).grid(row=4, column=0, columnspan=3, sticky="w", pady=4)

        ttk.Separator(tab_gen, orient="horizontal").grid(row=5, column=0, columnspan=3, sticky="ew", pady=7)

        ttk.Label(tab_gen, text=tr("Preferred GUI:")).grid(row=6, column=0, sticky="w", pady=4)
        ttk.Entry(tab_gen, textvariable=self.var_gui_path).grid(row=6, column=1, sticky="ew", pady=4, padx=(0, 6))
        ttk.Button(tab_gen, text=tr("Browse..."), command=self._browse_gui).grid(row=6, column=2, pady=4)

        ttk.Label(tab_gen, text=tr("Web UI URL:")).grid(row=7, column=0, sticky="w", pady=4)
        ttk.Entry(tab_gen, textvariable=self.var_gui_url).grid(row=7, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Label(tab_gen, text=tr("Models Download Folder:")).grid(row=8, column=0, sticky="w", pady=4)
        ttk.Entry(tab_gen, textvariable=self.var_dl_dir).grid(row=8, column=1, sticky="ew", pady=4, padx=(0, 6))
        ttk.Button(tab_gen, text=tr("Browse..."), command=self._browse_dl_dir).grid(row=8, column=2, pady=4)

        ttk.Separator(tab_gen, orient="horizontal").grid(row=9, column=0, columnspan=3, sticky="ew", pady=7)

        upd_row = ttk.Frame(tab_gen)
        upd_row.grid(row=10, column=0, columnspan=3, sticky="ew", pady=4)
        self.btn_update = ttk.Button(upd_row, text=tr("Check for updates"), command=self._check_updates_now)
        self.btn_update.pack(side="left")
        self.lbl_upd = ttk.Label(upd_row, text=trf("Current version: v{0}", APP_VERSION))
        self.lbl_upd.pack(side="left", padx=(10, 0))

        ttk.Separator(tab_gen, orient="horizontal").grid(row=11, column=0, columnspan=3, sticky="ew", pady=7)

        mcp_row = ttk.Frame(tab_gen)
        mcp_row.grid(row=12, column=0, columnspan=3, sticky="ew", pady=4)
        ttk.Button(
            mcp_row,
            text=tr("Copy MCP Server Configuration"),
            command=self._copy_mcp_config,
        ).pack(side="left")
        ttk.Label(
            tab_gen,
            text=tr("Copies a ModelDock-Tools entry to paste into your mcp_config.json file."),
            foreground="#555555",
        ).grid(row=13, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # Tab 2: Server & Repository
        tab_srv = ttk.Frame(nb, padding=12)
        tab_srv.columnconfigure(1, weight=1)
        nb.add(tab_srv, text=tr("Server & Updates"))

        ttk.Label(tab_srv, text=tr("llama-server.exe Path:")).grid(row=0, column=0, sticky="w", pady=4)
        ttk.Entry(tab_srv, textvariable=self.var_llama_exe).grid(row=0, column=1, sticky="ew", pady=4, padx=(0, 6))
        ttk.Button(tab_srv, text=tr("Browse..."), command=self._browse_llama).grid(row=0, column=2, pady=4)

        ttk.Label(tab_srv, text=tr("Default Host:")).grid(row=1, column=0, sticky="w", pady=4)
        ttk.Entry(tab_srv, textvariable=self.var_host).grid(row=1, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Label(tab_srv, text=tr("Default Port:")).grid(row=2, column=0, sticky="w", pady=4)
        ttk.Entry(tab_srv, textvariable=self.var_port).grid(row=2, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Label(tab_srv, text=tr("VRAM Safety Buffer (MB):")).grid(row=3, column=0, sticky="w", pady=4)
        ttk.Entry(tab_srv, textvariable=self.var_vram_buf).grid(row=3, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Separator(tab_srv, orient="horizontal").grid(row=4, column=0, columnspan=3, sticky="ew", pady=8)

        ttk.Label(tab_srv, text=tr("GitHub Repo (owner/repo):")).grid(row=5, column=0, sticky="w", pady=4)
        ttk.Entry(tab_srv, textvariable=self.var_repo).grid(row=5, column=1, columnspan=2, sticky="ew", pady=4)

        ttk.Label(tab_srv, text=tr("GitHub Token (private repo):")).grid(row=6, column=0, sticky="w", pady=4)
        ttk.Entry(tab_srv, textvariable=self.var_token, show="*").grid(row=6, column=1, columnspan=2, sticky="ew", pady=4)
        ttk.Label(
            tab_srv,
            text=tr("Optional if already logged into GitHub CLI (gh auth login)."),
            foreground="#555555",
        ).grid(row=7, column=0, columnspan=3, sticky="w", pady=(2, 0))

        # Dialog footer
        footer = ttk.Frame(self, padding=(10, 4, 10, 10))
        footer.pack(fill="x")
        ttk.Button(footer, text=tr("Cancel"), width=10, command=lambda: fade_out_and_destroy(self, 105)).pack(side="right")
        ttk.Button(footer, text=tr("OK"), width=10, command=self._save).pack(side="right", padx=(0, 6))

    def _browse_gui(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title=tr("Select Preferred Web GUI Launcher or Executable"),
            filetypes=[("Launchers / Executables", "*.bat;*.cmd;*.ps1;*.exe"), ("All Files", "*.*")],
        )
        if path:
            self.var_gui_path.set(path)

    def _browse_llama(self) -> None:
        path = filedialog.askopenfilename(
            parent=self,
            title=tr("Select llama-server.exe"),
            filetypes=[("Executables", "*.exe"), ("All Files", "*.*")],
        )
        if path:
            self.var_llama_exe.set(path)

    def _browse_dl_dir(self) -> None:
        folder = filedialog.askdirectory(parent=self, title=tr("Select Models Download Directory"))
        if folder:
            self.var_dl_dir.set(folder)

    def _copy_mcp_config(self) -> None:
        snippet = build_mcp_config_json()
        try:
            copy_text_to_clipboard(snippet)
            message_box(
                APP_NAME,
                trf("{0} MCP configuration copied to clipboard. Paste it into your mcp_config.json file.", MCP_SERVER_NAME),
                MB_OK | MB_ICONINFORMATION,
                self.winfo_id(),
            )
        except Exception as exc:
            message_box(APP_NAME, trf("Could not copy to clipboard: {0}", exc), MB_OK | MB_ICONERROR, self.winfo_id())

    def _check_updates_now(self) -> None:
        self.btn_update.configure(state="disabled")
        self.lbl_upd.configure(text=tr("Checking GitHub releases..."))
        repo = self.var_repo.get().strip()
        token = self.var_token.get().strip()

        def worker() -> None:
            res = check_for_updates(repo, token)
            self.after(0, lambda: self._handle_update_result(res))

        threading.Thread(target=worker, daemon=True).start()

    def _handle_update_result(self, res: UpdateCheckResult) -> None:
        if not self.winfo_exists():
            return
        self.btn_update.configure(state="normal")
        self.lbl_upd.configure(text=trf("Current version: v{0}", APP_VERSION))
        self._on_trigger_update(res)

    def _save(self) -> None:
        s = self._cfg.settings
        old_lang = s.language
        s.language = self._lang_map.get(self.var_lang.get(), "auto")
        s.start_on_boot = self.var_boot.get()
        s.start_minimized = self.var_start_min.get()
        s.minimize_to_tray = self.var_min_tray.get()
        s.check_updates_on_startup = self.var_auto_update.get()
        s.preferred_gui = self.var_gui_path.get().strip()
        s.preferred_gui_url = self.var_gui_url.get().strip()
        s.downloads_dir = self.var_dl_dir.get().strip() or str(default_downloads_dir())
        s.llama_server_path = self.var_llama_exe.get().strip()
        s.default_host = self.var_host.get().strip() or "127.0.0.1"
        s.github_repo = self.var_repo.get().strip()
        s.github_token = self.var_token.get().strip()

        try:
            s.default_port = int(self.var_port.get() or 8080)
            s.vram_safety_buffer_mb = int(self.var_vram_buf.get() or 600)
        except ValueError:
            message_box(APP_NAME, tr("Port and VRAM safety buffer must be whole numbers."), MB_OK | MB_ICONERROR, self.winfo_id())
            return

        try:
            set_startup_enabled(s.start_on_boot)
        except Exception as exc:
            message_box(APP_NAME, trf("Could not update startup registry: {0}", exc), MB_OK | MB_ICONERROR, self.winfo_id())

        lang_changed = old_lang != s.language
        self._on_applied(lang_changed)
        fade_out_and_destroy(self, 105)


class AgentImportDialog(tk.Toplevel):
    """Scan and import skills, rules, MCP configs, and memories from another AI agent."""

    def __init__(self, parent: tk.Misc, sync_root: Path) -> None:
        super().__init__(parent)
        self._sync_root = sync_root
        self._discovered: list[DiscoveredAsset] = []
        _apply_dialog_chrome(self, parent, tr("Import from Agent"), 620, 440)

        self._label_to_id = {label: aid for aid, label in AGENT_SOURCES}
        self.var_agent = tk.StringVar(value=AGENT_SOURCES[0][1])

        frame = ttk.Frame(self, padding=12)
        frame.pack(fill="both", expand=True)

        top = ttk.Frame(frame)
        top.pack(fill="x", pady=(0, 8))
        ttk.Label(top, text=tr("Source Agent:")).pack(side="left")
        ttk.Combobox(top, textvariable=self.var_agent, values=[l for _, l in AGENT_SOURCES], state="readonly", width=26).pack(side="left", padx=(6, 8))
        ttk.Button(top, text=tr("Scan"), width=10, command=self._scan).pack(side="left")

        cols = ("category", "name", "detail")
        self.tree = ttk.Treeview(frame, columns=cols, show="headings", selectmode="extended")
        self.tree.heading("category", text=tr("Type"))
        self.tree.heading("name", text=tr("Item"))
        self.tree.heading("detail", text=tr("Location / Details"))
        self.tree.column("category", width=85, anchor="w")
        self.tree.column("name", width=210, anchor="w")
        self.tree.column("detail", width=270, anchor="w")

        scroll = ttk.Scrollbar(frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)

        list_wrap = ttk.Frame(frame)
        list_wrap.pack(fill="both", expand=True)
        self.tree.pack(in_=list_wrap, side="left", fill="both", expand=True)
        scroll.pack(in_=list_wrap, side="right", fill="y")

        self.lbl_status = ttk.Label(frame, text=tr("Select an agent and click Scan to discover skills, rules, MCP configs, and memories."))
        self.lbl_status.pack(fill="x", pady=(8, 6))

        btns = ttk.Frame(frame)
        btns.pack(fill="x")
        ttk.Button(btns, text=tr("Close"), width=10, command=lambda: fade_out_and_destroy(self, 105)).pack(side="right")
        self.btn_import = ttk.Button(btns, text=tr("Import"), width=12, state="disabled", command=self._import)
        self.btn_import.pack(side="right", padx=(0, 6))
        _reveal_dialog(self)

    def _scan(self) -> None:
        agent_id = self._label_to_id[self.var_agent.get()]
        self._discovered = scan_agent_assets(agent_id)
        for item in self.tree.get_children():
            self.tree.delete(item)
        for idx, asset in enumerate(self._discovered):
            self.tree.insert("", "end", iid=str(idx), values=(asset.category, asset.name, asset.detail))
        if self._discovered:
            self.btn_import.configure(state="normal")
            self.lbl_status.configure(text=trf("Found {0} items. Click Import to apply them to your local AI setup.", len(self._discovered)))
        else:
            self.btn_import.configure(state="disabled")
            self.lbl_status.configure(text=tr("No skills, rules, MCP configs, or memories found for this agent."))

    def _import(self) -> None:
        selected = self.tree.selection()
        targets = [self._discovered[int(iid)] for iid in selected] if selected else self._discovered
        counts = import_assets(targets, self._sync_root)
        summary = trf(
            "Imported {0} skills, {1} rules, {2} MCP configs, and {3} memory folders into {4}.",
            counts["skill"],
            counts["rule"],
            counts["mcp"],
            counts["memory"],
            str(self._sync_root),
        )
        self.lbl_status.configure(text=summary)
        message_box(APP_NAME, summary, MB_OK | MB_ICONINFORMATION, self.winfo_id())


class TextViewerDialog(tk.Toplevel):
    """Read-only native Win32 dialog for server logs, GPU monitor, Quick-Start, and About."""

    def __init__(
        self,
        parent: tk.Misc,
        title: str,
        content_fn: Callable[[], str],
        refreshable: bool = False,
        width: int = 620,
        height: int = 420,
    ) -> None:
        super().__init__(parent)
        self._content_fn = content_fn
        _apply_dialog_chrome(self, parent, title, width, height)

        frame = ttk.Frame(self, padding=10)
        frame.pack(fill="both", expand=True)

        box = ttk.Frame(frame)
        box.pack(fill="both", expand=True)
        self.text = tk.Text(box, wrap="word", font=("Consolas" if refreshable else "Segoe UI", 9))
        scroll = ttk.Scrollbar(box, orient="vertical", command=self.text.yview)
        self.text.configure(yscrollcommand=scroll.set)
        self.text.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        btns = ttk.Frame(frame)
        btns.pack(fill="x", pady=(8, 0))
        ttk.Button(btns, text=tr("Close"), width=10, command=lambda: fade_out_and_destroy(self, 105)).pack(side="right")
        if refreshable:
            ttk.Button(btns, text=tr("Refresh"), width=10, command=self._reload).pack(side="right", padx=(0, 6))

        self._reload()
        _reveal_dialog(self)

    def _reload(self) -> None:
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        self.text.insert("1.0", self._content_fn())
        self.text.see("end")
        self.text.configure(state="disabled")


def format_server_logs() -> str:
    out_log, err_log = log_files()
    chunks: list[str] = []
    for label, path in (("stderr", err_log), ("stdout", out_log)):
        if path.is_file():
            lines = path.read_text(encoding="utf-8", errors="ignore").splitlines()[-120:]
            chunks.append(f"=== {label}: {path} ===\n" + "\n".join(lines))
    return "\n\n".join(chunks) if chunks else tr("No server log files found yet.")


def format_gpu_report() -> str:
    gpu = query_gpu_stats()
    if not gpu:
        return tr("nvidia-smi did not detect an NVIDIA GPU.")
    return "\n".join(
        [
            f"GPU: {gpu.name}",
            f"Total VRAM: {gpu.total_mb:,} MB ({gpu.total_mb / 1024:.2f} GB)",
            f"Used VRAM:  {gpu.used_mb:,} MB ({gpu.used_mb / 1024:.2f} GB)",
            f"Free VRAM:  {gpu.free_mb:,} MB ({gpu.free_mb / 1024:.2f} GB)",
            f"Temperature: {gpu.temp_c} C",
            f"GPU Utilization: {gpu.utilization_pct}%",
        ]
    )


def handle_update_ui(parent: tk.Misc, res: UpdateCheckResult, saved_token: str, silent_if_up_to_date: bool = False) -> None:
    hwnd = parent.winfo_id()
    if res.status == "error":
        if not silent_if_up_to_date:
            message_box(APP_NAME, trf("Update check failed: {0}", res.error), MB_OK | MB_ICONERROR, hwnd)
        return
    if res.status == "up_to_date":
        if not silent_if_up_to_date:
            message_box(APP_NAME, tr("You're on the latest version!"), MB_OK | MB_ICONINFORMATION, hwnd)
        return
    if res.status == "update_available":
        def download_worker() -> None:
            try:
                staged = download_and_stage_update(res, saved_token)
                def finish_ok() -> None:
                    if not parent.winfo_exists():
                        return
                    message_box(APP_NAME, trf("{0} will restart now", APP_NAME), MB_OK | MB_ICONINFORMATION, parent.winfo_id())
                    apply_update_and_restart(staged)
                    parent.winfo_toplevel().destroy()
                parent.after(0, finish_ok)
            except Exception as exc:
                err_msg = str(exc)
                def finish_err() -> None:
                    if parent.winfo_exists():
                        message_box(APP_NAME, trf("Could not apply update: {0}", err_msg), MB_OK | MB_ICONERROR, parent.winfo_id())
                parent.after(0, finish_err)

        threading.Thread(target=download_worker, daemon=True).start()


class HFLoginDialog(tk.Toplevel):
    """Sign in to Hugging Face with an Access Token for gated/private models."""

    def __init__(
        self,
        parent: tk.Misc,
        current_token: str = "",
        current_user: str = "",
        on_authenticated: Callable[[str, str], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._on_authenticated = on_authenticated
        self._verifying = False
        _apply_dialog_chrome(self, parent, tr("Sign in to Hugging Face"), 470, 225)

        self.var_token = tk.StringVar(value=current_token)
        status_msg = (
            trf("Signed in as {0}", current_user)
            if current_user
            else tr("Enter a Hugging Face Read Access Token to download gated models.")
        )

        frame = ttk.Frame(self, padding=14)
        frame.pack(fill="both", expand=True)
        frame.columnconfigure(1, weight=1)

        self.lbl_info = ttk.Label(frame, text=status_msg, wraplength=430)
        self.lbl_info.grid(row=0, column=0, columnspan=2, sticky="w", pady=(0, 10))

        ttk.Label(frame, text=tr("Access Token:")).grid(row=1, column=0, sticky="w", pady=6)
        self.ent_token = ttk.Entry(frame, textvariable=self.var_token, show="*")
        self.ent_token.grid(row=1, column=1, sticky="ew", pady=6, padx=(8, 0))

        link_row = ttk.Frame(frame)
        link_row.grid(row=2, column=0, columnspan=2, sticky="w", pady=(4, 12))
        ttk.Button(
            link_row,
            text=tr("Open Hugging Face Tokens Page"),
            command=lambda: webbrowser.open("https://huggingface.co/settings/tokens"),
        ).pack(side="left")

        btns = ttk.Frame(frame)
        btns.grid(row=3, column=0, columnspan=2, sticky="ew")
        if current_token or current_user:
            ttk.Button(btns, text=tr("Sign Out"), command=self._sign_out).pack(side="left")
        ttk.Button(btns, text=tr("Cancel"), width=10, command=lambda: fade_out_and_destroy(self, 105)).pack(side="right")
        self.btn_login = ttk.Button(btns, text=tr("Sign In"), width=12, command=self._verify_and_save)
        self.btn_login.pack(side="right", padx=(0, 6))

        self.ent_token.bind("<Return>", lambda _e: self._verify_and_save())
        _reveal_dialog(self)

    def _sign_out(self) -> None:
        if self._on_authenticated:
            self._on_authenticated("", "")
        fade_out_and_destroy(self, 105)

    def _verify_and_save(self) -> None:
        if self._verifying:
            return
        token = self.var_token.get().strip()
        if not token:
            message_box(APP_NAME, tr("Please enter a Hugging Face access token."), MB_OK | MB_ICONERROR, self.winfo_id())
            return
        self._verifying = True
        self.btn_login.configure(state="disabled")
        self.lbl_info.configure(text=tr("Verifying token with Hugging Face..."))

        def worker() -> None:
            try:
                user = verify_hf_token(token)
                self.after(0, lambda: self._finish_ok(token, user))
            except Exception as exc:
                msg = str(exc)
                self.after(0, lambda: self._finish_err(msg))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_ok(self, token: str, user: str) -> None:
        if not self.winfo_exists():
            return
        self._verifying = False
        if self._on_authenticated:
            self._on_authenticated(token, user)
        message_box(APP_NAME, trf("Signed in to Hugging Face as {0}.", user), MB_OK | MB_ICONINFORMATION, self.winfo_id())
        fade_out_and_destroy(self, 105)

    def _finish_err(self, err: str) -> None:
        if not self.winfo_exists():
            return
        self._verifying = False
        self.btn_login.configure(state="normal")
        self.lbl_info.configure(text=err)
        message_box(APP_NAME, err, MB_OK | MB_ICONERROR, self.winfo_id())
