"""Main native Win32 window for ModelDock."""

from __future__ import annotations

import threading
import tkinter as tk
import uuid
from pathlib import Path
from tkinter import ttk

from .. import APP_NAME, APP_VERSION
from ..config import (
    AppConfig,
    CONTEXT_OPTIONS,
    KV_CACHE_TYPES,
    ModelEntry,
    load_config,
    save_config,
    scan_additional_gguf_models,
)
from ..downloader import DownloadManager, DownloadTask
from ..i18n import from_code, set_language, system_default, tr, trf
from ..runner import (
    RunningState,
    open_web_gui,
    read_running_state,
    start_model_server,
    stop_model_server,
)
from ..tray import NativeTrayIcon
from ..updater import check_for_updates
from ..vram import (
    compute_status_indicator,
    estimate_required_vram_mb,
    query_gpu_stats,
    query_llama_context_usage_url,
)
from ..win32 import (
    MB_ICONERROR,
    MB_ICONINFORMATION,
    MB_OK,
    confirm_box,
    message_box,
)
from .dialogs import (
    AgentImportDialog,
    ModelEditorDialog,
    PreferencesDialog,
    TextViewerDialog,
    format_gpu_report,
    format_server_logs,
    handle_update_ui,
)
from .icons import StatusDot, asset_icon_path, generate_app_icon
from .motion import (
    FadeMenuBar,
    FadePopupMenu,
    MenuItem,
    apply_win11_chrome,
    fade_in_window,
    fade_out_and_destroy,
)
from .model_hub import ModelHubDialog
from .theme import apply_theme, apply_window_theme, style_text_widget


class MainWindow(tk.Tk):
    def __init__(self) -> None:
        super().__init__()
        self.withdraw()
        self.cfg: AppConfig = load_config()
        self._apply_configured_language()

        self._running = RunningState(running=False, healthy=False)
        self._busy = False
        self._suppress_select_event = False
        self._poll_job: str | None = None
        self._context_popup: FadePopupMenu | None = None
        self.menubar_frame: FadeMenuBar | None = None
        self._downloader = DownloadManager(on_complete=self._on_download_completed_bg)
        self._downloader.set_bandwidth_limits(
            self.cfg.settings.download_min_bandwidth_mb_s,
            self.cfg.settings.download_max_bandwidth_mb_s,
        )
        self._dialogs: dict[str, tk.Toplevel] = {}
        self._status_refresh_inflight = False
        self._tray: NativeTrayIcon | None = None
        self._in_tray = False
        self._tray_hint_shown = False
        self._quitting = False

        apply_theme(self, self.cfg.settings.theme)

        self.title(APP_NAME)
        self.minsize(680, 440)
        self.geometry("760x500")

        ico = asset_icon_path()
        if not ico.is_file():
            try:
                generate_app_icon(ico)
            except Exception:
                pass
        if ico.is_file():
            try:
                self.iconbitmap(str(ico))
            except Exception:
                pass

        self.var_context = tk.StringVar(value=self._tokens_to_label(self.cfg.settings.last_selected_context))
        self.var_flash_attn = tk.BooleanVar(value=True)
        self.var_kv_cache = tk.StringVar(value="q8_0")
        self.var_low_vram = tk.BooleanVar(value=self.cfg.settings.use_low_vram_mode)
        self.var_open_gui = tk.BooleanVar(value=self.cfg.settings.open_gui_on_start)

        self._build_menu()
        self._build_body()
        self._populate_models()
        self._sync_controls_from_model()
        self._refresh_status_async()
        self._schedule_poll()

        self.bind("<Alt-m>", lambda _e: self.menubar_frame.open_menu(0) if self.menubar_frame else None)
        self.bind("<Alt-t>", lambda _e: self.menubar_frame.open_menu(1) if self.menubar_frame else None)
        self.bind("<Alt-h>", lambda _e: self.menubar_frame.open_menu(2) if self.menubar_frame else None)
        self.bind("<Escape>", self._close_popups)

        self._tray = NativeTrayIcon(ico, self._on_tray_command, lambda: self._running.running)
        tray_ok = self._tray.start()

        apply_win11_chrome(self)
        if self.cfg.settings.start_minimized and tray_ok:
            self._in_tray = True
            self._tray_hint_shown = True
        else:
            try:
                self.attributes("-alpha", 0.0)
            except Exception:
                pass
            self.deiconify()
            fade_in_window(self, duration_ms=175)

        if self.cfg.settings.check_updates_on_startup:
            self.after(2000, self._startup_update_check)

        self.protocol("WM_DELETE_WINDOW", self._on_close)

    def _apply_configured_language(self) -> None:
        code = self.cfg.settings.language
        if code == "auto":
            set_language(system_default())
        else:
            set_language(from_code(code) or system_default())

    @staticmethod
    def _tokens_to_label(tokens: int) -> str:
        for label, val in CONTEXT_OPTIONS:
            if val == tokens:
                return label
        return "32K"

    def _selected_context_tokens(self) -> int:
        return dict(CONTEXT_OPTIONS).get(self.var_context.get(), 32768)

    def _selected_model(self) -> ModelEntry | None:
        sel = self.tree.selection()
        if not sel:
            return None
        mid = sel[0]
        return next((m for m in self.cfg.models if m.id == mid), None)

    def _close_popups(self, _event=None) -> None:
        if self.menubar_frame:
            self.menubar_frame.close_active()
        if self._context_popup:
            popup = self._context_popup
            self._context_popup = None
            popup.close()

    def _build_menu(self) -> None:
        if self.menubar_frame is not None:
            self.menubar_frame.close_active(immediate=True)
            self.menubar_frame.destroy()

        bar = FadeMenuBar(self)
        bar.add_menu(
            tr("Models"),
            lambda: [
                MenuItem(tr("Import Model..."), self._open_import_model),
                MenuItem(tr("Model Settings..."), self._open_model_settings, enabled=self._selected_model() is not None),
                MenuItem(tr("Download Models Online..."), self._open_model_hub),
                MenuItem(tr("Scan Installed Models"), self._scan_models),
                MenuItem(separator=True),
                MenuItem(tr("Remove Selected Model"), self._remove_selected_model, enabled=self._selected_model() is not None),
                MenuItem(separator=True),
                MenuItem(tr("Exit"), self._exit_app),
            ],
        )
        bar.add_menu(
            tr("Tools"),
            lambda: [
                MenuItem(tr("Preferences..."), self._open_preferences),
                MenuItem(tr("Open Web UI"), self._open_web_ui),
                MenuItem(tr("Import from Agent..."), self._open_agent_import),
                MenuItem(separator=True),
                MenuItem(tr("View Server Logs..."), self._open_logs),
                MenuItem(tr("GPU / VRAM Usage..."), self._open_gpu_monitor),
                MenuItem(tr("Restart Server"), self._restart_server, enabled=self._selected_model() is not None),
            ],
        )
        bar.add_menu(
            tr("Help"),
            lambda: [
                MenuItem(tr("Quick-Start Guide"), self._open_quickstart),
                MenuItem(tr("Check for updates"), self._manual_update_check),
                MenuItem(separator=True),
                MenuItem(trf("About {0}", APP_NAME), self._open_about),
            ],
        )
        if hasattr(self, "root_frame") and self.root_frame.winfo_exists():
            bar.pack(side="top", fill="x", before=self.root_frame)
        else:
            bar.pack(side="top", fill="x")
        self.menubar_frame = bar

    def _build_body(self) -> None:
        if hasattr(self, "root_frame"):
            self.root_frame.destroy()

        self.root_frame = ttk.Frame(self, padding=10)
        self.root_frame.pack(fill="both", expand=True)

        # Installed models list
        list_frame = ttk.LabelFrame(self.root_frame, text=tr("Installed Local Models"), padding=6)
        list_frame.pack(fill="both", expand=True)

        cols = ("name", "kind", "context", "vram", "state")
        self.tree = ttk.Treeview(list_frame, columns=cols, show="headings", selectmode="browse")
        self.tree.heading("name", text=tr("Model"))
        self.tree.heading("kind", text=tr("Type"))
        self.tree.heading("context", text=tr("Default Context"))
        self.tree.heading("vram", text=tr("Est. VRAM"))
        self.tree.heading("state", text=tr("Status"))

        self.tree.column("name", width=260, anchor="w")
        self.tree.column("kind", width=95, anchor="w")
        self.tree.column("context", width=105, anchor="center")
        self.tree.column("vram", width=90, anchor="e")
        self.tree.column("state", width=100, anchor="center")

        scroll = ttk.Scrollbar(list_frame, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=scroll.set)
        self.tree.pack(side="left", fill="both", expand=True)
        scroll.pack(side="right", fill="y")

        self.tree.bind("<<TreeviewSelect>>", lambda _e: self._on_model_selected())
        self.tree.bind("<Double-1>", lambda _e: self._open_model_settings())
        self.tree.bind("<Button-3>", self._on_tree_right_click)

        # Context, Flash Attention, KV Cache & mode bar
        opts = ttk.Frame(self.root_frame, padding=(0, 8, 0, 2))
        opts.pack(fill="x")

        ttk.Label(opts, text=tr("Context Size:")).pack(side="left")
        self.cb_context = ttk.Combobox(
            opts,
            textvariable=self.var_context,
            values=[c[0] for c in CONTEXT_OPTIONS],
            state="readonly",
            width=7,
        )
        self.cb_context.pack(side="left", padx=(6, 14))
        self.cb_context.bind("<<ComboboxSelected>>", lambda _e: self._on_runtime_options_changed())

        self.chk_flash_attn = ttk.Checkbutton(
            opts,
            text=tr("Flash Attention"),
            variable=self.var_flash_attn,
            command=self._on_runtime_options_changed,
        )
        self.chk_flash_attn.pack(side="left", padx=(0, 14))

        ttk.Label(opts, text=tr("KV Cache:")).pack(side="left")
        self.cb_kv_cache = ttk.Combobox(
            opts,
            textvariable=self.var_kv_cache,
            values=list(KV_CACHE_TYPES),
            state="readonly",
            width=7,
        )
        self.cb_kv_cache.pack(side="left", padx=(6, 0))
        self.cb_kv_cache.bind("<<ComboboxSelected>>", lambda _e: self._on_runtime_options_changed())

        opts_row2 = ttk.Frame(self.root_frame, padding=(0, 2, 0, 6))
        opts_row2.pack(fill="x")
        self.chk_low_vram = ttk.Checkbutton(
            opts_row2,
            text=tr("Low-VRAM / Coexist Mode (partial CPU offload)"),
            variable=self.var_low_vram,
            command=self._on_runtime_options_changed,
        )
        self.chk_low_vram.pack(side="left")

        ttk.Separator(self.root_frame, orient="horizontal").pack(fill="x", pady=(2, 8))

        # Bottom control bar
        bottom = ttk.Frame(self.root_frame)
        bottom.pack(fill="x")

        left_status = ttk.Frame(bottom)
        left_status.pack(side="left", fill="x", expand=True)

        self.chk_open_gui = ttk.Checkbutton(
            left_status,
            text=tr("Also open the GUI in my web browser"),
            variable=self.var_open_gui,
            command=self._save_ui_prefs,
        )
        self.chk_open_gui.pack(anchor="w")

        status_line = ttk.Frame(left_status, padding=(0, 4, 0, 0))
        status_line.pack(anchor="w", fill="x")
        self.status_dot = StatusDot(status_line, size=16)
        self.status_dot.pack(side="left", padx=(0, 6))
        self.lbl_status = ttk.Label(status_line, text=tr("Checking GPU VRAM..."))
        self.lbl_status.pack(side="left", fill="x", expand=True)

        self.btn_toggle = ttk.Button(
            bottom,
            text=tr("Start"),
            width=14,
            style="Primary.TButton",
            command=self._toggle_start_stop,
        )
        self.btn_toggle.pack(side="right", padx=(12, 0), ipady=4)

    def _populate_models(self) -> None:
        current_sel = self.cfg.settings.last_selected_model_id
        self._suppress_select_event = True
        try:
            for item in self.tree.get_children():
                self.tree.delete(item)

            for m in self.cfg.models:
                ctx_label = self._tokens_to_label(m.default_context) if m.kind == "llama-cpp" else tr("N/A")
                est_mb = estimate_required_vram_mb(
                    m,
                    m.default_context,
                    self.var_low_vram.get(),
                    self.cfg.settings.vram_safety_buffer_mb,
                )
                is_active = self._running.running and (
                    self._running.model_id == m.id
                    or (self._running.model_id is None and m.kind == "llama-cpp" and self._running.kind == "llama-cpp")
                )
                state_txt = tr("Running") if is_active else tr("Stopped")
                self.tree.insert(
                    "",
                    "end",
                    iid=m.id,
                    values=(m.name, m.kind, ctx_label, f"~{est_mb / 1024:.1f} GB", state_txt),
                )

            if current_sel and self.tree.exists(current_sel):
                self.tree.selection_set(current_sel)
                self.tree.focus(current_sel)
            elif self.cfg.models:
                first = self.cfg.models[0].id
                self.cfg.settings.last_selected_model_id = first
                self.tree.selection_set(first)
                self.tree.focus(first)
        finally:
            self._suppress_select_event = False

    def _sync_controls_from_model(self) -> None:
        model = self._selected_model()
        if not model:
            self.cb_context.configure(state="disabled")
            self.chk_flash_attn.configure(state="disabled")
            self.cb_kv_cache.configure(state="disabled")
            self.chk_low_vram.configure(state="disabled")
            return
        if model.kind == "llama-cpp":
            self.cb_context.configure(state="readonly")
            self.chk_flash_attn.configure(state="normal")
            self.chk_low_vram.configure(state="normal")
            self.var_context.set(self._tokens_to_label(model.default_context))
            self.var_flash_attn.set(bool(model.flash_attn))
            kv = model.cache_type_k if model.cache_type_k in KV_CACHE_TYPES else "q8_0"
            self.var_kv_cache.set(kv)
            self.cb_kv_cache.configure(state="readonly" if model.flash_attn else "disabled")
        else:
            self.cb_context.configure(state="disabled")
            self.chk_flash_attn.configure(state="disabled")
            self.cb_kv_cache.configure(state="disabled")
            self.chk_low_vram.configure(state="disabled")

    def _on_tree_right_click(self, event: tk.Event) -> None:
        self._close_popups()
        row_id = self.tree.identify_row(event.y)
        if row_id:
            self.tree.selection_set(row_id)
            self.tree.focus(row_id)
            self._on_model_selected()

        model = self._selected_model()
        items = [
            MenuItem(
                tr("Stop") if self._running.running else tr("Start"),
                self._toggle_start_stop,
                enabled=model is not None and not self._busy,
            ),
            MenuItem(tr("Model Settings..."), self._open_model_settings, enabled=model is not None),
            MenuItem(tr("Open Web UI"), self._open_web_ui, enabled=model is not None),
            MenuItem(tr("Restart Server"), self._restart_server, enabled=model is not None and not self._busy),
            MenuItem(separator=True),
            MenuItem(tr("Import Model..."), self._open_import_model),
            MenuItem(tr("Remove Selected Model"), self._remove_selected_model, enabled=model is not None),
        ]
        popup = FadePopupMenu(self, items, on_close=lambda: setattr(self, "_context_popup", None))
        self._context_popup = popup
        popup.show(event.x_root, event.y_root)

    def _on_model_selected(self) -> None:
        if self._suppress_select_event:
            return
        model = self._selected_model()
        if not model:
            return
        self.cfg.settings.last_selected_model_id = model.id
        self._sync_controls_from_model()
        if model.kind == "llama-cpp":
            self.cfg.settings.last_selected_context = model.default_context
        save_config(self.cfg)
        self._refresh_status_async()

    def _on_runtime_options_changed(self) -> None:
        model = self._selected_model()
        ctx_tokens = self._selected_context_tokens()
        self.cfg.settings.last_selected_context = ctx_tokens
        self.cfg.settings.use_low_vram_mode = self.var_low_vram.get()
        if model and model.kind == "llama-cpp":
            model.default_context = ctx_tokens
            model.flash_attn = self.var_flash_attn.get()
            kv = self.var_kv_cache.get()
            if kv in KV_CACHE_TYPES:
                model.cache_type_k = kv
                model.cache_type_v = kv
            self.cb_kv_cache.configure(state="readonly" if model.flash_attn else "disabled")
        save_config(self.cfg)
        self._populate_models()
        self._refresh_status_async()

    def _save_ui_prefs(self) -> None:
        self.cfg.settings.open_gui_on_start = self.var_open_gui.get()
        save_config(self.cfg)

    def _schedule_poll(self) -> None:
        self._poll_job = self.after(3000, self._poll_tick)

    def _poll_tick(self) -> None:
        if not self._busy:
            self._refresh_status_async()
        self._schedule_poll()

    def _owner_hwnd(self) -> int:
        try:
            return self.winfo_id() if self.winfo_viewable() else 0
        except Exception:
            return 0

    def _focus_existing_dialog(self, key: str) -> bool:
        win = self._dialogs.get(key)
        if win is not None and win.winfo_exists():
            try:
                win.deiconify()
                win.lift()
                win.focus_force()
            except Exception:
                pass
            return True
        self._dialogs.pop(key, None)
        return False

    def _safe_after(self, fn) -> None:
        try:
            self.after(0, fn)
        except (RuntimeError, tk.TclError):
            pass

    def _on_download_completed_bg(self, task: DownloadTask) -> None:
        self._safe_after(lambda t=task: self._install_downloaded_model(t))

    def _install_downloaded_model(self, task: DownloadTask) -> None:
        if not self.winfo_exists():
            return
        dest = Path(task.dest_path)
        if dest.is_file():
            norm_dest = str(dest.resolve()).lower()
            already = any(str(Path(m.path).resolve()).lower() == norm_dest for m in self.cfg.models if m.path)
            if not already:
                has_mmproj = bool(task.mmproj_dest and Path(task.mmproj_dest).is_file())
                entry = ModelEntry(
                    id=str(uuid.uuid4()),
                    name=dest.stem,
                    kind="llama-cpp",
                    path=str(dest),
                    mmproj_path=task.mmproj_dest if has_mmproj else "",
                    default_context=32768,
                    n_gpu_layers=99,
                    low_vram_layers=22,
                    flash_attn=True,
                    cache_type_k="q8_0",
                    cache_type_v="q8_0",
                    use_vision=has_mmproj,
                    use_mtp=False,
                    port=self.cfg.settings.default_port,
                )
                self.cfg.models.append(entry)
                self.cfg.settings.last_selected_model_id = entry.id
                save_config(self.cfg)
                self._populate_models()
                self._sync_controls_from_model()
                self._refresh_status_async()
                if self._tray and self._tray.active:
                    self._tray.notify(APP_NAME, trf("Installed model: {0}", entry.name))
        hub = self._dialogs.get("model_hub")
        if hub is not None and hub.winfo_exists() and hasattr(hub, "lbl_status"):
            hub.lbl_status.configure(text=trf("Installed model: {0}", dest.stem))

    def _refresh_status_async(self) -> None:
        if self._status_refresh_inflight:
            return
        self._status_refresh_inflight = True
        model = self._selected_model()
        ctx_tokens = self._selected_context_tokens()
        low_vram = self.var_low_vram.get()

        def worker() -> None:
            try:
                running = read_running_state(self.cfg.settings)
                gpu = query_gpu_stats()
                ctx_usage = None
                if running.running and running.kind == "llama-cpp":
                    ctx_usage = query_llama_context_usage_url(running.endpoint)
                indicator = compute_status_indicator(
                    gpu=gpu,
                    model=model,
                    context_tokens=ctx_tokens,
                    low_vram_mode=low_vram,
                    safety_buffer_mb=self.cfg.settings.vram_safety_buffer_mb,
                    is_running=running.running,
                    context_usage=ctx_usage,
                    context_warn_ratio=self.cfg.settings.context_warn_ratio,
                )
                self._safe_after(lambda: self._apply_status(running, indicator))
            except Exception:
                self._safe_after(lambda: setattr(self, "_status_refresh_inflight", False))

        threading.Thread(target=worker, daemon=True).start()

    @staticmethod
    def _localize_headline(indicator) -> str:
        if indicator.color == "yellow" and indicator.context_ratio is not None:
            return trf("Context {0}% full", int(round(indicator.context_ratio * 100)))
        known = {
            "Running": tr("Running"),
            "Ready to start": tr("Ready to start"),
            "Insufficient VRAM": tr("Insufficient VRAM"),
            "GPU unavailable": tr("GPU unavailable"),
            "No model selected": tr("No model selected"),
        }
        return known.get(indicator.headline, indicator.headline)

    def _apply_status(self, running: RunningState, indicator) -> None:
        self._status_refresh_inflight = False
        if not self.winfo_exists():
            return
        changed_running = running.running != self._running.running or running.model_id != self._running.model_id
        self._running = running

        if changed_running:
            self._populate_models()
            if running.running and running.model_id and self.tree.exists(running.model_id):
                self._suppress_select_event = True
                try:
                    self.tree.selection_set(running.model_id)
                finally:
                    self._suppress_select_event = False
                self._sync_controls_from_model()

        if not self._busy:
            self.btn_toggle.configure(text=tr("Stop") if running.running else tr("Start"), state="normal")

        self.status_dot.set_state(indicator.color, indicator.detail)
        self.lbl_status.configure(text=f"{self._localize_headline(indicator)}: {indicator.detail}")

    def _toggle_start_stop(self) -> None:
        if self._busy:
            return
        if self._running.running:
            self._do_stop()
        else:
            self._do_start()

    def _do_start(self) -> None:
        model = self._selected_model()
        if not model:
            message_box(APP_NAME, tr("Select or import a model first."), MB_OK | MB_ICONINFORMATION, self._owner_hwnd())
            return

        ctx_tokens = self._selected_context_tokens()
        low_vram = self.var_low_vram.get()
        open_gui = self.var_open_gui.get()

        self._busy = True
        self.btn_toggle.configure(text=tr("Starting..."), state="disabled")
        self.lbl_status.configure(text=trf("Starting {0}...", model.name))

        def worker() -> None:
            try:
                state = start_model_server(model, self.cfg.settings, ctx_tokens, low_vram_mode=low_vram)
                if open_gui:
                    open_web_gui(self.cfg.settings, model)
                self.after(0, lambda: self._finish_action(state, None))
            except Exception as exc:
                self.after(0, lambda: self._finish_action(None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _do_stop(self) -> None:
        self._busy = True
        self.btn_toggle.configure(text=tr("Stopping..."), state="disabled")
        self.lbl_status.configure(text=tr("Stopping model server and releasing VRAM..."))

        def worker() -> None:
            try:
                stop_model_server(self.cfg.settings)
                self.after(0, lambda: self._finish_action(RunningState(running=False, healthy=False), None))
            except Exception as exc:
                self.after(0, lambda: self._finish_action(None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _finish_action(self, new_state: RunningState | None, error: str | None) -> None:
        if not self.winfo_exists():
            return
        self._busy = False
        if new_state is not None:
            self._running = new_state
        if error:
            message_box(APP_NAME, error, MB_OK | MB_ICONERROR, self._owner_hwnd())
        self._populate_models()
        self._refresh_status_async()

    def _restart_server(self) -> None:
        if self._busy:
            return
        if not self._running.running:
            self._do_start()
            return
        model = self._selected_model()
        if not model:
            return
        self._busy = True
        self.btn_toggle.configure(text=tr("Starting..."), state="disabled")

        def worker() -> None:
            try:
                stop_model_server(self.cfg.settings)
                state = start_model_server(model, self.cfg.settings, self._selected_context_tokens(), self.var_low_vram.get())
                self.after(0, lambda: self._finish_action(state, None))
            except Exception as exc:
                self.after(0, lambda: self._finish_action(None, str(exc)))

        threading.Thread(target=worker, daemon=True).start()

    def _open_import_model(self) -> None:
        def on_save(entry: ModelEntry) -> None:
            self.cfg.models.append(entry)
            self.cfg.settings.last_selected_model_id = entry.id
            save_config(self.cfg)
            self._populate_models()
            self._sync_controls_from_model()
            self._refresh_status_async()

        ModelEditorDialog(self, self.cfg.settings.default_port, existing=None, on_save=on_save)

    def _open_model_hub(self) -> None:
        if self._focus_existing_dialog("model_hub"):
            return
        self._dialogs["model_hub"] = ModelHubDialog(self, self.cfg, self._downloader)

    def _open_model_settings(self) -> None:
        model = self._selected_model()
        if not model:
            message_box(APP_NAME, tr("Select a model to edit its settings."), MB_OK | MB_ICONINFORMATION, self.winfo_id())
            return

        def on_save(updated: ModelEntry) -> None:
            for idx, m in enumerate(self.cfg.models):
                if m.id == updated.id:
                    self.cfg.models[idx] = updated
                    break
            save_config(self.cfg)
            self._populate_models()
            self._sync_controls_from_model()
            self._refresh_status_async()

        ModelEditorDialog(self, self.cfg.settings.default_port, existing=model, on_save=on_save)

    def _scan_models(self) -> None:
        added = scan_additional_gguf_models(self.cfg)
        if added > 0:
            save_config(self.cfg)
            self._populate_models()
            message_box(APP_NAME, trf("Added {0} newly discovered GGUF models.", added), MB_OK | MB_ICONINFORMATION, self.winfo_id())
        else:
            message_box(APP_NAME, tr("No new GGUF models were found."), MB_OK | MB_ICONINFORMATION, self.winfo_id())

    def _remove_selected_model(self) -> None:
        model = self._selected_model()
        if not model:
            return
        if not confirm_box(APP_NAME, trf("Remove {0} from the list? (Model files on disk are kept.)", model.name), self.winfo_id()):
            return
        self.cfg.models = [m for m in self.cfg.models if m.id != model.id]
        save_config(self.cfg)
        self._populate_models()
        self._sync_controls_from_model()
        self._refresh_status_async()

    def _open_preferences(self) -> None:
        if self._focus_existing_dialog("preferences"):
            return

        def on_applied(rebuild: bool) -> None:
            save_config(self.cfg)
            self._downloader.set_bandwidth_limits(
                self.cfg.settings.download_min_bandwidth_mb_s,
                self.cfg.settings.download_max_bandwidth_mb_s,
            )
            apply_theme(self, self.cfg.settings.theme)
            apply_win11_chrome(self)
            if rebuild:
                self._apply_configured_language()
                self._build_menu()
                self._build_body()
                self._populate_models()
                self._sync_controls_from_model()
            for key, dlg in list(self._dialogs.items()):
                if dlg is not None and dlg.winfo_exists():
                    if hasattr(dlg, "apply_live_theme"):
                        dlg.apply_live_theme()
                    else:
                        apply_window_theme(dlg)
                        apply_win11_chrome(dlg)
                        if hasattr(dlg, "text"):
                            style_text_widget(dlg.text)
            self._refresh_status_async()

        def on_update(res) -> None:
            handle_update_ui(
                self,
                res,
                self.cfg.settings.github_token,
                silent_if_up_to_date=False,
                on_restart_exit=lambda: self._exit_app(immediate=True),
            )

        self._dialogs["preferences"] = PreferencesDialog(self, self.cfg, on_applied=on_applied, on_trigger_update=on_update)

    def _open_web_ui(self) -> None:
        try:
            open_web_gui(self.cfg.settings, self._selected_model())
        except Exception as exc:
            message_box(APP_NAME, str(exc), MB_OK | MB_ICONERROR, self._owner_hwnd())

    def _open_agent_import(self) -> None:
        if self._focus_existing_dialog("agent_import"):
            return
        self._dialogs["agent_import"] = AgentImportDialog(self, Path(self.cfg.settings.sync_root))

    def _open_logs(self) -> None:
        if self._focus_existing_dialog("logs"):
            return
        self._dialogs["logs"] = TextViewerDialog(self, tr("Server Logs"), format_server_logs, refreshable=True, width=700, height=440)

    def _open_gpu_monitor(self) -> None:
        if self._focus_existing_dialog("gpu"):
            return
        self._dialogs["gpu"] = TextViewerDialog(self, tr("GPU / VRAM Usage"), format_gpu_report, refreshable=True, width=460, height=260)

    def _open_quickstart(self) -> None:
        if self._focus_existing_dialog("quickstart"):
            return
        lines = [
            tr("Quick-Start Guide"),
            "",
            tr("1. Select a model from the list (use Models -> Import Model to add other GGUFs or video/image model servers)."),
            tr("2. Choose context size, Flash Attention, and KV Cache (q8_0 or q4_0 saves VRAM; enable Low-VRAM Mode when other apps use GPU memory)."),
            tr("3. Check the bottom-left status circle: Green = ready/running, Red = insufficient VRAM, Yellow = context nearly full."),
            tr("4. Check 'Also open the GUI in my web browser' to launch your preferred Web UI automatically."),
            tr("5. Click Start. Closing ModelDock leaves the model running; reopening it shows Stop for the active server."),
            tr("6. Use Tools -> Import from Agent to sync skills, rules, MCP configs, and memories from other AI agents."),
            tr("7. Open Tools -> Preferences and click Copy MCP Server Configuration to connect ModelDock-Tools to an AI assistant."),
        ]
        guide = "\n".join(lines)
        self._dialogs["quickstart"] = TextViewerDialog(self, tr("Quick-Start Guide"), lambda: guide, refreshable=False, width=610, height=370)

    def _open_about(self) -> None:
        if self._focus_existing_dialog("about"):
            return
        lines = [
            f"{APP_NAME} v{APP_VERSION}",
            "",
            tr("Native Win32 launcher and manager for local AI models (llama.cpp GGUF, video, image, and custom local servers)."),
            "",
            tr("Built with Python, native Win32 dialogs, Pillow, and PyInstaller."),
            tr("Localization system modeled on RustCleanup (12 languages)."),
            trf("Repository: {0}", self.cfg.settings.github_repo),
        ]
        about = "\n".join(lines)
        self._dialogs["about"] = TextViewerDialog(self, trf("About {0}", APP_NAME), lambda: about, refreshable=False, width=480, height=240)

    def _manual_update_check(self) -> None:
        def worker() -> None:
            res = check_for_updates(self.cfg.settings.github_repo, self.cfg.settings.github_token)
            self.after(
                0,
                lambda: handle_update_ui(
                    self,
                    res,
                    self.cfg.settings.github_token,
                    silent_if_up_to_date=False,
                    on_restart_exit=lambda: self._exit_app(immediate=True),
                ),
            )

        threading.Thread(target=worker, daemon=True).start()

    def _startup_update_check(self) -> None:
        def worker() -> None:
            res = check_for_updates(self.cfg.settings.github_repo, self.cfg.settings.github_token)
            if res.status == "update_available":
                self.after(
                    0,
                    lambda: handle_update_ui(
                        self,
                        res,
                        self.cfg.settings.github_token,
                        silent_if_up_to_date=True,
                        on_restart_exit=lambda: self._exit_app(immediate=True),
                    ),
                )

        threading.Thread(target=worker, daemon=True).start()

    def _on_tray_command(self, cmd: str) -> None:
        self.after(0, lambda: self._handle_tray_command(cmd))

    def _handle_tray_command(self, cmd: str) -> None:
        if cmd == "open":
            self._show_from_tray()
        elif cmd == "toggle_server":
            self._toggle_start_stop()
        elif cmd == "open_webui":
            self._open_web_ui()
        elif cmd == "download_models":
            self._open_model_hub()
        elif cmd == "check_updates":
            self._manual_update_check()
        elif cmd == "preferences":
            self._open_preferences()
        elif cmd == "about":
            self._open_about()
        elif cmd == "exit":
            self._exit_app()

    def _show_from_tray(self) -> None:
        already_visible = not self._in_tray and self.winfo_viewable()
        self._in_tray = False
        if already_visible:
            self.lift()
            self.focus_force()
            return
        try:
            self.attributes("-alpha", 0.0)
        except Exception:
            pass
        self.deiconify()
        self.lift()
        self.focus_force()
        apply_win11_chrome(self)
        fade_in_window(self, duration_ms=145)

    def _on_close(self) -> None:
        if not self._quitting and self.cfg.settings.minimize_to_tray and self._tray and self._tray.active:
            self._close_popups()
            self._in_tray = True
            self.withdraw()
            if not self._tray_hint_shown:
                self._tray_hint_shown = True
                self._tray.notify(
                    APP_NAME,
                    tr("ModelDock is still running in the system tray. Click its icon to open it, or right-click it and choose Exit to quit."),
                )
            try:
                save_config(self.cfg)
            except OSError:
                pass
            return
        self._exit_app()

    def _exit_app(self, immediate: bool = False) -> None:
        self._quitting = True
        self._close_popups()
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        self._downloader.pause_all()
        if self._tray is not None:
            self._tray.remove()
            self._tray = None
        try:
            save_config(self.cfg)
        except OSError:
            pass
        if immediate or self._in_tray:
            try:
                self.destroy()
            except Exception:
                pass
        else:
            fade_out_and_destroy(self, duration_ms=115)
