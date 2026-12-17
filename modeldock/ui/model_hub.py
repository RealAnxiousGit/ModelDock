"""Native Win32 Hugging Face Model Hub dialog with VRAM filtering and resumable downloads."""

from __future__ import annotations

import threading
import tkinter as tk
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk

from ..config import AppConfig, default_downloads_dir, save_config
from ..downloader import DownloadManager
from ..hf_api import (
    HFModelSummary,
    HFRepoFile,
    OfflineError,
    TAG_CATEGORY_FILTERS,
    fetch_repo_gguf_files,
    format_transfer_rate,
    is_recommended_repo_for_gpu,
    recommend_gguf_file_index,
    resolve_download_base_url,
    resolve_hf_token,
    search_gguf_models,
)
from ..i18n import tr, trf
from ..vram import GpuStats, query_gpu_stats
from .dialogs import HFLoginDialog, _apply_dialog_chrome, _reveal_dialog
from .icons import make_star_photoimage
from .motion import fade_out_and_destroy
from .theme import apply_window_theme, style_text_widget

SIZE_FILTERS: tuple[str, ...] = ("All", "<= 4B", "7B-9B", "12B-14B", "24B-32B", "70B+")


def _format_size(num_bytes: int) -> str:
    if num_bytes <= 0:
        return "?"
    gb = num_bytes / (1024 ** 3)
    if gb >= 1.0:
        return f"{gb:.2f} GB"
    mb = num_bytes / (1024 ** 2)
    return f"{mb:.0f} MB"


def _format_eta(seconds: int | None) -> str:
    if seconds is None or seconds < 0:
        return "-"
    if seconds < 60:
        return f"{seconds}s"
    mins, secs = divmod(seconds, 60)
    if mins < 60:
        return f"{mins}m {secs:02d}s"
    hrs, mins = divmod(mins, 60)
    return f"{hrs}h {mins:02d}m"


def _matches_param_range(param_b: float | None, size_filter: str) -> bool:
    if size_filter == "All" or param_b is None:
        return size_filter == "All"
    if size_filter == "<= 4B":
        return param_b <= 4.5
    if size_filter == "7B-9B":
        return 6.0 <= param_b <= 10.0
    if size_filter == "12B-14B":
        return 10.1 <= param_b <= 16.0
    if size_filter == "24B-32B":
        return 20.0 <= param_b <= 36.0
    if size_filter == "70B+":
        return param_b >= 60.0
    return True


class ModelHubDialog(tk.Toplevel):
    """Browse, filter, download (with pause/resume), and install GGUF models from Hugging Face."""

    def __init__(
        self,
        parent: tk.Misc,
        cfg: AppConfig,
        downloader: DownloadManager,
    ) -> None:
        super().__init__(parent)
        self._cfg = cfg
        self._downloader = downloader
        self._gpu: GpuStats | None = None
        self._models: list[HFModelSummary] = []
        self._repo_files: list[HFRepoFile] = []
        self._repo_mmproj: list[HFRepoFile] = []
        self._selected_summary: HFModelSummary | None = None
        self._poll_job: str | None = None
        self._debounce_job: str | None = None
        self._search_seq = 0
        self._detail_seq = 0
        self._vram_label_to_mb: dict[str, int | None] = {}

        _apply_dialog_chrome(self, parent, tr("Download Models Online"), 1100, 680)
        self.minsize(940, 580)

        self.var_query = tk.StringVar()
        self.var_tag = tk.StringVar(value="All")
        self.var_size = tk.StringVar(value="All")
        self.var_show_nsfw = tk.BooleanVar(value=cfg.settings.show_nsfw_models)
        vram_options = self._rebuild_vram_options()
        self.var_vram = tk.StringVar(value=vram_options[0])
        self.var_mmproj = tk.BooleanVar(value=True)
        self._star_icon = make_star_photoimage(self, size=14, canvas_w=28, canvas_h=16)
        self._star_legend_icon = make_star_photoimage(self, size=14, canvas_w=16, canvas_h=16)

        self._build_ui(vram_options)
        self.var_query.trace_add("write", self._on_query_changed)
        self._update_login_label()
        self._refresh_downloads_tree()
        self._schedule_download_poll()
        self._refresh_gpu_async()
        self._search_models()
        _reveal_dialog(self)

    def _rebuild_vram_options(self) -> list[str]:
        opts: list[tuple[str, int | None]] = []
        if self._gpu:
            opts.append((trf("Fits GPU ({0} GB)", round(self._gpu.total_mb / 1024)), self._gpu.total_mb))
        opts.extend([("8 GB", 8192), ("12 GB", 12288), ("16 GB", 16384), ("24 GB", 24576), (tr("Any"), None)])
        self._vram_label_to_mb = {lbl: mb for lbl, mb in opts}
        return [lbl for lbl, _mb in opts]

    def _safe_after(self, fn) -> None:
        try:
            self.after(0, fn)
        except (RuntimeError, tk.TclError):
            pass

    def _refresh_gpu_async(self) -> None:
        def worker() -> None:
            gpu = query_gpu_stats()
            self._safe_after(lambda: self._apply_gpu_stats(gpu))

        threading.Thread(target=worker, daemon=True).start()

    def _apply_gpu_stats(self, gpu: GpuStats | None) -> None:
        if not self.winfo_exists():
            return
        self._gpu = gpu
        old_val = self.var_vram.get()
        opts = self._rebuild_vram_options()
        self.cb_vram.configure(values=opts)
        if old_val not in opts:
            self.var_vram.set(opts[0])
        elif gpu and opts[0].startswith(tr("Fits GPU").split("(")[0].strip()):
            self.var_vram.set(opts[0])
        gpu_txt = (
            trf("Detected GPU: {0} ({1} GB free / {2} GB total)", gpu.name, f"{gpu.free_mb / 1024:.1f}", f"{gpu.total_mb / 1024:.1f}")
            if gpu
            else tr("No NVIDIA GPU detected")
        )
        self.lbl_gpu.configure(text=gpu_txt)
        if self._models:
            self._apply_local_filters()
        elif self._repo_files:
            self._refresh_files_tree()

    def _build_ui(self, vram_options: list[str]) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Header filters + HF auth (instant search without Search button)
        top = ttk.LabelFrame(root, text=tr("Hugging Face Model Hub"), padding=8)
        top.pack(fill="x", pady=(0, 8))

        row1 = ttk.Frame(top)
        row1.pack(fill="x")
        self.btn_login = ttk.Button(row1, text=tr("Sign in to Hugging Face"), command=self._open_login)
        self.btn_login.pack(side="left", padx=(0, 10))

        ttk.Label(row1, text=tr("Search:")).pack(side="left")
        self.ent_search = ttk.Entry(row1, textvariable=self.var_query)
        self.ent_search.pack(side="left", fill="x", expand=True, padx=(4, 10))
        self.ent_search.bind("<Return>", self._trigger_immediate_search)

        ttk.Label(row1, text=tr("Tag:")).pack(side="left")
        cb_tag = ttk.Combobox(row1, textvariable=self.var_tag, values=list(TAG_CATEGORY_FILTERS.keys()), state="readonly", width=11)
        cb_tag.pack(side="left", padx=(4, 8))
        cb_tag.bind("<<ComboboxSelected>>", lambda _e: self._search_models())

        ttk.Label(row1, text=tr("Params:")).pack(side="left")
        cb_size = ttk.Combobox(row1, textvariable=self.var_size, values=list(SIZE_FILTERS), state="readonly", width=9)
        cb_size.pack(side="left", padx=(4, 8))
        cb_size.bind("<<ComboboxSelected>>", lambda _e: self._apply_local_filters())

        ttk.Label(row1, text=tr("Max VRAM:")).pack(side="left")
        self.cb_vram = ttk.Combobox(row1, textvariable=self.var_vram, values=vram_options, state="readonly", width=15)
        self.cb_vram.pack(side="left", padx=(4, 0))
        self.cb_vram.bind("<<ComboboxSelected>>", lambda _e: self._refresh_files_tree())

        # Content container swaps cleanly between split view and offline view.
        self.content_wrap = ttk.Frame(root)
        self.content_wrap.pack(fill="both", expand=True)

        self.offline_frame = ttk.Frame(self.content_wrap, padding=36)
        ttk.Label(
            self.offline_frame,
            text=tr("Failed to connect to Hugging Face. Make sure you are connected to the internet and try again later."),
            font=("Segoe UI", 10),
            wraplength=560,
            justify="center",
        ).pack(pady=(40, 14))
        ttk.Button(self.offline_frame, text=tr("Retry"), width=14, command=self._search_models).pack()

        self.split = ttk.PanedWindow(self.content_wrap, orient="horizontal")
        self.split.pack(fill="both", expand=True)

        # Left: model search results with split Repository / Author columns + NSFW toggle
        left = ttk.LabelFrame(self.split, text=tr("Online Models (GGUF)"), padding=6)
        self.split.add(left, weight=3)
        m_wrap = ttk.Frame(left)
        m_wrap.pack(fill="both", expand=True)
        m_cols = ("repo", "author", "params", "downloads", "access")
        self.models_tree = ttk.Treeview(
            m_wrap,
            columns=m_cols,
            show="tree headings",
            selectmode="browse",
            style="StarList.Treeview",
        )
        self.models_tree.heading("#0", text="")
        self.models_tree.heading("repo", text=tr("Repository"))
        self.models_tree.heading("author", text=tr("Author"))
        self.models_tree.heading("params", text=tr("Params"))
        self.models_tree.heading("downloads", text=tr("Downloads"))
        self.models_tree.heading("access", text=tr("Access"))
        self.models_tree.column("#0", width=34, minwidth=34, stretch=False, anchor="center")
        self.models_tree.column("repo", width=168, anchor="w")
        self.models_tree.column("author", width=115, anchor="w")
        self.models_tree.column("params", width=55, anchor="center")
        self.models_tree.column("downloads", width=78, anchor="e")
        self.models_tree.column("access", width=66, anchor="center")
        m_scroll = ttk.Scrollbar(m_wrap, orient="vertical", command=self.models_tree.yview)
        self.models_tree.configure(yscrollcommand=m_scroll.set)
        self.models_tree.pack(side="left", fill="both", expand=True)
        m_scroll.pack(side="right", fill="y")
        self.models_tree.bind("<<TreeviewSelect>>", lambda _e: self._on_model_selected())

        left_foot = ttk.Frame(left, padding=(0, 6, 0, 0))
        left_foot.pack(fill="x")
        ttk.Checkbutton(
            left_foot,
            text=tr("Show NSFW models"),
            variable=self.var_show_nsfw,
            command=self._on_nsfw_toggled,
        ).pack(side="left")
        ttk.Label(left_foot, text=tr("Recommended for your system"), style="Muted.TLabel").pack(side="right")
        ttk.Label(left_foot, image=self._star_legend_icon).pack(side="right", padx=(0, 4))

        # Right: card details + GGUF quantization files
        right = ttk.LabelFrame(self.split, text=tr("Model Details & Quantizations"), padding=6)
        self.split.add(right, weight=3)

        self.txt_desc = tk.Text(right, height=7, wrap="word", font=("Segoe UI", 9))
        style_text_widget(self.txt_desc)
        self.txt_desc.insert("1.0", tr("Select a model on the left to inspect its GGUF files and VRAM fit."))
        self.txt_desc.configure(state="disabled")
        self.txt_desc.pack(fill="x", pady=(0, 6))

        f_wrap = ttk.Frame(right)
        f_wrap.pack(fill="both", expand=True)
        f_cols = ("file", "quant", "size", "vram", "fit")
        self.files_tree = ttk.Treeview(
            f_wrap,
            columns=f_cols,
            show="tree headings",
            selectmode="browse",
            height=6,
            style="StarList.Treeview",
        )
        self.files_tree.heading("#0", text="")
        self.files_tree.heading("file", text=tr("GGUF File"))
        self.files_tree.heading("quant", text=tr("Quant"))
        self.files_tree.heading("size", text=tr("Size"))
        self.files_tree.heading("vram", text=tr("Est. VRAM"))
        self.files_tree.heading("fit", text=tr("GPU Fit"))
        self.files_tree.column("#0", width=34, minwidth=34, stretch=False, anchor="center")
        self.files_tree.column("file", width=168, anchor="w")
        self.files_tree.column("quant", width=65, anchor="center")
        self.files_tree.column("size", width=68, anchor="e")
        self.files_tree.column("vram", width=72, anchor="e")
        self.files_tree.column("fit", width=95, anchor="center")
        f_scroll = ttk.Scrollbar(f_wrap, orient="vertical", command=self.files_tree.yview)
        self.files_tree.configure(yscrollcommand=f_scroll.set)
        self.files_tree.pack(side="left", fill="both", expand=True)
        f_scroll.pack(side="right", fill="y")
        self.files_tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_action_buttons())

        act = ttk.Frame(right, padding=(0, 6, 0, 0))
        act.pack(fill="x")
        self.chk_mmproj = ttk.Checkbutton(act, text=tr("Include vision projector (mmproj)"), variable=self.var_mmproj)
        self.chk_mmproj.pack(side="left")
        self.btn_view_hf = ttk.Button(act, text=tr("View on HF"), state="disabled", command=self._view_on_hf)
        self.btn_view_hf.pack(side="right")
        self.btn_download = ttk.Button(act, text=tr("Download & Install"), state="disabled", command=self._start_download)
        self.btn_download.pack(side="right", padx=(0, 6))

        # Bottom: persistent resumable downloads panel
        dl_frame = ttk.LabelFrame(root, text=tr("Downloads"), padding=6)
        dl_frame.pack(fill="x", pady=(8, 0))

        dl_wrap = ttk.Frame(dl_frame)
        dl_wrap.pack(fill="x")
        d_cols = ("file", "progress", "net", "disk", "eta", "status")
        self.dl_tree = ttk.Treeview(dl_wrap, columns=d_cols, show="headings", selectmode="browse", height=4)
        self.dl_tree.heading("file", text=tr("File"))
        self.dl_tree.heading("progress", text=tr("Progress"))
        self.dl_tree.heading("net", text=tr("Net Speed"))
        self.dl_tree.heading("disk", text=tr("Disk Speed"))
        self.dl_tree.heading("eta", text=tr("ETA"))
        self.dl_tree.heading("status", text=tr("Status"))
        self.dl_tree.column("file", width=230, anchor="w")
        self.dl_tree.column("progress", width=165, anchor="w")
        self.dl_tree.column("net", width=95, anchor="e")
        self.dl_tree.column("disk", width=95, anchor="e")
        self.dl_tree.column("eta", width=70, anchor="center")
        self.dl_tree.column("status", width=210, anchor="w")
        dl_scroll = ttk.Scrollbar(dl_wrap, orient="vertical", command=self.dl_tree.yview)
        self.dl_tree.configure(yscrollcommand=dl_scroll.set)
        self.dl_tree.pack(side="left", fill="x", expand=True)
        dl_scroll.pack(side="right", fill="y")
        self.dl_tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_dl_buttons())

        dl_btns = ttk.Frame(dl_frame, padding=(0, 6, 0, 0))
        dl_btns.pack(fill="x")
        self.lbl_status = ttk.Label(dl_btns, text=tr("Ready"))
        self.lbl_status.pack(side="left")
        self.lbl_gpu = ttk.Label(dl_btns, text=tr("Detecting GPU..."), style="Muted.TLabel")
        self.lbl_gpu.pack(side="left", padx=(14, 0))
        ttk.Button(dl_btns, text=tr("Close"), width=10, command=self._close).pack(side="right")
        self.btn_dl_cancel = ttk.Button(dl_btns, text=tr("Cancel Download"), state="disabled", command=self._cancel_dl)
        self.btn_dl_cancel.pack(side="right", padx=(0, 6))
        self.btn_dl_resume = ttk.Button(dl_btns, text=tr("Resume"), state="disabled", command=self._resume_dl)
        self.btn_dl_resume.pack(side="right", padx=(0, 6))
        self.btn_dl_pause = ttk.Button(dl_btns, text=tr("Pause"), state="disabled", command=self._pause_dl)
        self.btn_dl_pause.pack(side="right", padx=(0, 6))

    def _update_login_label(self) -> None:
        user = self._cfg.settings.hf_username.strip()
        tok = resolve_hf_token(self._cfg.settings.hf_token)
        if user:
            self.btn_login.configure(text=trf("HF: {0}", user))
        elif tok:
            self.btn_login.configure(text=tr("HF Token Set"))
        else:
            self.btn_login.configure(text=tr("Sign in to Hugging Face"))

    def _open_login(self) -> None:
        def on_auth(token: str, username: str) -> None:
            self._cfg.settings.hf_token = token
            self._cfg.settings.hf_username = username
            save_config(self._cfg)
            self._update_login_label()
            self._search_models()

        HFLoginDialog(
            self,
            current_token=self._cfg.settings.hf_token,
            current_user=self._cfg.settings.hf_username,
            on_authenticated=on_auth,
        )

    def _on_query_changed(self, *_args) -> None:
        if self._debounce_job is not None:
            try:
                self.after_cancel(self._debounce_job)
            except Exception:
                pass
            self._debounce_job = None
        if self.winfo_exists():
            self._debounce_job = self.after(300, self._search_models)

    def _trigger_immediate_search(self, _event=None) -> None:
        if self._debounce_job is not None:
            try:
                self.after_cancel(self._debounce_job)
            except Exception:
                pass
            self._debounce_job = None
        self._search_models()

    def _on_nsfw_toggled(self) -> None:
        self._cfg.settings.show_nsfw_models = self.var_show_nsfw.get()
        save_config(self._cfg)
        self._apply_local_filters()

    def _show_offline(self, show: bool) -> None:
        if show:
            self.split.pack_forget()
            self.offline_frame.pack(fill="both", expand=True)
        else:
            self.offline_frame.pack_forget()
            self.split.pack(fill="both", expand=True)

    def _search_models(self) -> None:
        self._debounce_job = None
        self._search_seq += 1
        seq = self._search_seq
        query = self.var_query.get().strip()
        tag = self.var_tag.get()
        token = self._cfg.settings.hf_token
        self._show_offline(False)
        self.lbl_status.configure(text=tr("Searching Hugging Face..."))

        def worker() -> None:
            try:
                results = search_gguf_models(query=query, tag=tag, limit=45, token=token)
                self._safe_after(lambda: self._on_search_done(seq, results, None))
            except OfflineError as exc:
                self._safe_after(lambda err=exc: self._on_search_done(seq, [], err))
            except Exception as exc:
                self._safe_after(lambda err=exc: self._on_search_done(seq, [], err))

        threading.Thread(target=worker, daemon=True).start()

    def _on_search_done(self, seq: int, results: list[HFModelSummary], err: Exception | None) -> None:
        if seq != self._search_seq or not self.winfo_exists():
            return
        if isinstance(err, OfflineError):
            self._show_offline(True)
            self.lbl_status.configure(text=str(err))
            return
        if err is not None:
            self.lbl_status.configure(text=trf("Search error: {0}", err))
            return
        self._models = results
        self._apply_local_filters()

    def _apply_local_filters(self) -> None:
        size_filter = self.var_size.get()
        show_nsfw = self.var_show_nsfw.get()
        prev_selected = self._selected_summary.repo_id if self._selected_summary else None
        for item in self.models_tree.get_children():
            self.models_tree.delete(item)

        shown = 0
        still_visible = False
        gpu_total_mb = self._gpu.total_mb if self._gpu else None
        for m in self._models:
            if m.is_nsfw and not show_nsfw:
                continue
            if not _matches_param_range(m.param_b, size_filter):
                continue
            param_txt = f"{m.param_b:g}B" if m.param_b is not None else "-"
            access_txt = f"🔒 {tr('Gated')}" if m.gated else tr("Open")
            insert_kwargs: dict = {
                "iid": m.repo_id,
                "values": (m.repo_name, m.author, param_txt, f"{m.downloads:,}", access_txt),
            }
            if is_recommended_repo_for_gpu(m, gpu_total_mb):
                insert_kwargs["image"] = self._star_icon
            self.models_tree.insert("", "end", **insert_kwargs)
            if m.repo_id == prev_selected:
                still_visible = True
            shown += 1

        if still_visible and prev_selected and self.models_tree.exists(prev_selected):
            self.models_tree.selection_set(prev_selected)
        else:
            self._selected_summary = None
            self._repo_files = []
            self._repo_mmproj = []
            self._refresh_files_tree()
            self._set_description(tr("Select a model on the left to inspect its GGUF files and VRAM fit."))

        self.lbl_status.configure(text=trf("Showing {0} GGUF repositories", shown))

    def _on_model_selected(self) -> None:
        sel = self.models_tree.selection()
        if not sel:
            return
        repo_id = sel[0]
        summary = next((m for m in self._models if m.repo_id == repo_id), None)
        if not summary:
            return
        self._selected_summary = summary
        self.btn_view_hf.configure(state="normal")
        self.btn_download.configure(state="disabled")

        self._detail_seq += 1
        seq = self._detail_seq
        token = self._cfg.settings.hf_token
        self._set_description(trf("Loading files for {0}...", repo_id))

        def worker() -> None:
            try:
                files, mmprojs, readme = fetch_repo_gguf_files(repo_id, token=token)
                self._safe_after(lambda: self._on_details_loaded(seq, summary, files, mmprojs, readme, None))
            except Exception as exc:
                self._safe_after(lambda err=exc: self._on_details_loaded(seq, summary, [], [], "", err))

        threading.Thread(target=worker, daemon=True).start()

    def _set_description(self, text: str) -> None:
        self.txt_desc.configure(state="normal")
        self.txt_desc.delete("1.0", "end")
        self.txt_desc.insert("1.0", text)
        self.txt_desc.configure(state="disabled")

    def _on_details_loaded(
        self,
        seq: int,
        summary: HFModelSummary,
        files: list[HFRepoFile],
        mmprojs: list[HFRepoFile],
        readme: str,
        err: Exception | None,
    ) -> None:
        if seq != self._detail_seq or not self.winfo_exists():
            return
        if isinstance(err, OfflineError):
            self._show_offline(True)
            self.lbl_status.configure(text=str(err))
            return
        if err is not None:
            self._repo_files = []
            self._repo_mmproj = []
            self._refresh_files_tree()
            self._set_description(f"{summary.repo_id}\n\n{err}")
            return

        self._repo_files = files
        self._repo_mmproj = mmprojs
        if mmprojs:
            self.chk_mmproj.configure(state="normal")
        else:
            self.chk_mmproj.configure(state="disabled")

        header_line = f"{summary.repo_id}  |  {tr('Downloads')}: {summary.downloads:,}"
        if summary.gated:
            header_line += f"  |  🔒 {tr('Gated (token required)')}"
        self._set_description(f"{header_line}\n\n{readme}")
        self._refresh_files_tree()

    def _refresh_files_tree(self) -> None:
        for item in self.files_tree.get_children():
            self.files_tree.delete(item)

        limit_mb = self._vram_label_to_mb.get(self.var_vram.get())
        visible: list[tuple[int, HFRepoFile]] = [
            (idx, f)
            for idx, f in enumerate(self._repo_files)
            if limit_mb is None or f.estimated_vram_mb <= limit_mb
        ]
        gpu_total_mb = self._gpu.total_mb if self._gpu else None
        gpu_free_mb = self._gpu.free_mb if self._gpu else None
        rec_vis_idx = recommend_gguf_file_index([f for _, f in visible], gpu_total_mb, gpu_free_mb)
        rec_iid: str | None = None

        for vis_idx, (orig_idx, f) in enumerate(visible):
            fit_txt = tr("Any")
            if self._gpu:
                if f.estimated_vram_mb <= self._gpu.free_mb:
                    fit_txt = tr("Fits Free VRAM")
                elif f.estimated_vram_mb <= self._gpu.total_mb:
                    fit_txt = tr("Fits GPU")
                else:
                    fit_txt = tr("Needs Low-VRAM")
            insert_kwargs: dict = {
                "iid": str(orig_idx),
                "values": (
                    Path(f.filename).name,
                    f.quant_label,
                    _format_size(f.size_bytes),
                    f"~{f.estimated_vram_mb / 1024:.1f} GB",
                    fit_txt,
                ),
            }
            if rec_vis_idx is not None and vis_idx == rec_vis_idx:
                insert_kwargs["image"] = self._star_icon
                rec_iid = str(orig_idx)
            self.files_tree.insert("", "end", **insert_kwargs)

        kids = self.files_tree.get_children()
        if rec_iid and rec_iid in kids:
            self.files_tree.selection_set(rec_iid)
            self.files_tree.see(rec_iid)
        elif kids:
            self.files_tree.selection_set(kids[0])
        self._sync_action_buttons()

    def _sync_action_buttons(self) -> None:
        has_file = bool(self.files_tree.selection())
        self.btn_download.configure(state="normal" if has_file else "disabled")
        self.btn_view_hf.configure(state="normal" if self._selected_summary else "disabled")

    def _start_download(self) -> None:
        sel = self.files_tree.selection()
        if not sel or not self._selected_summary:
            return
        file_obj = self._repo_files[int(sel[0])]
        default_root = Path(self._cfg.settings.downloads_dir or str(default_downloads_dir()))
        if self._cfg.settings.prompt_download_location:
            try:
                default_root.mkdir(parents=True, exist_ok=True)
            except OSError:
                pass
            init_dir = default_root if default_root.is_dir() else (default_root.parent if default_root.parent.is_dir() else Path.home())
            chosen = filedialog.askdirectory(
                parent=self,
                title=tr("Select Models Download Directory"),
                initialdir=str(init_dir),
            )
            if not chosen:
                return
            dest_root = Path(chosen)
        else:
            dest_root = default_root

        safe_repo = self._selected_summary.repo_id.replace("/", "__")
        dest_dir = dest_root / safe_repo
        dest_file = dest_dir / Path(file_obj.filename).name

        base_url = resolve_download_base_url(
            self._cfg.settings.download_server,
            self._cfg.settings.custom_download_mirror,
            gated=self._selected_summary.gated,
        )
        official_url = file_obj.download_url
        primary_url = official_url.replace("https://huggingface.co", base_url, 1) if official_url.startswith("https://huggingface.co") else official_url
        fallback_url = official_url if primary_url != official_url else ""

        mm_url = ""
        mm_fallback = ""
        mm_dest: Path | None = None
        if self._repo_mmproj and self.var_mmproj.get():
            mm_obj = self._repo_mmproj[0]
            mm_official = mm_obj.download_url
            mm_url = mm_official.replace("https://huggingface.co", base_url, 1) if mm_official.startswith("https://huggingface.co") else mm_official
            mm_fallback = mm_official if mm_url != mm_official else ""
            mm_dest = dest_dir / Path(mm_obj.filename).name

        extra_files: list[dict[str, object]] = []
        for shard_rel, shard_official, shard_size in file_obj.extra_shards:
            shard_url = (
                shard_official.replace("https://huggingface.co", base_url, 1)
                if shard_official.startswith("https://huggingface.co")
                else shard_official
            )
            shard_fallback = shard_official if shard_url != shard_official else ""
            extra_files.append({
                "url": shard_url,
                "fallback_url": shard_fallback,
                "dest_path": str(dest_dir / Path(shard_rel).name),
                "total_bytes": int(shard_size or 0),
            })

        self._downloader.start_download(
            repo_id=self._selected_summary.repo_id,
            filename=file_obj.filename,
            url=primary_url,
            dest_path=dest_file,
            total_bytes=file_obj.size_bytes,
            fallback_url=fallback_url,
            mmproj_url=mm_url,
            mmproj_dest=mm_dest,
            mmproj_fallback_url=mm_fallback,
            extra_files=extra_files,
            token=self._cfg.settings.hf_token,
        )
        self._refresh_downloads_tree()
        self.lbl_status.configure(text=trf("Started download: {0}", Path(file_obj.filename).name))

    def _view_on_hf(self) -> None:
        if self._selected_summary:
            webbrowser.open(f"https://huggingface.co/{self._selected_summary.repo_id}")

    def _refresh_downloads_tree(self) -> None:
        if not self.winfo_exists():
            return
        sel = self.dl_tree.selection()
        selected_id = sel[0] if sel else None
        tasks = self._downloader.list_tasks()
        rate_unit = self._cfg.settings.download_rate_unit

        for item in self.dl_tree.get_children():
            self.dl_tree.delete(item)

        for t in reversed(tasks):
            pct = (t.bytes_downloaded / t.total_bytes * 100.0) if t.total_bytes > 0 else 0.0
            prog = f"{pct:.1f}% ({_format_size(t.bytes_downloaded)} / {_format_size(t.total_bytes)})"
            net_s = format_transfer_rate(t.net_mb_s, rate_unit) if t.status == "downloading" else "-"
            disk_s = format_transfer_rate(t.disk_mb_s, rate_unit) if t.status == "downloading" else "-"
            eta_s = _format_eta(t.eta_seconds) if t.status == "downloading" else "-"
            status_txt = t.error if (t.error and t.status in ("paused", "error")) else tr(t.status.capitalize())
            self.dl_tree.insert("", "end", iid=t.task_id, values=(t.filename, prog, net_s, disk_s, eta_s, status_txt))

        if selected_id and self.dl_tree.exists(selected_id):
            self.dl_tree.selection_set(selected_id)
        self._sync_dl_buttons()

    def _sync_dl_buttons(self) -> None:
        sel = self.dl_tree.selection()
        task = self._downloader.get_task(sel[0]) if sel else None
        if not task:
            self.btn_dl_pause.configure(state="disabled")
            self.btn_dl_resume.configure(state="disabled")
            self.btn_dl_cancel.configure(state="disabled")
            return
        self.btn_dl_pause.configure(state="normal" if task.status == "downloading" else "disabled")
        self.btn_dl_resume.configure(state="normal" if task.status in ("paused", "error") else "disabled")
        self.btn_dl_cancel.configure(state="normal" if task.status in ("downloading", "paused", "error") else "disabled")

    def _pause_dl(self) -> None:
        sel = self.dl_tree.selection()
        if sel:
            self._downloader.pause(sel[0], wait=False)
            self._refresh_downloads_tree()

    def _resume_dl(self) -> None:
        sel = self.dl_tree.selection()
        if sel:
            self._downloader.resume(sel[0], token=self._cfg.settings.hf_token)
            self._refresh_downloads_tree()

    def _cancel_dl(self) -> None:
        sel = self.dl_tree.selection()
        if sel:
            self._downloader.cancel(sel[0], delete_part=True, wait=False)
            self._refresh_downloads_tree()

    def _schedule_download_poll(self) -> None:
        self._poll_job = self.after(400, self._poll_tick)

    def _poll_tick(self) -> None:
        if not self.winfo_exists():
            return
        self._refresh_downloads_tree()
        self._schedule_download_poll()

    def apply_live_theme(self) -> None:
        if not self.winfo_exists():
            return
        apply_window_theme(self)
        style_text_widget(self.txt_desc)
        from .motion import apply_win11_chrome

        apply_win11_chrome(self)

    def _cancel_timers(self) -> None:
        for attr in ("_poll_job", "_debounce_job"):
            job = getattr(self, attr, None)
            if job is not None:
                try:
                    self.after_cancel(job)
                except Exception:
                    pass
                setattr(self, attr, None)

    def _close(self) -> None:
        self._cancel_timers()
        fade_out_and_destroy(self, 105)

    def destroy(self) -> None:
        self._cancel_timers()
        super().destroy()
