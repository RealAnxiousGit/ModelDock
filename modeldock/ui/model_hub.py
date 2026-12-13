"""Native Win32 Hugging Face Model Hub dialog with VRAM filtering and resumable downloads."""

from __future__ import annotations

import threading
import tkinter as tk
import uuid
import webbrowser
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Callable

from .. import APP_NAME
from ..config import AppConfig, ModelEntry, default_downloads_dir, save_config
from ..downloader import DownloadManager, DownloadTask
from ..hf_api import (
    HFModelSummary,
    HFRepoFile,
    OfflineError,
    TAG_CATEGORY_FILTERS,
    fetch_repo_gguf_files,
    resolve_hf_token,
    search_gguf_models,
)
from ..i18n import tr, trf
from ..vram import GpuStats, query_gpu_stats
from ..win32 import MB_ICONERROR, MB_ICONINFORMATION, MB_OK, message_box
from .dialogs import HFLoginDialog, _apply_dialog_chrome, _reveal_dialog
from .motion import fade_out_and_destroy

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


def _parse_vram_limit_mb(label: str, gpu: GpuStats | None) -> int | None:
    if label == tr("Any"):
        return None
    if gpu and label.startswith(tr("Fits GPU")):
        return gpu.total_mb
    digits = "".join(ch for ch in label if ch.isdigit())
    if digits:
        return int(digits) * 1024
    return None


class ModelHubDialog(tk.Toplevel):
    """Browse, filter, download (with pause/resume), and install GGUF models from Hugging Face."""

    def __init__(
        self,
        parent: tk.Misc,
        cfg: AppConfig,
        downloader: DownloadManager,
        on_model_installed: Callable[[ModelEntry], None] | None = None,
    ) -> None:
        super().__init__(parent)
        self._cfg = cfg
        self._downloader = downloader
        self._on_model_installed = on_model_installed
        self._gpu: GpuStats | None = query_gpu_stats()
        self._models: list[HFModelSummary] = []
        self._repo_files: list[HFRepoFile] = []
        self._repo_mmproj: list[HFRepoFile] = []
        self._selected_summary: HFModelSummary | None = None
        self._poll_job: str | None = None
        self._search_seq = 0
        self._detail_seq = 0

        _apply_dialog_chrome(self, parent, tr("Download Models Online"), 1040, 680)
        self.minsize(880, 580)

        self.var_query = tk.StringVar()
        self.var_tag = tk.StringVar(value="All")
        self.var_size = tk.StringVar(value="All")
        vram_options = self._build_vram_options()
        self.var_vram = tk.StringVar(value=vram_options[0])
        self.var_dest = tk.StringVar(value=cfg.settings.downloads_dir or str(default_downloads_dir()))
        self.var_mmproj = tk.BooleanVar(value=True)

        self._build_ui(vram_options)
        self._update_login_label()
        self._refresh_downloads_tree()
        self._schedule_download_poll()
        self._search_models()
        _reveal_dialog(self)

    def _build_vram_options(self) -> list[str]:
        opts: list[str] = []
        if self._gpu:
            opts.append(trf("Fits GPU ({0} GB)", round(self._gpu.total_mb / 1024)))
        opts.extend(["8 GB", "12 GB", "16 GB", "24 GB", tr("Any")])
        return opts

    def _build_ui(self, vram_options: list[str]) -> None:
        root = ttk.Frame(self, padding=10)
        root.pack(fill="both", expand=True)

        # Header filters + HF auth
        top = ttk.LabelFrame(root, text=tr("Hugging Face Model Hub"), padding=8)
        top.pack(fill="x", pady=(0, 8))

        row1 = ttk.Frame(top)
        row1.pack(fill="x", pady=(0, 6))
        self.btn_login = ttk.Button(row1, text=tr("Sign in to Hugging Face"), command=self._open_login)
        self.btn_login.pack(side="left", padx=(0, 10))

        ttk.Label(row1, text=tr("Search:")).pack(side="left")
        ent_search = ttk.Entry(row1, textvariable=self.var_query)
        ent_search.pack(side="left", fill="x", expand=True, padx=(4, 6))
        ent_search.bind("<Return>", lambda _e: self._search_models())
        ttk.Button(row1, text=tr("Search"), width=10, command=self._search_models).pack(side="left", padx=(0, 10))

        ttk.Label(row1, text=tr("Tag:")).pack(side="left")
        cb_tag = ttk.Combobox(row1, textvariable=self.var_tag, values=list(TAG_CATEGORY_FILTERS.keys()), state="readonly", width=11)
        cb_tag.pack(side="left", padx=(4, 8))
        cb_tag.bind("<<ComboboxSelected>>", lambda _e: self._search_models())

        ttk.Label(row1, text=tr("Params:")).pack(side="left")
        cb_size = ttk.Combobox(row1, textvariable=self.var_size, values=list(SIZE_FILTERS), state="readonly", width=9)
        cb_size.pack(side="left", padx=(4, 8))
        cb_size.bind("<<ComboboxSelected>>", lambda _e: self._apply_local_filters())

        ttk.Label(row1, text=tr("Max VRAM:")).pack(side="left")
        cb_vram = ttk.Combobox(row1, textvariable=self.var_vram, values=vram_options, state="readonly", width=15)
        cb_vram.pack(side="left", padx=(4, 0))
        cb_vram.bind("<<ComboboxSelected>>", lambda _e: self._refresh_files_tree())

        row2 = ttk.Frame(top)
        row2.pack(fill="x")
        ttk.Label(row2, text=tr("Save to:")).pack(side="left")
        ttk.Entry(row2, textvariable=self.var_dest, state="readonly").pack(side="left", fill="x", expand=True, padx=(6, 6))
        ttk.Button(row2, text=tr("Folder..."), width=10, command=self._pick_dest_folder).pack(side="left")
        gpu_txt = (
            trf("Detected GPU: {0} ({1} GB free / {2} GB total)", self._gpu.name, f"{self._gpu.free_mb / 1024:.1f}", f"{self._gpu.total_mb / 1024:.1f}")
            if self._gpu
            else tr("No NVIDIA GPU detected")
        )
        ttk.Label(row2, text=gpu_txt, foreground="#555555").pack(side="right", padx=(12, 0))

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

        # Left: model search results
        left = ttk.LabelFrame(self.split, text=tr("Online Models (GGUF)"), padding=6)
        self.split.add(left, weight=2)
        m_cols = ("repo", "params", "downloads", "access")
        self.models_tree = ttk.Treeview(left, columns=m_cols, show="headings", selectmode="browse")
        self.models_tree.heading("repo", text=tr("Repository"))
        self.models_tree.heading("params", text=tr("Params"))
        self.models_tree.heading("downloads", text=tr("Downloads"))
        self.models_tree.heading("access", text=tr("Access"))
        self.models_tree.column("repo", width=195, anchor="w")
        self.models_tree.column("params", width=55, anchor="center")
        self.models_tree.column("downloads", width=78, anchor="e")
        self.models_tree.column("access", width=68, anchor="center")
        m_scroll = ttk.Scrollbar(left, orient="vertical", command=self.models_tree.yview)
        self.models_tree.configure(yscrollcommand=m_scroll.set)
        self.models_tree.pack(side="left", fill="both", expand=True)
        m_scroll.pack(side="right", fill="y")
        self.models_tree.bind("<<TreeviewSelect>>", lambda _e: self._on_model_selected())

        # Right: card details + GGUF quantization files
        right = ttk.LabelFrame(self.split, text=tr("Model Details & Quantizations"), padding=6)
        self.split.add(right, weight=3)

        self.txt_desc = tk.Text(right, height=7, wrap="word", font=("Segoe UI", 9))
        self.txt_desc.insert("1.0", tr("Select a model on the left to inspect its GGUF files and VRAM fit."))
        self.txt_desc.configure(state="disabled")
        self.txt_desc.pack(fill="x", pady=(0, 6))

        f_wrap = ttk.Frame(right)
        f_wrap.pack(fill="both", expand=True)
        f_cols = ("file", "quant", "size", "vram", "fit")
        self.files_tree = ttk.Treeview(f_wrap, columns=f_cols, show="headings", selectmode="browse", height=6)
        self.files_tree.heading("file", text=tr("GGUF File"))
        self.files_tree.heading("quant", text=tr("Quant"))
        self.files_tree.heading("size", text=tr("Size"))
        self.files_tree.heading("vram", text=tr("Est. VRAM"))
        self.files_tree.heading("fit", text=tr("GPU Fit"))
        self.files_tree.column("file", width=185, anchor="w")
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
        self.dl_tree.column("progress", width=155, anchor="w")
        self.dl_tree.column("net", width=90, anchor="e")
        self.dl_tree.column("disk", width=90, anchor="e")
        self.dl_tree.column("eta", width=70, anchor="center")
        self.dl_tree.column("status", width=190, anchor="w")
        dl_scroll = ttk.Scrollbar(dl_wrap, orient="vertical", command=self.dl_tree.yview)
        self.dl_tree.configure(yscrollcommand=dl_scroll.set)
        self.dl_tree.pack(side="left", fill="x", expand=True)
        dl_scroll.pack(side="right", fill="y")
        self.dl_tree.bind("<<TreeviewSelect>>", lambda _e: self._sync_dl_buttons())

        dl_btns = ttk.Frame(dl_frame, padding=(0, 6, 0, 0))
        dl_btns.pack(fill="x")
        self.lbl_status = ttk.Label(dl_btns, text=tr("Ready"))
        self.lbl_status.pack(side="left")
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

    def _pick_dest_folder(self) -> None:
        folder = filedialog.askdirectory(parent=self, title=tr("Select Models Download Directory"))
        if folder:
            self.var_dest.set(folder)
            self._cfg.settings.downloads_dir = folder
            save_config(self._cfg)

    def _show_offline(self, show: bool) -> None:
        if show:
            self.split.pack_forget()
            self.offline_frame.pack(fill="both", expand=True)
        else:
            self.offline_frame.pack_forget()
            self.split.pack(fill="both", expand=True)

    def _search_models(self) -> None:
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
                self.after(0, lambda: self._on_search_done(seq, results, None))
            except OfflineError as exc:
                self.after(0, lambda: self._on_search_done(seq, [], exc))
            except Exception as exc:
                self.after(0, lambda: self._on_search_done(seq, [], exc))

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
        for item in self.models_tree.get_children():
            self.models_tree.delete(item)

        shown = 0
        for m in self._models:
            if not _matches_param_range(m.param_b, size_filter):
                continue
            param_txt = f"{m.param_b:g}B" if m.param_b is not None else "-"
            access_txt = f"🔒 {tr('Gated')}" if m.gated else tr("Open")
            self.models_tree.insert(
                "",
                "end",
                iid=m.repo_id,
                values=(m.repo_id, param_txt, f"{m.downloads:,}", access_txt),
            )
            shown += 1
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
                self.after(0, lambda: self._on_details_loaded(seq, summary, files, mmprojs, readme, None))
            except Exception as exc:
                self.after(0, lambda: self._on_details_loaded(seq, summary, [], [], "", exc))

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

        limit_mb = _parse_vram_limit_mb(self.var_vram.get(), self._gpu)
        for idx, f in enumerate(self._repo_files):
            if limit_mb is not None and f.estimated_vram_mb > limit_mb:
                continue
            fit_txt = tr("Any")
            if self._gpu:
                if f.estimated_vram_mb <= self._gpu.free_mb:
                    fit_txt = tr("Fits Free VRAM")
                elif f.estimated_vram_mb <= self._gpu.total_mb:
                    fit_txt = tr("Fits GPU")
                else:
                    fit_txt = tr("Needs Low-VRAM")
            self.files_tree.insert(
                "",
                "end",
                iid=str(idx),
                values=(
                    Path(f.filename).name,
                    f.quant_label,
                    _format_size(f.size_bytes),
                    f"~{f.estimated_vram_mb / 1024:.1f} GB",
                    fit_txt,
                ),
            )
        kids = self.files_tree.get_children()
        if kids:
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
        dest_root = Path(self.var_dest.get().strip() or str(default_downloads_dir()))
        safe_repo = self._selected_summary.repo_id.replace("/", "__")
        dest_dir = dest_root / safe_repo
        dest_file = dest_dir / Path(file_obj.filename).name

        mm_url = ""
        mm_dest: Path | None = None
        if self._repo_mmproj and self.var_mmproj.get():
            mm_obj = self._repo_mmproj[0]
            mm_url = mm_obj.download_url
            mm_dest = dest_dir / Path(mm_obj.filename).name

        self._cfg.settings.downloads_dir = str(dest_root)
        save_config(self._cfg)

        self._downloader.set_on_complete(self._handle_download_completed)
        self._downloader.start_download(
            repo_id=self._selected_summary.repo_id,
            filename=file_obj.filename,
            url=file_obj.download_url,
            dest_path=dest_file,
            total_bytes=file_obj.size_bytes,
            mmproj_url=mm_url,
            mmproj_dest=mm_dest,
            token=self._cfg.settings.hf_token,
        )
        self._refresh_downloads_tree()
        self.lbl_status.configure(text=trf("Started download: {0}", Path(file_obj.filename).name))

    def _handle_download_completed(self, task: DownloadTask) -> None:
        # Install into ModelDock config cleanly on completion.
        dest = Path(task.dest_path)
        if dest.is_file():
            norm_dest = str(dest.resolve()).lower()
            already = any(str(Path(m.path).resolve()).lower() == norm_dest for m in self._cfg.models if m.path)
            if not already:
                entry = ModelEntry(
                    id=str(uuid.uuid4()),
                    name=dest.stem,
                    kind="llama-cpp",
                    path=str(dest),
                    mmproj_path=task.mmproj_dest if task.mmproj_dest and Path(task.mmproj_dest).is_file() else "",
                    default_context=32768,
                    n_gpu_layers=99,
                    low_vram_layers=22,
                    flash_attn=True,
                    cache_type_k="q8_0",
                    cache_type_v="q8_0",
                    use_vision=bool(task.mmproj_dest and Path(task.mmproj_dest).is_file()),
                    use_mtp=False,
                    port=self._cfg.settings.default_port,
                )
                self._cfg.models.append(entry)
                save_config(self._cfg)
                if self._on_model_installed:
                    self.after(0, lambda e=entry: self._on_model_installed(e))
        if self.winfo_exists():
            self.after(0, lambda: self.lbl_status.configure(text=trf("Installed model: {0}", dest.stem)))

    def _view_on_hf(self) -> None:
        if self._selected_summary:
            webbrowser.open(f"https://huggingface.co/{self._selected_summary.repo_id}")

    def _refresh_downloads_tree(self) -> None:
        if not self.winfo_exists():
            return
        sel = self.dl_tree.selection()
        selected_id = sel[0] if sel else None
        tasks = self._downloader.list_tasks()

        for item in self.dl_tree.get_children():
            self.dl_tree.delete(item)

        for t in reversed(tasks):
            pct = (t.bytes_downloaded / t.total_bytes * 100.0) if t.total_bytes > 0 else 0.0
            prog = f"{pct:.1f}% ({_format_size(t.bytes_downloaded)} / {_format_size(t.total_bytes)})"
            net_s = f"{t.net_mb_s:.1f} MB/s" if t.status == "downloading" else "-"
            disk_s = f"{t.disk_mb_s:.1f} MB/s" if t.status == "downloading" else "-"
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
            self._downloader.pause(sel[0])
            self._refresh_downloads_tree()

    def _resume_dl(self) -> None:
        sel = self.dl_tree.selection()
        if sel:
            self._downloader.set_on_complete(self._handle_download_completed)
            self._downloader.resume(sel[0], token=self._cfg.settings.hf_token)
            self._refresh_downloads_tree()

    def _cancel_dl(self) -> None:
        sel = self.dl_tree.selection()
        if sel:
            self._downloader.cancel(sel[0], delete_part=True)
            self._refresh_downloads_tree()

    def _schedule_download_poll(self) -> None:
        self._poll_job = self.after(400, self._poll_tick)

    def _poll_tick(self) -> None:
        if not self.winfo_exists():
            return
        self._refresh_downloads_tree()
        self._schedule_download_poll()

    def _close(self) -> None:
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        fade_out_and_destroy(self, 105)

    def destroy(self) -> None:
        if self._poll_job is not None:
            try:
                self.after_cancel(self._poll_job)
            except Exception:
                pass
            self._poll_job = None
        super().destroy()
