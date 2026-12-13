"""Persistent, chunked, resumable download manager with live network and disk speed telemetry."""

from __future__ import annotations

import json
import os
import socket
import threading
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

from . import APP_NAME, APP_VERSION
from .config import config_dir
from .hf_api import _StripAuthRedirectHandler, resolve_hf_token


@dataclass
class DownloadTask:
    task_id: str
    repo_id: str
    filename: str
    url: str
    dest_path: str
    mmproj_url: str = ""
    mmproj_dest: str = ""
    bytes_downloaded: int = 0
    total_bytes: int = 0
    status: str = "paused"  # "downloading" | "paused" | "completed" | "cancelled" | "error"
    net_mb_s: float = 0.0
    disk_mb_s: float = 0.0
    eta_seconds: int | None = None
    error: str = ""
    auto_installed: bool = False

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DownloadTask:
        valid = {f.name for f in cls.__dataclass_fields__.values()}
        filtered = {k: v for k, v in data.items() if k in valid}
        if not filtered.get("task_id"):
            filtered["task_id"] = str(uuid.uuid4())
        task = cls(**filtered)
        # Active downloads from a prior closed session resume on user trigger.
        if task.status == "downloading":
            task.status = "paused"
            task.net_mb_s = 0.0
            task.disk_mb_s = 0.0
            task.eta_seconds = None
        return task

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DownloadManager:
    """Thread-safe chunked HTTP Range downloader persisted across app restarts."""

    CHUNK_SIZE = 262144  # 256 KB chunks balance smooth telemetry with fast disk throughput.

    def __init__(
        self,
        state_file: Path | None = None,
        on_complete: Callable[[DownloadTask], None] | None = None,
    ) -> None:
        self._state_file = state_file or (config_dir() / "downloads.json")
        self._state_file.parent.mkdir(parents=True, exist_ok=True)
        self._on_complete = on_complete
        self._lock = threading.RLock()
        self._tasks: dict[str, DownloadTask] = {}
        self._pause_flags: dict[str, threading.Event] = {}
        self._cancel_flags: dict[str, threading.Event] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._worker_locks: dict[str, threading.Lock] = {}
        self._load_state()

    def set_on_complete(self, callback: Callable[[DownloadTask], None] | None) -> None:
        self._on_complete = callback

    def _load_state(self) -> None:
        if not self._state_file.is_file():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            for item in raw if isinstance(raw, list) else []:
                task = DownloadTask.from_dict(item)
                part_file = Path(task.dest_path + ".part")
                if task.status != "completed" and part_file.is_file():
                    task.bytes_downloaded = part_file.stat().st_size
                self._tasks[task.task_id] = task
        except Exception:
            self._tasks = {}

    def _save_state_locked(self) -> None:
        payload = [t.to_dict() for t in self._tasks.values()]
        tmp = self._state_file.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        tmp.replace(self._state_file)

    def list_tasks(self) -> list[DownloadTask]:
        with self._lock:
            return [DownloadTask(**t.to_dict()) for t in self._tasks.values()]

    def get_task(self, task_id: str) -> DownloadTask | None:
        with self._lock:
            t = self._tasks.get(task_id)
            return DownloadTask(**t.to_dict()) if t else None

    def start_download(
        self,
        *,
        repo_id: str,
        filename: str,
        url: str,
        dest_path: Path,
        total_bytes: int = 0,
        mmproj_url: str = "",
        mmproj_dest: Path | None = None,
        token: str = "",
    ) -> DownloadTask:
        dest_str = str(dest_path)
        with self._lock:
            for existing in self._tasks.values():
                if existing.dest_path == dest_str and existing.status in ("downloading", "paused", "error"):
                    self.resume(existing.task_id, token=token)
                    return DownloadTask(**existing.to_dict())

            task = DownloadTask(
                task_id=str(uuid.uuid4()),
                repo_id=repo_id,
                filename=Path(filename).name,
                url=url,
                dest_path=dest_str,
                mmproj_url=mmproj_url,
                mmproj_dest=str(mmproj_dest) if mmproj_dest else "",
                total_bytes=max(0, total_bytes),
                status="downloading",
            )
            self._tasks[task.task_id] = task
            self._save_state_locked()
            self._spawn_worker_locked(task.task_id, token=token)
            return DownloadTask(**task.to_dict())

    def pause(self, task_id: str) -> None:
        thread_to_wait: threading.Thread | None = None
        with self._lock:
            ev = self._pause_flags.get(task_id)
            if ev:
                ev.set()
            thread_to_wait = self._threads.get(task_id)
            task = self._tasks.get(task_id)
            if task and task.status == "downloading":
                task.status = "paused"
                task.net_mb_s = 0.0
                task.disk_mb_s = 0.0
                task.eta_seconds = None
                self._save_state_locked()
        if thread_to_wait and thread_to_wait.is_alive() and threading.current_thread() is not thread_to_wait:
            thread_to_wait.join(timeout=2.5)

    def pause_all(self) -> None:
        threads: list[threading.Thread] = []
        with self._lock:
            for tid, task in list(self._tasks.items()):
                if task.status == "downloading":
                    ev = self._pause_flags.get(tid)
                    if ev:
                        ev.set()
                    t = self._threads.get(tid)
                    if t and t.is_alive():
                        threads.append(t)
                    task.status = "paused"
                    task.net_mb_s = 0.0
                    task.disk_mb_s = 0.0
            self._save_state_locked()
        for t in threads:
            if threading.current_thread() is not t:
                t.join(timeout=2.5)

    def resume(self, task_id: str, token: str = "") -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if not task or task.status == "completed":
                return
            t_old = self._threads.get(task_id)
            if t_old and t_old.is_alive():
                return
            task.status = "downloading"
            task.error = ""
            self._save_state_locked()
            self._spawn_worker_locked(task_id, token=token)

    def cancel(self, task_id: str, delete_part: bool = True) -> None:
        dest = ""
        mm_dest = ""
        with self._lock:
            task = self._tasks.get(task_id)
            if not task:
                return
            ev = self._cancel_flags.get(task_id)
            if ev:
                ev.set()
            task.status = "cancelled"
            task.net_mb_s = 0.0
            task.disk_mb_s = 0.0
            task.eta_seconds = None
            dest = task.dest_path
            mm_dest = task.mmproj_dest
            self._save_state_locked()

        t_old = self._threads.get(task_id)
        if t_old and t_old.is_alive() and threading.current_thread() is not t_old:
            t_old.join(timeout=2.0)

        if delete_part:
            for candidate in (Path(dest + ".part"), Path(mm_dest + ".part") if mm_dest else None):
                if candidate and candidate.is_file():
                    try:
                        candidate.unlink()
                    except OSError:
                        pass

    def remove_finished(self, task_id: str) -> None:
        with self._lock:
            task = self._tasks.get(task_id)
            if task and task.status in ("completed", "cancelled", "error"):
                self._tasks.pop(task_id, None)
                self._save_state_locked()

    def _spawn_worker_locked(self, task_id: str, token: str = "") -> None:
        pause_ev = threading.Event()
        cancel_ev = threading.Event()
        self._pause_flags[task_id] = pause_ev
        self._cancel_flags[task_id] = cancel_ev
        thread = threading.Thread(
            target=self._worker,
            args=(task_id, token, pause_ev, cancel_ev),
            daemon=True,
        )
        self._threads[task_id] = thread
        thread.start()

    def _stream_file(
        self,
        *,
        task_id: str,
        url: str,
        dest: Path,
        token: str,
        pause_ev: threading.Event,
        cancel_ev: threading.Event,
        track_main_progress: bool,
    ) -> str:
        """Download or resume one file. Returns 'completed' | 'paused' | 'cancelled'."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = Path(str(dest) + ".part")
        if dest.is_file() and not part_path.is_file() and dest.stat().st_size > 0:
            if track_main_progress:
                with self._lock:
                    t = self._tasks.get(task_id)
                    if t:
                        t.bytes_downloaded = dest.stat().st_size
                        if t.total_bytes == 0:
                            t.total_bytes = t.bytes_downloaded
            return "completed"

        opener = urllib.request.build_opener(_StripAuthRedirectHandler())
        tok = resolve_hf_token(token)

        retries = 0
        max_retries = 3
        while True:
            if cancel_ev.is_set():
                return "cancelled"
            if pause_ev.is_set():
                return "paused"

            existing = part_path.stat().st_size if part_path.is_file() else 0
            headers = {"User-Agent": f"{APP_NAME}/{APP_VERSION}"}
            if tok:
                headers["Authorization"] = f"Bearer {tok}"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(url, headers=headers)
            try:
                with opener.open(req, timeout=20) as resp:
                    status_code = getattr(resp, "status", 200)
                    content_len = int(resp.headers.get("Content-Length") or 0)
                    if status_code == 206:
                        content_range = resp.headers.get("Content-Range", "")
                        range_start = existing
                        if content_range.lower().startswith("bytes "):
                            try:
                                range_start = int(content_range.split(" ", 1)[1].split("-", 1)[0])
                            except ValueError:
                                range_start = existing
                        existing = range_start
                        mode = "r+b" if part_path.is_file() else "wb"
                        total_size = existing + content_len if content_len > 0 else 0
                    else:
                        mode = "wb"
                        existing = 0
                        total_size = content_len

                    if track_main_progress:
                        with self._lock:
                            t = self._tasks.get(task_id)
                            if t:
                                t.bytes_downloaded = existing
                                if total_size > 0:
                                    t.total_bytes = total_size

                    downloaded = existing
                    win_bytes = 0
                    win_net_start = time.monotonic()
                    win_disk_time = 0.0
                    last_save = time.monotonic()

                    with part_path.open(mode) as fh:
                        if status_code == 206 and mode == "r+b":
                            fh.seek(existing)
                            fh.truncate(existing)
                        while True:
                            if cancel_ev.is_set():
                                return "cancelled"
                            if pause_ev.is_set():
                                return "paused"

                            t_read0 = time.monotonic()
                            chunk = resp.read(self.CHUNK_SIZE)
                            t_read1 = time.monotonic()
                            if not chunk:
                                break

                            t_disk0 = time.monotonic()
                            fh.write(chunk)
                            t_disk1 = time.monotonic()

                            retries = 0
                            n = len(chunk)
                            downloaded += n
                            win_bytes += n
                            win_disk_time += max(1e-6, t_disk1 - t_disk0)

                            if track_main_progress:
                                now = t_disk1
                                net_elapsed = max(1e-6, now - win_net_start)
                                if net_elapsed >= 0.35 or win_bytes >= self.CHUNK_SIZE * 4:
                                    net_mb_s = (win_bytes / (1024 * 1024)) / net_elapsed
                                    disk_mb_s = (win_bytes / (1024 * 1024)) / max(1e-5, win_disk_time)
                                    eta: int | None = None
                                    if total_size > downloaded and net_mb_s > 0.01:
                                        eta = int((total_size - downloaded) / (net_mb_s * 1024 * 1024))
                                    with self._lock:
                                        t = self._tasks.get(task_id)
                                        if t:
                                            t.bytes_downloaded = downloaded
                                            if total_size > 0:
                                                t.total_bytes = total_size
                                            t.net_mb_s = round(net_mb_s, 2)
                                            t.disk_mb_s = round(disk_mb_s, 2)
                                            t.eta_seconds = eta
                                            if now - last_save >= 0.8:
                                                self._save_state_locked()
                                                last_save = now
                                    win_bytes = 0
                                    win_net_start = now
                                    win_disk_time = 0.0
                                else:
                                    with self._lock:
                                        t = self._tasks.get(task_id)
                                        if t:
                                            t.bytes_downloaded = downloaded

                if part_path.is_file():
                    part_path.replace(dest)
                if track_main_progress:
                    with self._lock:
                        t = self._tasks.get(task_id)
                        if t:
                            final_size = dest.stat().st_size if dest.is_file() else downloaded
                            t.bytes_downloaded = final_size
                            t.total_bytes = max(t.total_bytes, final_size)
                return "completed"

            except urllib.error.HTTPError as exc:
                if exc.code == 416 and part_path.is_file():
                    part_path.replace(dest)
                    return "completed"
                raise
            except (urllib.error.URLError, socket.timeout, TimeoutError, ConnectionError, OSError) as exc:
                if cancel_ev.is_set():
                    return "cancelled"
                if pause_ev.is_set():
                    return "paused"
                retries += 1
                if retries > max_retries:
                    raise ConnectionError(
                        "Connection interrupted. Progress is saved; click Resume when back online."
                    ) from exc
                time.sleep(min(6.0, retries * 2.0))

    def _worker(
        self,
        task_id: str,
        token: str,
        pause_ev: threading.Event,
        cancel_ev: threading.Event,
    ) -> None:
        with self._lock:
            wlock = self._worker_locks.setdefault(task_id, threading.Lock())
        with wlock:
            task_snapshot = self.get_task(task_id)
            if not task_snapshot:
                return
            try:
                outcome = self._stream_file(
                    task_id=task_id,
                    url=task_snapshot.url,
                    dest=Path(task_snapshot.dest_path),
                    token=token,
                    pause_ev=pause_ev,
                    cancel_ev=cancel_ev,
                    track_main_progress=True,
                )
                if outcome == "completed" and task_snapshot.mmproj_url and task_snapshot.mmproj_dest:
                    outcome = self._stream_file(
                        task_id=task_id,
                        url=task_snapshot.mmproj_url,
                        dest=Path(task_snapshot.mmproj_dest),
                        token=token,
                        pause_ev=pause_ev,
                        cancel_ev=cancel_ev,
                        track_main_progress=False,
                    )

                completed_task: DownloadTask | None = None
                with self._lock:
                    t = self._tasks.get(task_id)
                    if t:
                        t.status = outcome
                        t.net_mb_s = 0.0
                        t.disk_mb_s = 0.0
                        t.eta_seconds = 0 if outcome == "completed" else None
                        self._save_state_locked()
                        if outcome == "completed":
                            completed_task = DownloadTask(**t.to_dict())

                if completed_task and self._on_complete:
                    try:
                        self._on_complete(completed_task)
                    except Exception:
                        pass
            except Exception as exc:
                with self._lock:
                    t = self._tasks.get(task_id)
                    if t:
                        t.status = "paused" if isinstance(exc, ConnectionError) else "error"
                        t.error = str(exc)
                        t.net_mb_s = 0.0
                        t.disk_mb_s = 0.0
                        t.eta_seconds = None
                        self._save_state_locked()
