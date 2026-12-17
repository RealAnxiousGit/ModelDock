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
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

from . import APP_NAME, APP_VERSION
from .config import config_dir
from .hf_api import _StripAuthRedirectHandler, _is_hf_official_host, resolve_hf_token


@dataclass
class DownloadTask:
    task_id: str
    repo_id: str
    filename: str
    url: str
    dest_path: str
    fallback_url: str = ""
    mmproj_url: str = ""
    mmproj_dest: str = ""
    mmproj_fallback_url: str = ""
    extra_files: list[dict[str, Any]] = field(default_factory=list)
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
    MIN_BW_GRACE_SECONDS = 10.0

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
        self._min_bw_mb_s: float = 0.0
        self._max_bw_mb_s: float = 0.0
        self._load_state()

    def set_bandwidth_limits(self, min_mb_s: float = 0.0, max_mb_s: float = 0.0) -> None:
        with self._lock:
            self._min_bw_mb_s = max(0.0, float(min_mb_s or 0.0))
            self._max_bw_mb_s = max(0.0, float(max_mb_s or 0.0))

    def set_on_complete(self, callback: Callable[[DownloadTask], None] | None) -> None:
        self._on_complete = callback

    def _load_state(self) -> None:
        if not self._state_file.is_file():
            return
        try:
            raw = json.loads(self._state_file.read_text(encoding="utf-8"))
            for item in raw if isinstance(raw, list) else []:
                task = DownloadTask.from_dict(item)
                if task.status != "completed":
                    total_so_far = 0
                    file_paths = [task.dest_path] + [
                        str(e.get("dest_path") or "")
                        for e in task.extra_files
                        if isinstance(e, dict) and e.get("dest_path")
                    ]
                    for fp in file_paths:
                        p = Path(fp)
                        part = Path(fp + ".part")
                        if part.is_file():
                            total_so_far += part.stat().st_size
                        elif p.is_file():
                            total_so_far += p.stat().st_size
                    if total_so_far > 0:
                        task.bytes_downloaded = total_so_far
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
        fallback_url: str = "",
        mmproj_url: str = "",
        mmproj_dest: Path | None = None,
        mmproj_fallback_url: str = "",
        extra_files: list[dict[str, Any]] | None = None,
        token: str = "",
    ) -> DownloadTask:
        dest_str = str(dest_path)
        with self._lock:
            stale_ids = [
                tid
                for tid, existing in self._tasks.items()
                if existing.dest_path == dest_str and existing.status == "cancelled"
            ]
            for tid in stale_ids:
                self._tasks.pop(tid, None)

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
                fallback_url=fallback_url,
                mmproj_url=mmproj_url,
                mmproj_dest=str(mmproj_dest) if mmproj_dest else "",
                mmproj_fallback_url=mmproj_fallback_url,
                extra_files=list(extra_files or []),
                total_bytes=max(0, total_bytes),
                status="downloading",
            )
            self._tasks[task.task_id] = task
            self._save_state_locked()
            self._spawn_worker_locked(task.task_id, token=token)
            return DownloadTask(**task.to_dict())

    def pause(self, task_id: str, wait: bool = True) -> None:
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
        if wait and thread_to_wait and thread_to_wait.is_alive() and threading.current_thread() is not thread_to_wait:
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
            old_pause = self._pause_flags.get(task_id)
            if t_old and t_old.is_alive() and not (old_pause and old_pause.is_set()):
                return
            task.status = "downloading"
            task.error = ""
            self._save_state_locked()
            self._spawn_worker_locked(task_id, token=token)

    def cancel(self, task_id: str, delete_part: bool = True, wait: bool = True) -> None:
        part_candidates: list[Path] = []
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
            part_candidates.append(Path(task.dest_path + ".part"))
            if task.mmproj_dest:
                part_candidates.append(Path(task.mmproj_dest + ".part"))
            for extra in task.extra_files:
                if isinstance(extra, dict) and extra.get("dest_path"):
                    part_candidates.append(Path(str(extra["dest_path"]) + ".part"))
            self._save_state_locked()

        t_old = self._threads.get(task_id)
        if not wait:
            if delete_part:
                def _cleanup() -> None:
                    if t_old and t_old.is_alive():
                        t_old.join(timeout=2.0)
                    for candidate in part_candidates:
                        if candidate.is_file():
                            try:
                                candidate.unlink()
                            except OSError:
                                pass

                threading.Thread(target=_cleanup, daemon=True).start()
            return

        if t_old and t_old.is_alive() and threading.current_thread() is not t_old:
            t_old.join(timeout=2.0)

        if delete_part:
            for candidate in part_candidates:
                if candidate.is_file():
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
        fallback_url: str = "",
        expected_total: int = 0,
        progress_offset: int = 0,
        overall_total: int = 0,
    ) -> str:
        """Download or resume one file. Returns 'completed' | 'paused' | 'cancelled'."""
        dest.parent.mkdir(parents=True, exist_ok=True)
        part_path = Path(str(dest) + ".part")
        if dest.is_file() and not part_path.is_file() and dest.stat().st_size > 0:
            actual = dest.stat().st_size
            if expected_total <= 0 or actual == expected_total:
                if track_main_progress:
                    eff_done = progress_offset + actual
                    eff_total = overall_total if overall_total > 0 else eff_done
                    with self._lock:
                        t = self._tasks.get(task_id)
                        if t:
                            t.bytes_downloaded = eff_done
                            t.total_bytes = max(t.total_bytes, eff_total)
                return "completed"

        opener = urllib.request.build_opener(_StripAuthRedirectHandler())
        tok = resolve_hf_token(token)
        active_url = url

        retries = 0
        max_retries = 3
        slow_reconnects = 0
        max_slow_reconnects = 3
        stale_416_retried = False
        while True:
            if cancel_ev.is_set():
                return "cancelled"
            if pause_ev.is_set():
                return "paused"

            existing = part_path.stat().st_size if part_path.is_file() else 0
            headers = {"User-Agent": f"{APP_NAME}/{APP_VERSION}"}
            if tok and _is_hf_official_host(active_url):
                headers["Authorization"] = f"Bearer {tok}"
            if existing > 0:
                headers["Range"] = f"bytes={existing}-"

            req = urllib.request.Request(active_url, headers=headers)
            slow_reconnect = False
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
                        eff_total = overall_total if overall_total > 0 else (progress_offset + total_size)
                        with self._lock:
                            t = self._tasks.get(task_id)
                            if t:
                                t.bytes_downloaded = progress_offset + existing
                                if eff_total > 0:
                                    t.total_bytes = max(t.total_bytes, eff_total)
                                expected_total = max(expected_total, total_size)

                    downloaded = existing
                    win_bytes = 0
                    win_net_start = time.monotonic()
                    win_disk_time = 0.0
                    last_save = time.monotonic()
                    throttle_bytes = 0
                    throttle_start = time.monotonic()
                    below_min_since: float | None = None

                    with part_path.open(mode) as fh:
                        if status_code == 206 and mode == "r+b":
                            fh.seek(existing)
                            fh.truncate(existing)
                        while True:
                            if cancel_ev.is_set():
                                return "cancelled"
                            if pause_ev.is_set():
                                return "paused"

                            with self._lock:
                                min_bw = self._min_bw_mb_s
                                max_bw = self._max_bw_mb_s

                            read_size = self.CHUNK_SIZE
                            if max_bw > 0:
                                read_size = min(self.CHUNK_SIZE, max(8192, int(max_bw * 1024 * 1024 / 6)))

                            chunk = resp.read(read_size)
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

                            if max_bw > 0:
                                throttle_bytes += n
                                cap_bps = max_bw * 1024 * 1024
                                needed = throttle_bytes / cap_bps
                                elapsed_t = time.monotonic() - throttle_start
                                if needed > elapsed_t:
                                    remain = needed - elapsed_t
                                    while remain > 0:
                                        if cancel_ev.is_set():
                                            return "cancelled"
                                        if pause_ev.is_set():
                                            return "paused"
                                        step_s = min(0.05, remain)
                                        time.sleep(step_s)
                                        remain -= step_s
                                if elapsed_t >= 2.0:
                                    throttle_bytes = 0
                                    throttle_start = time.monotonic()
                            else:
                                throttle_bytes = 0
                                throttle_start = time.monotonic()

                            if track_main_progress:
                                eff_done = progress_offset + downloaded
                                eff_total = overall_total if overall_total > 0 else (progress_offset + total_size)
                                now = time.monotonic()
                                net_elapsed = max(1e-6, now - win_net_start)
                                if net_elapsed >= 0.35 or win_bytes >= read_size * 4:
                                    net_mb_s = (win_bytes / (1024 * 1024)) / net_elapsed
                                    disk_mb_s = (win_bytes / (1024 * 1024)) / max(1e-5, win_disk_time)
                                    eta: int | None = None
                                    if eff_total > eff_done and net_mb_s > 0.01:
                                        eta = int((eff_total - eff_done) / (net_mb_s * 1024 * 1024))
                                    with self._lock:
                                        t = self._tasks.get(task_id)
                                        if t:
                                            t.bytes_downloaded = eff_done
                                            if eff_total > 0:
                                                t.total_bytes = max(t.total_bytes, eff_total)
                                            t.net_mb_s = round(net_mb_s, 2)
                                            t.disk_mb_s = round(disk_mb_s, 2)
                                            t.eta_seconds = eta
                                            if now - last_save >= 0.8:
                                                self._save_state_locked()
                                                last_save = now
                                    win_bytes = 0
                                    win_net_start = now
                                    win_disk_time = 0.0

                                    bw_check_active = min_bw > 0 and (max_bw <= 0 or min_bw <= max_bw)
                                    if bw_check_active and net_mb_s < min_bw:
                                        if below_min_since is None:
                                            below_min_since = now
                                        elif (now - below_min_since) >= self.MIN_BW_GRACE_SECONDS and slow_reconnects < max_slow_reconnects:
                                            slow_reconnects += 1
                                            below_min_since = None
                                            if fallback_url and active_url != fallback_url:
                                                active_url = fallback_url
                                            slow_reconnect = True
                                            with self._lock:
                                                self._save_state_locked()
                                            break
                                    else:
                                        below_min_since = None
                                else:
                                    with self._lock:
                                        t = self._tasks.get(task_id)
                                        if t:
                                            t.bytes_downloaded = eff_done

                if slow_reconnect:
                    continue

                if part_path.is_file():
                    part_path.replace(dest)
                if track_main_progress:
                    with self._lock:
                        t = self._tasks.get(task_id)
                        if t:
                            final_size = dest.stat().st_size if dest.is_file() else downloaded
                            eff_done = progress_offset + final_size
                            t.bytes_downloaded = eff_done
                            t.total_bytes = max(t.total_bytes, overall_total or eff_done)
                return "completed"

            except urllib.error.HTTPError as exc:
                if exc.code == 416 and part_path.is_file():
                    part_size = part_path.stat().st_size
                    if expected_total > 0 and part_size == expected_total:
                        try:
                            exc.close()
                        except Exception:
                            pass
                        part_path.replace(dest)
                        if track_main_progress:
                            with self._lock:
                                t = self._tasks.get(task_id)
                                if t:
                                    eff_done = progress_offset + part_size
                                    t.bytes_downloaded = eff_done
                                    t.total_bytes = max(t.total_bytes, overall_total or eff_done)
                        return "completed"
                    if not stale_416_retried:
                        stale_416_retried = True
                        try:
                            exc.close()
                        except Exception:
                            pass
                        try:
                            part_path.unlink()
                        except OSError:
                            pass
                        continue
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
                extra_list = [e for e in task_snapshot.extra_files if isinstance(e, dict) and e.get("url") and e.get("dest_path")]
                all_extra_sized = bool(extra_list) and all(int(e.get("total_bytes") or 0) > 0 for e in extra_list)
                if not extra_list:
                    primary_expected = task_snapshot.total_bytes
                elif all_extra_sized:
                    extra_sum = sum(int(e.get("total_bytes") or 0) for e in extra_list)
                    primary_expected = max(0, task_snapshot.total_bytes - extra_sum)
                else:
                    primary_expected = 0

                main_files: list[tuple[str, str, Path, int]] = [
                    (task_snapshot.url, task_snapshot.fallback_url, Path(task_snapshot.dest_path), primary_expected)
                ]
                for extra in extra_list:
                    main_files.append((
                        str(extra["url"]),
                        str(extra.get("fallback_url") or ""),
                        Path(str(extra["dest_path"])),
                        int(extra.get("total_bytes") or 0),
                    ))

                completed_bytes = 0
                overall_total = task_snapshot.total_bytes if all_extra_sized or not extra_list else 0
                outcome = "completed"
                for f_url, f_fallback, f_dest, f_expected in main_files:
                    outcome = self._stream_file(
                        task_id=task_id,
                        url=f_url,
                        dest=f_dest,
                        token=token,
                        pause_ev=pause_ev,
                        cancel_ev=cancel_ev,
                        track_main_progress=True,
                        fallback_url=f_fallback,
                        expected_total=f_expected,
                        progress_offset=completed_bytes,
                        overall_total=overall_total,
                    )
                    if outcome != "completed":
                        break
                    completed_bytes += f_dest.stat().st_size if f_dest.is_file() else f_expected

                if outcome == "completed" and task_snapshot.mmproj_url and task_snapshot.mmproj_dest:
                    outcome = self._stream_file(
                        task_id=task_id,
                        url=task_snapshot.mmproj_url,
                        dest=Path(task_snapshot.mmproj_dest),
                        token=token,
                        pause_ev=pause_ev,
                        cancel_ev=cancel_ev,
                        track_main_progress=False,
                        fallback_url=task_snapshot.mmproj_fallback_url,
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
