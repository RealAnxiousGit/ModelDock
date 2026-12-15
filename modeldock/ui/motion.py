"""Native Win32 DWM chrome, smooth alpha fade transitions, and animated popup menus."""

from __future__ import annotations

import ctypes
import time
import tkinter as tk
from dataclasses import dataclass
from typing import Callable

from .theme import current_palette
from ..win32 import apply_window_app_id

SPI_GETCLIENTAREAANIMATION = 0x1042
DWMWA_TRANSITIONS_FORCEDISABLED = 3
DWMWA_USE_IMMERSIVE_DARK_MODE_OLD = 19
DWMWA_USE_IMMERSIVE_DARK_MODE = 20
DWMWA_WINDOW_CORNER_PREFERENCE = 33
DWMWCP_ROUND = 2
DWMWCP_ROUNDSMALL = 3


def animations_enabled() -> bool:
    """Respect the Windows system 'Animation effects' accessibility setting."""
    try:
        flag = ctypes.c_int(1)
        ok = ctypes.windll.user32.SystemParametersInfoW(
            SPI_GETCLIENTAREAANIMATION, 0, ctypes.byref(flag), 0
        )
        return bool(flag.value) if ok else True
    except Exception:
        return True


def _root_hwnd(win: tk.Misc) -> int:
    try:
        hwnd = int(win.winfo_id())
        parent = ctypes.windll.user32.GetParent(hwnd)
        return int(parent) if parent else hwnd
    except Exception:
        return 0


def apply_win11_chrome(win: tk.Misc, small_corners: bool = False, dark: bool | None = None) -> None:
    """Enable native Windows 11 DWM rounded corners, dark/light title bar, and transitions."""
    try:
        win.update_idletasks()
        hwnd = _root_hwnd(win)
        if not hwnd:
            return
        dwmapi = ctypes.windll.dwmapi
        disabled = ctypes.c_int(0)
        dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_TRANSITIONS_FORCEDISABLED, ctypes.byref(disabled), ctypes.sizeof(disabled)
        )
        corner = ctypes.c_int(DWMWCP_ROUNDSMALL if small_corners else DWMWCP_ROUND)
        dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_WINDOW_CORNER_PREFERENCE, ctypes.byref(corner), ctypes.sizeof(corner)
        )
        is_dark = current_palette().is_dark if dark is None else bool(dark)
        dark_val = ctypes.c_int(1 if is_dark else 0)
        hr = dwmapi.DwmSetWindowAttribute(
            hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
        )
        if hr != 0:
            dwmapi.DwmSetWindowAttribute(
                hwnd, DWMWA_USE_IMMERSIVE_DARK_MODE_OLD, ctypes.byref(dark_val), ctypes.sizeof(dark_val)
            )
        if not small_corners:
            apply_window_app_id(hwnd)
    except Exception:
        pass


def _ease_out_cubic(t: float) -> float:
    inv = 1.0 - max(0.0, min(1.0, t))
    return 1.0 - inv * inv * inv


def fade_in_window(win: tk.Misc, duration_ms: int = 165, target_alpha: float = 1.0) -> None:
    """Smoothly fade a window or dialog from transparent to opaque."""
    if not animations_enabled() or duration_ms <= 0:
        try:
            win.attributes("-alpha", target_alpha)
        except Exception:
            pass
        return

    try:
        win.attributes("-alpha", 0.0)
    except Exception:
        return

    start = time.monotonic()
    dur_s = duration_ms / 1000.0

    def step() -> None:
        if not win.winfo_exists():
            return
        if getattr(win, "_fading_out", False):
            return
        elapsed = time.monotonic() - start
        progress = min(1.0, elapsed / dur_s)
        alpha = target_alpha * _ease_out_cubic(progress)
        try:
            win.attributes("-alpha", round(alpha, 3))
        except Exception:
            return
        if progress < 1.0:
            win.after(16, step)

    win.after(12, step)


def fade_out_and_destroy(
    win: tk.Misc,
    duration_ms: int = 105,
    on_done: Callable[[], None] | None = None,
) -> None:
    """Smoothly fade a window out before destroying it."""
    if getattr(win, "_fading_out", False):
        return
    setattr(win, "_fading_out", True)

    def finish() -> None:
        if on_done:
            try:
                on_done()
            except Exception:
                pass
        if win.winfo_exists():
            try:
                win.destroy()
            except Exception:
                pass

    if not animations_enabled() or duration_ms <= 0:
        finish()
        return

    try:
        start_alpha = float(win.attributes("-alpha"))
    except Exception:
        finish()
        return

    start = time.monotonic()
    dur_s = duration_ms / 1000.0

    def step() -> None:
        if not win.winfo_exists():
            return
        elapsed = time.monotonic() - start
        progress = min(1.0, elapsed / dur_s)
        alpha = start_alpha * (1.0 - _ease_out_cubic(progress))
        try:
            win.attributes("-alpha", max(0.0, round(alpha, 3)))
        except Exception:
            finish()
            return
        if progress < 1.0:
            win.after(16, step)
        else:
            finish()

    step()


@dataclass
class MenuItem:
    label: str = ""
    command: Callable[[], None] | None = None
    separator: bool = False
    enabled: bool = True


class FadePopupMenu:
    """Native-styled Win32/Win11 dropdown & context menu with smooth alpha fade transitions."""

    def __init__(
        self,
        parent: tk.Misc,
        items: list[MenuItem],
        on_close: Callable[[], None] | None = None,
        on_switch: Callable[[int], None] | None = None,
    ) -> None:
        self._parent = parent
        self._items = items
        self._on_close = on_close
        self._on_switch = on_switch
        self._win: tk.Toplevel | None = None
        self._rows: list[tuple[int, tk.Frame, tk.Label]] = []
        self._active_idx: int = -1
        self._root_bind_id: str | None = None
        self._closed = False
        p = current_palette()
        self.BG = p.surface
        self.BORDER = p.border
        self.TEXT = p.fg
        self.TEXT_DISABLED = p.fg_disabled
        self.HOVER_BG = p.hover_bg
        self.HOVER_BORDER = p.hover_border
        self.SEP_COLOR = p.sep

    def show(self, x: int, y: int) -> None:
        win = tk.Toplevel(self._parent)
        self._win = win
        win.withdraw()
        win.overrideredirect(True)
        win.attributes("-topmost", True)
        win.configure(bg=self.BORDER, padx=1, pady=1)

        inner = tk.Frame(win, bg=self.BG, padx=3, pady=4)
        inner.pack(fill="both", expand=True)

        for idx, item in enumerate(self._items):
            if item.separator:
                sep = tk.Frame(inner, bg=self.SEP_COLOR, height=1)
                sep.pack(fill="x", padx=8, pady=4)
                continue

            row = tk.Frame(inner, bg=self.BG, highlightthickness=1, highlightbackground=self.BG)
            row.pack(fill="x", pady=1)
            fg = self.TEXT if item.enabled else self.TEXT_DISABLED
            lbl = tk.Label(
                row,
                text=item.label,
                bg=self.BG,
                fg=fg,
                font=("Segoe UI", 9),
                anchor="w",
                padx=12,
                pady=4,
            )
            lbl.pack(fill="x")

            if item.enabled:
                row_pos = len(self._rows)
                self._rows.append((idx, row, lbl))
                for widget in (row, lbl):
                    widget.configure(cursor="hand2")
                    widget.bind("<Enter>", lambda _e, p=row_pos: self._highlight(p))
                    widget.bind("<Leave>", lambda _e, p=row_pos: self._unhighlight(p))
                    widget.bind("<ButtonRelease-1>", lambda _e, it=item: self._invoke(it))

        win.update_idletasks()
        w = max(176, win.winfo_reqwidth())
        h = win.winfo_reqheight()
        sw = win.winfo_screenwidth()
        sh = win.winfo_screenheight()
        px = min(x, max(0, sw - w - 6))
        py = min(y, max(0, sh - h - 6))
        win.geometry(f"{w}x{h}+{px}+{py}")

        apply_win11_chrome(win, small_corners=True)
        try:
            win.attributes("-alpha", 0.0)
        except Exception:
            pass
        win.deiconify()
        win.focus_set()

        win.bind("<Escape>", lambda _e: self.close())
        win.bind("<FocusOut>", self._on_focus_out)
        win.bind("<Up>", lambda _e: self._move(-1))
        win.bind("<Down>", lambda _e: self._move(1))
        win.bind("<Return>", lambda _e: self._activate_current())
        win.bind("<space>", lambda _e: self._activate_current())
        win.bind("<Left>", lambda _e: self._switch(-1))
        win.bind("<Right>", lambda _e: self._switch(1))

        top = self._parent.winfo_toplevel()
        self._root_bind_id = top.bind("<Button-1>", self._on_outside_click, add="+")
        fade_in_window(win, duration_ms=120)

    def _highlight(self, pos: int) -> None:
        for i, (_idx, row, lbl) in enumerate(self._rows):
            if i == pos:
                row.configure(bg=self.HOVER_BG, highlightbackground=self.HOVER_BORDER)
                lbl.configure(bg=self.HOVER_BG)
            else:
                row.configure(bg=self.BG, highlightbackground=self.BG)
                lbl.configure(bg=self.BG)
        self._active_idx = pos

    def _unhighlight(self, pos: int) -> None:
        if 0 <= pos < len(self._rows):
            _idx, row, lbl = self._rows[pos]
            row.configure(bg=self.BG, highlightbackground=self.BG)
            lbl.configure(bg=self.BG)
            if self._active_idx == pos:
                self._active_idx = -1

    def _move(self, delta: int) -> None:
        if not self._rows:
            return
        nxt = 0 if self._active_idx < 0 else (self._active_idx + delta) % len(self._rows)
        self._highlight(nxt)

    def _activate_current(self) -> None:
        if 0 <= self._active_idx < len(self._rows):
            item_idx = self._rows[self._active_idx][0]
            self._invoke(self._items[item_idx])

    def _switch(self, delta: int) -> None:
        if self._on_switch:
            self.close(immediate=True)
            self._on_switch(delta)

    def _invoke(self, item: MenuItem) -> None:
        self.close(immediate=True)
        if item.command:
            self._parent.after(10, item.command)

    def _on_focus_out(self, _event: tk.Event) -> None:
        if self._win and self._win.winfo_exists():
            self._win.after(20, self._check_focus)

    def _check_focus(self) -> None:
        if self._closed or not self._win or not self._win.winfo_exists():
            return
        focused = self._win.focus_get()
        if focused is None or focused.winfo_toplevel() != self._win:
            self.close()

    def _on_outside_click(self, event: tk.Event) -> None:
        if self._closed or not self._win or not self._win.winfo_exists():
            return
        wx, wy = self._win.winfo_rootx(), self._win.winfo_rooty()
        ww, wh = self._win.winfo_width(), self._win.winfo_height()
        if not (wx <= event.x_root <= wx + ww and wy <= event.y_root <= wy + wh):
            self.close()

    def close(self, immediate: bool = False) -> None:
        if self._closed:
            return
        self._closed = True
        if self._root_bind_id:
            try:
                self._parent.winfo_toplevel().unbind("<Button-1>", self._root_bind_id)
            except Exception:
                pass
            self._root_bind_id = None
        cb = self._on_close
        self._on_close = None
        if self._win and self._win.winfo_exists():
            if immediate:
                self._win.destroy()
                if cb:
                    cb()
            else:
                fade_out_and_destroy(self._win, duration_ms=85, on_done=cb)
        elif cb:
            cb()


class FadeMenuBar(tk.Frame):
    """Native-look Win32 top menu bar whose dropdowns smoothly fade in and out."""

    def __init__(self, parent: tk.Misc) -> None:
        p = current_palette()
        self.BAR_BG = p.surface
        self.BORDER = p.sep
        self.TEXT = p.fg
        self.HOVER_BG = p.hover_bg
        self.ACTIVE_BG = p.active_bg
        super().__init__(parent, bg=self.BAR_BG, height=26)
        self._entries: list[tuple[str, Callable[[], list[MenuItem]], tk.Label]] = []
        self._active_popup: FadePopupMenu | None = None
        self._active_index: int | None = None
        self._sep = tk.Frame(self, bg=self.BORDER, height=1)
        self._sep.pack(side="bottom", fill="x")
        self._row = tk.Frame(self, bg=self.BAR_BG)
        self._row.pack(side="top", fill="x", padx=2)

    def add_menu(self, label: str, items_provider: Callable[[], list[MenuItem]]) -> None:
        idx = len(self._entries)
        btn = tk.Label(
            self._row,
            text=label,
            bg=self.BAR_BG,
            fg=self.TEXT,
            font=("Segoe UI", 9),
            padx=9,
            pady=3,
            cursor="hand2",
        )
        btn.pack(side="left")
        btn.bind("<Enter>", lambda _e, i=idx: self._on_hover(i))
        btn.bind("<Leave>", lambda _e, i=idx: self._on_leave(i))
        btn.bind("<Button-1>", lambda _e, i=idx: self._on_click(i))
        self._entries.append((label, items_provider, btn))

    def _on_hover(self, idx: int) -> None:
        if self._active_index is not None and self._active_index != idx:
            self.open_menu(idx)
        elif self._active_index is None:
            self._entries[idx][2].configure(bg=self.HOVER_BG)

    def _on_leave(self, idx: int) -> None:
        if self._active_index != idx:
            self._entries[idx][2].configure(bg=self.BAR_BG)

    def _on_click(self, idx: int) -> str:
        if self._active_index == idx:
            self.close_active()
        else:
            self.open_menu(idx)
        return "break"

    def open_menu(self, idx: int) -> None:
        self.close_active(immediate=True)
        if not (0 <= idx < len(self._entries)):
            return
        _label, provider, btn = self._entries[idx]
        self._active_index = idx
        btn.configure(bg=self.ACTIVE_BG)
        x = btn.winfo_rootx()
        y = btn.winfo_rooty() + btn.winfo_height()

        def on_closed() -> None:
            if self._active_index == idx:
                self._active_index = None
                self._active_popup = None
                if btn.winfo_exists():
                    btn.configure(bg=self.BAR_BG)

        def on_switch(delta: int) -> None:
            nxt = (idx + delta) % len(self._entries)
            self.open_menu(nxt)

        popup = FadePopupMenu(self, provider(), on_close=on_closed, on_switch=on_switch)
        self._active_popup = popup
        popup.show(x, y)

    def close_active(self, immediate: bool = False) -> None:
        if self._active_popup is not None:
            popup = self._active_popup
            self._active_popup = None
            popup.close(immediate=immediate)
        if self._active_index is not None:
            idx = self._active_index
            self._active_index = None
            if 0 <= idx < len(self._entries) and self._entries[idx][2].winfo_exists():
                self._entries[idx][2].configure(bg=self.BAR_BG)
