"""Native Win32 system tray icon built directly on Shell_NotifyIconW."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import queue
import threading
from pathlib import Path
from typing import Callable

from . import APP_NAME
from .i18n import tr

WM_DESTROY = 0x0002
WM_CLOSE = 0x0010
WM_NULL = 0x0000
WM_TIMER = 0x0113
WM_CONTEXTMENU = 0x007B
WM_LBUTTONUP = 0x0202
WM_LBUTTONDBLCLK = 0x0203
WM_RBUTTONUP = 0x0205
WM_USER = 0x0400
WM_APP = 0x8000

CALLBACK_MSG = WM_APP + 1
SHOW_EXISTING_MSG = WM_APP + 2
RETRY_TIMER = 1
ICON_ID = 1

NIN_SELECT = WM_USER + 0
NIN_KEYSELECT = WM_USER + 1
NIN_BALLOONUSERCLICK = WM_USER + 5

NIM_ADD = 0x00000000
NIM_MODIFY = 0x00000001
NIM_DELETE = 0x00000002
NIM_SETVERSION = 0x00000004
NOTIFYICON_VERSION_4 = 4

NIF_MESSAGE = 0x00000001
NIF_ICON = 0x00000002
NIF_TIP = 0x00000004
NIF_INFO = 0x00000010
NIF_SHOWTIP = 0x00000080

NIIF_INFO = 0x00000001
NIIF_WARNING = 0x00000002
NIIF_ERROR = 0x00000003
NIIF_RESPECT_QUIET_TIME = 0x00000080

IMAGE_ICON = 1
LR_LOADFROMFILE = 0x00000010
SM_CXSMICON = 49
SM_CYSMICON = 50

MF_STRING = 0x00000000
MF_SEPARATOR = 0x00000800
MIIM_FTYPE = 0x00000100
MIIM_STRING = 0x00000040
MIIM_ID = 0x00000002
MFT_SEPARATOR = 0x00000800

TPM_LEFTALIGN = 0x0000
TPM_BOTTOMALIGN = 0x0020
TPM_RIGHTBUTTON = 0x0002
TPM_RETURNCMD = 0x0100

WS_OVERLAPPED = 0x00000000

TRAY_WINDOW_CLASS = "ModelDockNativeTrayClass"
TRAY_WINDOW_TITLE = "ModelDock Tray"

CMD_OPEN = 1
CMD_TOGGLE_SERVER = 2
CMD_OPEN_WEBUI = 3
CMD_DOWNLOAD_MODELS = 4
CMD_CHECK_UPDATES = 5
CMD_PREFERENCES = 6
CMD_ABOUT = 7
CMD_EXIT = 8

COMMAND_NAMES: dict[int, str] = {
    CMD_OPEN: "open",
    CMD_TOGGLE_SERVER: "toggle_server",
    CMD_OPEN_WEBUI: "open_webui",
    CMD_DOWNLOAD_MODELS: "download_models",
    CMD_CHECK_UPDATES: "check_updates",
    CMD_PREFERENCES: "preferences",
    CMD_ABOUT: "about",
    CMD_EXIT: "exit",
}

LRESULT = ctypes.c_ssize_t
WNDPROC = ctypes.WINFUNCTYPE(LRESULT, wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM)


class WNDCLASSW(ctypes.Structure):
    _fields_ = [
        ("style", wt.UINT),
        ("lpfnWndProc", WNDPROC),
        ("cbClsExtra", ctypes.c_int),
        ("cbWndExtra", ctypes.c_int),
        ("hInstance", wt.HINSTANCE),
        ("hIcon", wt.HICON),
        ("hCursor", wt.HANDLE),
        ("hbrBackground", wt.HBRUSH),
        ("lpszMenuName", wt.LPCWSTR),
        ("lpszClassName", wt.LPCWSTR),
    ]


class GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _DUMMYUNION(ctypes.Union):
    _fields_ = [("uTimeout", wt.UINT), ("uVersion", wt.UINT)]


class NOTIFYICONDATAW(ctypes.Structure):
    _anonymous_ = ("u",)
    _fields_ = [
        ("cbSize", wt.DWORD),
        ("hWnd", wt.HWND),
        ("uID", wt.UINT),
        ("uFlags", wt.UINT),
        ("uCallbackMessage", wt.UINT),
        ("hIcon", wt.HICON),
        ("szTip", wt.WCHAR * 128),
        ("dwState", wt.DWORD),
        ("dwStateMask", wt.DWORD),
        ("szInfo", wt.WCHAR * 256),
        ("u", _DUMMYUNION),
        ("szInfoTitle", wt.WCHAR * 64),
        ("dwInfoFlags", wt.DWORD),
        ("guidItem", GUID),
        ("hBalloonIcon", wt.HICON),
    ]


class MENUITEMINFOW(ctypes.Structure):
    _fields_ = [
        ("cbSize", wt.UINT),
        ("fMask", wt.UINT),
        ("fType", wt.UINT),
        ("fState", wt.UINT),
        ("wID", wt.UINT),
        ("hSubMenu", wt.HMENU),
        ("hbmpChecked", wt.HBITMAP),
        ("hbmpUnchecked", wt.HBITMAP),
        ("dwItemData", ctypes.c_size_t),
        ("dwTypeData", wt.LPWSTR),
        ("cch", wt.UINT),
        ("hbmpItem", wt.HBITMAP),
    ]


_user32 = ctypes.windll.user32
_kernel32 = ctypes.windll.kernel32
_shell32 = ctypes.windll.shell32

_user32.DefWindowProcW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
_user32.DefWindowProcW.restype = LRESULT
_user32.RegisterClassW.argtypes = [ctypes.POINTER(WNDCLASSW)]
_user32.RegisterClassW.restype = wt.ATOM
_user32.CreateWindowExW.argtypes = [
    wt.DWORD, wt.LPCWSTR, wt.LPCWSTR, wt.DWORD,
    ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
    wt.HWND, wt.HMENU, wt.HINSTANCE, wt.LPVOID,
]
_user32.CreateWindowExW.restype = wt.HWND
_user32.RegisterWindowMessageW.argtypes = [wt.LPCWSTR]
_user32.RegisterWindowMessageW.restype = wt.UINT
_user32.LoadImageW.argtypes = [wt.HINSTANCE, wt.LPCWSTR, wt.UINT, ctypes.c_int, ctypes.c_int, wt.UINT]
_user32.LoadImageW.restype = wt.HANDLE
_user32.LoadIconW.argtypes = [wt.HINSTANCE, wt.LPCWSTR]
_user32.LoadIconW.restype = wt.HICON
_user32.CreatePopupMenu.restype = wt.HMENU
_user32.AppendMenuW.argtypes = [wt.HMENU, wt.UINT, ctypes.c_size_t, wt.LPCWSTR]
_user32.AppendMenuW.restype = wt.BOOL
_user32.SetMenuDefaultItem.argtypes = [wt.HMENU, wt.UINT, wt.UINT]
_user32.SetMenuDefaultItem.restype = wt.BOOL
_user32.GetCursorPos.argtypes = [ctypes.POINTER(wt.POINT)]
_user32.GetCursorPos.restype = wt.BOOL
_user32.SetForegroundWindow.argtypes = [wt.HWND]
_user32.SetForegroundWindow.restype = wt.BOOL
_user32.TrackPopupMenu.argtypes = [
    wt.HMENU, wt.UINT, ctypes.c_int, ctypes.c_int, ctypes.c_int, wt.HWND, wt.LPVOID
]
_user32.TrackPopupMenu.restype = wt.BOOL
_user32.DestroyMenu.argtypes = [wt.HMENU]
_user32.DestroyMenu.restype = wt.BOOL
_user32.DestroyIcon.argtypes = [wt.HICON]
_user32.DestroyIcon.restype = wt.BOOL
_user32.DestroyWindow.argtypes = [wt.HWND]
_user32.DestroyWindow.restype = wt.BOOL
_user32.PostMessageW.argtypes = [wt.HWND, wt.UINT, wt.WPARAM, wt.LPARAM]
_user32.PostMessageW.restype = wt.BOOL
_user32.PostQuitMessage.argtypes = [ctypes.c_int]
_user32.FindWindowW.argtypes = [wt.LPCWSTR, wt.LPCWSTR]
_user32.FindWindowW.restype = wt.HWND
_user32.GetMessageW.argtypes = [ctypes.POINTER(wt.MSG), wt.HWND, wt.UINT, wt.UINT]
_user32.GetMessageW.restype = wt.BOOL
_user32.TranslateMessage.argtypes = [ctypes.POINTER(wt.MSG)]
_user32.DispatchMessageW.argtypes = [ctypes.POINTER(wt.MSG)]
_user32.SetTimer.argtypes = [wt.HWND, ctypes.c_size_t, wt.UINT, wt.LPVOID]
_user32.SetTimer.restype = ctypes.c_size_t
_user32.KillTimer.argtypes = [wt.HWND, ctypes.c_size_t]
_user32.GetMenuItemCount.argtypes = [wt.HMENU]
_user32.GetMenuItemCount.restype = ctypes.c_int
_user32.GetMenuItemInfoW.argtypes = [wt.HMENU, wt.UINT, wt.BOOL, ctypes.POINTER(MENUITEMINFOW)]
_user32.GetMenuItemInfoW.restype = wt.BOOL
_shell32.Shell_NotifyIconW.argtypes = [wt.DWORD, ctypes.POINTER(NOTIFYICONDATAW)]
_shell32.Shell_NotifyIconW.restype = wt.BOOL
_kernel32.GetModuleHandleW.argtypes = [wt.LPCWSTR]
_kernel32.GetModuleHandleW.restype = wt.HINSTANCE


def wake_existing_instance() -> bool:
    """If another ModelDock instance already owns the tray window, ask it to show itself."""
    hwnd = _user32.FindWindowW(TRAY_WINDOW_CLASS, TRAY_WINDOW_TITLE)
    if hwnd:
        _user32.PostMessageW(hwnd, SHOW_EXISTING_MSG, 0, 0)
        return True
    return False


def tray_menu_layout(is_running: bool) -> list[tuple[int | None, str]]:
    """Canonical tray menu order with two separator dividers."""
    return [
        (CMD_OPEN, tr("Open ModelDock")),
        (None, ""),
        (CMD_TOGGLE_SERVER, tr("Stop Server") if is_running else tr("Start Server")),
        (CMD_OPEN_WEBUI, tr("Open WebUI")),
        (CMD_DOWNLOAD_MODELS, tr("Download Models Online...")),
        (None, ""),
        (CMD_CHECK_UPDATES, tr("Check for Updates")),
        (CMD_PREFERENCES, tr("Preferences")),
        (CMD_ABOUT, tr("About")),
        (CMD_EXIT, tr("Exit")),
    ]


def build_tray_hmenu(is_running: bool) -> int:
    """Build the native Win32 HMENU for the system tray right-click menu."""
    hmenu = _user32.CreatePopupMenu()
    if not hmenu:
        raise OSError("CreatePopupMenu failed")
    for cmd_id, label in tray_menu_layout(is_running):
        if cmd_id is None:
            _user32.AppendMenuW(hmenu, MF_SEPARATOR, 0, None)
        else:
            _user32.AppendMenuW(hmenu, MF_STRING, cmd_id, label)
    _user32.SetMenuDefaultItem(hmenu, CMD_OPEN, 0)
    return int(hmenu)


def destroy_hmenu(hmenu: int) -> None:
    if hmenu:
        _user32.DestroyMenu(hmenu)


def inspect_hmenu_items(hmenu: int) -> list[tuple[str, bool, int]]:
    """Read back native Win32 menu entries as (label, is_separator, cmd_id)."""
    count = _user32.GetMenuItemCount(hmenu)
    out: list[tuple[str, bool, int]] = []
    for pos in range(max(0, count)):
        buf = ctypes.create_unicode_buffer(256)
        info = MENUITEMINFOW()
        info.cbSize = ctypes.sizeof(MENUITEMINFOW)
        info.fMask = MIIM_FTYPE | MIIM_STRING | MIIM_ID
        info.dwTypeData = ctypes.cast(buf, wt.LPWSTR)
        info.cch = 255
        if _user32.GetMenuItemInfoW(hmenu, pos, True, ctypes.byref(info)):
            is_sep = bool(info.fType & MFT_SEPARATOR)
            out.append(("" if is_sep else buf.value, is_sep, int(info.wID)))
    return out


class NativeTrayIcon:
    """Persistent Win32 notification-area icon running on its own message-loop thread."""

    def __init__(
        self,
        icon_path: Path,
        on_command: Callable[[str], None],
        is_running_fn: Callable[[], bool],
    ) -> None:
        self._icon_path = icon_path
        self._on_command = on_command
        self._is_running_fn = is_running_fn
        self._hwnd: int = 0
        self._hicon: int = 0
        self._icon_added = False
        self._taskbar_created = 0
        self._thread: threading.Thread | None = None
        self._wndproc_ref = WNDPROC(self._wndproc)
        self._menu_open = False

    @property
    def active(self) -> bool:
        return self._hwnd != 0 and self._icon_added

    @property
    def hwnd(self) -> int:
        return self._hwnd

    def start(self) -> bool:
        ready: queue.Queue[bool] = queue.Queue(maxsize=1)
        self._thread = threading.Thread(target=self._run_loop, args=(ready,), name="ModelDockTray", daemon=True)
        self._thread.start()
        try:
            return ready.get(timeout=5.0)
        except queue.Empty:
            return False

    def _base_nid(self) -> NOTIFYICONDATAW:
        nid = NOTIFYICONDATAW()
        nid.cbSize = ctypes.sizeof(NOTIFYICONDATAW)
        nid.hWnd = self._hwnd
        nid.uID = ICON_ID
        return nid

    def _load_hicon(self) -> int:
        cx = _user32.GetSystemMetrics(SM_CXSMICON) or 16
        cy = _user32.GetSystemMetrics(SM_CYSMICON) or 16
        if self._icon_path.is_file():
            h = _user32.LoadImageW(None, str(self._icon_path), IMAGE_ICON, cx, cy, LR_LOADFROMFILE)
            if h:
                return int(h)
        return int(_user32.LoadIconW(None, ctypes.cast(ctypes.c_void_p(32512), wt.LPCWSTR)))

    def _add_icon(self) -> bool:
        nid = self._base_nid()
        nid.uFlags = NIF_MESSAGE | NIF_ICON | NIF_TIP | NIF_SHOWTIP
        nid.uCallbackMessage = CALLBACK_MSG
        nid.hIcon = self._hicon
        nid.szTip = APP_NAME
        if not _shell32.Shell_NotifyIconW(NIM_ADD, ctypes.byref(nid)):
            return False
        ver = self._base_nid()
        ver.uVersion = NOTIFYICON_VERSION_4
        _shell32.Shell_NotifyIconW(NIM_SETVERSION, ctypes.byref(ver))
        self._icon_added = True
        return True

    def notify(self, title: str, body: str, kind: str = "info") -> None:
        if not self._hwnd or not self._icon_added:
            return
        nid = self._base_nid()
        nid.uFlags = NIF_INFO
        nid.szInfoTitle = title[:63]
        nid.szInfo = body[:255]
        flag = NIIF_ERROR if kind == "error" else (NIIF_WARNING if kind == "warning" else NIIF_INFO)
        nid.dwInfoFlags = flag | NIIF_RESPECT_QUIET_TIME
        _shell32.Shell_NotifyIconW(NIM_MODIFY, ctypes.byref(nid))

    def show_context_menu(self) -> None:
        if not self._hwnd or self._menu_open:
            return
        self._menu_open = True
        try:
            hmenu = build_tray_hmenu(self._is_running_fn())
            try:
                pt = wt.POINT()
                _user32.GetCursorPos(ctypes.byref(pt))
                _user32.SetForegroundWindow(self._hwnd)
                flags = TPM_LEFTALIGN | TPM_BOTTOMALIGN | TPM_RIGHTBUTTON | TPM_RETURNCMD
                selected = int(_user32.TrackPopupMenu(hmenu, flags, pt.x, pt.y, 0, self._hwnd, None))
                _user32.PostMessageW(self._hwnd, WM_NULL, 0, 0)
            finally:
                destroy_hmenu(hmenu)
            cmd_name = COMMAND_NAMES.get(selected)
            if cmd_name:
                try:
                    self._on_command(cmd_name)
                except Exception:
                    pass
        finally:
            self._menu_open = False

    def _run_loop(self, ready: queue.Queue[bool]) -> None:
        hinst = _kernel32.GetModuleHandleW(None)
        wc = WNDCLASSW()
        wc.lpfnWndProc = self._wndproc_ref
        wc.hInstance = hinst
        wc.lpszClassName = TRAY_WINDOW_CLASS
        _user32.RegisterClassW(ctypes.byref(wc))

        hwnd = _user32.CreateWindowExW(
            0, TRAY_WINDOW_CLASS, TRAY_WINDOW_TITLE, WS_OVERLAPPED,
            0, 0, 0, 0, None, None, hinst, None,
        )
        if not hwnd:
            ready.put(False)
            return

        self._hwnd = int(hwnd)
        self._hicon = self._load_hicon()
        self._taskbar_created = int(_user32.RegisterWindowMessageW("TaskbarCreated"))
        if not self._add_icon():
            _user32.SetTimer(self._hwnd, RETRY_TIMER, 2000, None)
        ready.put(True)

        msg = wt.MSG()
        while _user32.GetMessageW(ctypes.byref(msg), None, 0, 0) > 0:
            _user32.TranslateMessage(ctypes.byref(msg))
            _user32.DispatchMessageW(ctypes.byref(msg))

    def _wndproc(self, hwnd: int, msg: int, wparam: int, lparam: int) -> int:
        if msg == CALLBACK_MSG:
            evt = lparam & 0xFFFF
            if evt in (WM_CONTEXTMENU, WM_RBUTTONUP):
                self.show_context_menu()
                return 0
            if evt in (NIN_SELECT, NIN_KEYSELECT, NIN_BALLOONUSERCLICK, WM_LBUTTONUP, WM_LBUTTONDBLCLK):
                try:
                    self._on_command("open")
                except Exception:
                    pass
                return 0
            return 0
        if msg == SHOW_EXISTING_MSG:
            try:
                self._on_command("open")
            except Exception:
                pass
            return 0
        if msg == WM_TIMER and wparam == RETRY_TIMER:
            if self._add_icon():
                _user32.KillTimer(hwnd, RETRY_TIMER)
            return 0
        if self._taskbar_created and msg == self._taskbar_created:
            self._icon_added = False
            self._add_icon()
            return 0
        if msg == WM_CLOSE:
            if self._icon_added:
                nid = self._base_nid()
                _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                self._icon_added = False
            _user32.DestroyWindow(hwnd)
            return 0
        if msg == WM_DESTROY:
            if self._hicon:
                _user32.DestroyIcon(self._hicon)
                self._hicon = 0
            _user32.PostQuitMessage(0)
            return 0
        return int(_user32.DefWindowProcW(hwnd, msg, wparam, lparam))

    def remove(self) -> None:
        if self._hwnd:
            if self._icon_added:
                nid = self._base_nid()
                _shell32.Shell_NotifyIconW(NIM_DELETE, ctypes.byref(nid))
                self._icon_added = False
            _user32.PostMessageW(self._hwnd, WM_CLOSE, 0, 0)
            if self._thread and self._thread.is_alive():
                self._thread.join(timeout=2.0)
            self._hwnd = 0
            self._thread = None
