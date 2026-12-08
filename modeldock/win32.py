"""Native Win32 helpers: DPI awareness, MessageBoxW, startup registry, shortcuts."""

from __future__ import annotations

import ctypes
import subprocess
import sys
import winreg
from pathlib import Path

from . import APP_NAME

RUN_KEY_PATH = r"Software\Microsoft\Windows\CurrentVersion\Run"

MB_OK = 0x00000000
MB_OKCANCEL = 0x00000001
MB_YESNO = 0x00000004
MB_ICONERROR = 0x00000010
MB_ICONQUESTION = 0x00000020
MB_ICONWARNING = 0x00000030
MB_ICONINFORMATION = 0x00000040
IDOK = 1
IDYES = 6


def enable_dpi_awareness() -> None:
    try:
        # Per-Monitor v2 DPI awareness on Windows 10/11.
        ctypes.windll.user32.SetProcessDpiAwarenessContext(ctypes.c_void_p(-4))
    except Exception:
        try:
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass


def set_app_user_model_id(app_id: str = "RealAnxiousGit.ModelDock.1") -> None:
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


def message_box(title: str, text: str, flags: int = MB_OK | MB_ICONINFORMATION, hwnd: int = 0) -> int:
    return int(ctypes.windll.user32.MessageBoxW(hwnd, text, title, flags))


def confirm_box(title: str, text: str, hwnd: int = 0) -> bool:
    return message_box(title, text, MB_YESNO | MB_ICONQUESTION, hwnd) == IDYES


def copy_text_to_clipboard(text: str) -> None:
    """Write UTF-16 text directly to the Win32 clipboard so it persists after exit."""
    cf_unicodetext = 13
    gmem_moveable = 0x0002
    user32 = ctypes.windll.user32
    kernel32 = ctypes.windll.kernel32
    kernel32.GlobalAlloc.argtypes = [ctypes.c_uint, ctypes.c_size_t]
    kernel32.GlobalAlloc.restype = ctypes.c_void_p
    kernel32.GlobalLock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalLock.restype = ctypes.c_void_p
    kernel32.GlobalUnlock.argtypes = [ctypes.c_void_p]
    kernel32.GlobalFree.argtypes = [ctypes.c_void_p]
    user32.OpenClipboard.argtypes = [ctypes.c_void_p]
    user32.SetClipboardData.argtypes = [ctypes.c_uint, ctypes.c_void_p]
    user32.SetClipboardData.restype = ctypes.c_void_p

    data = (text + "\0").encode("utf-16-le")
    hmem = kernel32.GlobalAlloc(gmem_moveable, len(data))
    if not hmem:
        raise OSError("GlobalAlloc failed")
    ptr = kernel32.GlobalLock(hmem)
    if not ptr:
        kernel32.GlobalFree(hmem)
        raise OSError("GlobalLock failed")
    try:
        ctypes.memmove(ptr, data, len(data))
    finally:
        kernel32.GlobalUnlock(hmem)

    if not user32.OpenClipboard(None):
        kernel32.GlobalFree(hmem)
        raise OSError("OpenClipboard failed")
    try:
        user32.EmptyClipboard()
        if not user32.SetClipboardData(cf_unicodetext, hmem):
            kernel32.GlobalFree(hmem)
            raise OSError("SetClipboardData failed")
    finally:
        user32.CloseClipboard()


def current_launch_command() -> str:
    if getattr(sys, "frozen", False):
        return f'"{Path(sys.executable).resolve()}"'
    main_py = Path(__file__).resolve().parent.parent / "main.py"
    pythonw = Path(sys.executable).with_name("pythonw.exe")
    exe = pythonw if pythonw.is_file() else Path(sys.executable)
    return f'"{exe}" "{main_py}"'


def is_startup_enabled() -> bool:
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH, 0, winreg.KEY_READ) as key:
            winreg.QueryValueEx(key, APP_NAME)
            return True
    except OSError:
        return False


def set_startup_enabled(enabled: bool) -> None:
    with winreg.CreateKey(winreg.HKEY_CURRENT_USER, RUN_KEY_PATH) as key:
        if enabled:
            winreg.SetValueEx(key, APP_NAME, 0, winreg.REG_SZ, current_launch_command())
        else:
            try:
                winreg.DeleteValue(key, APP_NAME)
            except FileNotFoundError:
                pass


def create_start_menu_shortcut(exe_path: Path, icon_path: Path | None = None) -> Path:
    start_menu = Path.home() / "AppData" / "Roaming" / "Microsoft" / "Windows" / "Start Menu" / "Programs"
    lnk_path = start_menu / f"{APP_NAME}.lnk"
    icon_loc = str(icon_path) if icon_path and icon_path.is_file() else f"{exe_path},0"
    ps = (
        "$ws = New-Object -ComObject WScript.Shell; "
        f"$s = $ws.CreateShortcut('{str(lnk_path).replace(chr(39), chr(39)*2)}'); "
        f"$s.TargetPath = '{str(exe_path).replace(chr(39), chr(39)*2)}'; "
        f"$s.WorkingDirectory = '{str(exe_path.parent).replace(chr(39), chr(39)*2)}'; "
        f"$s.IconLocation = '{icon_loc.replace(chr(39), chr(39)*2)}'; "
        f"$s.Description = 'Native Win32 Local AI Model Manager'; "
        "$s.Save()"
    )
    subprocess.run(
        ["powershell.exe", "-NoProfile", "-Command", ps],
        check=True,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    return lnk_path
