"""Native Win32 helpers: DPI awareness, AppUserModelID taskbar pinning, startup registry, shortcuts."""

from __future__ import annotations

import ctypes
import ctypes.wintypes as wt
import subprocess
import sys
import winreg
from pathlib import Path

from . import APP_NAME

APP_USER_MODEL_ID = "RealAnxiousGit.ModelDock.1"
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


def set_app_user_model_id(app_id: str = APP_USER_MODEL_ID) -> None:
    try:
        ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID(app_id)
    except Exception:
        pass


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", wt.DWORD),
        ("Data2", wt.WORD),
        ("Data3", wt.WORD),
        ("Data4", ctypes.c_ubyte * 8),
    ]

    @classmethod
    def from_parts(cls, d1: int, d2: int, d3: int, d4: bytes) -> "_GUID":
        return cls(d1, d2, d3, (ctypes.c_ubyte * 8).from_buffer_copy(d4))


class _PROPERTYKEY(ctypes.Structure):
    _fields_ = [("fmtid", _GUID), ("pid", wt.DWORD)]


class _PROPVARIANT(ctypes.Structure):
    _fields_ = [
        ("vt", wt.USHORT),
        ("wReserved1", wt.USHORT),
        ("wReserved2", wt.USHORT),
        ("wReserved3", wt.USHORT),
        ("pwszVal", ctypes.c_void_p),
        ("pad", ctypes.c_void_p),
    ]


_CLSID_ShellLink = _GUID.from_parts(0x00021401, 0x0000, 0x0000, b"\xC0\x00\x00\x00\x00\x00\x00\x46")
_IID_IShellLinkW = _GUID.from_parts(0x000214F9, 0x0000, 0x0000, b"\xC0\x00\x00\x00\x00\x00\x00\x46")
_IID_IPersistFile = _GUID.from_parts(0x0000010B, 0x0000, 0x0000, b"\xC0\x00\x00\x00\x00\x00\x00\x46")
_IID_IPropertyStore = _GUID.from_parts(0x886D8EEB, 0x8CF2, 0x4446, b"\x8D\x02\xCD\xBA\x1D\xBD\xCF\x99")

_FMTID_APPUSERMODEL = _GUID.from_parts(0x9F4C2855, 0x9F79, 0x4B39, b"\xA8\xD0\xE1\xD4\x2D\xE1\xD5\xF3")
_PKEY_RELAUNCH_CMD = _PROPERTYKEY(_FMTID_APPUSERMODEL, 2)
_PKEY_RELAUNCH_ICON = _PROPERTYKEY(_FMTID_APPUSERMODEL, 3)
_PKEY_RELAUNCH_NAME = _PROPERTYKEY(_FMTID_APPUSERMODEL, 4)
_PKEY_APPUSERMODEL_ID = _PROPERTYKEY(_FMTID_APPUSERMODEL, 5)

_VT_LPWSTR = 31
_CLSCTX_INPROC_SERVER = 1
_STGM_READ = 0x00000000
_STGM_READWRITE = 0x00000002
_SHCNE_UPDATEITEM = 0x00002000
_SHCNF_PATHW = 0x0005


def _vtable_fn(com_ptr: ctypes.c_void_p, index: int, restype, *argtypes):
    vtable = ctypes.cast(com_ptr, ctypes.POINTER(ctypes.POINTER(ctypes.c_void_p))).contents
    fn_type = ctypes.WINFUNCTYPE(restype, ctypes.c_void_p, *argtypes)
    return fn_type(vtable[index])


def _com_release(com_ptr: ctypes.c_void_p | None) -> None:
    if com_ptr and com_ptr.value:
        try:
            _vtable_fn(com_ptr, 2, wt.ULONG)(com_ptr)
        except Exception:
            pass


def _com_qi(com_ptr: ctypes.c_void_p, iid: _GUID) -> ctypes.c_void_p:
    out = ctypes.c_void_p()
    hr = _vtable_fn(com_ptr, 0, ctypes.HRESULT, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p))(
        com_ptr, ctypes.byref(iid), ctypes.byref(out)
    )
    if hr < 0 or not out.value:
        raise OSError(f"QueryInterface failed: 0x{hr & 0xFFFFFFFF:08X}")
    return out


def _prop_set_str(pstore: ctypes.c_void_p, key: _PROPERTYKEY, value: str) -> None:
    buf = ctypes.create_unicode_buffer(value)
    pv = _PROPVARIANT()
    pv.vt = _VT_LPWSTR
    pv.pwszVal = ctypes.cast(buf, ctypes.c_void_p).value
    hr = _vtable_fn(pstore, 6, ctypes.HRESULT, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT))(
        pstore, ctypes.byref(key), ctypes.byref(pv)
    )
    if hr < 0:
        raise OSError(f"IPropertyStore::SetValue failed: 0x{hr & 0xFFFFFFFF:08X}")


def _prop_get_str(pstore: ctypes.c_void_p, key: _PROPERTYKEY) -> str:
    ole32 = ctypes.windll.ole32
    ole32.PropVariantClear.argtypes = [ctypes.POINTER(_PROPVARIANT)]
    pv = _PROPVARIANT()
    hr = _vtable_fn(pstore, 5, ctypes.HRESULT, ctypes.POINTER(_PROPERTYKEY), ctypes.POINTER(_PROPVARIANT))(
        pstore, ctypes.byref(key), ctypes.byref(pv)
    )
    if hr < 0:
        return ""
    try:
        if pv.vt == _VT_LPWSTR and pv.pwszVal:
            return ctypes.wstring_at(pv.pwszVal)
        return ""
    finally:
        ole32.PropVariantClear(ctypes.byref(pv))


def apply_window_app_id(hwnd: int, app_id: str = APP_USER_MODEL_ID, exe_path: Path | None = None) -> bool:
    """Bind Win32 window's IPropertyStore AppUserModelID + relaunch identity for single-icon taskbar pinning."""
    if not hwnd:
        return False
    shell32 = ctypes.windll.shell32
    shell32.SHGetPropertyStoreForWindow.argtypes = [wt.HWND, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)]
    shell32.SHGetPropertyStoreForWindow.restype = ctypes.HRESULT

    pstore = ctypes.c_void_p()
    try:
        hr = shell32.SHGetPropertyStoreForWindow(hwnd, ctypes.byref(_IID_IPropertyStore), ctypes.byref(pstore))
        if hr < 0 or not pstore.value:
            return False
        _prop_set_str(pstore, _PKEY_APPUSERMODEL_ID, app_id)
        _prop_set_str(pstore, _PKEY_RELAUNCH_NAME, APP_NAME)
        target_exe = exe_path or (Path(sys.executable).resolve() if getattr(sys, "frozen", False) else None)
        if target_exe and target_exe.is_file():
            _prop_set_str(pstore, _PKEY_RELAUNCH_CMD, f'"{target_exe}"')
            _prop_set_str(pstore, _PKEY_RELAUNCH_ICON, f"{target_exe},0")
        else:
            _prop_set_str(pstore, _PKEY_RELAUNCH_CMD, current_launch_command())
        _vtable_fn(pstore, 7, ctypes.HRESULT)(pstore)
        return True
    except Exception:
        return False
    finally:
        _com_release(pstore)


def write_shortcut_app_id(
    lnk_path: Path,
    app_id: str = APP_USER_MODEL_ID,
    target_path: Path | None = None,
    working_dir: Path | None = None,
    icon_location: str | None = None,
    description: str | None = None,
) -> bool:
    """Create or update a Windows .lnk shortcut with System.AppUserModel.ID."""
    ole32 = ctypes.windll.ole32
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wt.DWORD]
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID), ctypes.c_void_p, wt.DWORD, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
    ]
    ole32.CoCreateInstance.restype = ctypes.HRESULT
    co_hr = ole32.CoInitializeEx(None, 2)
    need_uninit = co_hr in (0, 1)

    psl = ctypes.c_void_p()
    ppf = ctypes.c_void_p()
    pstore = ctypes.c_void_p()
    try:
        lnk_path.parent.mkdir(parents=True, exist_ok=True)
        hr = ole32.CoCreateInstance(
            ctypes.byref(_CLSID_ShellLink), None, _CLSCTX_INPROC_SERVER, ctypes.byref(_IID_IShellLinkW), ctypes.byref(psl)
        )
        if hr < 0 or not psl.value:
            return False
        ppf = _com_qi(psl, _IID_IPersistFile)
        if lnk_path.is_file():
            hr_load = _vtable_fn(ppf, 5, ctypes.HRESULT, wt.LPCWSTR, wt.DWORD)(ppf, str(lnk_path), _STGM_READWRITE)
            if hr_load < 0:
                return False

        if target_path is not None:
            _vtable_fn(psl, 20, ctypes.HRESULT, wt.LPCWSTR)(psl, str(target_path))
        if working_dir is not None:
            _vtable_fn(psl, 9, ctypes.HRESULT, wt.LPCWSTR)(psl, str(working_dir))
        if icon_location is not None:
            icon_p, _, idx_str = icon_location.rpartition(",")
            try:
                icon_idx = int(idx_str.strip()) if idx_str.strip().lstrip("-").isdigit() else 0
            except ValueError:
                icon_idx = 0
                icon_p = icon_location
            if not icon_p:
                icon_p = str(target_path) if target_path else ""
            _vtable_fn(psl, 17, ctypes.HRESULT, wt.LPCWSTR, ctypes.c_int)(psl, icon_p, icon_idx)
        if description is not None:
            _vtable_fn(psl, 7, ctypes.HRESULT, wt.LPCWSTR)(psl, description)

        pstore = _com_qi(psl, _IID_IPropertyStore)
        _prop_set_str(pstore, _PKEY_APPUSERMODEL_ID, app_id)
        hr_commit = _vtable_fn(pstore, 7, ctypes.HRESULT)(pstore)
        if hr_commit < 0:
            return False
        hr_save = _vtable_fn(ppf, 6, ctypes.HRESULT, wt.LPCWSTR, wt.BOOL)(ppf, str(lnk_path), True)
        if hr_save < 0:
            return False
        try:
            ctypes.windll.shell32.SHChangeNotify(_SHCNE_UPDATEITEM, _SHCNF_PATHW, ctypes.c_wchar_p(str(lnk_path)), None)
        except Exception:
            pass
        return True
    finally:
        _com_release(pstore)
        _com_release(ppf)
        _com_release(psl)
        if need_uninit:
            ole32.CoUninitialize()


def read_shortcut_app_id(lnk_path: Path) -> str:
    """Read System.AppUserModel.ID from a Windows .lnk shortcut."""
    if not lnk_path.is_file():
        return ""
    ole32 = ctypes.windll.ole32
    ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, wt.DWORD]
    ole32.CoCreateInstance.argtypes = [
        ctypes.POINTER(_GUID), ctypes.c_void_p, wt.DWORD, ctypes.POINTER(_GUID), ctypes.POINTER(ctypes.c_void_p)
    ]
    ole32.CoCreateInstance.restype = ctypes.HRESULT
    co_hr = ole32.CoInitializeEx(None, 2)
    need_uninit = co_hr in (0, 1)

    psl = ctypes.c_void_p()
    ppf = ctypes.c_void_p()
    pstore = ctypes.c_void_p()
    try:
        hr = ole32.CoCreateInstance(
            ctypes.byref(_CLSID_ShellLink), None, _CLSCTX_INPROC_SERVER, ctypes.byref(_IID_IShellLinkW), ctypes.byref(psl)
        )
        if hr < 0 or not psl.value:
            return ""
        ppf = _com_qi(psl, _IID_IPersistFile)
        if _vtable_fn(ppf, 5, ctypes.HRESULT, wt.LPCWSTR, wt.DWORD)(ppf, str(lnk_path), _STGM_READ) < 0:
            return ""
        pstore = _com_qi(psl, _IID_IPropertyStore)
        return _prop_get_str(pstore, _PKEY_APPUSERMODEL_ID)
    except Exception:
        return ""
    finally:
        _com_release(pstore)
        _com_release(ppf)
        _com_release(psl)
        if need_uninit:
            ole32.CoUninitialize()


def pinned_taskbar_shortcut_path() -> Path:
    return (
        Path.home()
        / "AppData"
        / "Roaming"
        / "Microsoft"
        / "Internet Explorer"
        / "Quick Launch"
        / "User Pinned"
        / "TaskBar"
        / f"{APP_NAME}.lnk"
    )


def sync_taskbar_pinned_shortcut(exe_path: Path, app_id: str = APP_USER_MODEL_ID) -> Path | None:
    """Keep any pinned taskbar shortcut aligned with TargetPath, IconLocation, and AppUserModelID."""
    lnk_path = pinned_taskbar_shortcut_path()
    if not lnk_path.is_file():
        return None
    existing_id = read_shortcut_app_id(lnk_path)
    if existing_id == app_id and lnk_path.is_file():
        ps = (
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut('{str(lnk_path).replace(chr(39), chr(39)*2)}'); "
            'Write-Output "$($s.TargetPath)|$($s.IconLocation)"'
        )
        try:
            proc = subprocess.run(
                ["powershell.exe", "-NoProfile", "-Command", ps],
                capture_output=True,
                text=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
            cur = proc.stdout.strip()
            expected_target = str(exe_path.resolve())
            expected_icon = f"{expected_target},0"
            if cur.lower() == f"{expected_target}|{expected_icon}".lower():
                return lnk_path
        except Exception:
            pass

    if write_shortcut_app_id(
        lnk_path,
        app_id=app_id,
        target_path=exe_path.resolve(),
        working_dir=exe_path.resolve().parent,
        icon_location=f"{exe_path.resolve()},0",
        description="Native Win32 Local AI Model Manager",
    ):
        return lnk_path
    return None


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
    resolved_exe = exe_path.resolve()
    if resolved_exe.suffix.lower() == ".exe":
        icon_loc = f"{resolved_exe},0"
    else:
        icon_loc = str(icon_path) if icon_path and icon_path.is_file() else f"{resolved_exe},0"

    ok = write_shortcut_app_id(
        lnk_path,
        app_id=APP_USER_MODEL_ID,
        target_path=resolved_exe,
        working_dir=resolved_exe.parent,
        icon_location=icon_loc,
        description="Native Win32 Local AI Model Manager",
    )
    if not ok:
        ps = (
            "$ws = New-Object -ComObject WScript.Shell; "
            f"$s = $ws.CreateShortcut('{str(lnk_path).replace(chr(39), chr(39)*2)}'); "
            f"$s.TargetPath = '{str(resolved_exe).replace(chr(39), chr(39)*2)}'; "
            f"$s.WorkingDirectory = '{str(resolved_exe.parent).replace(chr(39), chr(39)*2)}'; "
            f"$s.IconLocation = '{icon_loc.replace(chr(39), chr(39)*2)}'; "
            f"$s.Description = 'Native Win32 Local AI Model Manager'; "
            "$s.Save()"
        )
        subprocess.run(
            ["powershell.exe", "-NoProfile", "-Command", ps],
            check=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        write_shortcut_app_id(lnk_path, app_id=APP_USER_MODEL_ID)

    sync_taskbar_pinned_shortcut(resolved_exe, app_id=APP_USER_MODEL_ID)
    return lnk_path
