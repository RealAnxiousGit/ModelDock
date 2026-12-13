"""Reproducible PyInstaller build script for ModelDock.exe and Start Menu shortcut."""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

from modeldock import APP_NAME
from modeldock.ui.icons import generate_app_icon
from modeldock.win32 import create_start_menu_shortcut


def main() -> None:
    parser = argparse.ArgumentParser(description=f"Build standalone {APP_NAME}.exe")
    parser.add_argument("--no-shortcut", action="store_true", help="Skip creating Start Menu shortcut")
    parser.add_argument("--copy-to", type=Path, default=None, help="Optional directory to copy built exe into")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    icon_path = generate_app_icon(root / "assets" / "modeldock.ico", root / "assets" / "modeldock.png")
    dist_dir = root / "dist"

    cmd = [
        sys.executable,
        "-m",
        "PyInstaller",
        "--noconfirm",
        "--clean",
        "--onefile",
        "--windowed",
        "--name",
        APP_NAME,
        "--icon",
        str(icon_path),
        "--add-data",
        f"{root / 'lang'};lang",
        "--add-data",
        f"{root / 'assets'};assets",
        "--hidden-import",
        "modeldock.mcp_server",
        "--hidden-import",
        "modeldock.tray",
        "--hidden-import",
        "modeldock.hf_api",
        "--hidden-import",
        "modeldock.downloader",
        "--hidden-import",
        "modeldock.ui.model_hub",
        "--hidden-import",
        "modeldock.ui.theme",
        "--exclude-module",
        "numpy",
        str(root / "main.py"),
    ]
    subprocess.run(cmd, cwd=root, check=True)

    exe_path = dist_dir / f"{APP_NAME}.exe"
    if not exe_path.is_file():
        raise FileNotFoundError(f"Expected built executable at {exe_path}")

    target_exe = exe_path
    if args.copy_to is not None:
        args.copy_to.mkdir(parents=True, exist_ok=True)
        target_exe = args.copy_to / f"{APP_NAME}.exe"
        shutil.copy2(exe_path, target_exe)

    print(f"BUILT_EXE: {exe_path} ({exe_path.stat().st_size / (1024 * 1024):.2f} MB)")

    if not args.no_shortcut:
        lnk = create_start_menu_shortcut(target_exe, icon_path)
        print(f"START_MENU_SHORTCUT: {lnk}")


if __name__ == "__main__":
    main()
