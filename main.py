"""Entrypoint for ModelDock native Win32 local AI manager and headless MCP server."""

import sys


def main() -> None:
    if "--mcp" in sys.argv[1:]:
        from modeldock.mcp_server import run_stdio_server

        run_stdio_server()
        return

    from modeldock.tray import wake_existing_instance

    if wake_existing_instance():
        return

    from pathlib import Path
    from modeldock.win32 import enable_dpi_awareness, set_app_user_model_id, sync_taskbar_pinned_shortcut
    from modeldock.ui.main_window import MainWindow

    enable_dpi_awareness()
    set_app_user_model_id()
    if getattr(sys, "frozen", False):
        try:
            sync_taskbar_pinned_shortcut(Path(sys.executable).resolve())
        except Exception:
            pass
    app = MainWindow()
    app.mainloop()


if __name__ == "__main__":
    main()
