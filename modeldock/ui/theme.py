"""Light, Dark (Night Mode), and Windows-System theme engine for ModelDock."""

from __future__ import annotations

import tkinter as tk
from dataclasses import dataclass
from tkinter import ttk

try:
    import winreg
except ImportError:  # pragma: no cover
    winreg = None


PERSONALIZE_KEY = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize"


@dataclass(frozen=True)
class ThemePalette:
    name: str
    is_dark: bool
    bg: str
    surface: str
    surface_alt: str
    border: str
    fg: str
    fg_muted: str
    fg_disabled: str
    accent: str
    accent_fg: str
    hover_bg: str
    hover_border: str
    active_bg: str
    header_bg: str
    header_hover: str
    button_bg: str
    button_hover: str
    button_pressed: str
    sep: str
    tooltip_bg: str
    tooltip_fg: str


LIGHT_PALETTE = ThemePalette(
    name="light",
    is_dark=False,
    bg="#F3F3F3",
    surface="#FFFFFF",
    surface_alt="#F8F9FA",
    border="#D0D4D9",
    fg="#1A1A1A",
    fg_muted="#595959",
    fg_disabled="#8A8A8A",
    accent="#0067C0",
    accent_fg="#FFFFFF",
    hover_bg="#E5F1FB",
    hover_border="#0078D7",
    active_bg="#CCE4F7",
    header_bg="#F5F6F8",
    header_hover="#EAECEF",
    button_bg="#FFFFFF",
    button_hover="#EBF3FC",
    button_pressed="#D6E6F7",
    sep="#E0E0E0",
    tooltip_bg="#FFFFE1",
    tooltip_fg="#111111",
)

DARK_PALETTE = ThemePalette(
    name="dark",
    is_dark=True,
    bg="#1E1E1E",
    surface="#262626",
    surface_alt="#2B2B2B",
    border="#3D4045",
    fg="#FFFFFF",
    fg_muted="#B8BDC4",
    fg_disabled="#787D84",
    accent="#0078D4",
    accent_fg="#FFFFFF",
    hover_bg="#2F353D",
    hover_border="#4FA3E3",
    active_bg="#1F4A70",
    header_bg="#2C2E33",
    header_hover="#373A40",
    button_bg="#2F3136",
    button_hover="#3B3E44",
    button_pressed="#25272B",
    sep="#36393F",
    tooltip_bg="#2D2F34",
    tooltip_fg="#FFFFFF",
)

_ACTIVE_PALETTE: ThemePalette = LIGHT_PALETTE


def detect_windows_theme() -> str:
    """Read Windows AppsUseLightTheme registry preference ('light' or 'dark')."""
    if winreg is None:
        return "light"
    try:
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, PERSONALIZE_KEY, 0, winreg.KEY_READ) as key:
            val, _typ = winreg.QueryValueEx(key, "AppsUseLightTheme")
            return "dark" if int(val) == 0 else "light"
    except OSError:
        return "light"


def resolve_theme(mode: str | None) -> str:
    cleaned = (mode or "system").strip().lower()
    if cleaned in ("dark", "night"):
        return "dark"
    if cleaned == "light":
        return "light"
    return detect_windows_theme()


def palette_for_mode(mode: str | None) -> ThemePalette:
    return DARK_PALETTE if resolve_theme(mode) == "dark" else LIGHT_PALETTE


def current_palette() -> ThemePalette:
    return _ACTIVE_PALETTE


def _configure_star_layout(style: ttk.Style) -> None:
    try:
        style.layout(
            "StarList.Treeview.Item",
            [
                (
                    "Treeitem.padding",
                    {
                        "sticky": "nswe",
                        "children": [
                            ("Treeitem.image", {"side": "left", "sticky": ""}),
                            ("Treeitem.text", {"side": "left", "sticky": ""}),
                        ],
                    },
                )
            ],
        )
    except tk.TclError:
        pass


def apply_window_theme(win: tk.Misc, palette: ThemePalette | None = None) -> None:
    p = palette or _ACTIVE_PALETTE
    try:
        win.configure(bg=p.bg)
    except tk.TclError:
        pass


def style_text_widget(widget: tk.Text, palette: ThemePalette | None = None) -> None:
    p = palette or _ACTIVE_PALETTE
    widget.configure(
        bg=p.surface,
        fg=p.fg,
        insertbackground=p.fg,
        selectbackground=p.accent,
        selectforeground=p.accent_fg,
        relief="flat",
        highlightthickness=1,
        highlightbackground=p.border,
        highlightcolor=p.accent,
        padx=6,
        pady=4,
    )


def apply_theme(root: tk.Misc, mode: str | None = "system") -> ThemePalette:
    global _ACTIVE_PALETTE
    p = palette_for_mode(mode)
    _ACTIVE_PALETTE = p

    style = ttk.Style(root)
    if p.is_dark:
        if "clam" in style.theme_names():
            style.theme_use("clam")
    else:
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")

    apply_window_theme(root, p)
    root.option_add("*TCombobox*Listbox.background", p.surface)
    root.option_add("*TCombobox*Listbox.foreground", p.fg)
    root.option_add("*TCombobox*Listbox.selectBackground", p.accent)
    root.option_add("*TCombobox*Listbox.selectForeground", p.accent_fg)

    style.configure("Muted.TLabel", foreground=p.fg_muted, background=p.bg, font=("Segoe UI", 9))

    if not p.is_dark:
        style.configure("TFrame", background=p.bg)
        style.configure("TLabel", background=p.bg, foreground=p.fg, font=("Segoe UI", 9))
        style.configure("Treeview", rowheight=24, font=("Segoe UI", 9))
        style.configure("StarList.Treeview", rowheight=24, font=("Segoe UI", 9), indent=0)
        style.configure("Primary.TButton", font=("Segoe UI", 9, "bold"), padding=(10, 4))
        _configure_star_layout(style)
        return p

    # Night Mode (dark theme via clam so Windows renders full dark colors across all controls).
    style.configure(
        ".",
        background=p.bg,
        foreground=p.fg,
        fieldbackground=p.surface,
        bordercolor=p.border,
        darkcolor=p.border,
        lightcolor=p.border,
        troughcolor=p.surface,
        focuscolor=p.accent,
        font=("Segoe UI", 9),
    )
    style.configure("TFrame", background=p.bg)
    style.configure("TLabel", background=p.bg, foreground=p.fg, font=("Segoe UI", 9))
    style.configure("Muted.TLabel", background=p.bg, foreground=p.fg_muted, font=("Segoe UI", 9))
    style.configure("TLabelframe", background=p.bg, bordercolor=p.border, relief="groove")
    style.configure("TLabelframe.Label", background=p.bg, foreground=p.fg, font=("Segoe UI", 9, "bold"))
    style.configure("TSeparator", background=p.sep)
    style.configure("TPanedwindow", background=p.bg)

    style.configure(
        "TButton",
        background=p.button_bg,
        foreground=p.fg,
        bordercolor=p.border,
        lightcolor=p.border,
        darkcolor=p.border,
        padding=(8, 4),
    )
    style.map(
        "TButton",
        background=[("disabled", p.bg), ("pressed", p.button_pressed), ("active", p.button_hover)],
        foreground=[("disabled", p.fg_disabled), ("!disabled", p.fg)],
        bordercolor=[("focus", p.accent), ("active", p.hover_border)],
    )

    style.configure(
        "Primary.TButton",
        background=p.accent,
        foreground=p.accent_fg,
        bordercolor=p.accent,
        lightcolor=p.accent,
        darkcolor=p.accent,
        font=("Segoe UI", 9, "bold"),
        padding=(10, 4),
    )
    style.map(
        "Primary.TButton",
        background=[("disabled", p.surface_alt), ("pressed", "#005A9E"), ("active", "#1084E0")],
        foreground=[("disabled", p.fg_disabled), ("!disabled", p.accent_fg)],
    )

    style.configure(
        "TCheckbutton",
        background=p.bg,
        foreground=p.fg,
        indicatorbackground=p.surface,
        indicatorforeground=p.accent_fg,
        indicatordiameter=14,
    )
    style.map(
        "TCheckbutton",
        background=[("active", p.bg)],
        foreground=[("disabled", p.fg_disabled), ("!disabled", p.fg)],
        indicatorbackground=[("selected", p.accent), ("!selected", p.surface)],
    )

    style.configure(
        "TEntry",
        fieldbackground=p.surface,
        foreground=p.fg,
        insertcolor=p.fg,
        bordercolor=p.border,
        lightcolor=p.border,
        darkcolor=p.border,
        padding=(5, 3),
    )
    style.map(
        "TEntry",
        fieldbackground=[("disabled", p.bg), ("readonly", p.surface_alt)],
        foreground=[("disabled", p.fg_disabled), ("readonly", p.fg_muted), ("!disabled", p.fg)],
        bordercolor=[("focus", p.accent)],
    )

    style.configure(
        "TCombobox",
        fieldbackground=p.surface,
        background=p.button_bg,
        foreground=p.fg,
        arrowcolor=p.fg,
        bordercolor=p.border,
        lightcolor=p.border,
        darkcolor=p.border,
        padding=(5, 3),
    )
    style.map(
        "TCombobox",
        fieldbackground=[("disabled", p.bg), ("readonly", p.surface)],
        foreground=[("disabled", p.fg_disabled), ("readonly", p.fg), ("!disabled", p.fg)],
        selectbackground=[("readonly", p.surface)],
        selectforeground=[("readonly", p.fg)],
        bordercolor=[("focus", p.accent)],
    )

    style.configure("TNotebook", background=p.bg, bordercolor=p.border, tabmargins=(2, 4, 2, 0))
    style.configure(
        "TNotebook.Tab",
        background=p.surface_alt,
        foreground=p.fg_muted,
        bordercolor=p.border,
        padding=(11, 5),
    )
    style.map(
        "TNotebook.Tab",
        background=[("selected", p.surface), ("active", p.button_hover)],
        foreground=[("selected", p.fg), ("active", p.fg), ("!selected", p.fg_muted)],
        expand=[("selected", (1, 1, 1, 0))],
    )

    for tv_style in ("Treeview", "StarList.Treeview"):
        extra = {"indent": 0} if tv_style == "StarList.Treeview" else {}
        style.configure(
            tv_style,
            background=p.surface,
            fieldbackground=p.surface,
            foreground=p.fg,
            bordercolor=p.border,
            rowheight=24,
            font=("Segoe UI", 9),
            **extra,
        )
        style.map(
            tv_style,
            background=[("selected", p.accent)],
            foreground=[("selected", p.accent_fg)],
        )
        style.configure(
            f"{tv_style}.Heading",
            background=p.header_bg,
            foreground=p.fg,
            bordercolor=p.border,
            relief="flat",
            padding=(6, 4),
            font=("Segoe UI", 9, "bold"),
        )
        style.map(
            f"{tv_style}.Heading",
            background=[("active", p.header_hover)],
            foreground=[("active", p.fg)],
        )

    for sb_style in ("Vertical.TScrollbar", "Horizontal.TScrollbar"):
        style.configure(
            sb_style,
            background=p.button_bg,
            troughcolor=p.surface,
            bordercolor=p.border,
            arrowcolor=p.fg,
        )
        style.map(sb_style, background=[("active", p.button_hover)])

    _configure_star_layout(style)
    return p
