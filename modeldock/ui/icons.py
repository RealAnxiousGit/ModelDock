"""Multi-resolution hardware-dock Windows .ico generator and live status dot widget."""

from __future__ import annotations

import base64
import io
import math
import sys
import tkinter as tk
from pathlib import Path

from PIL import Image, ImageDraw

from .motion import apply_win11_chrome, fade_in_window, fade_out_and_destroy
from .theme import current_palette

STATUS_COLORS = {
    "green": ("#16A34A", "#14532D"),
    "yellow": ("#EAB308", "#854D0E"),
    "red": ("#DC2626", "#7F1D1D"),
}


def asset_icon_path() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent.parent))
    return base / "assets" / "modeldock.ico"


def render_app_icon_image(size: int = 256) -> Image.Image:
    """Render a 4x-supersampled tactile hardware model-dock icon (no AI-slop gems/glows)."""
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    d = ImageDraw.Draw(img)

    def px(val: float) -> int:
        return int(round(val * scale))

    # Grounded charcoal aluminum outer tile (crisp contrast on both light and dark taskbars).
    d.rounded_rectangle(
        (px(14), px(14), px(242), px(242)),
        radius=px(48),
        fill=(30, 34, 42, 255),
        outline=(58, 65, 78, 255),
        width=px(5),
    )

    # Subtle recessed interior well where the local model cartridge docks.
    d.rounded_rectangle(
        (px(36), px(34), px(220), px(218)),
        radius=px(28),
        fill=(21, 24, 30, 255),
    )

    # Seated physical model cartridge (warm brushed off-white body + lower bevel + grip grooves).
    d.rounded_rectangle(
        (px(58), px(48), px(198), px(176)),
        radius=px(20),
        fill=(237, 234, 226, 255),
        outline=(255, 254, 250, 255),
        width=px(2),
    )
    # Lower matte bevel on the cartridge for tactile depth.
    d.rounded_rectangle(
        (px(58), px(148), px(198), px(176)),
        radius=px(14),
        fill=(209, 204, 193, 255),
    )
    # Recessed top pull-notch on the cartridge.
    d.rounded_rectangle(
        (px(104), px(62), px(152), px(74)),
        radius=px(6),
        fill=(182, 176, 164, 255),
    )
    # Three crisp hardware grip ribs (industrial utility motif).
    for y in (94, 112, 130):
        d.rounded_rectangle(
            (px(82), px(y), px(174), px(y + 8)),
            radius=px(4),
            fill=(152, 147, 138, 255),
        )

    # Terracotta-copper dock cradle wrapping the lower cartridge lip (one deliberate accent).
    d.rounded_rectangle(
        (px(40), px(158), px(216), px(218)),
        radius=px(20),
        fill=(201, 88, 46, 255),
    )
    # Lower shadow lip on the cradle for solid physical seating.
    d.rounded_rectangle(
        (px(40), px(198), px(216), px(218)),
        radius=px(14),
        fill=(158, 64, 30, 255),
    )
    # Dock slot cutout showing where the cartridge locks in.
    d.rounded_rectangle(
        (px(62), px(158), px(194), px(174)),
        radius=px(7),
        fill=(130, 50, 22, 255),
    )

    # Recessed dark bezel + emerald ready LED on the dock rail (mirrors the app's live status dot).
    d.rounded_rectangle(
        (px(66), px(184), px(150), px(196)),
        radius=px(6),
        fill=(44, 49, 58, 255),
    )
    d.ellipse(
        (px(166), px(179), px(190), px(203)),
        fill=(20, 83, 45, 255),
    )
    d.ellipse(
        (px(170), px(183), px(186), px(199)),
        fill=(34, 197, 94, 255),
    )

    return img.resize((size, size), Image.Resampling.LANCZOS)


def generate_app_icon(target_path: Path, png_preview_path: Path | None = None) -> Path:
    """Save multi-resolution Win32 .ico (16px..256px) and optional 256px PNG preview."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    base = render_app_icon_image(256)
    sizes = [(16, 16), (24, 24), (32, 32), (48, 48), (64, 64), (128, 128), (256, 256)]
    base.save(target_path, format="ICO", sizes=sizes)
    if png_preview_path is not None:
        png_preview_path.parent.mkdir(parents=True, exist_ok=True)
        base.save(png_preview_path, format="PNG")
    return target_path


def make_star_photoimage(
    master: tk.Misc,
    size: int = 14,
    canvas_w: int = 28,
    canvas_h: int = 16,
) -> tk.PhotoImage:
    """Render a crisp supersampled golden star centered inside a fixed transparent canvas."""
    scale = 4
    s = size * scale
    img = Image.new("RGBA", (s, s), (0, 0, 0, 0))
    draw = ImageDraw.Draw(img)

    cx = (s - 1) / 2.0
    cy = (s - 1) / 2.0 + scale * 0.35
    outer_r = s * 0.44
    inner_r = outer_r * 0.43
    points: list[tuple[float, float]] = []
    for idx in range(10):
        angle = math.radians(-90 + idx * 36)
        r = outer_r if idx % 2 == 0 else inner_r
        points.append((cx + r * math.cos(angle), cy + r * math.sin(angle)))

    draw.polygon(points, fill=(245, 184, 0, 255), outline=(184, 125, 0, 255))
    star = img.resize((size, size), Image.Resampling.LANCZOS)
    cw = max(size, canvas_w)
    ch = max(size, canvas_h)
    canvas = Image.new("RGBA", (cw, ch), (0, 0, 0, 0))
    canvas.paste(star, ((cw - size) // 2, (ch - size) // 2))
    buf = io.BytesIO()
    canvas.save(buf, format="PNG")
    b64 = base64.b64encode(buf.getvalue()).decode("ascii")
    return tk.PhotoImage(master=master, data=b64)


class StatusDot(tk.Canvas):
    """Native-blended circular VRAM/context status indicator with animated hover tooltip."""

    def __init__(self, master: tk.Widget, size: int = 16) -> None:
        bg = current_palette().bg
        super().__init__(master, width=size, height=size, highlightthickness=0, bd=0, bg=bg)
        self._size = size
        pad = 2
        self._oval = self.create_oval(
            pad, pad, size - pad, size - pad, fill="#DC2626", outline="#7F1D1D", width=1
        )
        self._tooltip_text = ""
        self._tip_win: tk.Toplevel | None = None
        self.bind("<Enter>", self._show_tip)
        self.bind("<Leave>", self._hide_tip)

    def set_state(self, color: str, tooltip: str) -> None:
        fill, outline = STATUS_COLORS.get(color, STATUS_COLORS["red"])
        self.itemconfigure(self._oval, fill=fill, outline=outline)
        self._tooltip_text = tooltip

    def _show_tip(self, _event: tk.Event) -> None:
        if not self._tooltip_text or self._tip_win is not None:
            return
        win = tk.Toplevel(self)
        win.withdraw()
        win.wm_overrideredirect(True)
        win.attributes("-topmost", True)
        x = self.winfo_rootx() + self._size + 8
        y = self.winfo_rooty() - 6
        win.wm_geometry(f"+{x}+{y}")
        p = current_palette()
        lbl = tk.Label(
            win,
            text=self._tooltip_text,
            background=p.tooltip_bg,
            foreground=p.tooltip_fg,
            relief="solid",
            borderwidth=1,
            padx=7,
            pady=4,
            font=("Segoe UI", 9),
            justify="left",
            wraplength=340,
        )
        lbl.pack()
        apply_win11_chrome(win, small_corners=True)
        try:
            win.attributes("-alpha", 0.0)
        except Exception:
            pass
        win.deiconify()
        fade_in_window(win, duration_ms=110)
        self._tip_win = win

    def _hide_tip(self, _event: tk.Event) -> None:
        if self._tip_win is not None:
            win = self._tip_win
            self._tip_win = None
            fade_out_and_destroy(win, duration_ms=80)
