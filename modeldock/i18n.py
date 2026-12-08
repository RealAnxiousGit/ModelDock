"""Interface languages matching RustCleanup's exact localization architecture.

English text is the key: tr("Start") looks up the active language under lang/
and falls back to English when missing. trf() substitutes {0}, {1}, ... so
translations can reorder placeholders. n_() marks static labels for coverage.
"""

from __future__ import annotations

import ctypes
import sys
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Lang:
    code: str
    native_name: str
    win_primary_id: int


ALL_LANGS: tuple[Lang, ...] = (
    Lang("en", "English", 0x09),
    Lang("es", "Español", 0x0A),
    Lang("pt", "Português", 0x16),
    Lang("fr", "Français", 0x0C),
    Lang("de", "Deutsch", 0x07),
    Lang("it", "Italiano", 0x10),
    Lang("nl", "Nederlands", 0x13),
    Lang("pl", "Polski", 0x15),
    Lang("tr", "Türkçe", 0x1F),
    Lang("ru", "Русский", 0x19),
    Lang("ja", "日本語", 0x11),
    Lang("zh", "简体中文", 0x04),
)

_BY_CODE: dict[str, Lang] = {lang.code: lang for lang in ALL_LANGS}
_BY_WIN_ID: dict[int, Lang] = {lang.win_primary_id: lang for lang in ALL_LANGS}
_CURRENT: Lang = ALL_LANGS[0]
_CACHE: dict[str, dict[str, str]] = {}


def lang_dir() -> Path:
    base = Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parent.parent))
    return base / "lang"


def from_code(code: str | None) -> Lang | None:
    if not code:
        return None
    return _BY_CODE.get(code.lower().strip())


def system_default() -> Lang:
    try:
        lang_id = ctypes.windll.kernel32.GetUserDefaultUILanguage()
        primary = lang_id & 0x3FF
        return _BY_WIN_ID.get(primary, ALL_LANGS[0])
    except Exception:
        return ALL_LANGS[0]


def parse_lang_source(source: str) -> dict[str, str]:
    table: dict[str, str] = {}
    lines = [
        line.strip()
        for line in source.splitlines()
        if not line.lstrip().startswith("#")
    ]
    i = 0
    n = len(lines)
    while i < n:
        while i < n and not lines[i]:
            i += 1
        if i >= n:
            break
        key = lines[i]
        i += 1
        if i < n and lines[i]:
            table[key] = lines[i]
            i += 1
        while i < n and lines[i]:
            i += 1
    return table


def _table_for(code: str) -> dict[str, str]:
    if code == "en":
        return {}
    if code in _CACHE:
        return _CACHE[code]
    path = lang_dir() / f"{code}.txt"
    if not path.is_file():
        _CACHE[code] = {}
        return {}
    parsed = parse_lang_source(path.read_text(encoding="utf-8"))
    _CACHE[code] = parsed
    return parsed


def set_language(lang_or_code: Lang | str) -> Lang:
    global _CURRENT
    if isinstance(lang_or_code, Lang):
        _CURRENT = lang_or_code
    else:
        _CURRENT = from_code(lang_or_code) or ALL_LANGS[0]
    return _CURRENT


def language() -> Lang:
    return _CURRENT


def tr(english: str) -> str:
    if _CURRENT.code == "en":
        return english
    return _table_for(_CURRENT.code).get(english, english)


def trf(english: str, *args: object) -> str:
    text = tr(english)
    for idx, val in enumerate(args):
        text = text.replace(f"{{{idx}}}", str(val))
    return text


def n_(english: str) -> str:
    return english
