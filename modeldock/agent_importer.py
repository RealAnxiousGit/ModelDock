"""Scan and import skills, rules, MCP configs, and memories from other AI agents."""

from __future__ import annotations

import json
import shutil
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

AGENT_SOURCES: tuple[tuple[str, str], ...] = (
    ("antigravity", "Google Antigravity"),
    ("claude-code", "Claude Code"),
    ("codex", "Codex / Cursor"),
    ("deepseek-harness", "DeepSeek Harness"),
)


@dataclass
class DiscoveredAsset:
    category: str  # "skill" | "rule" | "mcp" | "memory"
    name: str
    source_path: Path
    source_agent: str
    detail: str = ""


def _scan_skill_dir(root: Path, agent: str, seen: set[str], out: list[DiscoveredAsset]) -> None:
    if not root.is_dir():
        return
    try:
        for child in sorted(root.iterdir()):
            if not child.is_dir() or child.name in seen:
                continue
            if (child / "SKILL.md").is_file():
                seen.add(child.name)
                out.append(DiscoveredAsset("skill", child.name, child, agent, str(root)))
    except OSError:
        pass


def _safe_iterdir(path: Path) -> list[Path]:
    if not path.is_dir():
        return []
    try:
        return sorted(path.iterdir())
    except OSError:
        return []


def _safe_glob(path: Path, pattern: str) -> list[Path]:
    if not path.is_dir():
        return []
    try:
        return sorted(path.glob(pattern))
    except OSError:
        return []


def scan_agent_assets(agent_id: str) -> list[DiscoveredAsset]:
    home = Path.home()
    found: list[DiscoveredAsset] = []
    seen_skills: set[str] = set()

    if agent_id == "antigravity":
        _scan_skill_dir(home / ".gemini" / "config" / "skills", agent_id, seen_skills, found)
        plugins_root = home / ".gemini" / "config" / "plugins"
        for plugin in _safe_iterdir(plugins_root):
            if not plugin.is_dir():
                continue
            _scan_skill_dir(plugin / "skills", agent_id, seen_skills, found)
            for r in _safe_glob(plugin / "rules", "*.md"):
                found.append(DiscoveredAsset("rule", f"{plugin.name}-{r.name}", r, agent_id, "plugin rule"))
            mcp_file = plugin / "mcp_config.json"
            if mcp_file.is_file():
                found.append(DiscoveredAsset("mcp", f"{plugin.name}-mcp_config.json", mcp_file, agent_id, "plugin MCP"))
        _scan_skill_dir(home / ".gemini" / "antigravity" / "builtin" / "skills", agent_id, seen_skills, found)
        global_mcp = home / ".gemini" / "config" / "mcp_config.json"
        if global_mcp.is_file():
            found.append(DiscoveredAsset("mcp", "global-mcp_config.json", global_mcp, agent_id, "global MCP"))
        for r in _safe_glob(home / ".gemini" / "config" / "rules", "*.md"):
            found.append(DiscoveredAsset("rule", r.name, r, agent_id, "global rule"))

    elif agent_id == "claude-code":
        _scan_skill_dir(home / ".claude" / "skills", agent_id, seen_skills, found)
        claude_md = home / ".claude" / "CLAUDE.md"
        if claude_md.is_file():
            found.append(DiscoveredAsset("rule", "claude-global-CLAUDE.md", claude_md, agent_id, "global rule"))
        settings_json = home / ".claude" / "settings.json"
        if settings_json.is_file():
            found.append(DiscoveredAsset("mcp", "claude-settings.json", settings_json, agent_id, "Claude settings"))
        for proj in _safe_iterdir(home / ".claude" / "projects"):
            mem_dir = proj / "memory"
            mds = _safe_glob(mem_dir, "*.md")
            if mds:
                found.append(DiscoveredAsset("memory", proj.name, mem_dir, agent_id, f"{len(mds)} memory files"))

    elif agent_id == "codex":
        _scan_skill_dir(home / ".agents" / "skills", agent_id, seen_skills, found)
        _scan_skill_dir(home / ".cursor" / "skills", agent_id, seen_skills, found)
        for cfg in (home / ".cursor" / "mcp.json", home / ".codex" / "config.toml"):
            if cfg.is_file():
                found.append(DiscoveredAsset("mcp", cfg.name, cfg, agent_id, str(cfg.parent)))
        for rules_dir in (home / ".cursor" / "rules", home / ".agents" / "rules"):
            for r in _safe_glob(rules_dir, "*.md"):
                found.append(DiscoveredAsset("rule", r.name, r, agent_id, str(rules_dir)))

    elif agent_id == "deepseek-harness":
        dsh_home = home / ".dsh"
        agents_md = dsh_home / "AGENTS.md"
        if agents_md.is_file():
            found.append(DiscoveredAsset("rule", "dsh-AGENTS.md", agents_md, agent_id, str(dsh_home)))
        patch = dsh_home / "profiles" / "desktop" / "cordis.patch.yml"
        if patch.is_file():
            found.append(DiscoveredAsset("mcp", "dsh-desktop-cordis.patch.yml", patch, agent_id, "Desktop patch"))

    return found


def import_assets(assets: list[DiscoveredAsset], sync_root: Path) -> dict[str, int]:
    skills_dir = sync_root / "skills"
    rules_dir = sync_root / "rules"
    mcp_dir = sync_root / "mcp"
    mem_dir = sync_root / "memories"
    for d in (skills_dir, rules_dir, mcp_dir, mem_dir):
        d.mkdir(parents=True, exist_ok=True)

    counts = {"skill": 0, "rule": 0, "mcp": 0, "memory": 0}
    for item in assets:
        try:
            if item.category == "skill" and item.source_path.is_dir():
                dest = skills_dir / item.name
                if dest.exists():
                    shutil.rmtree(dest)
                shutil.copytree(item.source_path, dest)
                counts["skill"] += 1
            elif item.category == "rule" and item.source_path.is_file():
                shutil.copy2(item.source_path, rules_dir / item.name)
                counts["rule"] += 1
            elif item.category == "mcp" and item.source_path.is_file():
                shutil.copy2(item.source_path, mcp_dir / item.name)
                counts["mcp"] += 1
            elif item.category == "memory" and item.source_path.is_dir():
                dest = mem_dir / item.name
                dest.mkdir(parents=True, exist_ok=True)
                for md in item.source_path.glob("*.md"):
                    shutil.copy2(md, dest / md.name)
                counts["memory"] += 1
        except OSError:
            continue

    _rebuild_sync_index(sync_root)
    return counts


def _rebuild_sync_index(sync_root: Path) -> None:
    skills = [p.name for p in _safe_iterdir(sync_root / "skills") if p.is_dir() and (p / "SKILL.md").is_file()]
    rules = [p.name for p in _safe_glob(sync_root / "rules", "*.md")]
    mcps = [p.name for p in _safe_iterdir(sync_root / "mcp") if p.is_file()]
    mems = [p.name for p in _safe_iterdir(sync_root / "memories") if p.is_dir()]

    mcp_lines: list[str] = []
    for name in mcps:
        p = sync_root / "mcp" / name
        if p.suffix.lower() == ".json":
            try:
                data = json.loads(p.read_text(encoding="utf-8"))
                for srv_name, srv in (data.get("mcpServers") or {}).items():
                    kind = srv.get("command") or srv.get("url") or srv.get("serverUrl") or "configured"
                    mcp_lines.append(f"- **{srv_name}** (`{name}`): {kind}")
            except Exception:
                mcp_lines.append(f"- `{name}`")
        else:
            mcp_lines.append(f"- `{name}`")

    lines = [
        "# Synced Agent Context, Skills, Rules & Memory Index",
        "",
        f"Last updated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}",
        f"Sync root: `{sync_root}`",
        "",
        "## Summary",
        f"- Skills: {len(skills)}",
        f"- Rules: {len(rules)}",
        f"- MCP Configs: {len(mcps)}",
        f"- Project Memory Folders: {len(mems)}",
        "",
        "## Rules",
        *[f"- `rules/{r}`" for r in rules],
        "",
        "## MCP Servers",
        *(mcp_lines or ["- None"]),
        "",
        "## Project Memories",
        *[f"- `memories/{m}/`" for m in mems],
        "",
        f"## Skills ({len(skills)})",
        *[f"- **{s}**" for s in skills],
    ]
    (sync_root / "INDEX.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
