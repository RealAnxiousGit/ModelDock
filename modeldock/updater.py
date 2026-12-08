"""GitHub Releases updater supporting both public and private repositories."""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import tempfile
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass
from pathlib import Path

from . import APP_NAME, APP_VERSION

CREATE_NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


class _StripAuthRedirectHandler(urllib.request.HTTPRedirectHandler):
    """Strip GitHub Authorization header on cross-host redirects (e.g. GitHub API -> S3 asset)."""

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        redirected = super().redirect_request(req, fp, code, msg, headers, newurl)
        if redirected is not None:
            old_host = urllib.parse.urlparse(req.full_url).hostname
            new_host = urllib.parse.urlparse(newurl).hostname
            if old_host != new_host:
                for hdr in ("Authorization", "authorization"):
                    redirected.headers.pop(hdr, None)
                    redirected.unredirected_hdrs.pop(hdr, None)
        return redirected


@dataclass
class UpdateCheckResult:
    status: str  # "up_to_date" | "update_available" | "error"
    current_version: str
    latest_version: str = ""
    asset_url: str = ""
    asset_name: str = ""
    release_url: str = ""
    error: str = ""


def parse_semver(tag: str) -> tuple[int, ...]:
    nums = [int(n) for n in re.findall(r"\d+", tag or "")]
    return tuple(nums) if nums else (0,)


def is_newer_version(latest: str, current: str) -> bool:
    a = list(parse_semver(latest))
    b = list(parse_semver(current))
    size = max(len(a), len(b))
    a.extend([0] * (size - len(a)))
    b.extend([0] * (size - len(b)))
    return tuple(a) > tuple(b)


def resolve_github_token(saved_token: str = "") -> str:
    if saved_token.strip():
        return saved_token.strip()
    for env_key in ("MODELDOCK_GITHUB_TOKEN", "GH_TOKEN", "GITHUB_TOKEN"):
        val = os.environ.get(env_key, "").strip()
        if val:
            return val
    try:
        proc = subprocess.run(
            ["gh", "auth", "token"],
            capture_output=True,
            text=True,
            timeout=3,
            creationflags=CREATE_NO_WINDOW,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            return proc.stdout.strip()
    except Exception:
        pass
    return ""


def check_for_updates(repo_slug: str, saved_token: str = "", current_version: str = APP_VERSION) -> UpdateCheckResult:
    if not repo_slug or "/" not in repo_slug:
        return UpdateCheckResult("error", current_version, error="GitHub repository must be formatted as owner/repo.")

    url = f"https://api.github.com/repos/{repo_slug.strip()}/releases/latest"
    headers = {
        "User-Agent": f"{APP_NAME}/{current_version}",
        "Accept": "application/vnd.github+json",
    }
    token = resolve_github_token(saved_token)
    if token:
        headers["Authorization"] = f"Bearer {token}"

    try:
        req = urllib.request.Request(url, headers=headers)
        with urllib.request.urlopen(req, timeout=10) as resp:
            data = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        if exc.code == 404:
            return UpdateCheckResult(
                "error",
                current_version,
                error="Release not found (for private repos, add a GitHub token in Preferences or sign in via `gh auth login`).",
            )
        return UpdateCheckResult("error", current_version, error=f"GitHub HTTP {exc.code}: {exc.reason}")
    except Exception as exc:
        return UpdateCheckResult("error", current_version, error=str(exc))

    tag = str(data.get("tag_name") or "").strip()
    if not tag or not is_newer_version(tag, current_version):
        return UpdateCheckResult(
            "up_to_date",
            current_version=current_version,
            latest_version=tag or current_version,
            release_url=str(data.get("html_url") or ""),
        )

    asset_url = ""
    asset_name = ""
    for asset in data.get("assets") or []:
        name = str(asset.get("name") or "")
        if name.lower().endswith(".exe"):
            # Private repo asset downloads use the API asset URL with Accept: application/octet-stream.
            asset_url = str(asset.get("url") or asset.get("browser_download_url") or "")
            asset_name = name
            break

    return UpdateCheckResult(
        "update_available",
        current_version=current_version,
        latest_version=tag,
        asset_url=asset_url,
        asset_name=asset_name,
        release_url=str(data.get("html_url") or ""),
    )


def download_and_stage_update(result: UpdateCheckResult, saved_token: str = "") -> Path:
    if not result.asset_url:
        raise RuntimeError("No .exe asset attached to the latest GitHub release.")

    headers = {
        "User-Agent": f"{APP_NAME}/{APP_VERSION}",
        "Accept": "application/octet-stream",
    }
    token = resolve_github_token(saved_token)
    if token:
        headers["Authorization"] = f"Bearer {token}"

    tmp_dir = Path(tempfile.mkdtemp(prefix="modeldock-update-"))
    dest = tmp_dir / (result.asset_name or f"{APP_NAME}.exe")
    opener = urllib.request.build_opener(_StripAuthRedirectHandler())
    req = urllib.request.Request(result.asset_url, headers=headers)
    with opener.open(req, timeout=120) as resp, dest.open("wb") as fh:
        while True:
            chunk = resp.read(65536)
            if not chunk:
                break
            fh.write(chunk)
    return dest


def apply_update_and_restart(staged_exe: Path) -> None:
    if getattr(sys, "frozen", False):
        current_exe = Path(sys.executable).resolve()
        helper = staged_exe.parent / "apply-update.cmd"
        script = (
            "@echo off\r\n"
            "ping 127.0.0.1 -n 2 >nul\r\n"
            f'move /Y "{staged_exe}" "{current_exe}" >nul\r\n'
            f'start "" "{current_exe}"\r\n'
            'del "%~f0"\r\n'
        )
        helper.write_text(script, encoding="utf-8")
        subprocess.Popen(
            ["cmd.exe", "/c", str(helper)],
            creationflags=CREATE_NO_WINDOW | getattr(subprocess, "DETACHED_PROCESS", 0),
        )
    else:
        subprocess.Popen([sys.executable, str(Path(__file__).resolve().parent.parent / "main.py")])
