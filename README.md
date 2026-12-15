<p align="center">
  <img src="assets/modeldock.png" alt="ModelDock icon" width="96" height="96">
</p>

<h1 align="center">ModelDock</h1>

<p align="center">
  A lightweight Windows desktop launcher and system-tray manager for local AI models: <code>llama.cpp</code> GGUF models, vision models, video and image generators, and custom local servers.
</p>

## What it does

ModelDock gives you one pin-to-taskbar Windows app to pick a local model, download new GGUFs from Hugging Face, check whether a model fits in your GPU's free VRAM right now, start or stop the background server, and open your preferred browser WebUI.

- **Native Windows system tray:** Built directly on Win32 `Shell_NotifyIconW`. Closing the window minimizes to the notification area by default (configurable in **Tools -> Preferences** along with **Start minimized to system tray**). Right-click menu items (`Open ModelDock`, `Start/Stop Server`, `Open WebUI`, `Download Models Online...`, `Check for Updates`, `Preferences`, `About`, `Exit`) open standalone dialogs without forcing the main window open.
- **Hugging Face Model Hub (`Models -> Download Models Online...`):** Instant live-search indexing as you type (no Search button needed), split `Repository` and `Author` columns, a yellow star indicator marking models and quantizations recommended for your GPU's VRAM balance, tag/parameter/GPU-VRAM filters, an opt-in **Show NSFW models** toggle (off by default), Hugging Face Access Token sign-in for gated models, and HTTP `Range` pause, resume, cancel, live net/disk speed (Bytes or Bits), ETA, and automatic model registration (including companion `mmproj` vision projectors).
- **Categorized Preferences (`General`, `Downloads`, `Server & AI`, `Updates`):** Configure the models download directory, optional prompt-on-download folder picker, regional CDN/HF-Mirror/Custom download server, minimum bandwidth auto-reconnect, maximum bandwidth throttle limit, Bytes vs Bits transfer rate units, WebUI launcher/URL, local `llama-server.exe` defaults, MCP config export, and GitHub release updates.
- **Works with any local model:** Launch any GGUF LLM or VLM via `llama-server.exe`, or register video generators, image generators, and custom local server scripts (`ComfyUI`, Python, Batch).
- **Runtime tuning on the main bar:** Switch context length (`8K` to `128K`), toggle Flash Attention (`-fa on|off`), pick KV cache precision (`f16`, `q8_0`, `q4_0`), or enable Low-VRAM / Coexist mode for partial CPU offload when other apps need GPU memory.
- **Open WebUI ready (or built-in `llama-server` UI fallback):** Auto-detects a local Open WebUI install (`Start-OpenWebUI.bat` or `open-webui.exe`) for clean, low-overhead chat with zero baseline prompt bloat, and falls back to `http://127.0.0.1:8080` when no external UI is configured.
- **Live VRAM and context indicator:** A status circle in the bottom-left corner polls `nvidia-smi` and the running server's `/slots` endpoint:
  - Green: enough free VRAM to launch, or model is running cleanly.
  - Red: free VRAM is below the estimated footprint (lower context, switch KV cache to `q4_0`, or enable Low-VRAM mode).
  - Yellow: active context window is filling up (default threshold: 75%).
- **Persistent background state:** Servers run detached from the UI. Closing or minimizing ModelDock leaves your model running; reopening it keeps the primary button on **Stop**.
- **Built-in `ModelDock-Tools` MCP server:** Connect an MCP-compatible AI assistant to inspect GPU VRAM, edit model settings, calculate GPU-appropriate defaults, and start or stop local servers over stdio (`ModelDock.exe --mcp`).
- **Portable custom data directory & clean taskbar pinning:** Set `MODELDOCK_DATA_DIR`, place a `modeldock-data-dir.txt` file next to `ModelDock.exe`, or set `HKCU\Software\ModelDock\DataDir` to keep all configs, GUI state, logs, caches, and downloaded model `instances` on another drive. Explicit `AppUserModelID` binding keeps pinned taskbar shortcuts grouped onto a single icon.
- **Native Windows feel:** Win32 dialogs, **System / Light / Dark (Night Mode)** theme support with Windows 11 dark title bars, smooth fade transitions on windows, dialogs, menus, and right-click context menus (respecting Windows Animation Effects), Start-on-boot registry toggle, GitHub Releases updater, and 12 built-in languages.

## Quick start (Windows)

1. Download `ModelDock.exe` from the [latest GitHub Release](https://github.com/RealAnxiousGit/ModelDock/releases/latest) and put it anywhere convenient (or pin it to your taskbar).
2. Open **Tools -> Preferences -> Server & AI** and set the path to your `llama-server.exe` (ModelDock auto-detects `llama-server.exe` if it is on `PATH` or in a nearby `bin\llama-cpp\` folder). Configure your download folder, server region, or bandwidth limits under **Tools -> Preferences -> Downloads**.
3. Download a model via **Models -> Download Models Online...**, import an existing file via **Models -> Import Model...**, or click **Models -> Scan Installed Models** to scan standard local folders (`Documents\ModelDock\instances`, `models\`, `~/models`, `~/.cache/lm-studio/models`).
4. Pick a model, choose Context Size, Flash Attention, and KV Cache, optionally check **Also open the GUI in my web browser**, and click **Start**.

## Connecting `ModelDock-Tools` (MCP)

Open **Tools -> Preferences** and click **Copy MCP Server Configuration**, then paste it into your client's `mcp_config.json`:

```json
{
  "mcpServers": {
    "ModelDock-Tools": {
      "command": "C:\\path\\to\\ModelDock.exe",
      "args": ["--mcp"]
    }
  }
}
```

Exposed tools:

| Tool | Purpose |
| --- | --- |
| `modeldock_get_status` | Live GPU VRAM/temperature/utilization, running server state, active context fill, and per-model readiness |
| `modeldock_list_models` | List all configured models and their parameters |
| `modeldock_update_model` | Update context size, Flash Attention, KV cache K/V, GPU layers, alias, port, or launch command |
| `modeldock_get_preferences` | Read global ModelDock preferences (redacting any saved token) |
| `modeldock_update_preferences` | Update global defaults such as Low-VRAM mode, VRAM buffer, Web UI path/URL, or startup checks |
| `modeldock_optimize_for_gpu` | Inspect live GPU VRAM and recommend (or apply) balanced, max-context, or low-VRAM settings |
| `modeldock_control_server` | Start, stop, or restart a configured local model server |

## Menus and tools

- **Models:** Import Model, Model Settings, Download Models Online, Scan Installed Models, Remove Selected Model, Exit. Right-click any row in the model list for quick actions.
- **Tools:** Preferences (`General`, `Downloads`, `Server & AI`, `Updates`), Open Web UI, Import from Agent, View Server Logs, GPU / VRAM Usage, Restart Server.
- **Help:** Quick-Start Guide, Check for updates, About.

## Languages

ModelDock uses blank-line-separated English/translation files in [`lang/`](lang/) and defaults to the active Windows UI language via `GetUserDefaultUILanguage()`:

`en`, `es`, `pt`, `fr`, `de`, `it`, `nl`, `pl`, `tr`, `ru`, `ja`, `zh`.

## Build from source

Requires Windows 10/11 and Python 3.11+:

```powershell
git clone https://github.com/RealAnxiousGit/ModelDock.git
cd ModelDock
python -m pip install -r requirements.txt
python -m unittest discover -s tests -v
python build.py
```

`build.py` writes the standalone executable to `dist\ModelDock.exe` and registers a Start Menu shortcut (pass `--no-shortcut` to skip shortcut creation, or `--copy-to <dir>` to copy the built binary).

## License

[MIT](LICENSE)
