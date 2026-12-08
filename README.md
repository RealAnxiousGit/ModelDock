<p align="center">
  <img src="assets/modeldock.png" alt="ModelDock icon" width="96" height="96">
</p>

<h1 align="center">ModelDock</h1>

<p align="center">
  A lightweight Windows desktop launcher for local AI models: <code>llama.cpp</code> GGUF models, vision models, video and image generators, and custom local servers.
</p>

## What it does

ModelDock gives you one pin-to-taskbar Windows window to pick a local model, check whether it fits in your GPU's free VRAM right now, start or stop the background server, and open your preferred browser UI.

- **Works with any local model:** Launch any GGUF LLM or VLM via `llama-server.exe` (with automatic `mmproj` vision projector and speculative draft pairing), or register video generators, image generators, and custom local server scripts (`ComfyUI`, `Wan`, `LTX`, `vLLM`, Python/Batch launchers).
- **Runtime tuning on the main bar:** Switch context length (`8K` to `128K`), toggle Flash Attention (`-fa on|off`), pick KV cache precision (`f16`, `q8_0`, `q4_0`), or enable Low-VRAM / Coexist mode for partial CPU offload when other apps need GPU memory.
- **Live VRAM and context indicator:** A status circle in the bottom-left corner polls `nvidia-smi` and the running server's `/slots` endpoint:
  - Green: enough free VRAM to launch, or model is running cleanly.
  - Red: free VRAM is below the estimated footprint (lower context, switch KV cache to `q4_0`, or enable Low-VRAM mode).
  - Yellow: active context window is filling up (default threshold: 75%).
- **Persistent background state:** Servers run detached from the UI. Closing ModelDock leaves your model running; reopening it detects the active server and keeps the primary button on **Stop**.
- **Built-in `ModelDock-Tools` MCP server:** Connect an MCP-compatible AI assistant to inspect GPU VRAM, edit model settings, calculate GPU-appropriate defaults, and start or stop local servers over stdio (`ModelDock.exe --mcp`).
- **Native Windows feel:** Win32 dialogs, smooth fade transitions on windows, dialogs, menus, and right-click context menus (respecting Windows Animation Effects), Start-on-boot registry toggle, GitHub Releases updater, and 12 built-in languages.

## Quick start (Windows)

1. Download `ModelDock.exe` from the [latest GitHub Release](https://github.com/RealAnxiousGit/ModelDock/releases/latest) and put it anywhere convenient (or pin it to your taskbar).
2. Open **Tools -> Preferences -> Server & Updates** and set the path to your `llama-server.exe` (ModelDock auto-detects `llama-server.exe` if it is on `PATH` or in a nearby `bin\llama-cpp\` folder).
3. Add models via **Models -> Import Model...** (pick a `.gguf` file, a model folder, or a custom server launch command), or click **Models -> Scan Installed Models** to scan standard local model folders (`models\`, `~/models`, `~/.cache/lm-studio/models`).
4. Pick a model, choose Context Size, Flash Attention, and KV Cache, optionally check **Also open the GUI in my web browser**, and click **Start**.

By default, opening the Web UI navigates to your configured `Preferred GUI` launcher or URL (falling back to `llama-server`'s built-in browser UI at `http://127.0.0.1:8080`).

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

- **Models:** Import Model, Model Settings, Scan Installed Models, Remove Selected Model, Exit. Right-click any row in the model list for the same quick actions.
- **Tools:** Preferences, Open Web UI, Import from Agent (sync skills, rules, MCP configs, and memories from Antigravity, Claude Code, Codex/Cursor, or DeepSeek Harness), View Server Logs, GPU / VRAM Usage, Restart Server.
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
