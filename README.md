# Project Tuesday

Tuesday is a local-first Windows assistant. The first build is a Python CLI for resource checks and one-turn local conversation.

## Run the foundation

Use Windows 11 and Python 3.10 or later. The CLI has no Python package dependencies. Run these commands from the repository root. If `py` cannot find Python, invoke the installed `python.exe` directly in its place.

```powershell
py -3.10 -m tuesday status
```

For conversation, install Ollama for Windows and run it locally on the default port. Before starting Ollama, set `OLLAMA_NO_CLOUD=1` and point `OLLAMA_MODELS` to a model cache directory on the D: drive. Keep other Ollama jobs stopped while using this prototype. Download the 4B candidate first. The 8B candidate is optional and takes priority when installed and admitted. [Ollama setup and settings](https://docs.ollama.com/faq)

```powershell
ollama pull qwen3:4b-q4_K_M
# Optional
ollama pull qwen3:8b-q4_K_M

py -3.10 -m tuesday ask "Explain what VRAM is in two sentences."
```

The status command works without Ollama. Conversation requires a supported model and readable RAM and NVIDIA VRAM telemetry. Downloads require internet access. Generation uses the local Ollama server.

### Portable Ollama

You can extract the official Windows AMD64 standalone archive into `models/cache/runtime/` with `ollama.exe` at the root of that directory. Start the local server in a dedicated terminal. It binds to loopback, disables cloud features, and stores models in the ignored `models/cache/weights/` directory. Press Ctrl+C in that terminal to stop it. [Ollama Windows standalone setup](https://docs.ollama.com/windows#standalone-cli)

```powershell
.\scripts\start-ollama.ps1
```

In a second terminal, download a model or run Tuesday. If the Python launcher cannot find your interpreter, replace `py -3.10` with the full path to `python.exe`.

```powershell
.\models\cache\runtime\ollama.exe pull qwen3:4b-q4_K_M
py -3.10 -m tuesday ask "Explain what VRAM is in two sentences."
```

- [Technical architecture](docs/ARCHITECTURE.md)
- [Product and local AI specification](docs/PROJECT_TUESDAY_LOCAL_AI_SPEC.md)
