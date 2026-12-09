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

## Owner-only voice preview

Run these commands in an unlocked Windows desktop with an available microphone and speakers. Start Ollama first. Voice setup downloads the models into the ignored local cache. The voice commands use the project virtual environment.

```powershell
.\scripts\setup-voice.ps1 -Python "$env:LOCALAPPDATA\Programs\Python\Python310\python.exe"
.\.venv\Scripts\python.exe -m tuesday voice-enroll
.\.venv\Scripts\python.exe -m tuesday voice-ask
```

Read the three enrollment sentences when prompted. For each voice question, press Enter, say the six displayed digits one at a time, then ask your question in the same recording window. Tuesday verifies the speaker before transcription and checks the code before sending the question to local Ollama. Accepted replies use an installed female Windows SAPI voice. Run `voice-forget` to remove your Windows-user-encrypted profile. Raw recordings are kept in memory for processing.

This preview uses English and a single push-to-talk turn. Speaker matching and the changing code help reject other voices and fixed recordings. Accuracy on your microphone, mixed-speaker rejection, and resistance to synthetic voices need testing. Hands-free wake is a later phase.

- [Technical architecture](docs/ARCHITECTURE.md)
- [Product and local AI specification](docs/PROJECT_TUESDAY_LOCAL_AI_SPEC.md)
