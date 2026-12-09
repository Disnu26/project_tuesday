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

## Voice preview

### Run Tuesday in the Windows tray

On a new checkout, run `.\scripts\setup-voice.ps1` before starting the tray app. Run `.\scripts\start-tuesday.ps1 -InstallStartup` to launch Tuesday now and start it at future Windows sign-ins. The tray icon is a **T** next to the clock, sometimes under the **^** overflow menu. Hover to see the current state. Right-click to mute the microphone, end the current conversation, or quit.

Say **Hey Tuesday** once and ask a question after the tone. After each reply, the next tone opens a follow-up window for about 30 seconds. Say **Stop listening** to end the conversation, or let the window expire. Tuesday discards the conversation when it ends. It pauses when Windows locks and resumes after you unlock.

Run `.\scripts\start-tuesday.ps1` for a one-time launch, or `.\scripts\start-tuesday.ps1 -RemoveStartup` to remove the sign-in shortcut. Quit from the tray to stop the current session. The tray reuses an existing local Ollama instance or starts the portable copy on loopback. Startup errors appear in `logs/tray.log`.

### Console voice

Start Ollama and open PowerShell in the project directory. On a new checkout, run .\scripts\setup-voice.ps1 to install the voice dependencies and local models.

```powershell
.\.venv\Scripts\python.exe -m tuesday voice-wake
```

Wait for **Listening for "Hey Tuesday"**, say **Hey Tuesday**, and pause. After the tone, ask your question in English. Tuesday speaks the reply and returns to listening. Anyone near the microphone can use voice conversation while Windows is unlocked. If the keyword detector misses a short utterance, the local backup can recognize **Hey Tuesday**, **Hi Tuesday**, **Hello Tuesday**, or **Tuesday** by itself. For a single push-to-talk question, run `voice-ask` and wait for **Speak now**.

Press **M** in the listener window to mute or resume, or **Ctrl+C** to stop. The listener pauses while Windows is locked and resumes after you unlock. It can listen while the display is off if Windows stays awake. Use `.\.venv\Scripts\python.exe -m sounddevice` to list inputs, and pass `--device INDEX` to select one. Run `voice-check` to check the selected input.

For troubleshooting, start `voice-wake --diagnostics`, reproduce the issue, and press **Ctrl+C**. Share the `logs/voice-wake-*.jsonl` file named in the terminal. It contains audio levels, detection results, and timing. It omits audio, transcripts, replies, verification codes, and voice embeddings. Logging is off by default.

### Optional owner-only mode

Run `voice-enroll` and follow the three prompts to create an encrypted owner profile. Add `--owner-only` to `voice-wake` or `voice-ask` to enable speaker matching and the six-digit code. In this mode, read the digits and continue directly into your question. Run `voice-refine` to collect three wake samples by saying **Hey Tuesday** three times per prompt. Run `voice-forget` to remove the profile.

- [Technical architecture](docs/ARCHITECTURE.md)
- [Product and local AI specification](docs/PROJECT_TUESDAY_LOCAL_AI_SPEC.md)
