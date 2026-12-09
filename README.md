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

For enrollment and questions, press Enter and wait for **Speak now**. Read the full sentence during each enrollment prompt. For questions, say the six displayed digits one at a time, then ask your question in the same recording window. Tuesday verifies the speaker before transcription and checks the code before sending the question to local Ollama. Accepted replies use an installed female Windows SAPI voice. Run `voice-forget` to remove your Windows-user-encrypted profile. Raw recordings are kept in memory for processing.

If enrollment rejects a sample, run `.\.venv\Scripts\python.exe -m tuesday voice-check` to check the capture and get a specific error. Use `.\.venv\Scripts\python.exe -m sounddevice` to list inputs and pass `--device INDEX` to the voice commands to select one. Use the same device for enrollment and questions.

This preview uses English. Speaker matching and the changing code help reject other voices and fixed recordings. Mixed-speaker rejection and resistance to synthetic voices need testing.

### Hands-free wake preview

Keep the local Ollama server running. After enrolling, start the listener from any PowerShell window in the project directory.

```powershell
.\.venv\Scripts\python.exe -m tuesday voice-wake
```

Wait for **Listening for "Hey Tuesday"**, say **Hey Tuesday**, and pause. Once the wake voice matches your enrollment, Tuesday displays a fresh code in the terminal and reads it aloud. After the tone, repeat the digits and ask your question. Tuesday verifies this recording separately before sending it to the model and returns to wake listening after the turn.

Press **M** in the listener window to mute or resume the microphone, or **Ctrl+C** to stop. The listener pauses while Windows is locked and resumes after you unlock. It can listen while the display is off if Windows stays awake. Start the listener with the same `--device` option you used for enrollment, if any. On a checkout missing the wake model, rerun `scripts/setup-voice.ps1`.

To personalize wake recognition, stop the listener and run `.\.venv\Scripts\python.exe -m tuesday voice-refine`. At each **Speak now** prompt, say **Hey Tuesday** three times with short pauses. The longer recording gives the speaker model more evidence to compare with your existing enrollment. If a sample fails, retry that sample. The three accepted wake embeddings are stored encrypted when you finish. Start `voice-wake` again to try the personalized profile. Running `voice-enroll` again replaces both the general and wake samples.

For voice questions, read the digits and continue directly into your question. Once enough speech is captured, about 1.1 seconds of quiet can end the recording early. Spoken replies use short, plain-language answers. The same speaker and code checks apply before a reply.

If the wake detector misses a short utterance, Tuesday can check it with local speech recognition after it matches your enrolled voice. The backup accepts just **Hey Tuesday**, so pause before you ask anything. Both paths still require the fresh code and a separately verified question.

If wake detection stalls, stop the listener and restart it with `.\.venv\Scripts\python.exe -m tuesday voice-wake --diagnostics`. Reproduce the failure and press **Ctrl+C**. Share the `logs/voice-wake-*.jsonl` file named in the terminal. It includes audio levels, primary and backup detection, verification outcomes, and timing. It omits audio, transcripts, replies, verification codes, and voice embeddings. Logging is off by default.

- [Technical architecture](docs/ARCHITECTURE.md)
- [Product and local AI specification](docs/PROJECT_TUESDAY_LOCAL_AI_SPEC.md)
