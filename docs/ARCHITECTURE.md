# Technical architecture

## Running foundation

```mermaid
flowchart LR
    User[Local terminal] --> CLI[Python CLI]
    CLI -->|status| Sensors[Windows RAM and NVIDIA VRAM]
    CLI -->|ask| Lease[Single generation per Windows session]
    Lease --> Probe[Check running and installed models]
    Probe --> Admission[Select a model within the memory budget]
    Sensors --> Admission
    Admission --> Ollama[Ollama on 127.0.0.1]
    Ollama --> Model[Local Qwen3 8B or 4B]
    Model -->|Text| CLI
```

| Path | Responsibility |
| --- | --- |
| `tuesday/__main__.py` | CLI commands, input validation, and orchestration |
| `tuesday/core/resources.py` | Windows RAM and NVIDIA VRAM readings, admission checks, and the per-session lease |
| `tuesday/core/inference.py` | Ollama HTTP adapter, candidate registry, and primary/fallback selection |
| `docs/` | Architecture and product requirements |

`status` is a deterministic read-only command. `ask` checks Ollama's installed and running models and samples memory. It tries the 8B candidate first and selects 4B if 8B is unavailable or exceeds the budget. It requires at least 3,072 MiB of available RAM and 1,024 MiB of additional VRAM above the candidate budget. The candidate budgets are estimates of 6,400 MiB and 3,600 MiB pending target-machine measurements.

The CLI sends a single prompt and returns text. It requests unload after each generation, checks that Ollama is idle before the next generation, and fails closed if telemetry is unavailable. The lease covers Tuesday processes in the same Windows session. It cannot coordinate with other apps using Ollama or the GPU. The first slice uses sampled headroom, so admission cannot guarantee a model fits if conditions change after sampling. [Ollama chat and unload options](https://docs.ollama.com/api/chat) · [Ollama running-model API](https://docs.ollama.com/api/ps)

## Voice preview

`voice-ask` and `voice-wake` default to open voice conversation on an unlocked Windows desktop. They capture audio in memory and end recording early after enough speech and about 1.1 seconds of quiet. Optional `--owner-only` mode uses speaker and code checks. Enrollment stores unit-normalized embeddings encrypted with Windows DPAPI for the current account.

```text
Microphone → optional CAM++ speaker match → local Whisper → optional fresh code check
           → shared local inference path → Windows SAPI speech
```

In owner-only mode, the speaker gate checks the full sample and both halves before transcription. The local transcription must begin with the displayed one-time code. A failed identity or code check ends the request silently. Both modes use the same resource checks and Ollama adapter as the text CLI. Windows lock checks protect capture, inference dispatch and spoken output. [CAM++ ONNX release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) · [Whisper tiny.en export](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html)

| Module | Responsibility |
| --- | --- |
| `tuesday/voice/audio.py` | Microphone capture, speaker embeddings, and local speech recognition |
| `tuesday/voice/profile.py` | Windows-user-encrypted enrollment storage |
| `tuesday/voice/session.py` | Enrollment, speaker checks, and one-time code validation |
| `tuesday/voice/windows.py` | Desktop state checks and local speech output |
| `tuesday/voice/wake.py` | Opt-in CPU keyword detection, mute and lock handling, and hands-free turn control |

`voice-wake` runs an English Zipformer keyword spotter on one CPU thread. A local Vosk model checks short utterances against a wake-only vocabulary as a backup. Whisper transcribes the question after the tone. In owner-only mode, the backup checks the speaker before phrase recognition, and a verified wake voice receives a fresh code before the tone. Optional `voice-refine` adds encrypted wake-specific embeddings. Muting or locking closes capture and suppresses spoken output. [Sherpa-ONNX keyword spotting](https://k2-fsa.github.io/sherpa/onnx/kws/index.html) · [Vosk models](https://alphacephei.com/vosk/models)

## Windows tray and conversation

The tray window runs in the current Windows user session. The voice worker shares the console wake detector and microphone lease. It reuses local Ollama or starts the portable runtime on loopback when needed. It terminates only a server it started.

One accepted wake opens a conversation. Each reply reopens the microphone for a follow-up, with four recent question-and-reply pairs passed to local Ollama. The in-memory history expires when the listener times out, the user ends the conversation, or Windows locks. Muting and quitting stop capture and suppress pending spoken replies. The Windows Startup shortcut launches the tray in the user's session at sign-in.

## Planned service boundaries

```mermaid
flowchart LR
    Mic[Microphone] --> Wake[Local wake detector]
    Wake --> Owner[Per-utterance owner and replay checks]
    Owner -->|Accepted in unlocked session| ASR[Local speech recognition]
    ASR --> Gateway[Authenticated command gateway]
    Desktop[Desktop client] --> Gateway
    Mobile[iPhone client] --> Gateway
    Gateway --> Router[Intent router]
    Router --> Model[Local inference and resource governor]
    Router --> Policy[Independent action policy]
    Model -->|Typed action proposal| Policy
    Policy -->|Authorized| Tools[Allowlisted worker]
    Model -->|Reply| Voice[Local speech synthesis]
    Tools --> Events[Status and audit events]
    Model --> Events
    Events --> Desktop
    Events --> Mobile
    Trading[Independent paper trading service] --> Events
```

| Planned package | Responsibility |
| --- | --- |
| `tuesday/voice/` | Wake word, owner enrollment and speaker checks, transcription, speech synthesis |
| `tuesday/security/` | Windows session state, protected enrollment data, authentication, and action authorization |
| `tuesday/core/routing/` and `tuesday/core/tools/` | Deterministic commands, model-based intent selection, typed execution |
| `tuesday/desktop_surface/` and `tuesday/mobile/` | Desktop and authenticated iPhone clients served by a local gateway |
| `tuesday/vision/`, `tuesday/intelligence/`, and `tuesday/integrations/codex/` | On-demand vision, attributed online retrieval, and authorized Codex delegation |
| `tuesday/trading/` | Paper-only market processing, risk checks, and simulated orders in a separate service |
| `benchmarks/` | Reproducible workload measurements and candidate model results |

Voice requests pass owner verification before transcription, replies, or actions. During a locked session the voice path stays silent. Windows Hello handles unlocking. Typed tools require a separate policy decision, so model output has no direct execution path. Voice, GPU inference, and desktop workloads can throttle independently of the paper trading risk service.

Further work includes measuring the 8B candidate, field-testing hands-free activation and owner verification, and adding dedicated replay and synthetic-voice detection, desktop and mobile interfaces, and paper trading.
