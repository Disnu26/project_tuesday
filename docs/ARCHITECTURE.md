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

## Owner-only voice preview

`voice-enroll` captures three short samples and stores only unit-normalized speaker embeddings. Windows DPAPI encrypts them for the current account. `voice-ask` checks the active, unlocked desktop and captures up to nine seconds in memory, ending early after enough speech and about 1.1 seconds of quiet.

```text
Microphone → CAM++ speaker match → local Whisper → fresh code check
           → shared local inference path → Windows SAPI speech
```

The speaker gate checks the full sample and both halves before transcription. The local transcription must begin with the displayed one-time code. A failed identity or code check ends the request silently. The question goes through the same resource checks and Ollama adapter as the text CLI. Windows lock checks protect capture, inference dispatch and spoken output. The preview threshold is an initial setting. Test it with the enrolled owner, unfamiliar voices, and replay attempts on the target microphone before trusting its accuracy. [CAM++ ONNX release](https://github.com/k2-fsa/sherpa-onnx/releases/tag/speaker-recongition-models) · [Whisper tiny.en export](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/whisper/tiny.en.html)

| Module | Responsibility |
| --- | --- |
| `tuesday/voice/audio.py` | Microphone capture, speaker embeddings, and local speech recognition |
| `tuesday/voice/profile.py` | Windows-user-encrypted enrollment storage |
| `tuesday/voice/session.py` | Enrollment, speaker checks, and one-time code validation |
| `tuesday/voice/windows.py` | Desktop state checks and local speech output |
| `tuesday/voice/wake.py` | Opt-in CPU keyword detection, mute and lock handling, and hands-free turn control |

`voice-wake` runs an English Zipformer keyword spotter on one CPU thread. A matching keyword supplies up to two seconds of in-memory audio to the speaker verifier. If Zipformer misses a short utterance, the backup verifies its speaker first and uses local Whisper to check for “Hey Tuesday.” Optional `voice-refine` checks three wake samples against the general enrollment and adds encrypted wake-specific embeddings. Only a verified wake voice receives a fresh spoken challenge. The wake stream closes before Tuesday speaks, and the subsequent command uses the general speaker references and code checks. Whisper loads when first needed by a verified speaker. Muting or locking closes capture and suppresses spoken output. [Sherpa-ONNX keyword spotting](https://k2-fsa.github.io/sherpa/onnx/kws/index.html)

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
