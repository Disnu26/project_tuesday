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

The next implementation milestone is to measure real 4B and 8B inference and extend resource admission using those measurements. Voice enrollment, replay checks, desktop and mobile interfaces, and trading are planned components.
