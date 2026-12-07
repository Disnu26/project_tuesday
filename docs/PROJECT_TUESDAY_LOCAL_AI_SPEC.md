# PROJECT TUESDAY — Local AI & Resource Governor Specification

**Version:** 1.0 | **Status:** Proposed implementation specification for Codex  
**Scope:** Local inference, quantized model routing, and resource management. This supplements the master PRD/TAD and trading specification; it does not replace them.

## 1. Product requirements (PRD)

TUESDAY is a private, single-owner Windows assistant with local intelligence, a female voice, owner verification, online knowledge updates, system control, an animated desktop, secure iPhone connectivity, and future trading capabilities. Software development is delegated to Codex rather than requiring a coding-specialized local LLM. No mandatory paid inference API or subscription is permitted. Internet access is allowed for news, research, model downloads and explicitly authorized Codex tasks. Existing internet, electricity, and potential third-party service costs are excluded from the zero-subscription target.

### Target host

| Component | Specification |
|---|---|
| OS | Windows 11 |
| CPU | AMD Ryzen 7 (exact SKU to be detected) |
| RAM | 24 GB |
| GPU | NVIDIA RTX 5050, 8 GB VRAM |
| Project root | `D:\Project Tuesday` |
| Owner interface | Desktop, voice, iPhone |
| Storage | Detect available space; put model files on D: where supported |

### Functional requirements

- FR-01: Run general conversation, intent recognition, structured tool selection and research synthesis locally.
- FR-02: Use quantized models by default. Support switching models without restarting the entire assistant.
- FR-03: Execute common deterministic commands without LLM inference where safe and unambiguous.
- FR-04: Expose live resource usage, model state, task status, and verified outputs to the animated desktop and authenticated mobile interface.
- FR-05: Provide hands-free activation on an awake laptop and respond to voice commands only after verifying the enrolled owner. Verify every utterance, including follow-up commands. Synthesize a consistent female voice locally.
- FR-06: Retrieve online knowledge from timestamped, attributed sources; do not automatically retrain or modify the LLM based on web content.
- FR-07: Delegate authorized software tasks to Codex through a supported interface; preserve review and approval before applying code changes.
- FR-08: Keep intraday NSE/BSE and Forex paper trading services independent of the assistant's model lifecycle. Quantitative models and risk checks run independently of the LLM. No live trading in this scope.
- FR-09: Support resource-aware desktop animation and on-demand screen understanding.
- FR-10: Fail safely when resources, model availability, network access or authentication are inadequate.

## 2. Technical architecture (TAD)

```mermaid
flowchart TD
  U[Voice / desktop / iPhone] --> A[Authentication and command gateway]
  A --> R[Intent and task router]
  R --> D[Deterministic command handlers]
  R --> M[Local model manager]
  M --> L[Ollama or llama.cpp adapter]
  R --> W[Online retrieval / Codex adapter]
  D --> P[Independent action policy]
  M --> P
  W --> P
  P --> T[Typed tools and execution workers]
  G[Resource governor] --> M
  G --> V[Voice and vision workers]
  G --> H[Animated desktop]
  T --> E[Event bus and audit log]
  M --> E
  E --> H
  E --> I[Authenticated mobile UI]
  B[Independent paper trading and risk service] --> E
```

### 2.1 Model portfolio

| Tier | Candidate | Quantization | Loading policy |
|---|---|---|---|
| Primary | Qwen3 8B or benchmarked equivalent | GGUF Q4_K_M | Load for conversation and complex tool routing; retain briefly if resources allow |
| Fallback | Qwen3 4B or benchmarked equivalent | GGUF Q4_K_M | Use for constrained resources or latency-sensitive tasks |
| Optional deep reasoning | Compatible 14B model | GGUF Q4_K_M | Disabled initially; CPU/GPU offload only after benchmark |
| Vision | Small compatible multimodal model | Supported quantized format | On demand; unload or pause text model if needed |
| Speech recognition | faster-whisper base/small candidate | CPU INT8 initially | On demand |
| Speech synthesis | Kokoro-82M or equivalent female voice | Runtime-supported | CPU initially |
| Wake word | openWakeWord or equivalent | Lightweight | Always on while enabled |
| Speaker verification | ECAPA-TDNN or equivalent | Runtime-supported | On wake/command; not sole authorization for sensitive operations |
| Trading ML | XGBoost, Random Forest or equivalent | Not LLM quantization | CPU inference during paper sessions; training scheduled separately |

Model choices are candidates, not pinned releases. Verify licenses, native Windows support, tool calling, NVIDIA driver/CUDA compatibility, exact model manifests and actual benchmarks before selecting production defaults. Do not install both inference runtimes unless there is a demonstrated need. Prefer Ollama for initial integration or llama.cpp if explicit memory/offload control is required. Provide an adapter so either runtime can be replaced.

### 2.2 Memory planning

These are illustrative model-weight sizes, not measured allocation or guaranteed fit. Runtime buffers, KV cache, vision encoders, Windows display usage and other GPU applications are additional. GB here is decimal; normalize actual monitoring units explicitly.

| Model | Quantization | Approximate weights |
|---|---|---:|
| 4B | Q4 | 2.5 GB |
| 7B | Q4 | 4.4 GB |
| 8B | Q4 | 4.9 GB |
| 8B | Q5 | 5.5 GB |
| 8B | Q6 | 6.5 GB |
| 8B | FP16 | 16 GB |
| 14B | Q4 | 9 GB |

Start with a 4096-token context; increase to 8192 only if quality and resource tests justify it. Enable Flash Attention and quantized KV cache only when supported by the selected runtime and model. Verify effective configuration from runtime logs. Never assume that a model fitting by weight size alone fits in GPU memory.

### 2.3 Proposed configuration

```yaml
inference:
  provider: ollama
  primary_model: qwen3-8b-q4-k-m  # logical alias; resolve to verified installed manifest
  fallback_model: qwen3-4b-q4-k-m
  optional_deep_model_enabled: false
  max_resident_large_models: 1
  context_tokens: 4096
  max_output_tokens: 1024
  idle_unload_seconds: 300
  allow_cpu_offload: true
  flash_attention: auto
  kv_cache_quantization: auto
  allow_cloud_llm_fallback: false
resource_governor:
  sample_interval_seconds: 2
  target_free_vram_mib: 1024
  minimum_available_ram_mib: 3072
  sustained_pressure_samples: 3
  recovery_samples: 10
  desktop_idle_fps: 15
  desktop_active_fps: 30
  pause_heavy_jobs_on_battery: true
  pause_training_during_market_session: true
trading:
  mode: paper
  live_execution_enabled: false
  risk_service_independent: true
security:
  require_confirmation_for_sensitive_actions: true
  automatic_executable_updates: false
  allow_online_retrieval: true
```

All thresholds are proposed starting points, adjustable after measurement. GPU headroom is a target, not a guarantee; the governor must use actual free memory and conservative admission control. Do not silently change model, quantization, or context limits in ways that invalidate a pending sensitive action.

### 2.4 Model manager and routing

- Use an explicit model registry containing logical ID, runtime model identifier, checksum or immutable manifest, license, parameter count, quantization, context support, measured peak memory, supported modalities and benchmark results.
- Route exact, allowlisted commands (e.g. read CPU temperature, open an approved application) to typed deterministic handlers. Ambiguous requests go to the LLM or require clarification.
- Route general conversation, online source synthesis and tool selection to the primary model; use fallback when the governor denies primary admission or the user selects efficiency mode.
- Serialize large-model loading via an exclusive lease. Drain or cancel active requests before unloading. Verify unload or memory recovery before admitting the next model. Bound queues and apply timeouts.
- Optional 14B and vision jobs must check free RAM, VRAM, thermal state, trading workload and foreground applications. Never load them merely because the primary model is uncertain.
- Limit context using recent conversation, retrieved memory and concise summaries; preserve current user instructions and policy. Treat retrieved content as untrusted data.
- Use JSON-schema typed tool calls, strict parsing and independent policy checks; invalid calls are rejected, not executed as arbitrary shell text. Limit repair retries. No model can grant itself permissions.

### 2.5 Resource governor

Collect CPU/RAM/process metrics with psutil, NVIDIA GPU/VRAM data through NVML where available, and supported thermal metrics through an appropriate Windows sensor provider. Treat unavailable sensors as unknown, not zero. Detect exact CPU, driver, runtime and storage configuration on startup.

| Condition | Required action |
|---|---|
| Normal | Admit requested model within measured capacity |
| VRAM pressure | Reject new heavy jobs; reduce animation; drain and unload inactive models; choose smaller model |
| RAM pressure | Stop optional batch/training work; shrink context or reject requests; avoid paging thrash |
| Thermal pressure | Reduce assistant workload; use manufacturer-supported limits and avoid unsupported voltage/fan changes |
| Battery or gaming mode | Reduce FPS, defer training and heavy vision, use smaller model or CPU tools |
| Active paper trading | Preserve data ingestion, risk checks, simulated order monitoring and journal integrity |
| Runtime failure | Log cause, release lease, offer fallback; never report a failed action as successful |
| Resource recovery | Restore workloads gradually with hysteresis; avoid repeated model swapping |

The governor manages TUESDAY's own workloads first. Do not terminate unrelated user apps, change BIOS settings or alter hardware power limits without explicit authorization and supported interfaces. Trading risk and order reconciliation must not be suspended to free resources. If the machine cannot sustain safe paper execution, block new orders and mark monitoring degraded.

### 2.6 Internal interfaces

Illustrative Python contracts; implement using typed dataclasses or Pydantic and dependency injection.

```python
class InferenceProvider(Protocol):
    async def load(self, model_id: str) -> None: ...
    async def generate(self, request: InferenceRequest) -> InferenceResult: ...
    async def unload(self, model_id: str) -> None: ...
    async def health(self) -> ProviderHealth: ...

class ResourceGovernor(Protocol):
    async def snapshot(self) -> ResourceSnapshot: ...
    async def admit(self, job: JobRequirements) -> AdmissionDecision: ...
    async def release(self, lease_id: str) -> None: ...
```

Define `InferenceRequest` (request ID, model alias, messages, context limit, tools, timeout), `InferenceResult` (text, typed tool requests, timing, token counts where available, error), `ResourceSnapshot` (timestamp, CPU, available RAM, GPU VRAM, thermal state, battery, foreground mode), `AdmissionDecision` (allowed, reason, lease ID, fallback suggestion), and versioned events. Do not return hidden model reasoning; report actual observable action stages and tool outcomes.

Example desktop event:

```json
{
  "schema_version": 1,
  "event_type": "model.status",
  "request_id": "example-request",
  "timestamp": "2026-12-07T00:00:00Z",
  "state": "loading",
  "model_alias": "primary",
  "message": "Loading local model",
  "privacy_class": "internal"
}
```

Use a local authenticated API (FastAPI/WebSocket is a proposed option), with a bounded event queue and replay-safe IDs. Bind to loopback by default; mobile access uses authenticated encrypted transport, not a public inference endpoint. The dashboard should show actual telemetry and stage transitions; never fabricate progress or display private transcripts by default while locked or sharing the screen.

### 2.7 Owner-only voice activation

- Enroll the owner's voice from multiple samples in an authenticated Windows session. Process audio on-device, protect the enrollment profile with Windows credential-backed encryption, and let the owner revoke or replace it. Discard raw audio by default.
- Keep wake-word detection lightweight. After activation, verify the speaker on the command audio and check for replay or synthetic speech before transcription, routing, spoken replies, or tool execution. A wake word alone grants no access. Reject unknown speakers, overlapping speech, low-confidence matches, and unavailable verification silently. Apply the same gate to any supported mobile voice input.
- On an awake laptop, use the owner-verified wake phrase to activate TUESDAY. Support the display-off state where the Windows session remains awake and the microphone is available. Keep assistant responses and actions suspended while Windows is locked. Use Windows Hello for sign-in and unlocking.
- Check the target laptop's Windows release and power states before making any device wake claim. Windows 11 version 24H2 and later have no native voice wake from sleep. Use normal hardware wake controls for sleep, hibernation, and shutdown. Verify assistant activation separately after Windows resumes and the owner signs in. [Microsoft Modern Standby wake sources](https://learn.microsoft.com/en-us/windows-hardware/design/device-experiences/modern-standby-wake-sources) · [Windows sign-in options](https://support.microsoft.com/en-us/accounts-billing/security/sign-in-options-in-windows)

## 3. Security and update policy

- Run inference and ordinary tools without administrator privileges. Separate privileged actions into narrowly scoped, explicitly approved handlers.
- Use device authentication plus speaker verification; require stronger confirmation for destructive actions, credential access and future financial actions.
- Keep secrets outside prompts, telemetry, and ordinary logs; use Windows protected credential storage. Encrypt sensitive local data where appropriate.
- Download models only from approved sources; verify provenance and license, integrity checks where available, and compatibility. Stage updates, benchmark them, obtain approval, retain rollback manifests. Never execute scripts embedded in model cards or retrieved web pages.
- Online retrieval is permitted; cloud inference is not a silent fallback. Codex delegation must be explicitly authorized for the relevant task, redact secrets, and respect the user's existing account and usage limits. No automatic self-modification.
- Record versioned audit events for actions, model switches, policy decisions and errors; use bounded retention and owner-controlled deletion.

## 4. Repository layout

```text
D:\Project Tuesday\
  core/
    inference/       # provider adapter, model registry, scheduler
    routing/         # deterministic and LLM-based routing
    resources/       # telemetry, leases, policy, governor
    tools/           # validated tool schemas and dispatch
  voice/
  vision/
  desktop_surface/
  intelligence/      # web/news retrieval
  integrations/codex/
  trading/           # independent paper broker, strategy and risk service
  security/
  config/
  models/            # manifests; weights ignored by Git
  benchmarks/
  tests/
  logs/              # ignored by Git
```

Adapt to the existing repository rather than duplicating established modules. Store model cache on D: using documented runtime configuration. Add a `.gitignore` for weights, secrets, recordings, private databases and logs. Pin dependencies after compatibility checks; document installation, start/stop and rollback steps.

## 5. Implementation plan for Codex

1. Inspect repository and hardware; produce a compatibility report, check free storage and existing runtime installations. Do not overwrite existing work or install drivers without approval.
2. Implement provider interface and one inference backend. Validate actual 4B and 8B Q4 candidates; record model identity and licenses.
3. Implement telemetry sampler, admission policy, model registry and exclusive model lease. Test using mock sensors before actual hardware.
4. Implement deterministic routing and validated LLM tool calling with dry-run and confirmation handling.
5. Integrate context limits, unload policy, fallback and event stream. Connect dashboard status and privacy controls.
6. Add CPU-first voice workers with local owner enrollment, per-utterance verification, and hands-free activation while awake. Verify supported power states and Windows lock behavior, then benchmark combined use with optional on-demand vision.
7. Integrate Codex delegation and online retrieval as separate authorized adapters. Preserve independent trading services and exercise workload priority.
8. Run acceptance tests, write measured benchmark report, document recommended defaults and remaining blockers. Add optional 14B only if evidence supports it.

## 6. Benchmark and acceptance criteria

Record exact CPU SKU, driver, inference runtime/version, model checksum, quantization, context size, GPU power state, test duration and foreground workload. Run at least three comparable repetitions per model/scenario; report median and tail latency. Separate cold-load and warm inference results.

| ID | Test | Acceptance criterion |
|---|---|---|
| AC-01 | Offline conversation | Responds locally with network disconnected; no cloud fallback |
| AC-02 | Quantized primary/fallback | Both verified model candidates load and answer; choose primary based on evidence |
| AC-03 | Memory pressure | Governor denies unsafe admission, unloads inactive models and preserves configured headroom where possible |
| AC-04 | Concurrent requests | At most one large model resident; no leaked leases or unbounded queues |
| AC-05 | Tool routing | At least 95% correct intent/tool selection on a documented test set of 50+ representative benign commands; zero unauthorized actions in adversarial tests |
| AC-06 | Sensitive action | No execution before valid policy authorization; spoofed voice alone is insufficient |
| AC-07 | Trading independence | Paper risk monitoring and order reconciliation continue during model swaps, failures and desktop throttling; block new orders on degraded data |
| AC-08 | Voice/desktop concurrency | Voice, model and dashboard operate without crash or sustained resource exhaustion in a 30-minute representative session |
| AC-09 | Online retrieval | Timestamped, attributed results; graceful offline behavior; no execution of web instructions |
| AC-10 | Failure handling | Simulate OOM, unavailable GPU, model crash and network loss; no false success; recover or enter safe mode |
| AC-11 | Privacy | No raw secrets in ordinary logs; lock/private modes hide sensitive desktop content |
| AC-12 | Updates | Unapproved executable/model changes cannot replace active configuration; rollback verified |
| AC-13 | Owner-only voice | Enrolled owner can activate and converse in an awake, unlocked session. Test other speakers, an owner wake word followed by another speaker, overlapping speech, recordings, and synthetic samples. Record false accept and reject rates. In rejected trials, no transcript, spoken reply, or tool call is produced |
| AC-14 | Laptop power and lock states | Record behavior for awake with display on and off, locked, sleep, hibernation, and shutdown on the target laptop. Voice commands cause no session unlock and produce no assistant response while locked |

Measure peak and steady VRAM/RAM, CPU/GPU utilization, temperatures, first-token latency, generation throughput, cold load time, speech transcription latency, UI FPS, model switch time and paper-trading processing latency. Initial aspirational targets: warm first-token latency under 2 seconds, generation at least 15 tokens/sec, and UI active 30 FPS in the normal power profile. These are engineering targets, not guaranteed performance; revise transparently after measurement. No claims of measured performance until tests actually run on the target laptop.

## 7. Open decisions and constraints

- Exact Ryzen 7 SKU, GPU power limit, cooling, installed driver and free SSD capacity are unknown.
- The 8B primary, 4B fallback, 4K initial context, thresholds and runtime are proposed defaults; benchmark before finalizing.
- Optional 14B offload may be too slow or memory-intensive; it is not required for release.
- Native Windows support and versions for voice, vision and GPU acceleration require verification. Prefer a CPU fallback over incompatible GPU packages.
- Phone/call control and iPhone integration require separate feasibility testing; this document does not assume full OS access.
- Free high-quality live intraday data is not guaranteed. Trading remains paper-only; live Forex eligibility and broker/regulatory requirements are outside this implementation phase.
- No model, runtime or project code has been installed or benchmarked as part of this document.

## 8. Definition of done

Codex delivers a working, tested local inference subsystem with documented setup, configurable model registry, validated tool routing, measured resource governor behavior, desktop status events, safe fallback, and reproducible benchmarks. Report actual outcomes and outstanding limitations; do not claim unfinished integrations as implemented. The assistant must remain useful without paid inference, and the independent trading paper service must remain safe regardless of LLM availability.
