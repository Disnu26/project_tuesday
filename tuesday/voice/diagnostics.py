"""Opt-in, shareable diagnostics with no speech or identity content."""

import json
import tempfile
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path


@contextmanager
def voice_log(directory: Path):
    directory.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="\n", dir=directory,
        prefix="voice-wake-", suffix=".jsonl", delete=False,
    ) as stream:
        started = time.perf_counter()
        print(f"Voice diagnostics: {stream.name}", flush=True)

        def record(event: str, **fields) -> None:
            row = {"elapsed_s": round(time.perf_counter() - started, 3), "event": event, **fields}
            stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()

        record("session_started", schema=1, started_utc=datetime.now(timezone.utc).isoformat())
        try:
            yield record
        except KeyboardInterrupt:
            record("session_interrupted")
            raise
        except Exception as error:
            # Exception messages can contain file paths or model output.
            record("session_error", error_type=type(error).__name__)
            raise
        finally:
            record("session_stopped")
