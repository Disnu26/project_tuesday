"""Start private portable Ollama when no local instance is available."""

import os
import subprocess
from pathlib import Path
from threading import Lock

from ..core.inference import InferenceError, Ollama


class LocalRuntime:
    def __init__(self, root: Path, stopped):
        self.cache = root / "models" / "cache"
        self.stopped = stopped
        self.owned = None
        self.lock = Lock()
        self.provider = Ollama()

    def ensure(self) -> None:
        if self.stopped.is_set():
            raise InferenceError("Tuesday has stopped.")
        if self.provider.available():
            return
        with self.lock:
            if self.stopped.is_set():
                raise InferenceError("Tuesday has stopped.")
            if self.owned is None or self.owned.poll() is not None:
                executable = self.cache / "runtime" / "ollama.exe"
                if not executable.is_file():
                    raise InferenceError("Portable Ollama is missing. See the setup instructions.")
                environment = {
                    **os.environ,
                    "OLLAMA_MODELS": str(self.cache / "weights"),
                    "OLLAMA_HOST": "127.0.0.1:11434",
                    "OLLAMA_NO_CLOUD": "1",
                    "OLLAMA_MAX_LOADED_MODELS": "1",
                    "OLLAMA_NUM_PARALLEL": "1",
                }
                self.owned = subprocess.Popen(
                    [str(executable), "serve"], env=environment,
                    stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                    creationflags=subprocess.CREATE_NO_WINDOW,
                )
        for _ in range(50):
            if self.stopped.wait(1):
                break
            if self.provider.available():
                return
            if self.owned.poll() is not None:
                break
        raise InferenceError("Local Ollama did not start.")

    def close(self) -> None:
        with self.lock:
            if self.owned is not None and self.owned.poll() is None:
                self.owned.terminate()
                try:
                    self.owned.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    self.owned.kill()
