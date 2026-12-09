"""Owner embeddings encrypted with Windows DPAPI for the current user."""

import json
import os
import tempfile
from pathlib import Path

import numpy as np
import win32crypt

PROFILE_FORMAT = "campplus-53cab20b-v1"
SAMPLE_COUNT = 3


def profile_path() -> Path:
    return Path(os.environ["LOCALAPPDATA"]) / "ProjectTuesday" / "owner.dpapi"


def save_profile(path: Path, samples: np.ndarray, wake_samples: np.ndarray | None = None) -> None:
    profile = {"model": PROFILE_FORMAT, "samples": samples.tolist()}
    if wake_samples is not None:
        profile["wake_samples"] = wake_samples.tolist()
    payload = json.dumps(profile).encode()
    encrypted = win32crypt.CryptProtectData(payload, "Tuesday owner voice", None, None, None, 1)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = tempfile.NamedTemporaryFile(dir=path.parent, delete=False)
    try:
        with temporary:
            temporary.write(encrypted)
        os.replace(temporary.name, path)
    finally:
        Path(temporary.name).unlink(missing_ok=True)


def load_profile(path: Path, dimensions: int) -> np.ndarray:
    return load_voice_profile(path, dimensions)[0]


def load_voice_profile(path: Path, dimensions: int) -> tuple[np.ndarray, np.ndarray | None]:
    _, plain = win32crypt.CryptUnprotectData(path.read_bytes(), None, None, None, 1)
    profile = json.loads(plain)
    if profile.get("model") != PROFILE_FORMAT:
        raise ValueError("Voice enrollment is incompatible. Enroll again.")
    samples = _validated_samples(profile["samples"], dimensions)
    wake_samples = (
        _validated_samples(profile["wake_samples"], dimensions)
        if "wake_samples" in profile else None
    )
    return samples, wake_samples


def _validated_samples(values, dimensions: int) -> np.ndarray:
    samples = np.asarray(values, dtype=np.float32)
    if (
        samples.shape != (SAMPLE_COUNT, dimensions)
        or not np.isfinite(samples).all()
        or not np.allclose(np.linalg.norm(samples, axis=1), 1, atol=0.001)
    ):
        raise ValueError("Voice enrollment is incompatible. Enroll again.")
    return samples
