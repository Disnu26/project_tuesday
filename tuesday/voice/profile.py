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


def save_profile(path: Path, samples: np.ndarray) -> None:
    payload = json.dumps({"model": PROFILE_FORMAT, "samples": samples.tolist()}).encode()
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
    _, plain = win32crypt.CryptUnprotectData(path.read_bytes(), None, None, None, 1)
    profile = json.loads(plain)
    samples = np.asarray(profile["samples"], dtype=np.float32)
    if (
        profile.get("model") != PROFILE_FORMAT
        or samples.shape != (SAMPLE_COUNT, dimensions)
        or not np.isfinite(samples).all()
        or not np.allclose(np.linalg.norm(samples, axis=1), 1, atol=0.001)
    ):
        raise ValueError("Voice enrollment is incompatible. Enroll again.")
    return samples
