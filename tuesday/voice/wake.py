"""Opt-in streaming wake-word detection for an unlocked Windows desktop."""

import msvcrt
import sys
import time
import winsound
from collections import deque
from pathlib import Path

import numpy as np
import sherpa_onnx
import sounddevice

from ..core.inference import InferenceError
from .audio import RATE, Models, RejectedVoice, capture
from .profile import load_profile, profile_path
from .session import CACHE, matches_owner, new_challenge, respond
from .windows import desktop_unlocked, speak

WAKE_MODEL = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
CHECK_INTERVAL = 0.1
BLOCK_SIZE = int(RATE * CHECK_INTERVAL)


class ListenerControls:
    def __init__(self, profile: Path):
        self.profile = profile
        self.muted = False
        self.status = None

    def show(self, status: str) -> None:
        if status != self.status:
            print(status, flush=True)
            self.status = status

    def allowed(self) -> bool:
        if sys.stdin.isatty():
            while msvcrt.kbhit():
                if msvcrt.getwch().casefold() == "m":
                    self.muted = not self.muted
        if self.muted:
            self.show("Microphone muted. Press M to resume.")
            return False
        if not self.profile.is_file():
            raise RuntimeError("No owner voice profile. Run voice-enroll first.")
        if not desktop_unlocked():
            self.show("Paused while Windows is locked.")
            return False
        return True


class WakeDetector:
    def __init__(self, cache: Path):
        model = cache / WAKE_MODEL
        encoder, decoder, joiner = (
            model / f"{part}-epoch-12-avg-2-chunk-16-left-64.int8.onnx"
            for part in ("encoder", "decoder", "joiner")
        )
        tokens = model / "tokens.txt"
        if any(not path.is_file() for path in (encoder, decoder, joiner, tokens)):
            raise RuntimeError("Wake model is missing. Run scripts/setup-voice.ps1.")
        self.spotter = sherpa_onnx.KeywordSpotter(
            str(tokens), str(encoder), str(decoder), str(joiner),
            str(Path(__file__).with_name("wake-keywords.txt")),
            num_threads=1, keywords_threshold=0.25, num_trailing_blanks=2,
        )

    def wait(self, device: int | None, controls: ListenerControls) -> np.ndarray | None:
        stream = self.spotter.create_stream()
        recent = deque(maxlen=20)
        with sounddevice.InputStream(
            device=device, samplerate=RATE, channels=1, dtype="float32"
        ) as microphone:
            controls.show('Listening for "Hey Tuesday". M mutes. Ctrl+C stops.')
            while controls.allowed():
                block, dropped = microphone.read(BLOCK_SIZE)
                if not controls.allowed():
                    return None
                if dropped or not np.isfinite(block).all():
                    stream = self.spotter.create_stream()
                    recent.clear()
                    continue
                audio = block[:, 0].copy()
                recent.append(audio)
                if self.detect(stream, audio):
                    return np.concatenate(recent)
        return None

    def detect(self, stream, samples: np.ndarray) -> bool:
        stream.accept_waveform(RATE, samples)
        while self.spotter.is_ready(stream):
            self.spotter.decode_stream(stream)
            if self.spotter.get_result(stream):
                return True
        return False


def run_wake(generate, device: int | None) -> None:
    path = profile_path()
    if not path.is_file():
        raise RuntimeError("No owner voice profile. Run voice-enroll first.")
    detector = WakeDetector(CACHE)
    models = Models(CACHE)
    controls = ListenerControls(path)

    while True:
        if not controls.allowed():
            time.sleep(CHECK_INTERVAL)
            continue
        wake_audio = detector.wait(device, controls)
        if wake_audio is None or not controls.allowed():
            continue
        try:
            profile_version = path.stat().st_mtime_ns
            enrolled = load_profile(path, models.speaker.dim)

            def turn_allowed() -> bool:
                return controls.allowed() and path.stat().st_mtime_ns == profile_version

            def say(text: str) -> None:
                speak(text, allowed=turn_allowed)

            if not matches_owner(models, enrolled, wake_audio) or not turn_allowed():
                continue
            challenge = new_challenge()
            controls.show(f"Verification code: {' '.join(challenge)}. Wait for the tone before speaking.")
            say(f"After the tone, say {', '.join(challenge)}, then ask your question.")
            audio = capture(12, device, allowed=turn_allowed, on_ready=lambda: winsound.Beep(900, 120))
            respond(audio, challenge, models, enrolled, generate, say, turn_allowed)
        except RejectedVoice:
            continue
        except InferenceError as error:
            print(f"Tuesday: {error}", file=sys.stderr, flush=True)
