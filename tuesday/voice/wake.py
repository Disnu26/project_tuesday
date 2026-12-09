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
from .profile import SAMPLE_COUNT, load_voice_profile, profile_path, save_profile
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

    def wait(
        self, device: int | None, controls: ListenerControls, *, timeout: float | None = None,
        message: str = 'Listening for "Hey Tuesday". M mutes. Ctrl+C stops.',
    ) -> np.ndarray | None:
        stream = self.spotter.create_stream()
        recent = deque(maxlen=20)
        with sounddevice.InputStream(
            device=device, samplerate=RATE, channels=1, dtype="float32"
        ) as microphone:
            controls.show(message)
            deadline = None if timeout is None else time.monotonic() + timeout
            while controls.allowed() and (deadline is None or time.monotonic() < deadline):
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


def refine_wake(device: int | None) -> None:
    path = profile_path()
    if not path.is_file():
        raise RuntimeError("No owner voice profile. Run voice-enroll first.")
    profile_version = path.stat().st_mtime_ns
    models = Models(CACHE)
    enrolled, _ = load_voice_profile(path, models.speaker.dim)
    detector = WakeDetector(CACHE)
    controls = ListenerControls(path)
    samples = []
    while len(samples) < SAMPLE_COUNT:
        number = len(samples) + 1
        input(f"Sample {number}/{SAMPLE_COUNT}. Press Enter and wait for 'Speak now'.\n")
        if not desktop_unlocked() or path.stat().st_mtime_ns != profile_version:
            raise RuntimeError("The Windows session or enrollment changed. Run voice-refine again.")
        audio = detector.wait(
            device, controls, timeout=8, message='Speak now. Say "Hey Tuesday" as you normally do.',
        )
        if audio is None:
            controls.show("No wake phrase detected. Try this sample again or press Ctrl+C to stop.")
            continue
        try:
            embedding = models.embed(audio)
        except RejectedVoice:
            controls.show("The sample was too short for a voice match. Try this sample again.")
            continue
        if not matches_owner(enrolled, embedding):
            controls.show("Wake phrase detected, but the voice did not match. Try this sample again.")
            continue
        samples.append(embedding)
        controls.show(f"Sample {number}/{SAMPLE_COUNT} accepted.")
    if not desktop_unlocked() or path.stat().st_mtime_ns != profile_version:
        raise RuntimeError("The Windows session or enrollment changed. Run voice-refine again.")
    save_profile(path, enrolled, np.stack(samples))
    print("Personalized wake samples saved. Your voice enrollment is still active.")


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
            enrolled, wake_samples = load_voice_profile(path, models.speaker.dim)

            def turn_allowed() -> bool:
                return controls.allowed() and path.stat().st_mtime_ns == profile_version

            def say(text: str) -> None:
                speak(text, allowed=turn_allowed)

            references = enrolled if wake_samples is None else wake_samples
            if not matches_owner(references, models.embed(wake_audio)) or not turn_allowed():
                continue
            challenge = new_challenge()
            controls.show(f"Verification code: {' '.join(challenge)}. Wait for the tone before speaking.")
            say(f"After the tone, say {', '.join(challenge)}, then ask your question.")
            audio = capture(
                12, device, allowed=turn_allowed, on_ready=lambda: winsound.Beep(900, 120),
                end_on_silence=True,
            )
            respond(audio, challenge, models, enrolled, generate, say, turn_allowed)
        except RejectedVoice:
            continue
        except InferenceError as error:
            print(f"Tuesday: {error}", file=sys.stderr, flush=True)
