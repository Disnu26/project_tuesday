"""Opt-in streaming wake-word detection for an unlocked Windows desktop."""

import json
import msvcrt
import sys
import time
import winsound
from collections import deque
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import sherpa_onnx
import sounddevice

from ..core.inference import InferenceError
from ..core.resources import session_lease
from .audio import RATE, Models, RejectedVoice, capture
from .profile import SAMPLE_COUNT, load_voice_profile, profile_path, save_profile
from .session import (
    CACHE, DIGITS, MATCH, OPEN_QUESTION_MIN_SECONDS,
    matches_owner, new_challenge, respond, speaker_similarity,
)
from .windows import desktop_unlocked, speak

WAKE_MODEL = "sherpa-onnx-kws-zipformer-gigaspeech-3.3M-2024-01-01"
CHECK_INTERVAL = 0.1
BLOCK_SIZE = int(RATE * CHECK_INTERVAL)
WAKE_THRESHOLD = 0.18
BACKUP_MODEL = "vosk-model-small-en-us-0.15"
BACKUP_WAKE_PHRASES = ("hey tuesday", "hi tuesday", "hello tuesday", "tuesday")
DIGIT_WORDS = {digit: word for word, digit in DIGITS.items()}


@dataclass(frozen=True)
class WakeCandidate:
    audio: np.ndarray
    source: str


class ShortUtterance:
    """Collect a short sound span for the owner-gated backup check."""

    def __init__(self):
        self.recent = deque(maxlen=31)
        self.length = self.quiet = self.voiced = 0

    def push(self, block: np.ndarray, rms: float) -> np.ndarray | None:
        self.recent.append(block)
        if rms >= 0.006:
            self.length += 1
            self.voiced += 1
            self.quiet = 0
        elif self.length:
            self.length += 1
            self.quiet += 1
            if self.quiet == 6:
                length = self.length
                eligible = self.voiced >= 3 and length - self.quiet <= 23
                self.length = self.quiet = self.voiced = 0
                if eligible:
                    return np.concatenate(list(self.recent)[-(length + 2):])
        return None


class WakePhraseRecognizer:
    def __init__(self, cache: Path):
        import vosk

        model_path = cache / BACKUP_MODEL
        if not (model_path / "am" / "final.mdl").is_file():
            raise RuntimeError("Wake backup model is missing. Run scripts/setup-voice.ps1.")
        vosk.SetLogLevel(-1)
        self.model = vosk.Model(str(model_path))
        self.decoder = vosk.KaldiRecognizer(self.model, RATE, json.dumps([*BACKUP_WAKE_PHRASES, "[unk]"]))

    def recognize(self, audio: np.ndarray) -> str:
        self.decoder.Reset()
        pcm = (np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes()
        if self.decoder.AcceptWaveform(pcm):
            result = self.decoder.Result()
        else:
            result = self.decoder.FinalResult()
        return json.loads(result).get("text", "").strip()


class ListenerControls:
    stopped = False

    def __init__(self, profile: Path | None, trace=None):
        self.profile = profile
        self.trace = trace
        self.muted = False
        self.status = None

    def show(self, status: str, event: str | None = None) -> None:
        if status != self.status:
            print(status, flush=True)
            self.status = status
            if event is not None and self.trace is not None:
                self.trace(event)

    def allowed(self) -> bool:
        if sys.stdin is not None and sys.stdin.isatty():
            while msvcrt.kbhit():
                if msvcrt.getwch().casefold() == "m":
                    self.muted = not self.muted
        if self.muted:
            self.show("Microphone muted. Press M to resume.", "listener_muted")
            return False
        if self.profile is not None and not self.profile.is_file():
            raise RuntimeError("No owner voice profile. Run voice-enroll first.")
        if not desktop_unlocked():
            self.show("Paused while Windows is locked.", "windows_locked")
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
            num_threads=1, keywords_threshold=WAKE_THRESHOLD, num_trailing_blanks=2,
        )

    def wait(self, device: int | None, controls: ListenerControls, trace=None) -> WakeCandidate | None:
        stream = self.spotter.create_stream()
        recent = deque(maxlen=20)
        short_speech = ShortUtterance()
        blocks = dropped_blocks = invalid_blocks = 0
        peak = max_rms = 0.0
        with sounddevice.InputStream(
            device=device, samplerate=RATE, channels=1, dtype="float32"
        ) as microphone:
            controls.show('Listening for "Hey Tuesday". M mutes. Ctrl+C stops.')
            if trace is not None:
                trace("wake_input_open", device_index=int(microphone.device), sample_rate=RATE)
            while controls.allowed():
                block, dropped = microphone.read(BLOCK_SIZE)
                if not controls.allowed():
                    return None
                valid = np.isfinite(block).all()
                rms = float(np.sqrt(np.mean(block ** 2))) if valid else 0.0
                if trace is not None:
                    blocks += 1
                    dropped_blocks += int(dropped)
                    invalid_blocks += int(not valid)
                    if valid:
                        peak = max(peak, float(np.max(np.abs(block))))
                        max_rms = max(max_rms, rms)
                    if blocks == 20:
                        trace(
                            "wake_input_signal", window_s=2, peak=round(peak, 5),
                            max_rms=round(max_rms, 5), dropped_blocks=dropped_blocks,
                            invalid_blocks=invalid_blocks,
                        )
                        blocks = dropped_blocks = invalid_blocks = 0
                        peak = max_rms = 0.0
                if dropped or not valid:
                    stream = self.spotter.create_stream()
                    recent.clear()
                    short_speech = ShortUtterance()
                    continue
                audio = block[:, 0].copy()
                recent.append(audio)
                if self.detect(stream, audio):
                    if trace is not None:
                        trace("wake_phrase_detected", source="keyword", buffered_s=round(len(recent) * CHECK_INTERVAL, 2))
                    return WakeCandidate(np.concatenate(recent), "keyword")
                candidate = short_speech.push(audio, rms)
                if candidate is not None:
                    if trace is not None:
                        trace("backup_candidate", audio_s=round(len(candidate) / RATE, 3))
                    return WakeCandidate(candidate, "backup")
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
    samples = []
    while len(samples) < SAMPLE_COUNT:
        number = len(samples) + 1
        input(
            f"Sample {number}/{SAMPLE_COUNT}. Press Enter and wait for 'Speak now'. "
            'Say "Hey Tuesday" three times with short pauses.\n'
        )
        if not desktop_unlocked() or path.stat().st_mtime_ns != profile_version:
            raise RuntimeError("The Windows session or enrollment changed. Run voice-refine again.")
        try:
            audio = capture(7, device, minimum_seconds=1.2, end_on_silence=True)
            embedding = models.embed(audio)
        except RejectedVoice as error:
            print(f"{error or 'The speaker model could not use this recording.'} Retry this sample.", flush=True)
            continue
        if not matches_owner(enrolled, embedding):
            print("The sample did not match your enrolled voice. Retry this sample.", flush=True)
            continue
        samples.append(embedding)
        print(f"Sample {number}/{SAMPLE_COUNT} accepted.", flush=True)
    if not desktop_unlocked() or path.stat().st_mtime_ns != profile_version:
        raise RuntimeError("The Windows session or enrollment changed. Run voice-refine again.")
    save_profile(path, enrolled, np.stack(samples))
    print("Personalized wake samples saved. Your voice enrollment is still active.")


def verify_wake(candidate, models, enrolled, wake_samples, allowed, recognize, trace=None) -> bool:
    if not allowed():
        return False
    if enrolled is not None:
        embedding = models.embed(candidate.audio)
        general_score = speaker_similarity(enrolled, embedding)
        wake_score = speaker_similarity(wake_samples, embedding) if wake_samples is not None else None
        owner_matches = general_score >= MATCH or (wake_score is not None and wake_score >= MATCH)
        if trace is not None:
            trace(
                "wake_speaker_check", source=candidate.source, passed=owner_matches,
                general_score=round(general_score, 3),
                personalized_score=None if wake_score is None else round(wake_score, 3),
            )
        if not owner_matches or not allowed():
            return False
    if candidate.source == "keyword":
        return True
    if trace is not None:
        trace("backup_phrase_check_started")
    recognized = recognize(candidate.audio)
    passed = recognized in BACKUP_WAKE_PHRASES
    if trace is not None:
        trace("backup_phrase_check_finished", passed=passed, name_detected="tuesday" in recognized.split())
        if passed:
            trace("wake_phrase_detected", source="backup")
    return passed and allowed()


def run_wake(
    generate, device: int | None, trace=None, *,
    owner_only: bool = False, controls=None, on_wake=None,
) -> None:
    with session_lease("ProjectTuesdayWakeListener") as acquired:
        if not acquired:
            raise RuntimeError("Tuesday's microphone listener is already running.")
        _run_wake(generate, device, trace, owner_only=owner_only, controls=controls, on_wake=on_wake)


def _run_wake(generate, device, trace, *, owner_only, controls, on_wake) -> None:
    path = profile_path() if owner_only else None
    if path is not None and not path.is_file():
        raise RuntimeError("No owner voice profile. Run voice-enroll first.")
    detector = WakeDetector(CACHE)
    backup = WakePhraseRecognizer(CACHE)
    models = Models(CACHE, transcribe=not owner_only, speaker_verification=owner_only)
    if controls is None:
        controls = ListenerControls(path, trace)
    if trace is not None:
        trace("models_ready", wake_threshold=WAKE_THRESHOLD, backup_model=BACKUP_MODEL, owner_only=owner_only,
              speaker_threshold=MATCH if owner_only else None)

    while not controls.stopped:
        if not controls.allowed():
            time.sleep(CHECK_INTERVAL)
            continue
        candidate = detector.wait(device, controls, trace)
        if candidate is None or not controls.allowed():
            continue
        stage = "wake_verification"
        try:
            enrolled = wake_samples = profile_version = None
            if path is not None:
                profile_version = path.stat().st_mtime_ns
                enrolled, wake_samples = load_voice_profile(path, models.speaker.dim)

            def turn_allowed() -> bool:
                return controls.allowed() and (path is None or path.stat().st_mtime_ns == profile_version)

            def say(text: str) -> None:
                speak(text, allowed=turn_allowed)

            if not verify_wake(candidate, models, enrolled, wake_samples, turn_allowed, backup.recognize, trace):
                continue
            if on_wake is not None:
                on_wake(models)
                continue
            challenge = None
            if owner_only:
                challenge = new_challenge()
                controls.show(f"Verification code: {' '.join(challenge)}. Wait for the tone before speaking.")
                spoken_code = ", ".join(DIGIT_WORDS[digit] for digit in challenge)
                if trace is not None:
                    trace("challenge_started")
                say(f"After the tone, say {spoken_code}. Then ask your question.")
            stage = "command_capture"
            if trace is not None:
                trace("command_capture_started")
            audio = capture(
                12 if owner_only else 9, device,
                minimum_seconds=1.5 if owner_only else OPEN_QUESTION_MIN_SECONDS,
                allowed=turn_allowed, on_ready=lambda: winsound.Beep(900, 120), end_on_silence=True,
            )
            if trace is not None:
                trace("command_capture_finished", audio_s=round(len(audio) / RATE, 3))
            stage = "command_verification"
            respond(audio, challenge, models, enrolled, generate, say, turn_allowed, trace)
        except RejectedVoice as error:
            if trace is not None:
                trace("turn_rejected", stage=stage, reason=error.reason)
            continue
        except InferenceError as error:
            if trace is not None:
                trace("inference_failed")
            print(f"Tuesday: {error}", file=sys.stderr, flush=True)
