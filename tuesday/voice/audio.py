"""Capture bounded audio and run local CPU speaker and speech models."""

from pathlib import Path

import numpy as np
import sherpa_onnx
import sounddevice

from .windows import desktop_unlocked

RATE = 16000
SPEAKER_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
WHISPER = "sherpa-onnx-whisper-tiny.en"
FRAME_SAMPLES = RATE // 50


class RejectedVoice(Exception):
    """Capture or verification did not support handling a voice command."""


def _read(microphone, blocks: int, allowed) -> np.ndarray:
    chunks = []
    for _ in range(blocks):
        audio, overflowed = microphone.read(RATE // 10)
        if overflowed:
            raise RejectedVoice("The microphone dropped audio. Try another input device.")
        if not allowed():
            raise RejectedVoice("Recording paused or the Windows desktop locked.")
        chunks.append(audio[:, 0].copy())
    return np.concatenate(chunks)


def trim_recording(samples: np.ndarray, noise: np.ndarray, minimum_seconds: float) -> np.ndarray:
    if not np.isfinite(samples).all() or not np.isfinite(noise).all():
        raise RejectedVoice("The microphone returned invalid audio.")
    if np.mean(np.abs(samples) >= 0.99) > 0.01:
        raise RejectedVoice("The microphone clipped. Lower its input volume or move farther away.")

    noise_frames = noise.reshape(-1, FRAME_SAMPLES)
    noise_level = float(np.median(np.sqrt(np.mean(noise_frames ** 2, axis=1))))
    threshold = max(0.0008, noise_level * 2.5)
    frames = samples.reshape(-1, FRAME_SAMPLES)
    levels = np.sqrt(np.mean(frames ** 2, axis=1))
    active = np.flatnonzero(levels > threshold)
    voiced_seconds = len(active) / 50
    if voiced_seconds < minimum_seconds:
        if not len(active):
            raise RejectedVoice(
                f"No clear speech detected (loudest frame {levels.max():.1%}, "
                f"background {noise_level:.1%}). Check the input device and mic mute."
            )
        raise RejectedVoice(
            f"Detected only {voiced_seconds:.1f}s of speech above background. "
            "Wait for 'Speak now' and read the full sentence at a steady pace."
        )
    start = max(0, active[0] - 5) * FRAME_SAMPLES
    end = (active[-1] + 6) * FRAME_SAMPLES
    return samples[start:end]


def capture(
    seconds: int, device: int | None = None, minimum_seconds: float = 1.5,
    *, allowed=desktop_unlocked, on_ready=None,
) -> np.ndarray:
    if not allowed():
        raise RejectedVoice("Unlock Windows before recording.")
    with sounddevice.InputStream(
        device=device, samplerate=RATE, channels=1, dtype="float32"
    ) as microphone:
        noise = _read(microphone, 4, allowed)
        print(f"Speak now. You have {seconds} seconds.", flush=True)
        if on_ready is not None and allowed():
            on_ready()
        samples = _read(microphone, seconds * 10, allowed)
    return trim_recording(samples, noise, minimum_seconds)


class Models:
    def __init__(self, cache: Path, transcribe: bool = False):
        speaker = cache / SPEAKER_MODEL
        if not speaker.is_file():
            raise RuntimeError("Voice models are missing. Run scripts/setup-voice.ps1.")
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(speaker), num_threads=2, provider="cpu"
        )
        self.speaker = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        self.recognizer = None
        self.cache = cache
        if transcribe:
            self.enable_transcription()

    def enable_transcription(self) -> None:
        if self.recognizer is None:
            whisper = self.cache / WHISPER
            encoder = whisper / "tiny.en-encoder.onnx"
            decoder = whisper / "tiny.en-decoder.onnx"
            tokens = whisper / "tiny.en-tokens.txt"
            if any(not model.is_file() for model in (encoder, decoder, tokens)):
                raise RuntimeError("Voice models are missing. Run scripts/setup-voice.ps1.")
            self.recognizer = sherpa_onnx.OfflineRecognizer.from_whisper(
                encoder=str(encoder), decoder=str(decoder), tokens=str(tokens),
                num_threads=2, provider="cpu",
            )

    def embed(self, samples: np.ndarray) -> np.ndarray:
        stream = self.speaker.create_stream()
        stream.accept_waveform(RATE, samples)
        stream.input_finished()
        if not self.speaker.is_ready(stream):
            raise RejectedVoice
        vector = np.asarray(self.speaker.compute(stream), dtype=np.float32)
        norm = np.linalg.norm(vector)
        if not np.isfinite(norm) or norm <= 0:
            raise RejectedVoice
        return vector / norm

    def transcribe(self, samples: np.ndarray) -> str:
        self.enable_transcription()
        stream = self.recognizer.create_stream()
        stream.accept_waveform(RATE, samples)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()
