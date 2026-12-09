"""Capture bounded audio and run local CPU speaker and speech models."""

from pathlib import Path

import numpy as np
import sherpa_onnx
import sounddevice

from .windows import desktop_unlocked

RATE = 16000
SPEAKER_MODEL = "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx"
WHISPER = "sherpa-onnx-whisper-tiny.en"


class RejectedVoice(Exception):
    """Capture or verification did not support handling a voice command."""


def capture(seconds: int) -> np.ndarray:
    if not desktop_unlocked():
        raise RejectedVoice
    with sounddevice.InputStream(samplerate=RATE, channels=1, dtype="float32") as microphone:
        chunks = []
        for _ in range(seconds * 10):
            audio, overflowed = microphone.read(RATE // 10)
            if overflowed or not desktop_unlocked():
                raise RejectedVoice
            chunks.append(audio[:, 0].copy())
    samples = np.concatenate(chunks)
    frames = samples.reshape(-1, RATE // 50)
    active = np.flatnonzero(np.sqrt(np.mean(frames ** 2, axis=1)) > 0.008)
    if (
        len(active) < 75
        or not np.isfinite(samples).all()
        or np.mean(np.abs(samples) >= 0.99) > 0.01
    ):
        raise RejectedVoice
    start = max(0, active[0] - 5) * frames.shape[1]
    end = (active[-1] + 6) * frames.shape[1]
    return samples[start:end]


class Models:
    def __init__(self, cache: Path, transcribe: bool = False):
        speaker = cache / SPEAKER_MODEL
        whisper = cache / WHISPER
        encoder = whisper / "tiny.en-encoder.onnx"
        decoder = whisper / "tiny.en-decoder.onnx"
        tokens = whisper / "tiny.en-tokens.txt"
        needed = (speaker, encoder, decoder, tokens) if transcribe else (speaker,)
        if any(not model.is_file() for model in needed):
            raise RuntimeError("Voice models are missing. Run scripts/setup-voice.ps1.")
        config = sherpa_onnx.SpeakerEmbeddingExtractorConfig(
            model=str(speaker), num_threads=2, provider="cpu"
        )
        self.speaker = sherpa_onnx.SpeakerEmbeddingExtractor(config)
        if transcribe:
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
        stream = self.recognizer.create_stream()
        stream.accept_waveform(RATE, samples)
        self.recognizer.decode_stream(stream)
        return stream.result.text.strip()
