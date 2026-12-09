"""Interactive enrollment and a single, verified microphone turn."""

import re
import secrets
from pathlib import Path

import numpy as np
import pywintypes
from sounddevice import PortAudioError

from .audio import Models, RejectedVoice, capture
from .profile import load_profile, profile_path, save_profile
from .windows import desktop_unlocked, speak

CACHE = Path(__file__).resolve().parents[2] / "models" / "cache" / "voice"
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
# Initial cosine thresholds. Calibrate against target-microphone acceptance tests.
MATCH = 0.55
CHALLENGE_LENGTH = 6


def challenge_prompt(transcript: str, challenge: str) -> str:
    """Extract the question only when the transcript starts with the challenge."""
    prefix = ""
    for token in re.finditer(r"[A-Za-z]+|[0-9]+", transcript):
        word = token.group().lower()
        prefix += word if word.isascii() and word.isdecimal() else DIGITS.get(word, "?")
        if not challenge.startswith(prefix):
            return ""
        if prefix == challenge:
            return transcript[token.end():].lstrip(" .,:;!?-–—\t")
    return ""


def enroll() -> None:
    if not desktop_unlocked():
        raise RuntimeError("Unlock Windows before enrolling your voice.")
    models = Models(CACHE)
    embeddings = []
    phrases = (
        "Tuesday, show me what tasks are running on my laptop.",
        "I would like a short summary of my schedule today.",
        "Please tell me how much memory is available right now.",
    )
    for phrase in phrases:
        input(f"Press Enter, then say this within five seconds:\n{phrase}\n")
        embeddings.append(models.embed(capture(5)))
    samples = np.stack(embeddings)
    if np.min(samples @ samples.T) < MATCH or not desktop_unlocked():
        raise RuntimeError("Enrollment samples did not match. Try again in a quiet room.")
    save_profile(profile_path(), samples)
    print("Owner voice profile saved for the current Windows user.")


def listen(generate) -> None:
    if not desktop_unlocked():
        return
    path = profile_path()
    if not path.is_file():
        raise RuntimeError("No owner voice profile. Run voice-enroll first.")
    models = Models(CACHE, transcribe=True)
    enrolled = load_profile(path, models.speaker.dim)
    challenge = "".join(secrets.choice("0123456789") for _ in range(CHALLENGE_LENGTH))
    input(f"Press Enter, read these digits one at a time, then say your question:\n{' '.join(challenge)}\n")
    try:
        audio = capture(9)
        halves = np.array_split(audio, 2)
        for section in (audio, *halves):
            if np.median(enrolled @ models.embed(section)) < MATCH:
                return
        if not desktop_unlocked():
            return
        prompt = challenge_prompt(models.transcribe(audio), challenge)
        if not prompt or not desktop_unlocked():
            return
        reply = generate(prompt)
        if desktop_unlocked():
            speak(reply)
    except RejectedVoice:
        return


def run(command: str, generate) -> None:
    if not desktop_unlocked():
        return
    try:
        if command == "voice-enroll":
            enroll()
        elif command == "voice-forget":
            profile_path().unlink(missing_ok=True)
            print("Owner voice profile removed.")
        else:
            listen(generate)
    except RejectedVoice:
        if command == "voice-enroll":
            raise RuntimeError("Enrollment audio was too short, quiet, or clipped. Try again.") from None
    except (PortAudioError, pywintypes.error, ValueError, KeyError) as error:
        raise RuntimeError(f"Voice operation failed: {error}") from error
