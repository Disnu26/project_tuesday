"""Interactive enrollment and a single, verified microphone turn."""

import re
import secrets
from pathlib import Path

import numpy as np
import pywintypes
from sounddevice import PortAudioError, query_devices

from .audio import Models, RejectedVoice, capture
from .profile import load_profile, profile_path, save_profile
from .windows import desktop_unlocked, speak

CACHE = Path(__file__).resolve().parents[2] / "models" / "cache" / "voice"
DIGITS = dict(zip("zero one two three four five six seven eight nine".split(), "0123456789"))
# Initial cosine thresholds. Calibrate against target-microphone acceptance tests.
MATCH = 0.55
CHALLENGE_LENGTH = 6


def new_challenge() -> str:
    return "".join(secrets.choice("0123456789") for _ in range(CHALLENGE_LENGTH))


def matches_owner(enrolled, embedding) -> bool:
    return np.median(enrolled @ embedding) >= MATCH


def spoken_reply(text: str) -> str:
    """Keep model formatting and repeated filler out of speech synthesis."""
    text = re.sub(r"\x60\x60\x60.*?\x60\x60\x60", " ", text, flags=re.DOTALL)
    text = re.sub(r"\[([^\]\n]+)\]\([^)\n]+\)", r"\1", text)
    text = re.sub(r"https?://\S+", " ", text)
    text = re.sub(r"(?m)^\s*(?:[#>]+|[-*+] |\d+[.)] )\s*", "", text)
    text = text.translate(str.maketrans("", "", "*_\x60|"))
    text = " ".join(text.split())
    text = re.sub(r"\b([\w]+)(?:[\s,]+\1\b){2,}", r"\1", text, flags=re.IGNORECASE)
    if not any(character.isalnum() for character in text):
        return "I don't have a short answer. Try asking one specific question."
    words = text.split()
    if len(words) <= 40:
        return text
    short = " ".join(words[:40])
    endings = list(re.finditer(r"[.!?](?=\s|$)", short))
    if endings and endings[-1].end() >= len(short) // 2:
        return short[:endings[-1].end()]
    return short.rstrip(",;:-") + "."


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


def enroll(device: int | None = None) -> None:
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
        input(f"Press Enter and wait for 'Speak now':\n{phrase}\n")
        embeddings.append(models.embed(capture(7, device, minimum_seconds=1.0)))
    samples = np.stack(embeddings)
    if np.min(samples @ samples.T) < MATCH or not desktop_unlocked():
        raise RuntimeError("Enrollment samples did not match. Try again in a quiet room.")
    save_profile(profile_path(), samples)
    print("Owner voice profile saved for the current Windows user.")


def listen(generate, device: int | None = None) -> None:
    if not desktop_unlocked():
        return
    path = profile_path()
    if not path.is_file():
        raise RuntimeError("No owner voice profile. Run voice-enroll first.")
    models = Models(CACHE, transcribe=True)
    enrolled = load_profile(path, models.speaker.dim)
    challenge = new_challenge()
    input(f"Press Enter and wait for 'Speak now'. Read the digits, then ask your question:\n{' '.join(challenge)}\n")
    try:
        audio = capture(9, device, end_on_silence=True)
        respond(audio, challenge, models, enrolled, generate, speak, desktop_unlocked)
    except RejectedVoice:
        return


def respond(audio, challenge, models, enrolled, generate, say, allowed) -> None:
    for section in (audio, *np.array_split(audio, 2)):
        if not matches_owner(enrolled, models.embed(section)):
            return
    if not allowed():
        return
    prompt = challenge_prompt(models.transcribe(audio), challenge)
    if not prompt or not allowed():
        return
    reply = generate(prompt)
    if allowed():
        say(spoken_reply(reply))


def run(command: str, generate, device: int | None = None) -> None:
    if not desktop_unlocked():
        return
    try:
        if command == "voice-enroll":
            enroll(device)
        elif command == "voice-check":
            print(f"Input device: {query_devices(device, 'input')['name']}")
            input("Press Enter, wait for 'Speak now', then say a full sentence.\n")
            capture(7, device, minimum_seconds=1.0)
            print("Microphone check passed. Use the same device for enrollment.")
        elif command == "voice-forget":
            profile_path().unlink(missing_ok=True)
            print("Owner voice profile removed.")
        elif command in ("voice-wake", "voice-refine"):
            from .wake import refine_wake, run_wake

            if command == "voice-refine":
                refine_wake(device)
            else:
                run_wake(generate, device)
        else:
            listen(generate, device)
    except RejectedVoice as error:
        raise RuntimeError(str(error) or "The speaker model could not use this sample.") from None
    except (PortAudioError, pywintypes.error, ValueError, KeyError) as error:
        raise RuntimeError(f"Voice operation failed: {error}") from error
