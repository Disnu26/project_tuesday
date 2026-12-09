"""One wake phrase opens a bounded, in-memory conversation."""

import re
import winsound
from collections import deque

from .audio import RejectedVoice, capture
from .session import OPEN_QUESTION_MIN_SECONDS, spoken_reply
from .windows import speak

STOP_PHRASES = {"stop listening", "end conversation", "end the conversation", "goodbye tuesday"}


def run_conversation(models, device, generate, allowed, status) -> None:
    exchanges = deque(maxlen=4)
    while allowed():
        status("Listening for your follow-up" if exchanges else "Listening for your question")
        try:
            audio = capture(
                30 if exchanges else 12, device,
                minimum_seconds=OPEN_QUESTION_MIN_SECONDS, allowed=allowed,
                on_ready=lambda: winsound.Beep(900, 100), end_on_silence=True,
            )
        except RejectedVoice:
            return
        if not allowed():
            return
        question = models.transcribe(audio)
        normalized = " ".join(re.findall(r"[a-z]+", question.casefold()))
        if not normalized or normalized in STOP_PHRASES or not allowed():
            return
        status("Thinking")
        reply = spoken_reply(generate(question, tuple(exchanges)))
        if not allowed():
            return
        status("Speaking")
        speak(reply, allowed=allowed)
        if allowed():
            exchanges.append((question[:1000], reply[:400]))
