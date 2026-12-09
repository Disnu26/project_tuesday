"""Windows notification area control for the local voice assistant."""

import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
from threading import Event, Thread

import pythoncom
import pystray
from PIL import Image, ImageDraw

from ..core.inference import InferenceError, ask_local
from ..core.resources import session_lease
from ..voice.conversation import run_conversation
from ..voice.wake import ListenerControls, run_wake
from ..voice.windows import desktop_unlocked
from .runtime import LocalRuntime

ROOT = Path(__file__).resolve().parents[2]


def icon_image() -> Image.Image:
    image = Image.new("RGBA", (64, 64))
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((2, 2, 61, 61), radius=14, fill="#12384b")
    draw.rounded_rectangle((15, 17, 48, 23), radius=3, fill="#d0fff5")
    draw.rounded_rectangle((28, 19, 35, 45), radius=3, fill="#d0fff5")
    return image


class TrayControls(ListenerControls):
    def __init__(self, logger):
        super().__init__(None)
        self.stop_event = Event()
        self.conversation_active = Event()
        self.conversation_ended = Event()
        self.label = "Starting"
        self.logger = logger
        self.icon = pystray.Icon(
            "Project Tuesday", icon_image(), "Tuesday · Starting",
            menu=pystray.Menu(
                pystray.MenuItem("Mute microphone", self.toggle_mute, checked=lambda _: self.muted),
                pystray.MenuItem("End conversation", self.end_conversation),
                pystray.Menu.SEPARATOR,
                pystray.MenuItem("Quit Tuesday", self.quit),
            ),
        )

    @property
    def stopped(self) -> bool:
        return self.stop_event.is_set()

    def status_label(self, label: str) -> None:
        if self.stopped or self.label == label:
            return
        self.label = label
        self.icon.title = f"Tuesday · {label}"
        self.logger.info("State: %s", label)

    def show(self, status: str, event: str | None = None) -> None:
        if event == "listener_muted":
            self.status_label("Microphone muted")
        elif event == "windows_locked":
            self.status_label("Paused while Windows is locked")
        else:
            self.status_label("Waiting for Hey Tuesday")

    def allowed(self) -> bool:
        return not self.stopped and super().allowed()

    def turn_allowed(self) -> bool:
        return not self.conversation_ended.is_set() and self.allowed()

    def toggle_mute(self, _icon, _item) -> None:
        self.muted = not self.muted
        if self.muted:
            self.conversation_ended.set()
        self.status_label("Microphone muted" if self.muted else "Resuming")

    def end_conversation(self, _icon, _item) -> None:
        self.conversation_ended.set()

    def quit(self, icon, _item) -> None:
        self.stop_event.set()
        icon.stop()

    def monitor_lock(self) -> None:
        while not self.stop_event.wait(0.2):
            if self.conversation_active.is_set() and not desktop_unlocked():
                self.conversation_ended.set()
                self.show("", "windows_locked")


def run_tray(device: int | None = None) -> None:
    with session_lease("ProjectTuesdayTray") as acquired:
        if acquired:
            _run_tray(device)


def _run_tray(device: int | None) -> None:
    log_dir = ROOT / "logs"
    log_dir.mkdir(exist_ok=True)
    logger = logging.getLogger("tuesday.tray")
    logger.setLevel(logging.INFO)
    handler = RotatingFileHandler(log_dir / "tray.log", maxBytes=120_000, backupCount=1, encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(message)s"))
    logger.addHandler(handler)
    controls = TrayControls(logger)
    runtime = LocalRuntime(ROOT, controls.stop_event)

    def generate(question, history):
        runtime.ensure()
        if not controls.turn_allowed():
            return ""
        return ask_local(question, spoken=True, history=history)

    def on_wake(models) -> None:
        controls.conversation_ended.clear()
        controls.conversation_active.set()
        try:
            run_conversation(models, device, generate, controls.turn_allowed, controls.status_label)
        except InferenceError as error:
            logger.info("Ollama: %s", error)
        finally:
            controls.conversation_active.clear()

    def work() -> None:
        pythoncom.CoInitialize()
        try:
            while not controls.stopped:
                try:
                    controls.status_label("Starting")
                    runtime.ensure()
                    run_wake(None, device, controls=controls, on_wake=on_wake)
                except (RuntimeError, OSError) as error:
                    controls.status_label("Unavailable · see tray log")
                    logger.warning("Listener unavailable: %s", error)
                    controls.stop_event.wait(5)
                except Exception as error:
                    controls.status_label("Unavailable · see tray log")
                    logger.warning("Unexpected listener error: %s", type(error).__name__)
                    controls.stop_event.wait(5)
        finally:
            pythoncom.CoUninitialize()

    def start(icon) -> None:
        icon.visible = True
        logger.info("Tray icon started")
        Thread(target=controls.monitor_lock, daemon=True).start()
        Thread(target=work, daemon=True).start()

    try:
        controls.icon.run(setup=start)
    finally:
        controls.stop_event.set()
        runtime.close()
        logger.info("Tray app stopped")
        logger.removeHandler(handler)
        handler.close()
