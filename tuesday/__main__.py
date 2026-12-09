"""Local command-line entry point."""

import argparse
import json
import sys
from dataclasses import asdict
from functools import partial

from .core.inference import ask_local
from .core.resources import snapshot


def main() -> int:
    parser = argparse.ArgumentParser(prog="tuesday")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Show available RAM and NVIDIA VRAM")
    tray = commands.add_parser("tray", help="Run Tuesday in the Windows notification area")
    tray.add_argument("--device", type=int, help="Input device index from python -m sounddevice")
    ask = commands.add_parser("ask", help="Send one text prompt to local Ollama")
    ask.add_argument("prompt")
    voice_commands = (
        ("voice-check", "Check microphone levels before enrolling"),
        ("voice-enroll", "Enroll or replace your local voice profile"),
        ("voice-refine", "Personalize wake recognition with three Hey Tuesday samples"),
        ("voice-ask", "Speak one question to Tuesday"),
        ("voice-wake", "Listen for Hey Tuesday until stopped"),
    )
    for command, help_text in voice_commands:
        voice = commands.add_parser(command, help=help_text)
        voice.add_argument("--device", type=int, help="Input device index from python -m sounddevice")
        if command in ("voice-ask", "voice-wake"):
            voice.add_argument("--owner-only", action="store_true", help="Require enrollment and a spoken code")
        if command == "voice-wake":
            voice.add_argument("--diagnostics", action="store_true", help="Save a shareable wake log to logs/")
    commands.add_parser("voice-forget", help="Delete your local voice profile")
    args = parser.parse_args()

    if sys.platform != "win32":
        parser.exit(1, "Tuesday currently targets Windows.\n")
    if args.command == "status":
        print(json.dumps(asdict(snapshot())))
        return 0
    try:
        if args.command == "ask":
            if not args.prompt.strip() or len(args.prompt.encode("utf-8")) > 8000:
                ask.error("provide a nonempty prompt of at most 8000 UTF-8 bytes")
            print(ask_local(args.prompt, lambda tag: print(f"Using {tag}", file=sys.stderr)))
        elif args.command == "tray":
            from .desktop.tray import run_tray

            run_tray(args.device)
        else:
            from .voice.session import run

            run(
                args.command, partial(ask_local, spoken=True), getattr(args, "device", None),
                diagnostics=getattr(args, "diagnostics", False),
                owner_only=getattr(args, "owner_only", False),
            )
    except ModuleNotFoundError as error:
        print(f"Tuesday: Voice dependencies are missing ({error.name}). Run scripts/setup-voice.ps1.", file=sys.stderr)
        return 1
    except (RuntimeError, OSError) as error:
        print(f"Tuesday: {error}", file=sys.stderr)
        return 1
    except (EOFError, KeyboardInterrupt):
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
