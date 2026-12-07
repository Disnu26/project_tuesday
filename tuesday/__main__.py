"""Local command-line entry point."""

import argparse
import json
import sys
from dataclasses import asdict

from .core.inference import InferenceError, Ollama, select_model
from .core.resources import inference_lease, snapshot


def main() -> int:
    parser = argparse.ArgumentParser(prog="tuesday")
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("status", help="Show available RAM and NVIDIA VRAM")
    ask = commands.add_parser("ask", help="Send one text prompt to local Ollama")
    ask.add_argument("prompt")
    args = parser.parse_args()

    if sys.platform != "win32":
        parser.exit(1, "Tuesday currently targets Windows.\n")
    if args.command == "status":
        print(json.dumps(asdict(snapshot())))
        return 0
    if not args.prompt.strip() or len(args.prompt.encode("utf-8")) > 8000:
        ask.error("provide a nonempty prompt of at most 8000 UTF-8 bytes")

    try:
        with inference_lease() as acquired:
            if not acquired:
                raise InferenceError("Tuesday is already handling an inference request.")
            provider = Ollama()
            provider.require_idle()
            model = select_model(provider.installed_models(), snapshot())
            print(f"Using {model.tag}", file=sys.stderr)
            reply = provider.generate(model, args.prompt)
            print(reply)
    except (InferenceError, OSError) as error:
        print(f"Tuesday: {error}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
