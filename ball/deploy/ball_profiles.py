"""Shared Ball profile selection for the launchers, client and probe."""
import argparse
import json
from pathlib import Path

SETTINGS = json.loads((Path(__file__).resolve().parents[1] / "profiles.json").read_text())
MODELS = SETTINGS["models"]
PREFERRED = SETTINGS["preferred"]
DEFAULT_MODEL = SETTINGS["default"]
if DEFAULT_MODEL not in PREFERRED or not set(PREFERRED).issubset(MODELS):
    raise ValueError("Ball default must be preferred and all preferred profiles must exist")


def add_model_argument(parser):
    choices = PREFERRED + [name for name in MODELS if name not in PREFERRED]
    parser.add_argument("model", nargs="?", choices=choices, default=DEFAULT_MODEL,
                        help=f"Preferred: {', '.join(PREFERRED)} (default: %(default)s)")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    add_model_argument(parser)
    print(parser.parse_args().model)
