"""Construct an isolated, byte-checked JAX source tree for one Ball profile."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess

HERE = Path(__file__).resolve().parent
CONFIG = json.loads((HERE.parent / "profiles.json").read_text())


def build(name, destination):
    profile = CONFIG["models"][name]
    shutil.copytree(HERE / "base", destination, ignore=shutil.ignore_patterns("__pycache__", "*.pyc"))
    if name != "N":
        with (HERE / (name + ".patch")).open("rb") as patch:
            subprocess.run(["patch", "--batch", "--fuzz=0", "--forward", "-s", "-p1"],
                           stdin=patch, cwd=destination, check=True)
    manifest = ""
    for path in sorted(destination.rglob("*.py"), key=lambda f: f.as_posix()):
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        manifest += f"{digest}  {path.relative_to(destination).as_posix()}\n"
    if hashlib.sha256(manifest.encode()).hexdigest() != profile["source_sha256"]:
        raise ValueError(f"Invalid source tree for {name}")
    (destination / "source.sha256").write_text(manifest)
    print(name, profile["source_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("name", choices=CONFIG["models"])
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    build(args.name, args.destination)
