"""Read-only model store. Pin and record use, never evict a checkpoint on launch."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

ROOT = Path(__file__).resolve().parents[1]
MODELS = json.loads((ROOT / "profiles.json").read_text())["models"]
STATE = ROOT / "work" / "cache"


def mount():
    if "BALL_MOUNT" not in os.environ:
        return
    point = os.environ["BALL_MOUNT"]
    def field(key):
        return subprocess.check_output(["findmnt", "-nr", "-M", point, "-o", key], text=True).strip()
    if (field("UUID") != os.environ["BALL_UUID"]
            or not field("SOURCE").endswith("[" + os.environ["BALL_SUBVOL"] + "]")
            or "rw" not in field("OPTIONS").split(",")
            or (ROOT / "weights").resolve(strict=True) != Path(point, "ball/weights")):
        raise RuntimeError("unexpected storage mount")


def choose(name):
    mount()
    for parent in (Path("/dev/shm/ball/weights"), ROOT / "weights"):
        path = parent / name / "1095"
        if path.is_dir():
            return path.resolve(strict=True)
    raise FileNotFoundError(name)


def verify(name, ckpt, full=False):
    manifest = ckpt / "model.sha256"
    digest = hashlib.sha256(manifest.read_bytes()).hexdigest()
    if digest != MODELS[name]["model_sha256"]:
        raise RuntimeError("unrecognized model manifest")
    files = []
    for line in manifest.read_text().splitlines():
        _, rel = line.split("  ", 1)
        file = ckpt / rel
        if not file.resolve(strict=True).is_relative_to(ckpt) or not file.is_file():
            raise RuntimeError("invalid model path")
        st = file.stat()
        files.append([rel, st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns])
    index = STATE / (name + ".verified")
    identity = json.dumps([str(ckpt), digest, files])
    if full or not index.exists() or index.read_text() != identity:
        subprocess.run(["sha256sum", "--quiet", "-c", "model.sha256"], cwd=ckpt, check=True)
        index.write_text(identity)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=("list", "verify", "pin", "touch", "unpin"))
    parser.add_argument("name", nargs="?", choices=MODELS)
    args = parser.parse_args()
    STATE.mkdir(parents=True, exist_ok=True)
    if args.action == "list":
        for name in MODELS:
            used = STATE / (name + ".used")
            print(name, "pinned" if (STATE / (name + ".pin")).exists() else "-",
                  time.ctime(used.stat().st_mtime) if used.exists() else "unused",
                  "RAM" if (Path("/dev/shm/ball/weights") / name / "1095").is_dir() else "disk")
        return
    if not args.name:
        parser.error("a model name is required")
    lock = STATE / (args.name + ".lock")
    with lock.open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if args.action == "verify":
            verify(args.name, choose(args.name), full=True)
        elif args.action == "touch":
            (STATE / (args.name + ".used")).touch()
        elif args.action == "pin":
            (STATE / (args.name + ".pin")).touch(exist_ok=False)
        else:
            (STATE / (args.name + ".pin")).unlink()


if __name__ == "__main__":
    main()
