"""Verify the standalone Y setup before importing Isaac Sim."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MAPPING = Path("real_to_sim/direct50/Y.json")
USD = Path("simulation/assets/PiperBall_anchor.usd")
Y_SHA256 = "b95512a4c9844f688bbdee06cf136d266a41ef2797670d4aa92968f6bcc63e6c"
FILES = (
    MAPPING,
    MAPPING.with_name("mapper.py"),
    USD,
    Path("simulation/cases.jsonl"),
    Path("simulation/physics/Y/contact.json"),
    Path("simulation/physics/load.json"),
    Path("simulation/physics/pad_physics.py"),
    Path("simulation/physics/rigid_grip.py"),
    Path("simulation/scene.py"),
)


def verify(root=ROOT):
    """Validate a fixed set of paths. Never select an alternate scene."""
    root = root.resolve()
    manifest = (root / "simulation/scene.sha256").read_text(encoding="ascii")
    entries = [line.split("  ", 1) for line in manifest.splitlines()]
    hashes = {path: digest for digest, path in entries}
    if len(entries) != len(FILES) or set(hashes) != {p.as_posix() for p in FILES}:
        raise ValueError("Unexpected Y scene manifest")
    if hashes[MAPPING.as_posix()] != Y_SHA256:
        raise ValueError("Unexpected Y calibration digest")
    for path in FILES:
        file = root / path
        if file.resolve(strict=True) != file:
            raise ValueError(f"Expected a local copy of {path}")
        with file.open("rb") as source:
            digest = hashlib.file_digest(source, "sha256").hexdigest()
        if digest != hashes[path.as_posix()]:
            raise ValueError(f"Y checksum mismatch: {path}")
    return json.loads((root / MAPPING).read_bytes())


if __name__ == "__main__":
    verify()
    print(f"Y OK | {len(FILES)} files | Y.json {Y_SHA256}")
