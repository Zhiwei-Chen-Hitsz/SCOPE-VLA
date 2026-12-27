"""Verify the real Ball demonstrations without h5py or a training environment."""
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DAY = "2026-12-10"
FILES = {
    ".complete", "quality_report.json", "robot/merged_raw.hdf5", "robot/merged.hdf5",
    "aligned/merged.hdf5", "aligned/quality_report.json",
    "video/cam_third.mp4", "video/cam_wrist.mp4",
}


def verify(root=ROOT):
    root = root.resolve()
    manifest = json.loads((root / "manifest.json").read_bytes())
    if (manifest["date"], manifest["source"], manifest["fps"]) != (DAY, "real", 30):
        raise ValueError("Expected the 30 Hz real Ball dataset")
    records = manifest["episodes"]
    if [row["episode"] for row in records] != list(range(50)):
        raise ValueError("Expected episodes 0 through 49")
    folder = root / "raw" / DAY
    if {p.name for p in folder.iterdir()} != {str(i) for i in range(50)}:
        raise ValueError("Unexpected set of episode directories")
    raw = aligned = frames = 0
    for row in records:
        path = folder / str(row["episode"])
        first, last = row["source_row_start"], row["source_row_end_inclusive"]
        if not 0 <= first <= last < row["raw_rows"] or row["frames"] <= 0:
            raise ValueError(f"Invalid row bounds in {path}")
        raw += row["raw_rows"]
        aligned += last - first + 1
        frames += row["frames"]
        if set(row["sha256"]) != FILES:
            raise ValueError(f"Incomplete manifest for {path}")
        actual = {p.relative_to(path).as_posix() for p in path.rglob("*") if p.is_file()}
        if actual != FILES:
            raise ValueError(f"Unexpected contents in {path}")
        for name, expected in row["sha256"].items():
            file = path / name
            if file.resolve(strict=True) != file:
                raise ValueError(f"Expected a local file at {file}")
            with file.open("rb") as src:
                if hashlib.file_digest(src, "sha256").hexdigest() != expected:
                    raise ValueError(f"SHA256 mismatch: {file}")
    if (raw, aligned, frames) != (35425, 35067, 35122):
        raise ValueError("Unexpected raw, aligned or output counts")
    print(f"Ball OK | {len(records)} episodes | {len(records)*len(FILES)} files | "
          f"{raw} raw rows | {aligned} aligned rows | {frames} training frames")


if __name__ == "__main__":
    verify()
