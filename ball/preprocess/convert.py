#!/usr/bin/env python3
"""Piper single arm -> LeRobot v2.1. Raw inputs are never modified.

Uses a LeRobot writer with CODEBASE_VERSION v2.1.
State/action: six absolute joint angles (rad), gripper opening (m).
Action is the recorded future follower feedback, NOT a master command.
Keep the timeline intact; training masks select starting points, not rows.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import shutil
import subprocess
import tempfile
from importlib.metadata import version
from pathlib import Path

import cv2
import h5py
import numpy as np

CAMERAS = ("third", "wrist")
NAMES = [f"joint_{i}" for i in range(1, 7)] + ["gripper_opening"]


def write_json(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")


def nearest(reference, samples):
    right = np.clip(np.searchsorted(samples, reference), 0, len(samples) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(samples[right] - reference) < abs(samples[left] - reference), right, left)


def source_tables(path):
    """Keep camera files at the episode root. Never shift the aligned table twice."""
    if (path / "aligned").is_dir():
        return "aligned/merged.hdf5", "aligned/quality_report.json"
    return "robot/merged.hdf5", "quality_report.json"


def discover(roots):
    found = set()
    for root in roots:
        root = root.expanduser().resolve()
        if not root.is_dir():
            raise NotADirectoryError(root)
        if (root / "robot/merged.hdf5").is_file():
            found.add(root)
        found.update(p.parent.parent for p in root.rglob("robot/merged.hdf5"))
    return sorted(found, key=lambda p: [int(s) if s.isdigit() else s for s in re.split(r"(\d+)", str(p))])


def read_episode(path, fps, clip_gripper=False, extra_action_lead_frames=1):
    if not (path / ".complete").is_file():
        raise ValueError("missing .complete; episode may still be recording")
    merged, quality = source_tables(path)
    report = json.loads((path / quality).read_text())
    if report.get("status") != "PASS" or report.get("recommended_for_conversion") is not True:
        raise ValueError("quality report does not recommend conversion (PASS required)")
    with h5py.File(path / merged, "r") as f:
        if "arm2" in f:
            raise ValueError("dual-arm file; refusing to silently discard arm2")
        state = np.column_stack((f["arm1/state/joints"][:], f["arm1/state/gripper/value"][:])).astype(np.float32)
        action = np.column_stack((f["arm1/action/joints"][:], f["arm1/action/gripper/value"][:])).astype(np.float32)
        ts = f["arm1/timestamp/state"][:]
        action_ts = f["arm1/timestamp/action"][:]
        if state.shape != (len(ts), 7) or action.shape != state.shape:
            raise ValueError(f"expected (N,7) state/action, got {state.shape}/{action.shape}")
        for arr in (state, action, ts, action_ts):
            if not np.isfinite(arr).all():
                raise ValueError("nonfinite data; refusing to remove rows and break temporal continuity")
        if len(ts) < 16 or np.any(np.diff(ts) <= 0) or np.any(np.diff(action_ts) <= 0):
            raise ValueError("short episode or nonmonotonic timestamps")
        if np.max(np.diff(ts)) > 0.1:
            raise ValueError("robot timestamp gap exceeds 100 ms")
        lead = float(f.attrs["action_lead_sec"])
        if not np.allclose(action_ts - ts, lead, atol=0.02, rtol=0):
            raise ValueError("recorded future action timestamps disagree with action_lead_sec")
        source = str(f.attrs.get("action_source", report.get("action_source", "unknown")))
        if source not in {"follower_feedback_future_offset", "follower_feedback_current"}:
            raise ValueError(f"unsupported action semantics: {source}")
        # Shift only current-feedback groups; keep the source HDF5 untouched.
        # Action at output row r is follower feedback at r + lead.
        if extra_action_lead_frames:
            if lead != 0 or source != "follower_feedback_current":
                raise ValueError("extra lead requires current-feedback source with zero existing lead")
            if extra_action_lead_frames >= len(ts):
                raise ValueError("action lead exceeds episode length")
            lead = extra_action_lead_frames / fps
            source = "follower_feedback_future_offset"
        # The tail has no future action; exclude it rather than wrapping.
        last_state_row = len(ts) - 1 - extra_action_lead_frames
        grid = ts[0] + np.arange(int(np.floor((ts[last_state_row] - ts[0]) * fps)) + 1) / fps
        rows = nearest(grid, ts)
        # Empirical maximum for the 50-episode experiment: 20.007134 ms.
        if np.max(abs(ts[rows] - grid)) > 0.02001:
            raise ValueError("robot resampling error exceeds experimental 20.01 ms tolerance")
        masks = {name: np.asarray(f[f"training/{name}"][:], dtype=bool)[rows]
                 for name in ("valid_sample_mask", "finite_sample_mask", "camera_sync_mask", "idle_sample_mask")}
        if not np.any(masks["valid_sample_mask"]):
            raise ValueError("no valid training starting points")
        camera_indices, camera_errors, sizes, counts = {}, {}, {}, {}
        for cam in CAMERAS:
            cam_ts = f[f"cameras/{cam}/alignment_timestamp"][:]
            if not np.isfinite(cam_ts).all() or np.any(np.diff(cam_ts) <= 0):
                raise ValueError(f"invalid {cam} camera timestamps")
            stored = f[f"alignment/{cam}_frame_index"][:].astype(np.int64)
            if len(stored) != len(ts) or np.any(stored < 0) or np.any(stored >= len(cam_ts)):
                raise ValueError(f"invalid {cam} alignment indices")
            offset = float(f.attrs.get("camera_offset_sec", 0.0))
            if offset and report.get("dataset_kind") != "timing_experiment":
                raise ValueError("camera offset requires explicit experiment provenance")
            if not np.array_equal(stored, nearest(ts + offset, cam_ts)):
                raise ValueError(f"{cam} stored alignment is not nearest timestamp alignment")
            indices = stored[rows]
            errors = cam_ts[indices] - ts[rows]
            # An occasional boundary/synchronization outlier is excluded via the
            # quality mask, not by dropping the whole otherwise usable episode.
            masks["camera_sync_mask"] &= abs(errors - offset) <= 0.05
            capture = cv2.VideoCapture(str(path / f"video/cam_{cam}.mp4"))
            try:
                count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
                video_fps = capture.get(cv2.CAP_PROP_FPS)
                ok, frame = capture.read()
                if not ok or frame is None or count != len(cam_ts) or abs(video_fps - fps) > 0.1:
                    raise ValueError(f"{cam} video/count/FPS mismatch")
                sizes[cam] = tuple(frame.shape)
                counts[cam] = count
            finally:
                capture.release()
            camera_indices[cam], camera_errors[cam] = indices, errors
        masks["valid_sample_mask"] &= masks["camera_sync_mask"]
        if not np.any(masks["valid_sample_mask"]):
            raise ValueError("no valid starts remain after checking actual camera alignment")
        state, action = state[rows], action[rows + extra_action_lead_frames]
        clipped = {"state": int(np.sum(state[:, 6] < 0)), "action": int(np.sum(action[:, 6] < 0))}
        if clip_gripper:
            state[:, 6] = np.maximum(state[:, 6], 0)
            action[:, 6] = np.maximum(action[:, 6], 0)
        return dict(path=path, state=state, action=action, rows=rows, grid=grid,
                    state_ts=ts[rows], action_ts=action_ts[rows + extra_action_lead_frames], masks=masks,
                    camera_indices=camera_indices, camera_errors=camera_errors,
                    sizes=sizes, counts=counts, lead=lead, source=source,
                    negative_gripper_count=clipped, quality=report)


def encode_h264(img_dir, video_path, fps, overwrite=False, **kwargs):
    """Bound FFmpeg threads; RGB images are stored as H.264 yuv420p MP4."""
    video_path = Path(video_path)
    video_path.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-hide_banner", "-loglevel", "error", "-y" if overwrite else "-n",
                    "-framerate", str(fps), "-start_number", "0", "-i", str(Path(img_dir) / "frame_%06d.png"),
                    "-an", "-c:v", "libx264", "-preset", "fast", "-crf", "18", "-threads", "2",
                    "-pix_fmt", "yuv420p", str(video_path)], check=True)


def load_writer():
    try:
        from lerobot.common.datasets import lerobot_dataset
    except ModuleNotFoundError as exc:
        if exc.name not in ("lerobot.common", "lerobot.common.datasets"):
            raise
        from lerobot.datasets import lerobot_dataset
    if lerobot_dataset.CODEBASE_VERSION != "v2.1":
        raise RuntimeError(f"Writer format is {lerobot_dataset.CODEBASE_VERSION}; v2.1 required.")
    print(f"LeRobot package {version('lerobot')}; dataset format {lerobot_dataset.CODEBASE_VERSION}")
    if shutil.which("ffmpeg") is None:
        raise RuntimeError("ffmpeg required")
    # Same API as the previous converter, but use H.264 for portable playback.
    lerobot_dataset.encode_video_frames = encode_h264
    return lerobot_dataset.LeRobotDataset


def features(episode):
    result = {key: {"dtype": "float32", "shape": (7,), "names": NAMES}
              for key in ("observation.state", "action")}
    for cam in CAMERAS:
        h, w, c = episode["sizes"][cam]
        result[f"observation.images.{cam}"] = {"dtype": "video", "shape": (c, h, w), "names": ["channels", "height", "width"]}
        result[f"source.{cam}_frame_index"] = {"dtype": "int64", "shape": (1,), "names": None}
        result[f"source.{cam}_time_error_sec"] = {"dtype": "float64", "shape": (1,), "names": None}
    for key in ("source.state_timestamp", "source.action_timestamp", "source.grid_timestamp"):
        result[key] = {"dtype": "float64", "shape": (1,), "names": None}
    result["source.robot_row_index"] = {"dtype": "int64", "shape": (1,), "names": None}
    for key in ("valid_sample", "finite_sample", "camera_sync", "idle_sample"):
        result[f"training.{key}"] = {"dtype": "bool", "shape": (1,), "names": None}
    return result


def frame_generator(ep):
    captures = {cam: cv2.VideoCapture(str(ep["path"] / f"video/cam_{cam}.mp4")) for cam in CAMERAS}
    current = {cam: -1 for cam in CAMERAS}
    cached = {}
    try:
        for i in range(len(ep["rows"])):
            frame = {"observation.state": ep["state"][i], "action": ep["action"][i]}
            for cam in CAMERAS:
                wanted = int(ep["camera_indices"][cam][i])
                while current[cam] < wanted:
                    ok, image = captures[cam].read()
                    if not ok or image is None:
                        raise RuntimeError(f"{cam} decoder ended at {current[cam]+1}, need {wanted}")
                    current[cam] += 1
                    cached[cam] = image
                frame[f"observation.images.{cam}"] = cv2.cvtColor(cached[cam], cv2.COLOR_BGR2RGB)
                frame[f"source.{cam}_frame_index"] = np.array([wanted], dtype=np.int64)
                frame[f"source.{cam}_time_error_sec"] = np.array([ep["camera_errors"][cam][i]], dtype=np.float64)
            for key, arr in (("source.state_timestamp", ep["state_ts"]), ("source.action_timestamp", ep["action_ts"]),
                             ("source.grid_timestamp", ep["grid"]), ("source.robot_row_index", ep["rows"])):
                frame[key] = np.asarray([arr[i]])
            for name, values in ep["masks"].items():
                frame["training." + name.removesuffix("_mask")] = np.array([values[i]], dtype=bool)
            yield frame
    finally:
        for capture in captures.values():
            capture.release()


def modality():
    slices = {name: {"start": i, "end": i+1, "absolute": True, "dtype": "float32"} for i, name in enumerate(NAMES)}
    # Short gripper name allows existing stats code to identify the final channel.
    slices["gripper"] = slices.pop("gripper_opening")
    return {"state": slices, "action": slices,
            "video": {"primary_image": {"original_key": "observation.images.third"},
                      "wrist_image": {"original_key": "observation.images.wrist"}},
            "annotation": {"human.action.task_description": {"original_key": "task_index"}}}


def statistics(arr):
    return {"mean": arr.mean(0).tolist(), "std": arr.std(0).tolist(), "min": arr.min(0).tolist(),
            "max": arr.max(0).tolist(), "q01": np.quantile(arr, .01, axis=0).tolist(), "q99": np.quantile(arr, .99, axis=0).tolist()}


def source_hashes(path):
    result = {}
    for relative in (*source_tables(path), "video/cam_third.mp4", "video/cam_wrist.mp4"):
        digest = hashlib.sha256()
        with (path / relative).open("rb") as file:
            for block in iter(lambda: file.read(1024*1024), b""):
                digest.update(block)
        result[relative] = digest.hexdigest()
    return result


def validate_v21_contract(root, fps):
    """Audit the official v2.1 disk contract independently of source episodes.

    Reference: huggingface/lerobot v0.3.3 datasets/{utils,compute_stats,
    lerobot_dataset}. Extra source/training columns are valid declared features.
    stats_gr00t.json/modality.json are VLA-JEPA extensions, not standard v2.1.
    """
    import pyarrow as pa
    import pyarrow.parquet as pq
    root = Path(root)
    info = json.loads((root / "meta/info.json").read_text())
    def require(condition, message):
        if not condition:
            raise ValueError("v2.1 contract: " + message)
    def lines(name):
        return [json.loads(line) for line in (root / "meta" / name).read_text().splitlines() if line.strip()]
    require(info["codebase_version"] == "v2.1", "wrong dataset version")
    require(info["fps"] == fps, "wrong FPS")
    episodes, tasks, stats = lines("episodes.jsonl"), lines("tasks.jsonl"), lines("episodes_stats.jsonl")
    require([ep["episode_index"] for ep in episodes] == list(range(info["total_episodes"])), "episode IDs not contiguous")
    require([ep["episode_index"] for ep in stats] == list(range(info["total_episodes"])), "episode stats IDs mismatch")
    require([t["task_index"] for t in tasks] == list(range(info["total_tasks"])), "task IDs mismatch")
    require(all(isinstance(t["task"], str) and t["task"].strip() for t in tasks), "empty task description")
    task_texts = {t["task_index"]: t["task"] for t in tasks}
    expected = {"timestamp": "float32", "frame_index": "int64", "episode_index": "int64", "index": "int64", "task_index": "int64"}
    for key, dtype in expected.items():
        require(info["features"][key]["dtype"] == dtype and info["features"][key]["shape"] == [1], f"standard field {key}")
    video_keys = [k for k, ft in info["features"].items() if ft["dtype"] == "video"]
    require(info["total_videos"] == len(episodes)*len(video_keys), "video count")
    require(info["total_chunks"] == (len(episodes)+info["chunks_size"]-1)//info["chunks_size"], "chunk count")
    require(len(list(root.glob("data/chunk-*/*.parquet"))) == len(episodes), "Parquet file count")
    require(len(list(root.glob("videos/chunk-*/*/*.mp4"))) == info["total_videos"], "MP4 file count")
    all_vectors = {"observation.state": [], "action": []}
    offset = 0
    for ep, ep_stats in zip(episodes, stats):
        e, n = ep["episode_index"], ep["length"]
        table = pq.read_table(root / info["data_path"].format(episode_chunk=e//info["chunks_size"], episode_index=e))
        require(table.num_rows == n and n > 0, f"episode {e} length")
        numeric_keys = {k for k, ft in info["features"].items() if ft["dtype"] not in ("video", "image")}
        require(set(table.column_names) == numeric_keys, f"episode {e} columns")
        data = table.to_pydict()
        np.testing.assert_array_equal(data["frame_index"], np.arange(n))
        np.testing.assert_array_equal(data["index"], np.arange(offset, offset+n))
        np.testing.assert_array_equal(data["episode_index"], np.full(n, e))
        np.testing.assert_allclose(data["timestamp"], np.arange(n)/fps, atol=1e-5, rtol=0)
        ids = set(data["task_index"])
        require(ids <= task_texts.keys(), f"episode {e} unknown task ID")
        require(set(ep["tasks"]) == {task_texts[i] for i in ids}, f"episode {e} task text mismatch")
        require(set(ep_stats["stats"]) == set(info["features"]), f"episode {e} stats keys")
        for key in numeric_keys:
            ft = info["features"][key]
            arrow = table.schema.field(key).type
            if ft["shape"] != [1]:
                require(pa.types.is_list(arrow) or pa.types.is_fixed_size_list(arrow), f"{key} must be an Arrow vector")
                arrow = arrow.value_type
            require(arrow == pa.from_numpy_dtype(np.dtype(ft["dtype"])), f"{key} Arrow dtype differs from info.json")
            values = np.asarray(data[key]).reshape(n, -1)
            require(values.shape[1:] == tuple(ft["shape"]), f"{key} dimensions")
            recorded = ep_stats["stats"][key]
            require(recorded["count"] == [n], f"{key} stats count")
            for name, actual in (("min", values.min(0)), ("max", values.max(0)), ("mean", values.mean(0)), ("std", values.std(0))):
                np.testing.assert_allclose(recorded[name], actual, atol=2e-5, rtol=2e-5, err_msg=f"{key}/{name}")
            if key in all_vectors:
                all_vectors[key].append(values)
        for key in video_keys:
            ft, s = info["features"][key], ep_stats["stats"][key]
            shape = dict(zip(ft["names"], ft["shape"]))
            require(shape.get("channels", shape.get("channel")) == 3, f"{key} RGB channels")
            for name in ("min", "max", "mean", "std"):
                arr = np.asarray(s[name])
                require(arr.shape == (3, 1, 1) and np.isfinite(arr).all(), f"{key}/{name} stats shape")
                require(np.all((arr >= 0) & (arr <= 1)), f"{key}/{name} stats must be normalized")
            require(0 < s["count"][0] <= n, f"{key} sampled image stats count")
            vi = ft.get("info", ft.get("video_info", {}))
            require(vi["video.fps"] == fps and vi["video.height"] == shape["height"] and vi["video.width"] == shape["width"], f"{key} video metadata")
            video = root / info["video_path"].format(episode_chunk=e//info["chunks_size"], episode_index=e, video_key=key)
            probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=codec_name,pix_fmt", "-of", "json", str(video)]))["streams"][0]
            require(probe["codec_name"] == vi["video.codec"] and probe["pix_fmt"] == vi["video.pix_fmt"], f"{key} codec metadata")
        offset += n
    require(offset == info["total_frames"], "global frame count")
    # This file is an additional VLA-JEPA cache; check against actual full data.
    extra = json.loads((root / "meta/stats_gr00t.json").read_text())
    for key, arrays in all_vectors.items():
        actual = statistics(np.concatenate(arrays))
        for name, values in actual.items():
            np.testing.assert_allclose(extra[key][name], values, rtol=2e-5, atol=2e-5, err_msg=f"GR00T cache {key}/{name}")
    return {"status": "PASS", "reference": "huggingface/lerobot v0.3.3", "format": "v2.1", "episodes": len(episodes), "frames": offset}


def validate_output(root, episodes, fps):
    import pyarrow.parquet as pq
    info = json.loads((root / "meta/info.json").read_text())
    assert info["codebase_version"] == "v2.1", info["codebase_version"]
    assert info["total_episodes"] == len(episodes)
    for e, ep in enumerate(episodes):
        data = pq.read_table(root / info["data_path"].format(episode_chunk=e//info["chunks_size"], episode_index=e)).to_pydict()
        for key in ("observation.state", "action"):
            np.testing.assert_array_equal(np.asarray(data[key], np.float32), ep["state" if key == "observation.state" else "action"])
        np.testing.assert_array_equal(data["source.robot_row_index"], ep["rows"])
        for name, mask in ep["masks"].items():
            np.testing.assert_array_equal(data["training." + name.removesuffix("_mask")], mask)
        for key, arr in (("source.state_timestamp", ep["state_ts"]), ("source.action_timestamp", ep["action_ts"]),
                         ("source.grid_timestamp", ep["grid"])):
            np.testing.assert_array_equal(data[key], arr)
        np.testing.assert_allclose(data["timestamp"], np.arange(len(ep["rows"]))/fps, atol=1e-5)
        for cam in CAMERAS:
            np.testing.assert_array_equal(data[f"source.{cam}_frame_index"], ep["camera_indices"][cam])
            video = root / info["video_path"].format(episode_chunk=e//info["chunks_size"], episode_index=e, video_key=f"observation.images.{cam}")
            capture = cv2.VideoCapture(str(video))
            original = cv2.VideoCapture(str(ep["path"] / f"video/cam_{cam}.mp4"))
            selected = {0, len(ep["rows"])//2, len(ep["rows"])-1}
            try:
                decoded = 0
                while True:
                    ok, image = capture.read()
                    if not ok:
                        break
                    if image.shape != ep["sizes"][cam]:
                        raise RuntimeError("output video resolution mismatch")
                    if decoded in selected:
                        original.set(cv2.CAP_PROP_POS_FRAMES, int(ep["camera_indices"][cam][decoded]))
                        ok_source, source_image = original.read()
                        if not ok_source:
                            raise RuntimeError("source frame cannot be decoded during validation")
                        # Compression changes pixels; low mean difference verifies
                        # camera identity, frame mapping and RGB/BGR orientation.
                        mae = float(np.mean(abs(image.astype(np.float32)-source_image.astype(np.float32))))
                        if mae > 12:
                            raise RuntimeError(f"encoded frame differs from aligned source: {cam}/{decoded}, MAE={mae}")
                    decoded += 1
                if decoded != len(ep["rows"]) or abs(capture.get(cv2.CAP_PROP_FPS)-fps) > .1:
                    raise RuntimeError(f"output video invalid: {video}, decoded {decoded} frames")
            finally:
                capture.release()
                original.release()
    contract = validate_v21_contract(root, fps)
    return {"status": "PASS", "official_v21_contract": contract, "episodes": len(episodes), "frames": sum(len(ep["rows"]) for ep in episodes),
            "checks": ["v2.1 metadata", "exact state/action equality", "exact source timestamps", "camera mapping indices",
                       "aligned source/output image comparison", "uniform timestamps", "full video decoding", "training masks"]}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, action="append", required=True)
    p.add_argument("--output", type=Path, required=True, help="New directory; existing outputs are never overwritten")
    p.add_argument("--repo-id", default="local/ball")
    p.add_argument("--task", default="Put the small ball on the green plate into the white bottle.", help="Actual instruction; technical PASS does not certify task success")
    p.add_argument("--fps", type=int, default=30)
    mode = p.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true")
    mode.add_argument("--verify-existing", action="store_true",
                      help="Compare every episode to the existing dataset without writing files")
    p.set_defaults(skip_invalid=False, clip_gripper=False)
    p.add_argument("--extra-action-lead-frames", type=int, default=1, choices=[1], help="Shift zero-lead follower feedback one source row into the future")
    args = p.parse_args()
    if args.fps != 30 or not args.task.strip():
        p.error("current Piper recordings require fps=30 and a nonempty actual task description")
    episodes, rejected = [], []
    for path in discover(args.input):
        try:
            ep = read_episode(path, args.fps, args.clip_gripper, args.extra_action_lead_frames)
            if episodes and (ep["sizes"] != episodes[0]["sizes"] or ep["lead"] != episodes[0]["lead"]):
                raise ValueError("resolution or action lead differs from other episodes")
            episodes.append(ep)
            print(f"PASS {path}: {len(ep['rows'])} output frames; {int(ep['masks']['valid_sample_mask'].sum())} valid starts")
        except (OSError, ValueError, KeyError) as exc:
            rejected.append({"source": str(path), "reason": str(exc)})
            print(f"REJECT {path}: {exc}")
            if not args.skip_invalid:
                raise
    if not episodes:
        raise RuntimeError("no eligible episodes")
    if args.dry_run:
        print(json.dumps({"accepted_episodes": len(episodes), "rejected_episodes": len(rejected),
                          "frames": sum(len(ep["rows"]) for ep in episodes),
                          "valid_starts": sum(int(ep["masks"]["valid_sample_mask"].sum()) for ep in episodes)}))
        print("Dry run completed; no output written")
        return
    output = args.output.expanduser().resolve()
    if args.verify_existing:
        print(json.dumps(validate_output(output, episodes, args.fps)))
        return
    if output.exists():
        raise FileExistsError(f"Choose a new output; existing path protected: {output}")
    Writer = load_writer()
    output.parent.mkdir(parents=True, exist_ok=True)
    stage = Path(tempfile.mkdtemp(prefix=output.name + ".partial-", dir=output.parent)) / "dataset"
    writer = None
    try:
        writer = Writer.create(repo_id=args.repo_id, root=stage, fps=args.fps, robot_type="piper_single",
                               features=features(episodes[0]), use_videos=True, video_backend="pyav",
                               image_writer_processes=0, image_writer_threads=4)
        if writer.meta.info["codebase_version"] != "v2.1":
            raise RuntimeError("writer does not produce v2.1")
        for ep in episodes:
            for frame in frame_generator(ep):
                frame["task"] = args.task.strip()
                writer.add_frame(frame)
            writer.save_episode()
        # v2.1 revisions differ: some finalize per save_episode, others expose
        # consolidate/finalize. Validate the completed on-disk result in all cases.
        if hasattr(writer, "consolidate"):
            writer.consolidate()
        elif hasattr(writer, "finalize"):
            writer.finalize()
        write_json(stage / "meta/modality.json", modality())
        write_json(stage / "meta/stats_gr00t.json", {key: statistics(np.concatenate([ep[arr] for ep in episodes]))
                                                    for key, arr in (("observation.state", "state"), ("action", "action"))})
        manifest = {"format": "v2.1", "lerobot_package_version": version("lerobot"),
                    "format_reference": "huggingface/lerobot v0.3.3 (b883328e6c95681ca90a18b102e4ae5e1f91e2bf)",
                    "task": args.task.strip(), "robot_type": "piper_single", "fps": args.fps,
                    "units": {"joints": "rad", "gripper": "m"}, "action_source": episodes[0]["source"],
                    "action_lead_sec": episodes[0]["lead"], "extra_action_lead_frames": args.extra_action_lead_frames, "clip_gripper": args.clip_gripper,
                    "sampling": "uniform output grid, nearest robot state; stored nearest-camera indices; explicit extra action shift after source quality checks",
                    "mask_policy": "retain continuous episodes; adapter filters start points and checks future window",
                    "sources": [{"episode_index": e, "path": str(ep["path"]), "frames": len(ep["rows"]),
                                 "sha256": source_hashes(ep["path"]),
                                 "negative_gripper_count": ep["negative_gripper_count"], "quality": ep["quality"]} for e, ep in enumerate(episodes)],
                    "rejected": rejected}
        write_json(stage / "meta/conversion_manifest.json", manifest)
        result = validate_output(stage, episodes, args.fps)
        write_json(stage / "meta/conversion_validation.json", result)
        # Rename only after all validation passes. Partial failures remain inspectable.
        if output.exists():
            raise FileExistsError(output)
        stage.rename(output)
        stage.parent.rmdir()
        print(json.dumps(result)); print(f"Output: {output}")
    except Exception:
        print(f"Conversion failed. Partial data retained at {stage}")
        raise
    finally:
        if writer is not None:
            writer.stop_image_writer()


if __name__ == "__main__":
    main()
