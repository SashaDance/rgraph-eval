from __future__ import annotations

import json
import bisect
import math
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from PIL import Image

from common import image_paths, normalized_frame_name, read_json, update_run_report, write_json_atomic


def planning_goal(source: Path | None, explicit: str | None) -> tuple[str, dict[str, Any]]:
    if explicit and explicit.strip():
        return explicit.strip(), {"type": "explicit_text"}
    if source is None:
        raise ValueError("A planning goal or planning-goal JSON is required")
    value = read_json(source)
    goal = value.get("planning_goal") if isinstance(value, dict) else None
    if not isinstance(goal, str) or not goal.strip():
        raise ValueError(f"No planning_goal in {source}")
    allowed = {
        "schema_version", "episode_id", "dataset_name", "scene_id", "planning_goal",
        "frame_count", "source_dataset", "source_subset",
    }
    forbidden = sorted(set(value) - allowed)
    if forbidden:
        raise ValueError(f"Planning-goal input contains forbidden extra fields: {forbidden}")
    return goal.strip(), {
        "type": "planning_goal_json",
        "episode_id": value.get("episode_id"),
        "dataset_name": value.get("dataset_name"),
        "scene_id": value.get("scene_id"),
    }


def video_timestamps(video: Path) -> list[float]:
    command = [
        "ffprobe", "-v", "error", "-select_streams", "v:0",
        "-show_entries", "frame=best_effort_timestamp_time", "-of", "json",
        str(video),
    ]
    value = json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)
    timestamps = []
    for frame in value.get("frames", []):
        timestamp = float(frame["best_effort_timestamp_time"])
        if not math.isfinite(timestamp):
            raise ValueError(f"Non-finite video timestamp in {video}")
        timestamps.append(timestamp)
    if timestamps != sorted(timestamps):
        raise ValueError(f"Non-monotonic video timestamps in {video}")
    return timestamps


def sampled_frame_indices(timestamps: list[float], target_fps: float) -> list[int]:
    if not math.isfinite(target_fps) or target_fps <= 0:
        raise ValueError("target_fps must be a positive finite number")
    if not timestamps:
        return []
    if len(timestamps) == 1:
        return [0]
    step = 1.0 / target_fps
    desired = timestamps[0]
    selected = []
    while desired <= timestamps[-1] + 1e-9:
        right = bisect.bisect_left(timestamps, desired)
        candidates = [index for index in (right - 1, right) if 0 <= index < len(timestamps)]
        selected.append(min(candidates, key=lambda index: (abs(timestamps[index] - desired), index)))
        desired += step
    selected.extend((0, len(timestamps) - 1))
    return sorted(set(selected))


def decode_video(video: Path, temporary: Path) -> tuple[list[Path], list[float]]:
    if not video.is_file():
        raise FileNotFoundError(video)
    pattern = temporary / "frame_%09d.png"
    command = [
        "ffmpeg", "-hide_banner", "-loglevel", "error", "-i", str(video),
        "-vsync", "0", str(pattern),
    ]
    subprocess.run(command, check=True)
    decoded = image_paths(temporary)
    timestamps = video_timestamps(video)
    if len(decoded) != len(timestamps):
        raise ValueError(
            f"Decoded frame/timestamp mismatch for {video}: {len(decoded)} != {len(timestamps)}"
        )
    return decoded, timestamps


def prepare(
    output: Path,
    images: Path | None,
    video: Path | None,
    goal_json: Path | None,
    goal_text: str | None,
    overwrite: bool = False,
    target_video_fps: float | None = None,
) -> dict[str, Any]:
    if (images is None) == (video is None):
        raise ValueError("Specify exactly one of --images or --video")
    context_path = output / "input.json"
    if context_path.is_file() and not overwrite:
        existing = read_json(context_path)
        existing_sampling = existing.get("source", {}).get("temporal_sampling")
        requested_fps = float(target_video_fps) if video is not None and target_video_fps is not None else None
        existing_fps = existing_sampling.get("target_fps") if isinstance(existing_sampling, dict) else None
        try:
            existing_frames = image_paths(output / "frames")
            if len(existing_frames) == int(existing["frame_count"]) and existing_fps == requested_fps:
                return existing
        except Exception:
            pass
    if output.exists() and not overwrite and not context_path.is_file():
        visible = {path.name for path in output.iterdir() if not path.name.startswith(".")}
        if visible - {"frames"}:
            raise FileExistsError(f"Refusing non-empty unprepared output: {output}")
    output.mkdir(parents=True, exist_ok=True)
    frames_out = Path(tempfile.mkdtemp(prefix=".frames.", dir=output))
    frames_out.chmod(0o755)
    goal, source_metadata = planning_goal(goal_json, goal_text)
    with tempfile.TemporaryDirectory(prefix="unified_sgg_decode_") as temporary_name:
        temporary = Path(temporary_name)
        if images is not None:
            all_sources = image_paths(images)
            timestamps = None
            selected_indices = list(range(len(all_sources)))
        else:
            all_sources, timestamps = decode_video(video, temporary)
            selected_indices = (
                sampled_frame_indices(timestamps, float(target_video_fps))
                if target_video_fps is not None else list(range(len(all_sources)))
            )
        sources = [all_sources[index] for index in selected_indices]
        dimensions = set()
        for index, source in enumerate(sources):
            with Image.open(source) as image:
                rgb = image.convert("RGB")
                dimensions.add(rgb.size)
                rgb.save(frames_out / normalized_frame_name(index), format="PNG")
    if len(dimensions) != 1:
        raise ValueError(f"Frame dimensions vary within video: {sorted(dimensions)}")
    width, height = next(iter(dimensions))
    context = {
        "schema_version": "unified_sgg_input_v1",
        "planning_goal": goal,
        "frame_count": len(sources),
        "width": width,
        "height": height,
        "frame_pattern": "frames/frame_%06d.png",
        "source": {
            **source_metadata,
            "input_kind": "image_directory" if images is not None else "video",
            "input_path": str((images or video).resolve()),
        },
    }
    if video is not None:
        context["source"]["temporal_sampling"] = {
            "method": "timestamp_nearest_preserve_endpoints_v1" if target_video_fps is not None else "all_frames_v1",
            "target_fps": float(target_video_fps) if target_video_fps is not None else None,
            "original_frame_count": len(all_sources),
            "sampled_frame_count": len(sources),
            "source_frame_map": [
                {
                    "output_frame_index": output_index,
                    "source_frame_index": source_index,
                    "source_timestamp_seconds": timestamps[source_index],
                }
                for output_index, source_index in enumerate(selected_indices)
            ],
        }
    final_frames = output / "frames"
    backup = None
    if final_frames.exists():
        backup = output / ".frames.backup"
        if backup.exists():
            shutil.rmtree(backup)
        final_frames.replace(backup)
    frames_out.replace(final_frames)
    if backup is not None:
        shutil.rmtree(backup)
    write_json_atomic(context_path, context)
    update_run_report(output, "prepare", "success", {
        "frame_count": len(sources),
        "input_kind": context["source"]["input_kind"],
        "target_video_fps": float(target_video_fps) if target_video_fps is not None else None,
    })
    return context
