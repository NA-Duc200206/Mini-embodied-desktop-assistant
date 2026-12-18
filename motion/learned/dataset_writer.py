"""NumPy/JSONL LeRobot-compatible dataset writer and validator (no GPU/torch deps)."""

from __future__ import annotations

import json
import math
import os
import tempfile
from pathlib import Path
from typing import Any

import numpy as np

from interface.spec import RobotSpec
from interface.types import build_lerobot_features

_REQUIRED_NPZ_KEYS: tuple[str, ...] = (
    "observation.images.head",
    "observation.state",
    "action",
    "timestamp",
    "frame_index",
    "episode_index",
    "task_index",
)


def _assert_no_privileged_keys(obj: Any, path: str = "") -> None:
    """Reject dicts or nested structures containing any 'privileged' key."""
    if isinstance(obj, dict):
        for key, value in obj.items():
            key_str = str(key)
            next_path = f"{path}.{key_str}" if path else key_str
            if "privileged" in key_str.lower():
                raise ValueError(f"Privileged data must not be stored in dataset: '{next_path}'")
            _assert_no_privileged_keys(value, next_path)
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            _assert_no_privileged_keys(item, f"{path}[{idx}]")


def _serialize_features(spec: RobotSpec) -> dict[str, dict[str, Any]]:
    """Serialize `build_lerobot_features(spec)` into JSON-compatible dicts."""
    raw = build_lerobot_features(spec)
    serialized: dict[str, dict[str, Any]] = {}
    for name, feat in raw.items():
        serialized[name] = {
            "dtype": str(feat["dtype"]),
            "shape": list(feat["shape"]),  # type: ignore[arg-type]
            "names": list(feat["names"]),  # type: ignore[arg-type]
        }
    return serialized


def _validate_numeric_array(
    arr_like: np.ndarray,
    expected_shape: tuple[int, ...],
    name: str,
    *,
    bounds: tuple[float, float] | None = None,
) -> np.ndarray:
    arr = np.asarray(arr_like)
    if arr.shape != expected_shape:
        raise ValueError(f"Expected {name} shape {expected_shape}, got {arr.shape}")
    if not np.issubdtype(arr.dtype, np.number) or np.issubdtype(arr.dtype, np.bool_):
        raise ValueError(f"Expected numeric non-bool dtype for {name}, got {arr.dtype}")
    arr_f32 = arr.astype(np.float32, copy=False)
    if not np.all(np.isfinite(arr_f32)):
        raise ValueError(f"{name} contains non-finite values")
    if bounds is not None:
        lo, hi = bounds
        if np.any(arr_f32 < lo) or np.any(arr_f32 > hi):
            raise ValueError(
                f"{name} values must lie in [{lo}, {hi}], got [{arr_f32.min()}, {arr_f32.max()}]"
            )
    return arr_f32


def _atomic_write_text(path: Path, content: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _atomic_savez(path: Path, arrays: dict[str, np.ndarray], *, compress: bool) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    tmp_path = Path(tmp_name)
    try:
        # Write via an already-open binary handle so NumPy does not append '.npz' to tmp_name.
        with os.fdopen(fd, "wb") as fh:
            if compress:
                np.savez_compressed(fh, **arrays)
            else:
                np.savez(fh, **arrays)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp_path, path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


class LeRobotEpisodeWriter:
    """Writes validated successful episodes in a LeRobot-compatible NumPy/JSONL layout."""

    def __init__(
        self,
        root_dir: Path | str,
        spec: RobotSpec,
        task_name: str,
        fps: int | None = None,
        *,
        compress: bool = True,
    ) -> None:
        if not task_name or not task_name.strip():
            raise ValueError("task_name must be a non-empty string")
        resolved_fps = int(round(spec.control.policy_hz)) if fps is None else int(fps)
        if resolved_fps <= 0:
            raise ValueError(f"fps must be positive, got {resolved_fps}")

        self._root_dir = Path(root_dir)
        self._episodes_dir = self._root_dir / "episodes"
        self._meta_dir = self._root_dir / "meta"
        self._episodes_dir.mkdir(parents=True, exist_ok=True)
        self._meta_dir.mkdir(parents=True, exist_ok=True)

        self._spec = spec
        self._task_name = task_name.strip()
        self._fps = resolved_fps
        self._compress = compress

        features = build_lerobot_features(spec)
        self._image_shape: tuple[int, int, int] = tuple(
            features["observation.images.head"]["shape"]  # type: ignore[arg-type]
        )
        self._state_shape: tuple[int] = tuple(features["observation.state"]["shape"])  # type: ignore[arg-type]
        self._action_shape: tuple[int] = tuple(features["action"]["shape"])  # type: ignore[arg-type]

        self._episode_active = False
        self._images: list[np.ndarray] = []
        self._states: list[np.ndarray] = []
        self._actions: list[np.ndarray] = []
        self._timestamps: list[float] = []

        self._total_episodes = 0
        self._total_frames = 0

    def start_episode(self) -> None:
        """Begin buffering frames for a new episode."""
        if self._episode_active:
            raise RuntimeError("An episode is already active; commit or discard it first")
        self._episode_active = True
        self._images = []
        self._states = []
        self._actions = []
        self._timestamps = []

    def add_frame(
        self,
        image: np.ndarray,
        state: np.ndarray,
        action: np.ndarray,
        timestamp_s: float,
    ) -> None:
        """Validate and append one `(obs_t, action_t)` transition to the active episode."""
        if not self._episode_active:
            raise RuntimeError("No active episode; call start_episode() first")

        img = np.asarray(image)
        if img.shape != self._image_shape or img.dtype != np.uint8:
            raise ValueError(
                f"Expected image shape {self._image_shape} uint8, got {img.shape} {img.dtype}"
            )

        state_f32 = _validate_numeric_array(state, self._state_shape, "state")
        action_f32 = _validate_numeric_array(
            action, self._action_shape, "action", bounds=(-1.0, 1.0)
        )

        if (
            not isinstance(timestamp_s, (int, float))
            or isinstance(timestamp_s, bool)
            or not math.isfinite(float(timestamp_s))
            or float(timestamp_s) < 0.0
        ):
            raise ValueError(f"timestamp_s must be finite >= 0, got {timestamp_s!r}")
        ts = float(timestamp_s)
        if self._timestamps and ts < self._timestamps[-1]:
            raise ValueError(
                f"timestamp_s must be non-decreasing ({ts} < {self._timestamps[-1]})"
            )

        self._images.append(img.copy())
        self._states.append(state_f32.copy())
        self._actions.append(action_f32.copy())
        self._timestamps.append(ts)

    def commit_episode(self, metadata: dict[str, Any]) -> int:
        """Persist buffered frames if `metadata['success'] is True` and no privileged keys exist."""
        if not self._episode_active:
            raise RuntimeError("No active episode; call start_episode() first")
        num_frames = len(self._images)
        if num_frames == 0:
            raise ValueError("Cannot commit an empty episode with 0 frames")
        if metadata.get("success") is not True:
            raise ValueError(
                "Only successful episodes (metadata['success'] is True) can be committed"
            )
        _assert_no_privileged_keys(metadata)

        episode_idx = self._total_episodes
        rel_ep_path = Path("episodes") / f"episode_{episode_idx:06d}.npz"
        ep_path = self._root_dir / rel_ep_path

        arrays = {
            "observation.images.head": np.stack(self._images, axis=0).astype(np.uint8, copy=False),
            "observation.state": np.stack(self._states, axis=0).astype(np.float32, copy=False),
            "action": np.stack(self._actions, axis=0).astype(np.float32, copy=False),
            "timestamp": np.asarray(self._timestamps, dtype=np.float64),
            "frame_index": np.arange(num_frames, dtype=np.int64),
            "episode_index": np.full((num_frames,), episode_idx, dtype=np.int64),
            "task_index": np.zeros((num_frames,), dtype=np.int64),
        }
        _atomic_savez(ep_path, arrays, compress=self._compress)

        record = {
            "episode_index": episode_idx,
            "episode_file": rel_ep_path.as_posix(),
            "tasks": [self._task_name],
            "length": num_frames,
            "success": True,
            "metadata": dict(metadata),
        }
        ep_jsonl = self._meta_dir / "episodes.jsonl"
        with ep_jsonl.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
            fh.flush()

        self._total_episodes += 1
        self._total_frames += num_frames
        self.discard_episode()
        return episode_idx

    def discard_episode(self) -> None:
        """Drop buffered frames for an episode without writing files to disk."""
        self._episode_active = False
        self._images = []
        self._states = []
        self._actions = []
        self._timestamps = []

    def finalize(self) -> Path:
        """Write `meta/tasks.jsonl` and `meta/info.json` after all episodes are committed."""
        if self._episode_active:
            raise RuntimeError(
                "Cannot finalize while an episode is active; commit or discard first"
            )

        ep_jsonl = self._meta_dir / "episodes.jsonl"
        if not ep_jsonl.exists():
            _atomic_write_text(ep_jsonl, "")

        tasks_line = json.dumps({"task_index": 0, "task": self._task_name}, ensure_ascii=False)
        _atomic_write_text(self._meta_dir / "tasks.jsonl", tasks_line + "\n")

        info = {
            "codebase_version": "lerobot-compat-v1",
            "robot_type": self._spec.name,
            "fps": self._fps,
            "task_name": self._task_name,
            "total_episodes": self._total_episodes,
            "total_frames": self._total_frames,
            "total_tasks": 1,
            "data_format": "npz",
            "features": _serialize_features(self._spec),
        }
        info_path = self._meta_dir / "info.json"
        _atomic_write_text(info_path, json.dumps(info, indent=2, ensure_ascii=False) + "\n")
        return info_path


class DatasetReader:
    """Validates and reads datasets written by `LeRobotEpisodeWriter`."""

    def load_episode(self, root_dir: Path | str, episode_index: int) -> dict[str, np.ndarray]:
        """Load all array fields from a single stored episode `.npz`."""
        ep_path = Path(root_dir) / "episodes" / f"episode_{episode_index:06d}.npz"
        if not ep_path.exists():
            raise FileNotFoundError(f"Missing episode file: {ep_path}")
        with np.load(ep_path, allow_pickle=False) as loaded:
            return {key: loaded[key] for key in loaded.files}

    def validate(self, root_dir: Path | str, spec: RobotSpec) -> dict[str, Any]:
        """Verify metadata, feature schema, success flags, dtypes, and no privileged data."""
        root = Path(root_dir)
        meta_dir = root / "meta"
        info_path = meta_dir / "info.json"
        tasks_path = meta_dir / "tasks.jsonl"
        episodes_path = meta_dir / "episodes.jsonl"

        for required in (info_path, tasks_path, episodes_path):
            if not required.exists():
                raise FileNotFoundError(f"Missing dataset metadata file: {required}")

        info = json.loads(info_path.read_text(encoding="utf-8"))
        _assert_no_privileged_keys(info, "info.json")
        expected_features = _serialize_features(spec)
        if info.get("features") != expected_features:
            raise ValueError("Dataset feature schema in meta/info.json does not match RobotSpec")

        ep_records: list[dict[str, Any]] = []
        with episodes_path.open("r", encoding="utf-8") as fh:
            for line_num, line in enumerate(fh, start=1):
                stripped = line.strip()
                if stripped:
                    rec = json.loads(stripped)
                    _assert_no_privileged_keys(rec, f"episodes.jsonl:{line_num}")
                    ep_records.append(rec)

        expected_total_ep = int(info.get("total_episodes", -1))
        if len(ep_records) != expected_total_ep:
            raise ValueError(
                f"episodes.jsonl count ({len(ep_records)}) != info.total_episodes "
                f"({expected_total_ep})"
            )

        h, w = spec.sensors.head_camera.resolution
        total_frames = 0
        for expected_idx, rec in enumerate(ep_records):
            if rec.get("episode_index") != expected_idx:
                raise ValueError(
                    f"Expected episode_index={expected_idx}, got {rec.get('episode_index')}"
                )
            if rec.get("success") is not True:
                raise ValueError(
                    f"Episode {expected_idx} has success={rec.get('success')!r}, expected True"
                )
            ep_len = int(rec.get("length", 0))
            if ep_len <= 0:
                raise ValueError(f"Episode {expected_idx} must have positive length, got {ep_len}")

            ep_file = root / str(rec.get("episode_file", ""))
            if not ep_file.exists():
                raise FileNotFoundError(f"Missing episode data file: {ep_file}")

            with np.load(ep_file, allow_pickle=False) as loaded:
                for key in loaded.files:
                    if "privileged" in key.lower():
                        raise ValueError(f"Privileged array key '{key}' found in {ep_file}")
                missing = set(_REQUIRED_NPZ_KEYS) - set(loaded.files)
                if missing:
                    raise ValueError(f"Episode {ep_file} missing keys: {sorted(missing)}")

                imgs = loaded["observation.images.head"]
                if imgs.shape != (ep_len, h, w, 3) or imgs.dtype != np.uint8:
                    raise ValueError(
                        f"Episode {ep_file} image shape/dtype invalid: {imgs.shape} {imgs.dtype}"
                    )

                states = _validate_numeric_array(
                    loaded["observation.state"], (ep_len, 8), "observation.state"
                )
                if states.dtype != loaded["observation.state"].dtype:
                    actual_dtype = loaded["observation.state"].dtype
                    raise ValueError(f"Expected float32 observation.state, got {actual_dtype}")

                actions = _validate_numeric_array(
                    loaded["action"], (ep_len, 4), "action", bounds=(-1.0, 1.0)
                )
                if actions.dtype != loaded["action"].dtype:
                    raise ValueError(f"Expected float32 action, got {loaded['action'].dtype}")

                ts = loaded["timestamp"]
                if ts.shape != (ep_len,) or not np.all(np.isfinite(ts)):
                    raise ValueError(f"Invalid timestamp array in {ep_file}")
                if ep_len > 1 and np.any(np.diff(ts) < 0.0):
                    raise ValueError(f"Timestamps must be non-decreasing in {ep_file}")

            total_frames += ep_len

        if total_frames != int(info.get("total_frames", -1)):
            raise ValueError(
                f"Summed episode frames ({total_frames}) != info.total_frames "
                f"({info.get('total_frames')})"
            )

        return {
            "num_episodes": len(ep_records),
            "total_frames": total_frames,
            "fps": int(info["fps"]),
            "task_name": str(info["task_name"]),
            "features": info["features"],
        }
