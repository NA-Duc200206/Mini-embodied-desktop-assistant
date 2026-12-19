"""Bridge from NumPy/JSONL demo datasets to LeRobotDataset (lazy importlib loading)."""

from __future__ import annotations

import importlib
import inspect
import json
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from interface.experiment_log import compute_file_sha256
from interface.spec import RobotSpec, load_robot_spec
from interface.types import build_lerobot_features
from motion.learned.dataset_writer import (
    DatasetReader,
    _assert_no_privileged_keys,
    _atomic_write_text,
)

SUPPORTED_IMAGE_SIZES: tuple[int, ...] = (96, 128, 224)
SUPPORTED_CHANNEL_DIM_NAMES: tuple[str, ...] = ("channel", "channels")

_REPO_ROOT = Path(__file__).resolve().parents[2]
_DEFAULT_SPEC_PATH = _REPO_ROOT / "robot_spec.yaml"
_LEROBOT_MODULE_CANDIDATES: tuple[str, ...] = (
    "lerobot.datasets.lerobot_dataset",
    "lerobot.common.datasets.lerobot_dataset",
)


@dataclass(frozen=True)
class LeRobotApiCapabilities:
    """Detected runtime signature capabilities of a `LeRobotDataset` class."""

    lerobot_version: str
    dataset_class_path: str
    create_accepts_use_videos: bool
    create_accepts_robot_type: bool
    add_frame_accepts_task_kwarg: bool
    save_episode_accepts_task_kwarg: bool
    has_finalize: bool


def load_lerobot_dataset_class() -> tuple[type[Any], str]:
    """Lazily import `LeRobotDataset` via importlib without top-level GPU dependencies."""
    dataset_mod: Any | None = None
    last_error: Exception | None = None
    for mod_name in _LEROBOT_MODULE_CANDIDATES:
        try:
            dataset_mod = importlib.import_module(mod_name)
            break
        except (ModuleNotFoundError, ImportError) as exc:
            last_error = exc

    if dataset_mod is None or not hasattr(dataset_mod, "LeRobotDataset"):
        raise RuntimeError(
            "The 'lerobot' package is required to convert datasets to LeRobot format. "
            "Install the training stack with: uv sync --extra train"
        ) from last_error

    dataset_cls = dataset_mod.LeRobotDataset
    try:
        pkg = importlib.import_module("lerobot")
        version = str(getattr(pkg, "__version__", "unknown"))
    except (ModuleNotFoundError, ImportError):
        version = "unknown"
    return dataset_cls, version


def _accepts_kwarg(fn: Any, name: str, *, allow_var_kw: bool) -> bool:
    sig = inspect.signature(fn)
    if name in sig.parameters:
        param = sig.parameters[name]
        return param.kind in (
            inspect.Parameter.POSITIONAL_OR_KEYWORD,
            inspect.Parameter.KEYWORD_ONLY,
        )
    if allow_var_kw:
        return any(p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
    return False


def detect_lerobot_api(
    dataset_cls: type[Any],
    lerobot_version: str = "unknown",
) -> LeRobotApiCapabilities:
    """Inspect `LeRobotDataset` method signatures across v2/v3 API variants."""
    create_fn = dataset_cls.create
    add_frame_fn = dataset_cls.add_frame
    save_episode_fn = dataset_cls.save_episode
    finalize_fn = getattr(dataset_cls, "finalize", None)
    return LeRobotApiCapabilities(
        lerobot_version=lerobot_version,
        dataset_class_path=f"{dataset_cls.__module__}.{dataset_cls.__qualname__}",
        create_accepts_use_videos=_accepts_kwarg(create_fn, "use_videos", allow_var_kw=True),
        create_accepts_robot_type=_accepts_kwarg(create_fn, "robot_type", allow_var_kw=True),
        add_frame_accepts_task_kwarg=_accepts_kwarg(add_frame_fn, "task", allow_var_kw=False),
        save_episode_accepts_task_kwarg=_accepts_kwarg(
            save_episode_fn, "task", allow_var_kw=False
        ),
        has_finalize=callable(finalize_fn),
    )


def resize_rgb_uint8(image: np.ndarray, target_size: tuple[int, int]) -> np.ndarray:
    """Resize an `(H, W, 3) uint8` RGB image using pure-NumPy bilinear interpolation."""
    arr = np.asarray(image)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(f"Expected (H, W, 3) uint8 image, got {arr.shape} {arr.dtype}")

    target_h, target_w = int(target_size[0]), int(target_size[1])
    if target_h <= 0 or target_w <= 0:
        raise ValueError(f"target_size must be positive (H, W), got {target_size}")

    src_h, src_w, _ = arr.shape
    if (src_h, src_w) == (target_h, target_w):
        return arr

    # Align pixel centers for symmetric downsampling/upsampling.
    ys = (np.arange(target_h, dtype=np.float32) + 0.5) * (src_h / target_h) - 0.5
    xs = (np.arange(target_w, dtype=np.float32) + 0.5) * (src_w / target_w) - 0.5
    ys = np.clip(ys, 0.0, float(src_h - 1))
    xs = np.clip(xs, 0.0, float(src_w - 1))

    y0 = np.floor(ys).astype(np.intp)
    x0 = np.floor(xs).astype(np.intp)
    y1 = np.minimum(y0 + 1, src_h - 1)
    x1 = np.minimum(x0 + 1, src_w - 1)

    wy = (ys - y0).reshape(target_h, 1, 1)
    wx = (xs - x0).reshape(1, target_w, 1)

    arr_f = arr.astype(np.float32)
    top = arr_f[y0[:, None], x0[None, :]] * (1.0 - wx) + arr_f[y0[:, None], x1[None, :]] * wx
    bot = arr_f[y1[:, None], x0[None, :]] * (1.0 - wx) + arr_f[y1[:, None], x1[None, :]] * wx
    out = top * (1.0 - wy) + bot * wy
    return np.clip(np.rint(out), 0.0, 255.0).astype(np.uint8)


def build_conversion_features(
    spec: RobotSpec,
    *,
    image_size: int | None = None,
    include_proprio: bool = True,
    use_videos: bool = True,
    channel_dim_name: str = "channel",
) -> dict[str, dict[str, Any]]:
    """Build a LeRobot feature dictionary derived from `build_lerobot_features(spec)`."""
    if channel_dim_name not in SUPPORTED_CHANNEL_DIM_NAMES:
        raise ValueError(
            f"Unsupported channel_dim_name {channel_dim_name!r}; "
            f"expected one of {SUPPORTED_CHANNEL_DIM_NAMES}"
        )
    if image_size is not None and image_size not in SUPPORTED_IMAGE_SIZES:
        raise ValueError(
            f"Unsupported image_size {image_size!r}; expected one of {SUPPORTED_IMAGE_SIZES}"
        )

    base = build_lerobot_features(spec)
    features: dict[str, dict[str, Any]] = {}
    for key, spec_entry in base.items():
        if key == "observation.state" and not include_proprio:
            continue
        dtype_val = str(spec_entry["dtype"])
        shape_val = tuple(int(dim) for dim in spec_entry["shape"])  # type: ignore[union-attr]
        names_val = [str(name) for name in spec_entry["names"]]  # type: ignore[union-attr]

        if key == "observation.images.head":
            dtype_val = "video" if use_videos else "image"
            if image_size is not None:
                shape_val = (int(image_size), int(image_size), 3)
            names_val = ["height", "width", channel_dim_name]

        features[key] = {
            "dtype": dtype_val,
            "shape": shape_val,
            "names": names_val,
        }
    return features


def _git_commit() -> str:
    try:
        res = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=_REPO_ROOT,
            capture_output=True,
            text=True,
            check=True,
            timeout=5,
        )
        commit = res.stdout.strip()
        return commit if len(commit) >= 4 else "nogit"
    except Exception:
        return "nogit"


def _serialize_features_for_manifest(features: dict[str, dict[str, Any]]) -> dict[str, Any]:
    return {
        key: {
            "dtype": str(entry["dtype"]),
            "shape": list(entry["shape"]),
            "names": list(entry["names"]),
        }
        for key, entry in features.items()
    }


def convert_npz_dataset_to_lerobot(
    source_dir: Path | str,
    target_dir: Path | str,
    repo_id: str,
    *,
    max_episodes: int | None = None,
    spec_path: Path | str = _DEFAULT_SPEC_PATH,
    image_size: int | None = None,
    include_proprio: bool = True,
    use_videos: bool = True,
    channel_dim_name: str = "channel",
    dataset_cls: type[Any] | None = None,
) -> dict[str, Any]:
    """Validate an `.npz`/JSONL demo dataset and export it into a `LeRobotDataset` directory."""
    clean_repo_id = repo_id.strip() if isinstance(repo_id, str) else ""
    if not clean_repo_id:
        raise ValueError("repo_id must be a non-empty string")
    if max_episodes is not None and max_episodes < 1:
        raise ValueError(f"max_episodes must be >= 1 or None, got {max_episodes}")

    source_path = Path(source_dir)
    target_path = Path(target_dir)
    if target_path.exists() and any(target_path.iterdir()):
        raise FileExistsError(f"Target directory already exists and is non-empty: {target_path}")

    resolved_spec_path = Path(spec_path)
    spec = load_robot_spec(resolved_spec_path)
    spec_hash = compute_file_sha256(resolved_spec_path)
    features = build_conversion_features(
        spec,
        image_size=image_size,
        include_proprio=include_proprio,
        use_videos=use_videos,
        channel_dim_name=channel_dim_name,
    )

    reader = DatasetReader()
    summary = reader.validate(source_path, spec)
    _assert_no_privileged_keys(summary, "dataset_summary")

    if dataset_cls is None:
        cls, lerobot_version = load_lerobot_dataset_class()
    else:
        cls, lerobot_version = dataset_cls, "injected"
    api = detect_lerobot_api(cls, lerobot_version=lerobot_version)

    fps = int(summary["fps"])
    task_name = str(summary["task_name"])
    target_h, target_w, _ = features["observation.images.head"]["shape"]

    create_kwargs: dict[str, Any] = {
        "repo_id": clean_repo_id,
        "fps": fps,
        "features": features,
        "root": target_path,
    }
    if api.create_accepts_robot_type:
        create_kwargs["robot_type"] = spec.name
    if api.create_accepts_use_videos:
        create_kwargs["use_videos"] = use_videos

    dataset = cls.create(**create_kwargs)

    num_available = int(summary["num_episodes"])
    num_to_convert = num_available if max_episodes is None else min(num_available, max_episodes)
    total_frames = 0

    for ep_idx in range(num_to_convert):
        ep = reader.load_episode(source_path, ep_idx)
        _assert_no_privileged_keys({k: True for k in ep}, f"episode_{ep_idx:06d}")

        images = ep["observation.images.head"]
        states = ep["observation.state"]
        actions = ep["action"]
        ep_len = int(images.shape[0])

        for t in range(ep_len):
            img_t = resize_rgb_uint8(images[t], (target_h, target_w))
            frame: dict[str, Any] = {
                "observation.images.head": img_t,
                "action": actions[t].astype(np.float32, copy=False),
            }
            if include_proprio:
                frame["observation.state"] = states[t].astype(np.float32, copy=False)

            if api.add_frame_accepts_task_kwarg:
                dataset.add_frame(frame, task=task_name)
            elif not api.save_episode_accepts_task_kwarg:
                frame["task"] = task_name
                dataset.add_frame(frame)
            else:
                dataset.add_frame(frame)

        if not api.add_frame_accepts_task_kwarg and api.save_episode_accepts_task_kwarg:
            dataset.save_episode(task=task_name)
        else:
            dataset.save_episode()
        total_frames += ep_len

    if api.has_finalize:
        dataset.finalize()

    resolved_image_size = (
        int(image_size)
        if image_size is not None
        else (int(target_h) if target_h == target_w else None)
    )
    manifest: dict[str, Any] = {
        "schema_version": 1,
        "source_dir": str(source_path),
        "target_dir": str(target_path),
        "repo_id": clean_repo_id,
        "task_name": task_name,
        "fps": fps,
        "num_episodes": num_to_convert,
        "total_frames": total_frames,
        "image_size": resolved_image_size,
        "include_proprio": include_proprio,
        "use_videos": use_videos,
        "channel_dim_name": channel_dim_name,
        "lerobot_version": lerobot_version,
        "git_commit": _git_commit(),
        "spec_hash": spec_hash,
        "features": _serialize_features_for_manifest(features),
    }
    manifest_path = target_path / "meta" / "conversion_manifest.json"
    _atomic_write_text(manifest_path, json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")
    return manifest
