"""Unit tests for the LeRobot dataset conversion bridge and CLI (no torch/lerobot required)."""

from __future__ import annotations

import ast
import importlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from interface.spec import load_robot_spec
from interface.types import build_lerobot_features
from motion.learned.dataset_writer import LeRobotEpisodeWriter
from motion.learned.lerobot_bridge import (
    LeRobotApiCapabilities,
    build_conversion_features,
    convert_npz_dataset_to_lerobot,
    detect_lerobot_api,
    load_lerobot_dataset_class,
    resize_rgb_uint8,
)
from scripts import convert_to_lerobot

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "robot_spec.yaml"


def _write_dummy_npz_dataset(
    root_dir: Path,
    *,
    num_episodes: int = 3,
    frames_per_ep: int = 4,
    task_name: str = "approach",
) -> None:
    spec = load_robot_spec(SPEC_PATH)
    h, w = spec.sensors.head_camera.resolution
    writer = LeRobotEpisodeWriter(root_dir, spec, task_name=task_name, fps=15)
    for ep_idx in range(num_episodes):
        writer.start_episode()
        for t in range(frames_per_ep):
            grad_x = np.linspace(0, 255, w, dtype=np.uint8)
            img = np.broadcast_to(grad_x[None, :, None], (h, w, 3)).copy()
            img[..., 0] = np.uint8((ep_idx * 40 + t * 10) % 256)
            state = np.full((8,), float(ep_idx + t * 0.1), dtype=np.float32)
            action = np.full((4,), float(0.1 * t - 0.15), dtype=np.float32)
            writer.add_frame(img, state, action, timestamp_s=t / 15.0)
        writer.commit_episode({"success": True, "seed": 100 + ep_idx})
    writer.finalize()


class FakeLeRobotDatasetV3:
    """Mock matching LeRobot v3 style: task key inside `add_frame(frame)`, `finalize()`."""

    last_instance: FakeLeRobotDatasetV3 | None = None

    def __init__(
        self,
        *,
        repo_id: str,
        fps: int,
        features: dict[str, Any],
        root: Path,
        robot_type: str | None = None,
        use_videos: bool = True,
    ) -> None:
        self.repo_id = repo_id
        self.fps = fps
        self.features = features
        self.root = Path(root)
        self.robot_type = robot_type
        self.use_videos = use_videos
        self.current_frames: list[dict[str, Any]] = []
        self.episodes: list[list[dict[str, Any]]] = []
        self.finalize_calls = 0

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict[str, Any],
        root: str | Path | None = None,
        robot_type: str | None = None,
        use_videos: bool = True,
    ) -> FakeLeRobotDatasetV3:
        assert root is not None
        inst = cls(
            repo_id=repo_id,
            fps=fps,
            features=features,
            root=Path(root),
            robot_type=robot_type,
            use_videos=use_videos,
        )
        cls.last_instance = inst
        return inst

    def add_frame(self, frame: dict[str, Any]) -> None:
        assert "task" in frame and isinstance(frame["task"], str) and frame["task"]
        self.current_frames.append(frame)

    def save_episode(self) -> None:
        assert self.current_frames
        self.episodes.append(self.current_frames)
        self.current_frames = []

    def finalize(self) -> None:
        self.finalize_calls += 1


class FakeLeRobotDatasetSaveTask:
    """Mock matching `save_episode(task=...)` API without `task` in frame."""

    last_instance: FakeLeRobotDatasetSaveTask | None = None

    def __init__(self, features: dict[str, Any]) -> None:
        self.features = features
        self.current_frames: list[dict[str, Any]] = []
        self.episodes: list[tuple[str | None, list[dict[str, Any]]]] = []

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict[str, Any],
        root: str | Path | None = None,
        use_videos: bool = True,
    ) -> FakeLeRobotDatasetSaveTask:
        del repo_id, fps, root, use_videos
        inst = cls(features=features)
        cls.last_instance = inst
        return inst

    def add_frame(self, frame: dict[str, Any]) -> None:
        assert "task" not in frame
        self.current_frames.append(frame)

    def save_episode(self, task: str | None = None) -> None:
        self.episodes.append((task, self.current_frames))
        self.current_frames = []


class FakeLeRobotDatasetAddTask:
    """Mock matching `add_frame(frame, task=...)` API."""

    last_instance: FakeLeRobotDatasetAddTask | None = None

    def __init__(self, features: dict[str, Any]) -> None:
        self.features = features
        self.current_frames: list[tuple[str, dict[str, Any]]] = []
        self.episodes: list[list[tuple[str, dict[str, Any]]]] = []

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict[str, Any],
        root: str | Path | None = None,
    ) -> FakeLeRobotDatasetAddTask:
        del repo_id, fps, root
        inst = cls(features=features)
        cls.last_instance = inst
        return inst

    def add_frame(self, frame: dict[str, Any], task: str) -> None:
        assert "task" not in frame
        self.current_frames.append((task, frame))

    def save_episode(self) -> None:
        self.episodes.append(self.current_frames)
        self.current_frames = []


def test_build_conversion_features_and_resize_rgb_uint8() -> None:
    spec = load_robot_spec(SPEC_PATH)
    base = build_lerobot_features(spec)
    default_feats = build_conversion_features(spec)
    assert set(default_feats.keys()) == set(base.keys())
    assert default_feats["observation.images.head"]["shape"] == (224, 224, 3)
    assert default_feats["observation.images.head"]["dtype"] == "video"
    assert default_feats["observation.images.head"]["names"] == ["height", "width", "channel"]
    assert default_feats["observation.state"]["shape"] == (8,)
    assert default_feats["action"]["shape"] == (4,)

    for size in (96, 128, 224):
        resized_feats = build_conversion_features(
            spec,
            image_size=size,
            include_proprio=True,
            use_videos=False,
            channel_dim_name="channels",
        )
        assert resized_feats["observation.images.head"]["shape"] == (size, size, 3)
        assert resized_feats["observation.images.head"]["dtype"] == "image"
        assert resized_feats["observation.images.head"]["names"] == ["height", "width", "channels"]

    no_proprio_feats = build_conversion_features(spec, include_proprio=False)
    assert "observation.state" not in no_proprio_feats

    with pytest.raises(ValueError, match="image_size"):
        build_conversion_features(spec, image_size=64)
    with pytest.raises(ValueError, match="channel_dim_name"):
        build_conversion_features(spec, channel_dim_name="rgb")

    # Identity resize returns the same array without copy overhead
    src = np.full((224, 224, 3), 137, dtype=np.uint8)
    same = resize_rgb_uint8(src, (224, 224))
    assert same is src

    # Uniform image remains exact across 224 -> 96 and 224 -> 128
    for target in ((96, 96), (128, 128)):
        out = resize_rgb_uint8(src, target)
        assert out.shape == (target[0], target[1], 3)
        assert out.dtype == np.uint8
        assert np.all(out == 137)

    # Horizontal gradient remains monotonically non-decreasing
    grad = np.broadcast_to(np.linspace(0, 255, 224, dtype=np.uint8)[None, :, None], (224, 224, 3))
    out_grad = resize_rgb_uint8(grad.copy(), (96, 96))
    assert out_grad.shape == (96, 96, 3) and out_grad.dtype == np.uint8
    assert np.all(np.diff(out_grad[0, :, 0].astype(np.int16)) >= 0)


def test_missing_lerobot_raises_actionable_runtime_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def _fail_import(name: str, *args: Any, **kwargs: Any) -> Any:
        del args, kwargs
        raise ModuleNotFoundError(f"No module named '{name}'")

    monkeypatch.setattr(importlib, "import_module", _fail_import)
    with pytest.raises(RuntimeError, match="uv sync --extra train"):
        load_lerobot_dataset_class()


def test_convert_npz_dataset_v3_api_max_episodes_resize_and_manifest(tmp_path: Path) -> None:
    source_dir = tmp_path / "src_npz"
    target_dir = tmp_path / "out_lerobot"
    _write_dummy_npz_dataset(source_dir, num_episodes=3, frames_per_ep=4, task_name="approach")

    manifest = convert_npz_dataset_to_lerobot(
        source_dir=source_dir,
        target_dir=target_dir,
        repo_id="local/approach_smoke",
        max_episodes=2,
        spec_path=SPEC_PATH,
        image_size=128,
        include_proprio=True,
        use_videos=True,
        dataset_cls=FakeLeRobotDatasetV3,
    )

    inst = FakeLeRobotDatasetV3.last_instance
    assert inst is not None
    assert inst.repo_id == "local/approach_smoke"
    assert inst.fps == 15
    assert inst.use_videos is True
    assert inst.finalize_calls == 1
    assert len(inst.episodes) == 2
    assert sum(len(ep) for ep in inst.episodes) == 8

    sample_frame = inst.episodes[0][0]
    assert sample_frame["observation.images.head"].shape == (128, 128, 3)
    assert sample_frame["observation.images.head"].dtype == np.uint8
    assert sample_frame["observation.state"].shape == (8,)
    assert sample_frame["observation.state"].dtype == np.float32
    assert sample_frame["action"].shape == (4,)
    assert sample_frame["action"].dtype == np.float32
    assert sample_frame["task"] == "approach"

    manifest_path = target_dir / "meta" / "conversion_manifest.json"
    assert manifest_path.exists()
    loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert loaded_manifest == manifest
    for key in (
        "schema_version",
        "source_dir",
        "target_dir",
        "repo_id",
        "task_name",
        "fps",
        "num_episodes",
        "total_frames",
        "image_size",
        "include_proprio",
        "use_videos",
        "channel_dim_name",
        "lerobot_version",
        "git_commit",
        "spec_hash",
        "features",
    ):
        assert key in loaded_manifest
    assert loaded_manifest["num_episodes"] == 2
    assert loaded_manifest["total_frames"] == 8
    assert loaded_manifest["image_size"] == 128
    assert loaded_manifest["include_proprio"] is True
    assert loaded_manifest["features"]["observation.images.head"]["shape"] == [128, 128, 3]


def test_convert_no_proprio_and_alternate_lerobot_signatures(tmp_path: Path) -> None:
    source_dir = tmp_path / "src_npz"
    _write_dummy_npz_dataset(source_dir, num_episodes=2, frames_per_ep=3, task_name="push_to")

    # 1) save_episode(task=...) signature with include_proprio=False
    out_save_task = tmp_path / "out_save_task"
    manifest_a = convert_npz_dataset_to_lerobot(
        source_dir=source_dir,
        target_dir=out_save_task,
        repo_id="local/push_save_task",
        spec_path=SPEC_PATH,
        image_size=96,
        include_proprio=False,
        use_videos=False,
        channel_dim_name="channels",
        dataset_cls=FakeLeRobotDatasetSaveTask,
    )
    inst_a = FakeLeRobotDatasetSaveTask.last_instance
    assert inst_a is not None
    assert "observation.state" not in inst_a.features
    assert len(inst_a.episodes) == 2
    assert inst_a.episodes[0][0] == "push_to"
    assert "observation.state" not in inst_a.episodes[0][1][0]
    assert inst_a.episodes[0][1][0]["observation.images.head"].shape == (96, 96, 3)
    assert manifest_a["include_proprio"] is False
    assert manifest_a["channel_dim_name"] == "channels"

    # 2) add_frame(frame, task=...) signature
    out_add_task = tmp_path / "out_add_task"
    convert_npz_dataset_to_lerobot(
        source_dir=source_dir,
        target_dir=out_add_task,
        repo_id="local/push_add_task",
        spec_path=SPEC_PATH,
        dataset_cls=FakeLeRobotDatasetAddTask,
    )
    inst_b = FakeLeRobotDatasetAddTask.last_instance
    assert inst_b is not None
    assert len(inst_b.episodes) == 2
    assert inst_b.episodes[0][0][0] == "push_to"
    assert inst_b.episodes[0][0][1]["observation.images.head"].shape == (224, 224, 3)

    caps = detect_lerobot_api(FakeLeRobotDatasetAddTask, lerobot_version="0.7.0")
    assert caps.add_frame_accepts_task_kwarg is True
    assert caps.save_episode_accepts_task_kwarg is False
    assert caps.has_finalize is False


def test_convert_rejects_privileged_data_and_nonempty_target(tmp_path: Path) -> None:
    source_dir = tmp_path / "src_priv"
    _write_dummy_npz_dataset(source_dir, num_episodes=1, frames_per_ep=2)

    # Non-empty target directory must be rejected
    nonempty = tmp_path / "nonempty_target"
    nonempty.mkdir()
    (nonempty / "keep.txt").write_text("existing", encoding="utf-8")
    with pytest.raises(FileExistsError):
        convert_npz_dataset_to_lerobot(
            source_dir=source_dir,
            target_dir=nonempty,
            repo_id="local/nonempty",
            spec_path=SPEC_PATH,
            dataset_cls=FakeLeRobotDatasetV3,
        )

    # Privileged key injected into episode npz must raise ValueError without writing manifest
    ep_path = source_dir / "episodes" / "episode_000000.npz"
    with np.load(ep_path, allow_pickle=False) as loaded:
        tampered = {k: loaded[k] for k in loaded.files}
    tampered["privileged_object_pos"] = np.zeros((2, 3), dtype=np.float32)
    with ep_path.open("wb") as fh:
        np.savez(fh, **tampered)

    target_dir = tmp_path / "out_priv"
    with pytest.raises(ValueError, match="privileged"):
        convert_npz_dataset_to_lerobot(
            source_dir=source_dir,
            target_dir=target_dir,
            repo_id="local/priv_fail",
            spec_path=SPEC_PATH,
            dataset_cls=FakeLeRobotDatasetV3,
        )
    assert not (target_dir / "meta" / "conversion_manifest.json").exists()


def test_convert_cli_parser_and_check_api(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # --check-api path
    monkeypatch.setattr(
        convert_to_lerobot,
        "load_lerobot_dataset_class",
        lambda: (FakeLeRobotDatasetV3, "0.7.0"),
    )
    monkeypatch.setattr(
        convert_to_lerobot,
        "detect_lerobot_api",
        lambda cls, lerobot_version="unknown": LeRobotApiCapabilities(
            lerobot_version=lerobot_version,
            dataset_class_path=f"{cls.__module__}.{cls.__qualname__}",
            create_accepts_use_videos=True,
            create_accepts_robot_type=True,
            add_frame_accepts_task_kwarg=False,
            save_episode_accepts_task_kwarg=False,
            has_finalize=True,
        ),
    )
    assert convert_to_lerobot.main(["--check-api"]) == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["lerobot_version"] == "0.7.0"
    assert payload["has_finalize"] is True

    # Conversion path forwards overrides accurately
    captured: dict[str, Any] = {}

    def _fake_convert(**kwargs: Any) -> dict[str, Any]:
        captured.update(kwargs)
        return {
            "repo_id": kwargs["repo_id"],
            "num_episodes": 2,
            "total_frames": 6,
            "image_size": kwargs["image_size"],
            "include_proprio": kwargs["include_proprio"],
            "use_videos": kwargs["use_videos"],
        }

    monkeypatch.setattr(convert_to_lerobot, "convert_npz_dataset_to_lerobot", _fake_convert)
    rc = convert_to_lerobot.main(
        [
            "--source",
            str(tmp_path / "src"),
            "--target",
            str(tmp_path / "dst"),
            "--repo-id",
            "local/test_cli",
            "--max-episodes",
            "10",
            "--image-size",
            "96",
            "--no-proprio",
            "--no-videos",
            "--channel-dim-name",
            "channels",
        ]
    )
    assert rc == 0
    assert captured["repo_id"] == "local/test_cli"
    assert captured["max_episodes"] == 10
    assert captured["image_size"] == 96
    assert captured["include_proprio"] is False
    assert captured["use_videos"] is False
    assert captured["channel_dim_name"] == "channels"
    assert "local/test_cli" in capsys.readouterr().out


def test_bridge_has_no_static_torch_lerobot_or_backend_imports() -> None:
    forbidden = {"torch", "lerobot", "mujoco", "serial", "socket", "sim"}
    for path in (
        ROOT / "motion" / "learned" / "lerobot_bridge.py",
        ROOT / "scripts" / "convert_to_lerobot.py",
    ):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                names = {alias.name.split(".")[0] for alias in node.names}
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = {node.module.split(".")[0]}
            else:
                names = set()
            assert not (names & forbidden), f"{path} imports forbidden module {names & forbidden}"
