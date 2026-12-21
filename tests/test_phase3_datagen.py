"""Unit and smoke tests for Phase 3 dataset generation orchestrator and seed guards."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from scripts.run_phase3_datagen import (
    DEFAULT_TASK_SEEDS,
    assert_dataset_seeds_disjoint,
    assert_seed_range_disjoint,
    load_frozen_seeds,
    run_phase3_datagen,
)
from scripts.run_phase3_datagen import (
    main as datagen_main,
)

ROOT = Path(__file__).resolve().parent.parent
SPEC_PATH = ROOT / "robot_spec.yaml"


class _FakeLeRobotDataset:
    created: list[dict[str, Any]] = []

    def __init__(self, repo_id: str, fps: int, features: dict[str, Any], root: Path) -> None:
        self.repo_id = repo_id
        self.fps = fps
        self.features = features
        self.root = root
        self.frames: list[dict[str, Any]] = []
        self.episodes: list[list[dict[str, Any]]] = []
        self.finalized = False

    @classmethod
    def create(
        cls,
        repo_id: str,
        fps: int,
        features: dict[str, Any],
        root: str | Path | None = None,
        robot_type: str | None = None,
        use_videos: bool = True,
    ) -> _FakeLeRobotDataset:
        del robot_type, use_videos
        assert root is not None
        inst = cls(repo_id=repo_id, fps=fps, features=features, root=Path(root))
        cls.created.append({"repo_id": repo_id, "root": Path(root), "inst": inst})
        return inst

    def add_frame(self, frame: dict[str, Any]) -> None:
        self.frames.append(frame)

    def save_episode(self) -> None:
        self.episodes.append(self.frames)
        self.frames = []

    def finalize(self) -> None:
        self.finalized = True


def test_frozen_seed_disjointness_guard_blocks_overlap_and_accepts_default_ranges() -> None:
    frozen = load_frozen_seeds()
    assert len(frozen) == 400
    assert 10000 in frozen and 10199 in frozen
    assert 20000 in frozen and 20199 in frozen

    # Default Task 5 seed bases with 50k attempt budget must be disjoint
    assert_seed_range_disjoint(DEFAULT_TASK_SEEDS["approach"], 50_000, frozen)
    assert_seed_range_disjoint(DEFAULT_TASK_SEEDS["push_to"], 50_000, frozen)

    # Overlapping ranges must fail loudly
    with pytest.raises(ValueError, match="overlaps frozen test seeds"):
        assert_seed_range_disjoint(9_990, 50, frozen)
    with pytest.raises(ValueError, match="overlaps frozen test seeds"):
        assert_seed_range_disjoint(20_050, 10, frozen)


def test_run_phase3_datagen_end_to_end_validate_convert_cleanup_and_report(
    tmp_path: Path,
) -> None:
    _FakeLeRobotDataset.created.clear()
    out_root = tmp_path / "demos"
    lr_root = tmp_path / "lerobot"
    report_path = tmp_path / "phase3_datasets.md"

    report = run_phase3_datagen(
        tasks=("approach",),
        num_demos=2,
        scaling_splits=(1, 2),
        randomization="none",
        output_root=out_root,
        lerobot_root=lr_root,
        repo_prefix="local",
        workers=1,
        render_camera=False,
        convert=True,
        cleanup_npz_after_convert=True,
        report_path=report_path,
        spec_path=SPEC_PATH,
        dataset_cls=_FakeLeRobotDataset,
    )

    assert len(report["raw_datasets"]) == 1
    raw_info = report["raw_datasets"][0]
    assert raw_info["saved_episodes"] == 2
    assert raw_info["validated"] is True
    assert raw_info["disjoint_from_frozen"] is True
    assert raw_info["cleaned_up"] is True
    assert not (out_root / "approach_2").exists()

    assert len(report["converted_splits"]) == 2
    assert [sp["repo_id"] for sp in report["converted_splits"]] == [
        "local/approach_1",
        "local/approach_2",
    ]
    assert [sp["num_episodes"] for sp in report["converted_splits"]] == [1, 2]
    assert all(entry["inst"].finalized for entry in _FakeLeRobotDataset.created)

    assert report_path.exists()
    md = report_path.read_text(encoding="utf-8")
    assert "# Phase 3 — Generated Simulation Datasets" in md
    assert "local/approach_1" in md
    assert "local/approach_2" in md
    assert "PASS" in md


def test_run_phase3_datagen_rejects_stale_nonempty_dir_unless_overwrite(tmp_path: Path) -> None:
    stale_dir = tmp_path / "demos" / "approach_1"
    stale_dir.mkdir(parents=True)
    (stale_dir / "old.txt").write_text("stale", encoding="utf-8")

    with pytest.raises(FileExistsError, match="non-empty"):
        run_phase3_datagen(
            tasks=("approach",),
            num_demos=1,
            scaling_splits=(1,),
            randomization="none",
            output_root=tmp_path / "demos",
            lerobot_root=tmp_path / "lerobot",
            render_camera=False,
            convert=False,
            overwrite=False,
            report_path=None,
            spec_path=SPEC_PATH,
        )


def test_datagen_cli_skip_convert_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_root = tmp_path / "demos"
    report_path = tmp_path / "phase3_datasets.md"
    rc = datagen_main(
        [
            "--tasks",
            "approach",
            "--num-demos",
            "1",
            "--scaling-splits",
            "1",
            "--randomization",
            "none",
            "--workers",
            "1",
            "--no-render",
            "--skip-convert",
            "--output-root",
            str(out_root),
            "--report-path",
            str(report_path),
        ]
    )
    assert rc == 0
    assert report_path.exists()
    raw_dir = out_root / "approach_1"
    disjoint = assert_dataset_seeds_disjoint(raw_dir, load_frozen_seeds())
    assert disjoint["disjoint_from_frozen"] is True
    assert disjoint["min_seed"] == DEFAULT_TASK_SEEDS["approach"]
    assert "Report written to:" in capsys.readouterr().out
