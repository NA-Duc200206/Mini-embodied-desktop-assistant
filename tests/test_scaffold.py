import importlib
import sys
from pathlib import Path

REQUIRED_DIRS = [
    "configs/randomization",
    "configs/tasks",
    "configs/train",
    "interface",
    "sim/mjcf",
    "sim/scenes",
    "sim/models",
    "sim/envs",
    "motion/reflex",
    "motion/classic",
    "motion/expert",
    "motion/learned",
    "brain/audio",
    "brain/vlm",
    "brain/dialog",
    "brain/planner",
    "studio",
    "firmware",
    "cad",
    "experiments",
    "tests",
    "docs",
]


def test_python_version_compatible() -> None:
    assert (3, 11) <= sys.version_info[:2] < (3, 13)


def test_repo_directory_structure() -> None:
    root = Path(__file__).resolve().parent.parent
    for rel in REQUIRED_DIRS:
        assert (root / rel).is_dir(), f"Missing directory: {rel}"
    assert (root / "docs" / "PROJECT_PLAN.md").is_file()


def test_core_packages_importable() -> None:
    for pkg in (
        "interface",
        "sim",
        "motion",
        "brain",
        "cad",
        "mujoco",
        "gymnasium",
        "pydantic",
        "yaml",
        "numpy",
    ):
        importlib.import_module(pkg)
