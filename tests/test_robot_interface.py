import ast
from pathlib import Path

import numpy as np
import pytest

from interface.real_backend import RealRobotBackend
from interface.robot_interface import RobotInterface
from interface.sim_backend import SimRobotBackend
from interface.spec import load_robot_spec
from interface.types import ActionChunk, ActionSpace, build_lerobot_features

ROOT = Path(__file__).resolve().parent.parent


def test_stub_sim_backend_contract_and_determinism() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    assert isinstance(backend, RobotInterface)
    obs1 = backend.reset(seed=42)
    obs2 = backend.reset(seed=42)
    h, w = spec.sensors.head_camera.resolution
    assert obs1.image.shape == (h, w, 3)
    assert obs1.image.dtype == np.uint8
    assert np.array_equal(obs1.image, obs2.image)
    assert obs1.to_proprio_vector().shape == (8,)
    obs1.validate(spec)


def test_rejects_invalid_action_shape_and_non_finite_values() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    backend.reset(seed=1)

    with pytest.raises(ValueError):
        backend.send_action_chunk(
            ActionChunk(actions=np.zeros((10, 6), dtype=np.float32), hz=15.0)
        )
    with pytest.raises(ValueError):
        backend.send_action_chunk(
            ActionChunk(actions=np.zeros((0, 4), dtype=np.float32), hz=15.0)
        )

    bad_nan = np.zeros((10, 4), dtype=np.float32)
    bad_nan[0, 0] = np.nan
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=bad_nan, hz=15.0))

    bad_range = np.full((10, 4), 1.5, dtype=np.float32)
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=bad_range, hz=15.0))

    # I2: Inf, bool array, string array, and bool/non-numeric hz must all raise ValueError
    bad_inf = np.zeros((4, 4), dtype=np.float32)
    bad_inf[0, 1] = np.inf
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=bad_inf, hz=15.0))
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=np.ones((2, 4), dtype=bool), hz=15.0))
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=np.full((2, 4), "x"), hz=15.0))
    with pytest.raises(ValueError):
        backend.send_action_chunk(ActionChunk(actions=np.zeros((2, 4), dtype=np.float32), hz=True))


def test_observation_validate_checks_arm_and_timestamp() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    obs = backend.reset(seed=3)

    from dataclasses import replace

    with pytest.raises(ValueError):
        replace(obs, arm_angles_deg=np.array([np.nan, 0.0], dtype=np.float32)).validate(spec)
    with pytest.raises(ValueError):
        replace(obs, timestamp_s=-1.0).validate(spec)
    with pytest.raises(ValueError):
        replace(obs, timestamp_s=float("inf")).validate(spec)


def test_emergency_stop_latches_until_reset() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    backend.reset(seed=7)
    backend.emergency_stop()
    chunk = ActionChunk(actions=np.ones((5, 4), dtype=np.float32) * 0.5, hz=15.0)
    backend.send_action_chunk(chunk)
    obs = backend.get_observation()
    assert np.allclose(obs.wheel_velocities_rad_s, 0.0)

    backend.reset(seed=7)
    backend.send_action_chunk(chunk)
    obs_after = backend.get_observation()
    assert np.any(obs_after.wheel_velocities_rad_s > 0.0)


def test_edge_reflex_blocks_forward_motion_when_edge_detected() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    backend = SimRobotBackend(spec)
    backend.reset(seed=9)
    # Simulate front-left ToF seeing drop-off (> edge_threshold_m = 0.04m)
    backend.set_stub_edge_distances(np.array([0.12, 0.02, 0.02, 0.02], dtype=np.float32))
    fwd = ActionChunk(actions=np.array([[0.8, 0.8, 0.0, 0.0]], dtype=np.float32), hz=15.0)
    backend.send_action_chunk(fwd)
    obs = backend.get_observation()
    assert np.all(obs.wheel_velocities_rad_s <= 0.0)


def test_action_space_roundtrip_and_lerobot_schema() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    space = ActionSpace(spec)
    norm = np.array([[0.5, -0.5, 0.25, -0.25]], dtype=np.float32)
    phys = space.denormalize(norm)
    assert np.allclose(space.normalize(phys), norm, atol=1e-5)

    features = build_lerobot_features(spec)
    assert features["observation.images.head"]["shape"] == (224, 224, 3)
    assert features["observation.state"]["shape"] == (8,)
    assert features["action"]["shape"] == (4,)


def test_real_backend_skeleton_raises_not_implemented() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    real = RealRobotBackend(spec)
    assert real.spec() == spec
    with pytest.raises(NotImplementedError):
        real.get_observation()


def test_architecture_boundary_no_direct_backend_imports() -> None:
    forbidden = {"mujoco", "serial", "socket"}
    for folder in (ROOT / "brain", ROOT / "motion" / "learned"):
        for py_file in folder.rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = {alias.name.split(".")[0] for alias in node.names}
                elif isinstance(node, ast.ImportFrom) and node.module:
                    names = {node.module.split(".")[0]}
                else:
                    names = set()
                assert not (names & forbidden), (
                    f"{py_file} imports forbidden module {names & forbidden}"
                )
