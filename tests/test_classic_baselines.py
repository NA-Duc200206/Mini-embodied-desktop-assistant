from __future__ import annotations

from pathlib import Path

import numpy as np

from interface.spec import load_robot_spec
from motion.classic.detector import ColorBlobDetector
from motion.classic.look_at_pid import LookAtPIDController
from motion.classic.visual_servoing import VisualServoingApproach

ROOT = Path(__file__).resolve().parents[1]


def test_color_blob_detector_localizes_known_object_and_rejects_unknown() -> None:
    image = np.full((64, 64, 3), (125, 95, 70), dtype=np.uint8)
    image[25:36, 30:43] = (217, 46, 46)
    detector = ColorBlobDetector()

    detection = detector.detect(image, "mug_red")

    assert detection is not None
    assert detection.center_xy == (36.0, 30.0)
    assert detection.area_px == 143
    assert detector.detect(image, "not_an_object") is None


def test_classic_controllers_emit_normalized_four_dimensional_actions() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    image = np.zeros((*spec.sensors.head_camera.resolution, 3), dtype=np.uint8)
    h, w = image.shape[:2]
    image[h // 2 - 8 : h // 2 + 8, w // 2 + 12 : w // 2 + 28] = (217, 46, 46)
    obs = {"image": image, "state": np.zeros(8, dtype=np.float32)}
    detector = ColorBlobDetector()

    visual_action = VisualServoingApproach(spec, detector).act(obs, "mug_red")
    look_action = LookAtPIDController(spec, detector).act(obs, "mug_red")

    for action in (visual_action, look_action):
        assert action.shape == (4,)
        assert np.all(np.isfinite(action))
        assert np.all((-1.0 <= action) & (action <= 1.0))
    assert np.allclose(look_action[:2], 0.0)


def test_classic_vision_controllers_search_when_the_target_is_not_visible() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    image = np.zeros((*spec.sensors.head_camera.resolution, 3), dtype=np.uint8)
    obs = {"image": image, "state": np.zeros(8, dtype=np.float32)}

    visual_action = VisualServoingApproach(spec).act(obs, "mug_red")
    look_action = LookAtPIDController(spec).act(obs, "mug_red")

    assert visual_action[0] < 0.0 < visual_action[1]
    assert look_action[0] < 0.0 < look_action[1]
