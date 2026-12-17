"""Classic pure-vision baselines: color-blob detector, look-at PID, and visual servoing."""

from motion.classic.detector import ColorBlobDetector, Detection, ObjectDetector
from motion.classic.look_at_pid import (
    LookAtPIDConfig,
    LookAtPIDController,
    evaluate_look_at_episode,
)
from motion.classic.visual_servoing import VisualServoingApproach, VisualServoingConfig

__all__ = [
    "ColorBlobDetector",
    "Detection",
    "LookAtPIDConfig",
    "LookAtPIDController",
    "ObjectDetector",
    "VisualServoingApproach",
    "VisualServoingConfig",
    "evaluate_look_at_episode",
]
