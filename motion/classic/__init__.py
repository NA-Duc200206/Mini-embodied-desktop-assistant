"""Classical image-based controllers used as reproducible simulation baselines."""

from motion.classic.detector import ColorBlobDetector, Detection
from motion.classic.look_at_pid import LookAtPIDController
from motion.classic.visual_servoing import VisualServoingApproach

__all__ = [
    "ColorBlobDetector",
    "Detection",
    "LookAtPIDController",
    "VisualServoingApproach",
]
