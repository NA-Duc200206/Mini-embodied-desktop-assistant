"""Pytest session setup for headless MuJoCo rendering."""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux") and (
    not os.environ.get("DISPLAY")
    or (os.environ.get("WAYLAND_DISPLAY") and not os.environ.get("XDG_RUNTIME_DIR"))
):
    os.environ.setdefault("MUJOCO_GL", "egl")
