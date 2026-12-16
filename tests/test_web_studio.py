"""Tests for Web Studio payload builder, command parser, server, and Three.js assets."""

from __future__ import annotations

import base64
import json
from pathlib import Path

import pytest

from interface.sim_backend import SimRobotBackend
from interface.spec import load_robot_spec
from sim.scenes.desk import GoalZoneSpec, TableObjectSpec
from studio.server import apply_studio_command, build_studio_state_payload, parse_studio_command

ROOT = Path(__file__).resolve().parent.parent


def test_studio_payload_and_teleop_estop_commands() -> None:
    spec = load_robot_spec("robot_spec.yaml")
    backend = SimRobotBackend(
        spec,
        objects=[TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.12, 0.0))],
        goal_zone=GoalZoneSpec(pos_xy=(0.24, 0.0), radius_m=0.04),
        render_camera=False,
    )
    backend.reset(seed=5)

    payload = build_studio_state_payload(backend, emotion="happy")
    encoded = json.dumps(payload)
    assert isinstance(encoded, str) and len(encoded) > 100
    assert payload["emotion"] == "happy"
    assert len(payload["edge_distances_m"]) == 4
    assert "robot_pose" in payload and "joints" in payload
    assert "spec" in payload and "desk" in payload
    assert payload["estop_active"] is False
    assert payload["goal_zone"] is not None
    assert "mug_red" in payload["objects"]

    png_bytes = base64.b64decode(payload["camera_png_b64"])
    assert png_bytes.startswith(b"\x89PNG\r\n\x1a\n")

    cmd = parse_studio_command(json.dumps({"type": "teleop", "action": [2.0, -2.0, 0.0, 0.0]}))
    assert cmd["action"] == [1.0, -1.0, 0.0, 0.0]

    state = {"emotion": "neutral"}
    apply_studio_command(
        backend,
        parse_studio_command(json.dumps({"type": "set_emotion", "emotion": "alert"})),
        state=state,
    )
    assert state["emotion"] == "alert"

    x0 = payload["robot_pose"]["pos_xyz"][0]
    apply_studio_command(
        backend,
        parse_studio_command(json.dumps({"type": "teleop", "action": [0.7, 0.7, 0.0, 0.0]})),
        state=state,
    )
    payload_moved = build_studio_state_payload(backend, emotion=state["emotion"])
    assert payload_moved["robot_pose"]["pos_xyz"][0] > x0 + 0.005

    apply_studio_command(backend, parse_studio_command(json.dumps({"type": "estop"})), state=state)
    payload_estop = build_studio_state_payload(backend, emotion=state["emotion"])
    assert payload_estop["estop_active"] is True

    apply_studio_command(
        backend,
        parse_studio_command(json.dumps({"type": "reset", "seed": 5})),
        state=state,
    )
    payload_reset = build_studio_state_payload(backend, emotion=state["emotion"])
    assert payload_reset["estop_active"] is False
    backend.close()


def test_parse_studio_command_rejects_invalid_payloads() -> None:
    bad_inputs = [
        "not-json",
        json.dumps([1, 2, 3]),
        json.dumps({"type": "unknown"}),
        json.dumps({"type": "teleop", "action": [0.0, 0.0, 0.0]}),
        json.dumps({"type": "teleop", "action": [float("nan"), 0.0, 0.0, 0.0]}),
        json.dumps({"type": "set_emotion", "emotion": "furious"}),
    ]
    for raw in bad_inputs:
        with pytest.raises(ValueError):
            parse_studio_command(raw)


def test_studio_web_assets_exist_and_reference_expected_endpoints() -> None:
    web_dir = ROOT / "studio" / "web"
    html = (web_dir / "index.html").read_text(encoding="utf-8")
    css = (web_dir / "styles.css").read_text(encoding="utf-8")
    js = (web_dir / "app.js").read_text(encoding="utf-8")

    assert len(css.strip()) > 100
    assert "styles.css" in html
    assert "app.js" in html
    assert "three" in html.lower()
    for token in ("OrbitControls", "WebSocket", "teleop", "estop", "reset", "set_emotion"):
        assert token in js
