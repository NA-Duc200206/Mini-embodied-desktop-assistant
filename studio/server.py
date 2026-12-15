"""Local HTTP + WebSocket server for the Three.js Web Studio (Stage 1.8)."""

from __future__ import annotations

import argparse
import asyncio
import base64
import functools
import json
import math
import struct
import threading
import zlib
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import numpy as np
from websockets.asyncio.server import Server, ServerConnection, serve

from interface.robot_interface import RobotInterface
from interface.sim_backend import SimRobotBackend
from interface.spec import load_robot_spec
from interface.types import ActionChunk
from sim.scenes.desk import DeskConfig, GoalZoneSpec, TableObjectSpec

VALID_EMOTIONS: tuple[str, ...] = (
    "neutral",
    "happy",
    "thinking",
    "listening",
    "alert",
    "sleepy",
)

_DEFAULT_WEB_DIR = Path(__file__).resolve().parent / "web"
_PNG_SIG = b"\x89PNG\r\n\x1a\n"


def _png_chunk(chunk_type: bytes, data: bytes) -> bytes:
    crc = zlib.crc32(chunk_type + data) & 0xFFFFFFFF
    return struct.pack(">I", len(data)) + chunk_type + data + struct.pack(">I", crc)


def encode_rgb_png_base64(image_rgb: np.ndarray) -> str:
    """Encode an `(H, W, 3)` uint8 RGB array to a base64 PNG string using stdlib zlib."""
    if image_rgb.ndim != 3 or image_rgb.shape[2] != 3 or image_rgb.dtype != np.uint8:
        raise ValueError(
            f"Expected (H, W, 3) uint8 image, got {image_rgb.shape} {image_rgb.dtype}"
        )
    height, width, _ = image_rgb.shape
    ihdr = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
    row_prefix = np.zeros((height, 1), dtype=np.uint8)
    scanlines = np.concatenate((row_prefix, image_rgb.reshape(height, width * 3)), axis=1)
    compressed = zlib.compress(scanlines.tobytes(), level=1)
    png_bytes = (
        _PNG_SIG
        + _png_chunk(b"IHDR", ihdr)
        + _png_chunk(b"IDAT", compressed)
        + _png_chunk(b"IEND", b"")
    )
    return base64.b64encode(png_bytes).decode("ascii")


def build_studio_state_payload(
    backend: RobotInterface,
    emotion: str = "neutral",
    include_camera: bool = True,
) -> dict[str, Any]:
    """Serialize current robot state, geometry spec, sensors, and camera PNG for Web Studio."""
    if emotion not in VALID_EMOTIONS:
        raise ValueError(f"Unsupported emotion '{emotion}'; expected one of {VALID_EMOTIONS}")

    obs = backend.get_observation()
    spec = backend.spec()
    sb = spec.scaled_body()

    priv: dict[str, Any] = {}
    if hasattr(backend, "get_privileged_state"):
        priv = backend.get_privileged_state()

    desk_cfg = getattr(backend, "_active_desk", DeskConfig())
    estop_active = bool(getattr(backend, "_estop_active", False))
    active_objects = getattr(backend, "_active_objects", [])
    obj_meta = {obj.id: obj for obj in active_objects}

    pos_xyz = [float(x) for x in priv.get("robot_pos_xyz", [0.0, 0.0, desk_cfg.height_m + 0.05])]
    quat_wxyz = [float(x) for x in priv.get("robot_quat_wxyz", [1.0, 0.0, 0.0, 0.0])]
    yaw_deg = float(priv.get("robot_yaw_deg", 0.0))

    objects_payload: dict[str, dict[str, Any]] = {}
    for obj_id, xyz in priv.get("objects", {}).items():
        meta = obj_meta.get(obj_id)
        objects_payload[obj_id] = {
            "kind": meta.kind if meta is not None else "block",
            "pos_xyz": [float(v) for v in xyz],
            "rgba": [float(c) for c in meta.rgba] if meta is not None else [0.85, 0.2, 0.2, 1.0],
        }

    gz = priv.get("goal_zone")
    goal_payload = None
    if gz is not None:
        goal_payload = {
            "pos_xy": [float(gz.pos_xy[0]), float(gz.pos_xy[1])],
            "radius_m": float(gz.radius_m),
            "rgba": [float(c) for c in gz.rgba],
        }

    edge_distances = [float(d) for d in obs.edge_distances_m]
    edge_threshold = float(spec.sensors.edge_tof.edge_threshold_m)
    raw_flags = int(priv.get("last_reflex_flags", 0))
    edge_exceeded = any(d > edge_threshold for d in edge_distances)
    reflex_active = bool(raw_flags != 0 or edge_exceeded or estop_active)

    camera_b64 = encode_rgb_png_base64(obs.image) if include_camera else ""
    cam_h, cam_w = spec.sensors.head_camera.resolution

    return {
        "timestamp_s": float(obs.timestamp_s),
        "spec": {
            "scale": float(spec.scale),
            "body": {
                "length_m": float(sb.length_m),
                "width_m": float(sb.width_m),
                "height_m": float(sb.height_m),
            },
            "wheel_diameter_m": float(spec.base.wheel_diameter_m * spec.scale),
            "edge_threshold_m": edge_threshold,
            "tof_positions_m": [[float(c) for c in p] for p in spec.edge_sensor_positions_m()],
        },
        "desk": {
            "length_x_m": float(desk_cfg.length_x_m),
            "width_y_m": float(desk_cfg.width_y_m),
            "height_m": float(desk_cfg.height_m),
            "thickness_m": float(desk_cfg.thickness_m),
            "rgba": [float(c) for c in desk_cfg.rgba],
        },
        "robot_pose": {
            "pos_xyz": pos_xyz,
            "quat_wxyz": quat_wxyz,
            "yaw_deg": yaw_deg,
            "on_table": bool(priv.get("robot_on_table", True)),
            "tipped": bool(priv.get("robot_tipped", False)),
        },
        "joints": {
            "neck_pan_deg": float(obs.neck_angles_deg[0]),
            "neck_tilt_deg": float(obs.neck_angles_deg[1]),
            "arm_shoulder_deg": float(obs.arm_angles_deg[0]),
            "arm_elbow_deg": float(obs.arm_angles_deg[1]),
            "wheel_left_rad_s": float(obs.wheel_velocities_rad_s[0]),
            "wheel_right_rad_s": float(obs.wheel_velocities_rad_s[1]),
        },
        "objects": objects_payload,
        "goal_zone": goal_payload,
        "edge_distances_m": edge_distances,
        "edge_threshold_m": edge_threshold,
        "reflex_active": reflex_active,
        "reflex_flags": raw_flags,
        "reflex_trigger_count": int(priv.get("reflex_trigger_count", 0)),
        "estop_active": estop_active,
        "emotion": emotion,
        "camera_png_b64": camera_b64,
        "camera_resolution": [int(cam_h), int(cam_w)],
    }


def parse_studio_command(raw_json: str) -> dict[str, Any]:
    """Parse and validate a JSON WebSocket command from the Web Studio frontend."""
    try:
        data = json.loads(raw_json)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON command: {exc}") from exc

    if not isinstance(data, dict) or "type" not in data:
        raise ValueError("Command must be a JSON object with a 'type' field")

    cmd_type = data["type"]
    if cmd_type == "teleop":
        action = data.get("action")
        if not isinstance(action, list) or len(action) != 4:
            raise ValueError("Teleop 'action' must be a list of 4 numbers")
        clamped: list[float] = []
        for val in action:
            if isinstance(val, bool) or not isinstance(val, (int, float)):
                raise ValueError(f"Teleop action entries must be numeric, got {val!r}")
            fval = float(val)
            if not math.isfinite(fval):
                raise ValueError("Teleop action entries must be finite")
            clamped.append(max(-1.0, min(1.0, fval)))
        return {"type": "teleop", "action": clamped}

    if cmd_type == "estop":
        return {"type": "estop"}

    if cmd_type == "reset":
        seed = data.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise ValueError("Reset 'seed' must be an integer or null")
        return {"type": "reset", "seed": seed}

    if cmd_type == "set_emotion":
        emotion = data.get("emotion")
        if not isinstance(emotion, str) or emotion not in VALID_EMOTIONS:
            raise ValueError(f"Invalid emotion {emotion!r}; expected {VALID_EMOTIONS}")
        return {"type": "set_emotion", "emotion": emotion}

    if cmd_type == "arm_gesture":
        sh = data.get("shoulder_deg")
        el = data.get("elbow_deg")
        if (
            isinstance(sh, bool)
            or isinstance(el, bool)
            or not isinstance(sh, (int, float))
            or not isinstance(el, (int, float))
            or not math.isfinite(float(sh))
            or not math.isfinite(float(el))
        ):
            raise ValueError("arm_gesture requires finite numeric shoulder_deg and elbow_deg")
        return {"type": "arm_gesture", "shoulder_deg": float(sh), "elbow_deg": float(el)}

    raise ValueError(f"Unknown command type: {cmd_type!r}")


def apply_studio_command(
    backend: RobotInterface,
    command: dict[str, Any],
    state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Execute a validated Web Studio command against `RobotInterface`."""
    studio_state = state if state is not None else {"emotion": "neutral"}
    cmd_type = command["type"]

    if cmd_type == "teleop":
        act = np.asarray(command["action"], dtype=np.float32).reshape(1, 4)
        chunk = ActionChunk(actions=act, hz=float(backend.spec().control.policy_hz))
        backend.send_action_chunk(chunk)
    elif cmd_type == "estop":
        backend.emergency_stop()
        studio_state["emotion"] = "alert"
    elif cmd_type == "reset":
        backend.reset(seed=command.get("seed"))
        studio_state["emotion"] = "neutral"
    elif cmd_type == "set_emotion":
        studio_state["emotion"] = command["emotion"]
    elif cmd_type == "arm_gesture":
        if hasattr(backend, "set_arm_gesture_deg"):
            backend.set_arm_gesture_deg(command["shoulder_deg"], command["elbow_deg"])
    else:
        raise ValueError(f"Unsupported command type: {cmd_type!r}")

    return studio_state


class _StudioHTTPHandler(SimpleHTTPRequestHandler):
    ws_port: int = 8765

    def do_GET(self) -> None:
        if self.path == "/config.json":
            body = json.dumps({"ws_port": self.ws_port}).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        super().do_GET()

    def log_message(self, format: str, *args: object) -> None:  # noqa: A002
        return


class StudioServer:
    """Serves Three.js static assets over HTTP and streams robot state over WebSocket."""

    def __init__(
        self,
        backend: RobotInterface,
        http_port: int = 8080,
        ws_port: int = 8765,
        host: str = "127.0.0.1",
        stream_hz: float = 15.0,
        web_dir: Path | None = None,
    ) -> None:
        self._backend = backend
        self._http_port = http_port
        self._ws_port = ws_port
        self._host = host
        self._stream_hz = max(1.0, float(stream_hz))
        self._web_dir = web_dir if web_dir is not None else _DEFAULT_WEB_DIR

        self._state: dict[str, Any] = {"emotion": "neutral"}
        self._clients: set[ServerConnection] = set()
        self._lock = asyncio.Lock()
        self._http_server: ThreadingHTTPServer | None = None
        self._http_thread: threading.Thread | None = None
        self._ws_server: Server | None = None
        self._broadcast_task: asyncio.Task[None] | None = None
        self._running = False

    async def _ws_handler(self, websocket: ServerConnection) -> None:
        self._clients.add(websocket)
        try:
            async with self._lock:
                initial = build_studio_state_payload(
                    self._backend,
                    emotion=str(self._state["emotion"]),
                )
            await websocket.send(json.dumps(initial))

            async for raw in websocket:
                if not isinstance(raw, str):
                    continue
                try:
                    cmd = parse_studio_command(raw)
                except ValueError as exc:
                    await websocket.send(json.dumps({"type": "error", "message": str(exc)}))
                    continue
                async with self._lock:
                    apply_studio_command(self._backend, cmd, state=self._state)
                    payload = build_studio_state_payload(
                        self._backend,
                        emotion=str(self._state["emotion"]),
                    )
                await self._broadcast_json(json.dumps(payload))
        finally:
            self._clients.discard(websocket)

    async def _broadcast_json(self, message: str) -> None:
        if not self._clients:
            return
        stale: list[ServerConnection] = []
        for client in list(self._clients):
            try:
                await client.send(message)
            except Exception:
                stale.append(client)
        for client in stale:
            self._clients.discard(client)

    async def _broadcast_loop(self) -> None:
        period = 1.0 / self._stream_hz
        while self._running:
            if self._clients:
                async with self._lock:
                    payload = build_studio_state_payload(
                        self._backend,
                        emotion=str(self._state["emotion"]),
                    )
                await self._broadcast_json(json.dumps(payload))
            await asyncio.sleep(period)

    async def start(self) -> None:
        if self._running:
            return
        self._running = True

        handler_cls = type(
            "ConfiguredStudioHTTPHandler",
            (_StudioHTTPHandler,),
            {"ws_port": self._ws_port},
        )
        handler = functools.partial(handler_cls, directory=str(self._web_dir))
        self._http_server = ThreadingHTTPServer((self._host, self._http_port), handler)
        self._http_port = int(self._http_server.server_address[1])
        self._http_thread = threading.Thread(
            target=self._http_server.serve_forever,
            daemon=True,
        )
        self._http_thread.start()

        self._ws_server = await serve(self._ws_handler, self._host, self._ws_port)
        self._broadcast_task = asyncio.create_task(self._broadcast_loop())

    async def stop(self) -> None:
        self._running = False
        if self._broadcast_task is not None:
            self._broadcast_task.cancel()
            try:
                await self._broadcast_task
            except asyncio.CancelledError:
                pass
            self._broadcast_task = None

        if self._ws_server is not None:
            self._ws_server.close()
            await self._ws_server.wait_closed()
            self._ws_server = None

        if self._http_server is not None:
            self._http_server.shutdown()
            self._http_server.server_close()
            self._http_server = None
        self._http_thread = None

    async def serve_forever(self) -> None:
        await self.start()
        try:
            while self._running:
                await asyncio.sleep(0.5)
        finally:
            await self.stop()


def main() -> None:
    parser = argparse.ArgumentParser(description="Launch the Three.js Web Studio server")
    parser.add_argument("--host", default="127.0.0.1", help="Bind host (use 0.0.0.0 for SSH)")
    parser.add_argument("--http-port", type=int, default=8080, help="HTTP static server port")
    parser.add_argument("--ws-port", type=int, default=8765, help="WebSocket telemetry port")
    parser.add_argument("--no-render", action="store_true", help="Disable MuJoCo camera rendering")
    parser.add_argument("--randomization", default="none", help="Randomization preset name/path")
    args = parser.parse_args()

    spec = load_robot_spec("robot_spec.yaml")
    rand_path = Path("configs/randomization") / f"{args.randomization}.yaml"
    rand_cfg = rand_path if rand_path.exists() else args.randomization
    backend = SimRobotBackend(
        spec,
        desk=DeskConfig(),
        objects=[
            TableObjectSpec(id="mug_red", kind="mug", pos_xy=(0.10, 0.04)),
            TableObjectSpec(
                id="block_blue",
                kind="block",
                pos_xy=(0.04, -0.09),
                rgba=(0.15, 0.35, 0.88, 1.0),
            ),
        ],
        goal_zone=GoalZoneSpec(pos_xy=(0.24, 0.0), radius_m=0.04),
        randomization_cfg=rand_cfg,
        render_camera=not args.no_render,
    )
    backend.reset(seed=42)

    server = StudioServer(
        backend,
        http_port=args.http_port,
        ws_port=args.ws_port,
        host=args.host,
    )
    print(f"Web Studio HTTP: http://{args.host}:{args.http_port}  WS: ws://{args.host}:{args.ws_port}")
    try:
        asyncio.run(server.serve_forever())
    except KeyboardInterrupt:
        pass
    finally:
        backend.close()


if __name__ == "__main__":
    main()
