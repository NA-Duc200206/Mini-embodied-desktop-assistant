"""Binary PC <-> ESP32-S3 protocol codec (CRC32 framed) and CommWatchdog."""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass

import numpy as np

MAGIC = b"MD"
PROTOCOL_VERSION = 1
MSG_ACTION_CHUNK = 0x01
MSG_TELEMETRY = 0x02
MSG_EMERGENCY_STOP = 0x03

ACTION_DIM = 4
MAX_CHUNK_LEN = 50

# Header: magic (2s), version (B), msg_type (B), seq (I), timestamp_ms (I) -> 12 bytes
_HEADER_STRUCT = struct.Struct("<2sBBII")
_CRC_STRUCT = struct.Struct("<I")
_ACTION_META_STRUCT = struct.Struct("<fH")  # hz (float32), chunk_len (uint16)
_TELEMETRY_BODY_STRUCT = struct.Struct("<8fBH")  # 8 floats + reflex_flags (u8) + battery_mv (u16)


class ProtocolError(ValueError):
    """Raised when a packet fails framing, version, bounds, or CRC32 verification."""


@dataclass(frozen=True)
class ActionChunkPacket:
    seq: int
    timestamp_ms: int
    hz: float
    actions: np.ndarray


@dataclass(frozen=True)
class TelemetryPacket:
    seq: int
    timestamp_ms: int
    neck_angles_deg: tuple[float, float]
    wheel_velocities_rad_s: tuple[float, float]
    edge_distances_m: tuple[float, float, float, float]
    reflex_flags: int
    battery_mv: int


@dataclass(frozen=True)
class EmergencyStopPacket:
    seq: int
    timestamp_ms: int
    reason: str


def _wrap_frame(msg_type: int, seq: int, timestamp_ms: int, payload: bytes) -> bytes:
    if seq < 0 or timestamp_ms < 0:
        raise ProtocolError("seq and timestamp_ms must be non-negative")
    header = _HEADER_STRUCT.pack(MAGIC, PROTOCOL_VERSION, msg_type, seq, timestamp_ms)
    body = header + payload
    crc = zlib.crc32(body) & 0xFFFFFFFF
    return body + _CRC_STRUCT.pack(crc)


def _unwrap_frame(data: bytes, expected_msg_type: int) -> tuple[int, int, bytes]:
    min_size = _HEADER_STRUCT.size + _CRC_STRUCT.size
    if len(data) < min_size:
        raise ProtocolError(f"Packet too short ({len(data)} bytes < {min_size})")
    body = data[: -_CRC_STRUCT.size]
    (received_crc,) = _CRC_STRUCT.unpack_from(data, len(body))
    expected_crc = zlib.crc32(body) & 0xFFFFFFFF
    if received_crc != expected_crc:
        raise ProtocolError(
            f"CRC32 mismatch: got 0x{received_crc:08x}, expected 0x{expected_crc:08x}"
        )
    magic, version, msg_type, seq, timestamp_ms = _HEADER_STRUCT.unpack_from(body, 0)
    if magic != MAGIC:
        raise ProtocolError(f"Invalid magic bytes: {magic!r}")
    if version != PROTOCOL_VERSION:
        raise ProtocolError(f"Unsupported protocol version: {version}")
    if msg_type != expected_msg_type:
        raise ProtocolError(
            f"Unexpected msg_type 0x{msg_type:02x}, expected 0x{expected_msg_type:02x}"
        )
    return seq, timestamp_ms, body[_HEADER_STRUCT.size :]


def encode_action_chunk(packet: ActionChunkPacket) -> bytes:
    arr = np.asarray(packet.actions, dtype="<f4")
    if arr.ndim != 2 or arr.shape[1] != ACTION_DIM or not (1 <= arr.shape[0] <= MAX_CHUNK_LEN):
        raise ProtocolError(
            f"Invalid actions shape {arr.shape}; expected (1..{MAX_CHUNK_LEN}, {ACTION_DIM})"
        )
    if not np.all(np.isfinite(arr)) or np.any(arr < -1.0) or np.any(arr > 1.0):
        raise ProtocolError("ActionChunkPacket actions must be finite and within [-1.0, 1.0]")
    if packet.hz <= 0.0 or not np.isfinite(packet.hz):
        raise ProtocolError(f"ActionChunkPacket hz must be positive finite, got {packet.hz}")
    payload = _ACTION_META_STRUCT.pack(float(packet.hz), arr.shape[0]) + arr.tobytes()
    return _wrap_frame(MSG_ACTION_CHUNK, packet.seq, packet.timestamp_ms, payload)


def decode_action_chunk(data: bytes) -> ActionChunkPacket:
    seq, timestamp_ms, payload = _unwrap_frame(data, MSG_ACTION_CHUNK)
    if len(payload) < _ACTION_META_STRUCT.size:
        raise ProtocolError("Truncated action chunk metadata")
    hz, chunk_len = _ACTION_META_STRUCT.unpack_from(payload, 0)
    if not math.isfinite(hz) or hz <= 0.0:
        raise ProtocolError(f"Decoded ActionChunkPacket hz must be positive finite, got {hz}")
    if not (1 <= chunk_len <= MAX_CHUNK_LEN):
        raise ProtocolError(f"Invalid chunk_len {chunk_len}")
    expected_bytes = _ACTION_META_STRUCT.size + chunk_len * ACTION_DIM * 4
    if len(payload) != expected_bytes:
        raise ProtocolError(
            f"Action payload length mismatch: got {len(payload)}, expected {expected_bytes}"
        )
    arr = np.frombuffer(payload, dtype="<f4", offset=_ACTION_META_STRUCT.size).reshape(
        (chunk_len, ACTION_DIM)
    )
    actions = arr.astype(np.float32, copy=True)
    if not np.all(np.isfinite(actions)) or np.any(actions < -1.0) or np.any(actions > 1.0):
        raise ProtocolError("Decoded actions out of [-1.0, 1.0] or non-finite")
    return ActionChunkPacket(seq=seq, timestamp_ms=timestamp_ms, hz=float(hz), actions=actions)


def encode_telemetry(packet: TelemetryPacket) -> bytes:
    values = (
        *packet.neck_angles_deg,
        *packet.wheel_velocities_rad_s,
        *packet.edge_distances_m,
    )
    if not all(np.isfinite(v) for v in values):
        raise ProtocolError("Telemetry contains non-finite float values")
    if not (0 <= packet.reflex_flags <= 0xFF) or not (0 <= packet.battery_mv <= 0xFFFF):
        raise ProtocolError("Telemetry reflex_flags or battery_mv out of range")
    payload = _TELEMETRY_BODY_STRUCT.pack(*values, packet.reflex_flags, packet.battery_mv)
    return _wrap_frame(MSG_TELEMETRY, packet.seq, packet.timestamp_ms, payload)


def decode_telemetry(data: bytes) -> TelemetryPacket:
    seq, timestamp_ms, payload = _unwrap_frame(data, MSG_TELEMETRY)
    if len(payload) != _TELEMETRY_BODY_STRUCT.size:
        raise ProtocolError(
            f"Telemetry payload size {len(payload)} != {_TELEMETRY_BODY_STRUCT.size}"
        )
    unpacked = _TELEMETRY_BODY_STRUCT.unpack(payload)
    if not all(math.isfinite(float(v)) for v in unpacked[:8]):
        raise ProtocolError("Decoded telemetry contains non-finite float values")
    return TelemetryPacket(
        seq=seq,
        timestamp_ms=timestamp_ms,
        neck_angles_deg=(float(unpacked[0]), float(unpacked[1])),
        wheel_velocities_rad_s=(float(unpacked[2]), float(unpacked[3])),
        edge_distances_m=(
            float(unpacked[4]),
            float(unpacked[5]),
            float(unpacked[6]),
            float(unpacked[7]),
        ),
        reflex_flags=int(unpacked[8]),
        battery_mv=int(unpacked[9]),
    )


def encode_emergency_stop(packet: EmergencyStopPacket) -> bytes:
    reason_bytes = packet.reason.encode("utf-8")
    if len(reason_bytes) > 64:
        raise ProtocolError("Emergency stop reason exceeds 64 UTF-8 bytes")
    payload = struct.pack("<B", len(reason_bytes)) + reason_bytes
    return _wrap_frame(MSG_EMERGENCY_STOP, packet.seq, packet.timestamp_ms, payload)


def decode_emergency_stop(data: bytes) -> EmergencyStopPacket:
    seq, timestamp_ms, payload = _unwrap_frame(data, MSG_EMERGENCY_STOP)
    if len(payload) < 1:
        raise ProtocolError("Truncated emergency stop payload")
    reason_len = payload[0]
    if len(payload) != 1 + reason_len:
        raise ProtocolError("Emergency stop reason length mismatch")
    try:
        reason = payload[1:].decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError("Invalid UTF-8 in emergency stop reason") from exc
    return EmergencyStopPacket(seq=seq, timestamp_ms=timestamp_ms, reason=reason)


class CommWatchdog:
    """Failsafe watchdog enforcing `comm_timeout_ms` (default 300 ms from robot_spec.yaml)."""

    def __init__(self, timeout_ms: int = 300) -> None:
        if timeout_ms <= 0:
            raise ValueError(f"timeout_ms must be positive, got {timeout_ms}")
        self._timeout_ms = timeout_ms
        self._last_rx_ms: int | None = None

    @property
    def timeout_ms(self) -> int:
        return self._timeout_ms

    def feed(self, now_ms: int) -> None:
        if self._last_rx_ms is not None and now_ms < self._last_rx_ms:
            raise ValueError("Watchdog monotonic clock moved backwards")
        self._last_rx_ms = now_ms

    def time_since_last_ms(self, now_ms: int) -> int:
        if self._last_rx_ms is None or now_ms < self._last_rx_ms:
            return self._timeout_ms + 1
        return now_ms - self._last_rx_ms

    def is_timed_out(self, now_ms: int) -> bool:
        if self._last_rx_ms is None or now_ms < self._last_rx_ms:
            return True
        return (now_ms - self._last_rx_ms) > self._timeout_ms
