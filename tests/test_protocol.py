import numpy as np
import pytest

from interface.protocol import (
    ActionChunkPacket,
    CommWatchdog,
    EmergencyStopPacket,
    ProtocolError,
    TelemetryPacket,
    decode_action_chunk,
    decode_emergency_stop,
    decode_telemetry,
    encode_action_chunk,
    encode_emergency_stop,
    encode_telemetry,
)


def test_action_chunk_packet_roundtrip() -> None:
    actions = np.linspace(-0.8, 0.8, 40, dtype=np.float32).reshape(10, 4)
    pkt = ActionChunkPacket(seq=12, timestamp_ms=123456, hz=15.0, actions=actions)
    raw = encode_action_chunk(pkt)
    decoded = decode_action_chunk(raw)
    assert decoded.seq == 12
    assert decoded.timestamp_ms == 123456
    assert decoded.hz == pytest.approx(15.0)
    assert np.allclose(decoded.actions, actions)


def test_telemetry_packet_roundtrip() -> None:
    pkt = TelemetryPacket(
        seq=99,
        timestamp_ms=5000,
        neck_angles_deg=(10.0, -5.0),
        wheel_velocities_rad_s=(2.5, 2.5),
        edge_distances_m=(0.02, 0.02, 0.021, 0.019),
        reflex_flags=1,
        battery_mv=7800,
    )
    decoded = decode_telemetry(encode_telemetry(pkt))
    assert decoded.seq == 99
    assert decoded.reflex_flags == 1
    assert decoded.battery_mv == 7800
    assert decoded.neck_angles_deg == pytest.approx(pkt.neck_angles_deg, rel=1e-4)
    assert decoded.wheel_velocities_rad_s == pytest.approx(pkt.wheel_velocities_rad_s, rel=1e-4)
    assert decoded.edge_distances_m == pytest.approx(pkt.edge_distances_m, rel=1e-4)


def test_emergency_stop_packet_roundtrip() -> None:
    pkt = EmergencyStopPacket(seq=3, timestamp_ms=9999, reason="user_stop")
    decoded = decode_emergency_stop(encode_emergency_stop(pkt))
    assert decoded == pkt


def test_protocol_rejects_corrupted_packet() -> None:
    actions = np.zeros((5, 4), dtype=np.float32)
    raw = bytearray(
        encode_action_chunk(ActionChunkPacket(seq=1, timestamp_ms=10, hz=15.0, actions=actions))
    )
    # Flip 1 byte in payload -> CRC mismatch
    raw[-6] ^= 0xFF
    with pytest.raises(ProtocolError):
        decode_action_chunk(bytes(raw))
    # Truncated frame -> length error
    with pytest.raises(ProtocolError):
        decode_action_chunk(bytes(raw[:8]))
    # Wrong message type fed to action decoder
    estop_raw = encode_emergency_stop(EmergencyStopPacket(seq=1, timestamp_ms=10, reason="halt"))
    with pytest.raises(ProtocolError):
        decode_action_chunk(estop_raw)


def test_watchdog_triggers_stop_after_comm_timeout() -> None:
    wd = CommWatchdog(timeout_ms=300)
    assert wd.is_timed_out(now_ms=0) is True
    wd.feed(now_ms=1000)
    assert wd.is_timed_out(now_ms=1299) is False
    assert wd.is_timed_out(now_ms=1300) is False
    assert wd.is_timed_out(now_ms=1301) is True
    assert wd.time_since_last_ms(now_ms=1350) == 350
    # I1: Backwards clock must fail-safe (timed out), never fail-open
    assert wd.is_timed_out(now_ms=900) is True


def test_decode_rejects_invalid_hz_and_non_finite_telemetry() -> None:
    import struct
    import zlib

    from interface.protocol import MAGIC, MSG_ACTION_CHUNK, MSG_TELEMETRY, PROTOCOL_VERSION

    def _frame(msg_type: int, payload: bytes) -> bytes:
        body = struct.pack("<2sBBII", MAGIC, PROTOCOL_VERSION, msg_type, 1, 100) + payload
        return body + struct.pack("<I", zlib.crc32(body) & 0xFFFFFFFF)

    # Valid CRC action packet with hz = 0.0 and hz = NaN -> must fail
    zeros = np.zeros((1, 4), dtype="<f4").tobytes()
    for bad_hz in (0.0, -5.0, float("nan"), float("inf")):
        raw = _frame(MSG_ACTION_CHUNK, struct.pack("<fH", bad_hz, 1) + zeros)
        with pytest.raises(ProtocolError):
            decode_action_chunk(raw)

    # Valid CRC telemetry packet containing NaN -> must fail
    bad_tel = _frame(
        MSG_TELEMETRY,
        struct.pack("<8fBH", float("nan"), 0.0, 0.0, 0.0, 0.02, 0.02, 0.02, 0.02, 0, 7400),
    )
    with pytest.raises(ProtocolError):
        decode_telemetry(bad_tel)
