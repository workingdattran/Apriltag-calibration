"""Stage 5: Low-latency UDP broadcaster for NMPC state streaming."""

from __future__ import annotations

import json
import socket
import struct
from typing import Any, Dict, Tuple

from src.state_estimator import VehicleState

# Little-endian binary packet layout (53 bytes):
#   double  timestamp_s
#   uint32  tag_id
#   double  x_m
#   double  y_m
#   double  yaw_rad
#   double  v_mps
#   double  omega_radps
#   uint8   tracking_valid (1 = valid, 0 = invalid)
PACKET_STRUCT_FORMAT = "<dIdddddB"
PACKET_STRUCT = struct.Struct(PACKET_STRUCT_FORMAT)


class UDPBroadcaster:
    """Non-blocking UDP sender streaming NMPC vehicle states in binary or JSON format."""

    def __init__(
        self,
        target_ip: str = "127.0.0.1",
        target_port: int = 5005,
        fmt: str = "binary",
        enabled: bool = True,
    ) -> None:
        self.target_ip = str(target_ip)
        self.target_port = int(target_port)
        self.fmt = str(fmt).lower()
        if self.fmt not in ("binary", "json"):
            raise ValueError(f"Unsupported UDP format: {fmt!r}. Use 'binary' or 'json'.")
        self.enabled = bool(enabled)

        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self.packets_sent = 0

    @staticmethod
    def pack_binary(state: VehicleState) -> bytes:
        """Pack VehicleState into a 53-byte little-endian binary UDP payload."""
        return PACKET_STRUCT.pack(
            state.timestamp_s,
            state.tag_id,
            state.x_m,
            state.y_m,
            state.yaw_rad,
            state.v_mps,
            state.omega_radps,
            1 if state.tracking_valid else 0,
        )

    @staticmethod
    def unpack_binary(payload: bytes) -> Tuple[float, int, float, float, float, float, float, bool]:
        """Unpack a 53-byte binary NMPC packet back into typed fields."""
        ts, tag_id, x_m, y_m, yaw_rad, v_mps, omega_radps, valid_u8 = (
            PACKET_STRUCT.unpack(payload)
        )
        return (ts, tag_id, x_m, y_m, yaw_rad, v_mps, omega_radps, bool(valid_u8))

    @staticmethod
    def pack_json(state: VehicleState) -> bytes:
        """Serialize VehicleState as a compact UTF-8 JSON payload."""
        obj: Dict[str, Any] = {
            "timestamp_s": state.timestamp_s,
            "tag_id": state.tag_id,
            "x_m": state.x_m,
            "y_m": state.y_m,
            "yaw_rad": state.yaw_rad,
            "v_mps": state.v_mps,
            "omega_radps": state.omega_radps,
            "tracking_valid": state.tracking_valid,
        }
        return json.dumps(obj, separators=(",", ":")).encode("utf-8")

    def send(self, state: VehicleState) -> int:
        """Transmit a VehicleState packet over UDP. Returns bytes sent (0 if disabled)."""
        if not self.enabled:
            return 0

        payload = (
            self.pack_binary(state)
            if self.fmt == "binary"
            else self.pack_json(state)
        )
        try:
            sent = self._sock.sendto(payload, (self.target_ip, self.target_port))
            self.packets_sent += 1
            return sent
        except BlockingIOError:
            return 0

    def close(self) -> None:
        """Close underlying UDP socket."""
        try:
            self._sock.close()
        except OSError:
            pass

    def __enter__(self) -> "UDPBroadcaster":
        return self

    def __exit__(self, *_: Any) -> None:
        self.close()
