"""Exact adapter for the current 2026gongxun STM32 UART protocol (CRC-8)."""
from dataclasses import dataclass
import struct

SOF = b"\xaa\x55"
CMD_VELOCITY, CMD_STOP, CMD_GRIP, STATUS = 0x01, 0x02, 0x03, 0x81
NAV_FLAG_RC, NAV_FLAG_TIMEOUT, NAV_FLAG_ENC_ERR = 0x01, 0x02, 0x04


def crc8(data):
    value = 0
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = ((value << 1) ^ 0x31) & 0xFF if value & 0x80 else (value << 1) & 0xFF
    return value


def _frame(command, payload):
    body = bytes((command,)) + payload
    return SOF + body + bytes((crc8(body),))


def velocity_frame(vx_mm_s, vy_mm_s, wz_mrad_s):
    values = (vx_mm_s, vy_mm_s, wz_mrad_s)
    if any(type(v) is not int or not -32768 <= v <= 32767 for v in values):
        raise ValueError("VELOCITY_INT16_RANGE")
    return _frame(CMD_VELOCITY, struct.pack("<hhh", *values))


def stop_frame():
    return _frame(CMD_STOP, b"")


def grip_frame(close):
    if type(close) is not bool:
        raise ValueError("GRIP_BOOL_REQUIRED")
    return _frame(CMD_GRIP, bytes((int(close),)))


@dataclass(frozen=True)
class Status:
    flags: int
    start_zone: int
    received_at: float

    @property
    def remote_control_active(self):
        return bool(self.flags & NAV_FLAG_RC)

    @property
    def host_command_timed_out(self):
        return bool(self.flags & NAV_FLAG_TIMEOUT)

    @property
    def encoder_error(self):
        return bool(self.flags & NAV_FLAG_ENC_ERR)


class StatusFramer:
    """Parse the fixed six-byte 0x81 status frame without assuming USB video nodes."""
    def __init__(self, max_buffer=256):
        self.buffer = bytearray()
        self.max_buffer = max_buffer
        self.errors = 0

    def feed(self, data, now):
        if len(self.buffer) + len(data) > self.max_buffer:
            self.buffer.clear()
            data = data[-self.max_buffer:]
            self.errors += 1
        self.buffer.extend(data)
        out = []
        while self.buffer:
            start = self.buffer.find(SOF)
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1] == SOF[0] else b""
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 6:
                break
            raw = bytes(self.buffer[:6])
            if raw[2] != STATUS or crc8(raw[2:5]) != raw[5] or raw[4] not in (1, 2, 3, 4):
                del self.buffer[0]
                self.errors += 1
                continue
            if raw[3] & ~(NAV_FLAG_RC | NAV_FLAG_TIMEOUT | NAV_FLAG_ENC_ERR):
                del self.buffer[:6]
                self.errors += 1
                continue
            out.append(Status(raw[3], raw[4], now))
            del self.buffer[:6]
        return out


class LegacyLink:
    """Current firmware supports motion/grip/status only, with no action feedback."""
    supports_action_feedback = False
    supports_team_color = False
    supports_start_event = False

    def __init__(self, send, log=lambda event: None):
        self.send, self.log = send, log
        self.parser = StatusFramer()
        self.last_status = None

    def _write(self, raw, name, now):
        if self.send(raw) != len(raw):
            raise OSError("UART_SHORT_WRITE")
        self.log({"event": "legacy_tx", "t": now, "frame": raw.hex(" "), "command": name})

    def send_velocity(self, vx_mm_s, vy_mm_s, wz_mrad_s, now):
        self._write(velocity_frame(vx_mm_s, vy_mm_s, wz_mrad_s), "VELOCITY", now)

    def send_stop(self, now):
        self._write(stop_frame(), "STOP", now)

    def send_grip(self, close, now):
        self._write(grip_frame(close), "GRIP", now)

    def poll(self, data, now):
        for status in self.parser.feed(data, now):
            self.last_status = status
            self.log({"event": "legacy_status", "t": now, "flags": status.flags,
                      "start_zone": status.start_zone})
        return self.last_status
