"""UART framing for STM32 (AA55/CRC8) and OpenMV (A5 5A/CRC16)."""
from collections import deque
from dataclasses import dataclass
import struct

MAGIC = b"\xaa\x55"

# OpenMV uses a separate A5 5A/CRC16 framing format, but shares this core
# transport module so both UART links have one authoritative checksum code.
VERSION = 1


def crc16(data):
    """CRC-16/CCITT-FALSE used by the OpenMV UART (poly 0x1021, init 0xFFFF)."""
    value = 0xFFFF
    for byte in data:
        value ^= byte << 8
        for _ in range(8):
            if value & 0x8000:
                value = ((value << 1) ^ 0x1021) & 0xFFFF
            else:
                value = (value << 1) & 0xFFFF
    return value

LEGACY_VELOCITY, LEGACY_STOP, LEGACY_GRIP, LEGACY_STATUS = 0x01, 0x02, 0x03, 0x81
ACTION_CMD, ACTION_ACK, ACTION_STARTED = 0x10, 0x11, 0x12
ACTION_DONE, ACTION_FAILED, STATUS = 0x13, 0x14, 0x15
ACTION_CANCEL, ACTION_CANCEL_ACK = 0x18, 0x19

GRIP, DRIVE_MM, ROTATE_MDEG = 0x03, 0x20, 0x21
SUPPORTED_ACTIONS = {GRIP, DRIVE_MM, ROTATE_MDEG}

TEAM_UNKNOWN, ZONE_UNKNOWN = 0xFF, 0
STATUS_RC_ACTIVE = 0x01
STATUS_HOST_TIMEOUT = 0x02
STATUS_ENCODER_FAULT = 0x04
STATUS_STOPPED = 0x08
STATUS_HOST_ACTIVE = 0x10
STATUS_ACTION_ACTIVE = 0x20
STATUS_FLAGS_MASK = 0x3F

MAX_PAYLOAD = 16
EXT_HEADER = struct.Struct("<BHHB")  # type, sequence, action id, payload length
STATUS_STRUCT = struct.Struct("<BBBBH")  # flags, team, zone, match state, active action id

ERROR_NAMES = {
    1: "UNKNOWN_ACTION", 2: "VALUE_RANGE", 3: "BUSY", 4: "ENCODER_FAULT",
    5: "ACTION_TIMEOUT", 6: "CANCELLED", 7: "NOT_CANCELLABLE",
}


def crc8(data):
    value = 0
    for byte in data:
        value ^= byte
        for _ in range(8):
            value = ((value << 1) ^ 0x31) & 0xFF if value & 0x80 else (value << 1) & 0xFF
    return value


@dataclass(frozen=True)
class Message:
    msg_type: int
    sequence_id: int
    action_id: int
    payload: bytes


def encode(message):
    if not 0 <= message.msg_type <= 0xFF:
        raise ValueError("MESSAGE_TYPE_RANGE")
    if not 1 <= message.sequence_id <= 0xFFFF or not 0 <= message.action_id <= 0xFFFF:
        raise ValueError("MESSAGE_ID_RANGE")
    if not isinstance(message.payload, bytes) or len(message.payload) > MAX_PAYLOAD:
        raise ValueError("MESSAGE_PAYLOAD_RANGE")
    body = EXT_HEADER.pack(message.msg_type, message.sequence_id,
                           message.action_id, len(message.payload)) + message.payload
    return MAGIC + body + bytes((crc8(body),))


def encode_velocity(vx_mm_s, vy_mm_s, wz_mrad_s):
    values = (vx_mm_s, vy_mm_s, wz_mrad_s)
    if any(type(value) is not int or not -32768 <= value <= 32767 for value in values):
        raise ValueError("CHASSIS_COMMAND_RANGE")
    body = bytes((LEGACY_VELOCITY,)) + struct.pack("<hhh", *values)
    return MAGIC + body + bytes((crc8(body),))


def encode_stop():
    body = bytes((LEGACY_STOP,))
    return MAGIC + body + bytes((crc8(body),))


class Framer:
    """Stream parser for the retained fixed AA55 frames and extended frames."""
    LEGACY_LENGTHS = {
        LEGACY_VELOCITY: 10, LEGACY_STOP: 4, LEGACY_GRIP: 5, LEGACY_STATUS: 6,
    }
    EXTENDED_TYPES = {
        ACTION_CMD, ACTION_ACK, ACTION_STARTED, ACTION_DONE, ACTION_FAILED, STATUS,
        ACTION_CANCEL, ACTION_CANCEL_ACK,
    }

    def __init__(self, max_buffer=1024, partial_timeout=0.1):
        self.buffer = bytearray()
        self.max_buffer, self.partial_timeout = max_buffer, partial_timeout
        self.partial_at, self.errors = None, 0

    def feed(self, data, now):
        if self.partial_at is not None and now - self.partial_at > self.partial_timeout:
            self.buffer.clear()
            self.partial_at = None
            self.errors += 1
        if len(data) + len(self.buffer) > self.max_buffer:
            self.buffer.clear()
            data = data[-self.max_buffer:]
            self.errors += 1
        self.buffer.extend(data)
        messages = []
        while self.buffer:
            start = self.buffer.find(MAGIC)
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1] == MAGIC[0] else b""
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 3:
                break
            kind = self.buffer[2]
            if kind in self.LEGACY_LENGTHS:
                total = self.LEGACY_LENGTHS[kind]
                extended = False
            elif kind in self.EXTENDED_TYPES:
                if len(self.buffer) < 8:
                    break
                length = self.buffer[7]
                if length > MAX_PAYLOAD:
                    del self.buffer[0]
                    self.errors += 1
                    continue
                total, extended = 9 + length, True
            else:
                del self.buffer[0]
                self.errors += 1
                continue
            if len(self.buffer) < total:
                break
            raw_body = bytes(self.buffer[2:total - 1])
            if crc8(raw_body) != self.buffer[total - 1]:
                del self.buffer[0]
                self.errors += 1
                continue
            if extended:
                _, sequence_id, action_id, length = EXT_HEADER.unpack(raw_body[:EXT_HEADER.size])
                payload = raw_body[EXT_HEADER.size:EXT_HEADER.size + length]
                messages.append(Message(kind, sequence_id, action_id, payload))
            else:
                if kind == LEGACY_STATUS:
                    payload = bytes(self.buffer[3:5])
                elif kind == LEGACY_VELOCITY:
                    payload = bytes(self.buffer[3:9])
                elif kind == LEGACY_GRIP:
                    payload = bytes(self.buffer[3:4])
                else:
                    payload = b""
                messages.append(Message(kind, 0, 0, payload))
            del self.buffer[:total]
        if self.buffer and self.partial_at is None:
            self.partial_at = now
        elif not self.buffer:
            self.partial_at = None
        return messages


@dataclass
class PendingAction:
    message: Message
    command: int
    value: int
    sent_at: float
    last_feedback_at: float
    acked: bool = False
    started: bool = False
    done: bool = False
    failed: bool = False
    error_code: int = 0
    cancel_requested_at: float = None


class Link:
    """Single-flight action transport plus the legacy chassis velocity frames."""
    def __init__(self, send, log=lambda event: None, ack_timeout=0.5,
                 action_timeout=12.0, feedback_timeout=0.5, max_retries=2):
        self.send_bytes, self.log = send, log
        self.ack_timeout, self.action_timeout = ack_timeout, action_timeout
        self.feedback_timeout, self.max_retries = feedback_timeout, max_retries
        self.framer = Framer()
        self.sequence_id = self.action_id = 0
        self.pending = None
        self.events = deque()
        self.last_rx = None
        self.last_feedback = None
        self.error = ""
        self.retries = 0

    def _send(self, raw, now, event):
        if self.send_bytes(raw) != len(raw):
            self.error = "UART_SHORT_WRITE"
            raise OSError(self.error)
        self.log({"event": event, "t": now, "bytes": list(raw)})

    def _send_message(self, message, now, event="tx"):
        self._send(encode(message), now, event)

    def request(self, command, value, now):
        if command == GRIP:
            valid = type(value) is int and value in (0, 1)
        elif command == DRIVE_MM:
            valid = type(value) is int and -2000 <= value <= 2000 and value != 0
        elif command == ROTATE_MDEG:
            valid = type(value) is int and -360000 <= value <= 360000 and value != 0
        else:
            valid = False
        if not valid:
            raise ValueError("UNSUPPORTED_DISCRETE_ACTION")
        if self.pending:
            pending = self.pending
            if (pending.command, pending.value) != (command, value):
                raise RuntimeError("ACTION_PENDING")
            self._send_message(pending.message, now, "tx_retry")
            return pending
        self.sequence_id = (self.sequence_id + 1) & 0xFFFF or 1
        self.action_id = (self.action_id + 1) & 0xFFFF or 1
        payload = bytes((command,)) + struct.pack("<i", value)
        message = Message(ACTION_CMD, self.sequence_id, self.action_id, payload)
        self.pending = PendingAction(message, command, value, now, now)
        self.retries = 0
        self._send_message(message, now)
        return self.pending

    def consume(self):
        if self.pending and self.pending.done:
            self.pending = None
            return True
        return False

    def _matching(self, message):
        pending = self.pending
        return bool(pending and message.sequence_id == pending.message.sequence_id
                    and message.action_id == pending.message.action_id)

    def receive(self, message, now):
        self.last_rx = message
        self.log({"event": "rx", "t": now, "msg_type": message.msg_type,
                  "sequence_id": message.sequence_id, "action_id": message.action_id,
                  "payload": list(message.payload)})
        if message.msg_type == LEGACY_STATUS:
            self.events.append(("LEGACY_STATUS", {
                "flags": message.payload[0], "start_zone": message.payload[1],
            }))
            return
        if message.msg_type == STATUS:
            if (message.action_id != 0 or len(message.payload) != STATUS_STRUCT.size):
                self.error = "MALFORMED_STATUS"
                return
            flags, team, zone, match_state, active_action_id = STATUS_STRUCT.unpack(message.payload)
            if (flags & ~STATUS_FLAGS_MASK or team not in (0, 1, TEAM_UNKNOWN)
                    or zone not in (ZONE_UNKNOWN, 1, 2, 3, 4) or match_state not in (0, 1)):
                self.error = "INVALID_STATUS_FIELDS"
                return
            control = 2 if flags & STATUS_RC_ACTIVE else 1 if flags & STATUS_HOST_ACTIVE else 0
            status = {
                "flags": flags, "team": team, "start_zone": zone,
                "match_started": bool(match_state), "active_action_id": active_action_id,
                "control": control,
            }
            self.events.append(("STATUS", status))
            self.last_feedback = now
            if self.pending:
                self.pending.last_feedback_at = now
            return
        if message.msg_type not in (ACTION_ACK, ACTION_STARTED, ACTION_DONE,
                                    ACTION_FAILED, ACTION_CANCEL_ACK):
            self.framer.errors += 1
            return
        if not self._matching(message):
            self.log({"event": "stale_action_feedback", "t": now,
                      "sequence_id": message.sequence_id, "action_id": message.action_id})
            return
        pending = self.pending
        self.last_feedback = now
        pending.last_feedback_at = now
        if message.msg_type == ACTION_ACK:
            if len(message.payload) != 3 or message.payload[0] not in (0, 1):
                self.error = "MALFORMED_ACTION_ACK"
                return
            accepted, pending.error_code = message.payload[0], struct.unpack("<H", message.payload[1:])[0]
            if not accepted:
                pending.failed = True
                self.error = "ACTION_REJECTED_%d" % pending.error_code
            else:
                pending.acked = True
        elif message.msg_type == ACTION_STARTED:
            if not pending.acked or message.payload:
                self.error = "INVALID_ACTION_STARTED"
            else:
                pending.started = True
        elif message.msg_type == ACTION_DONE:
            if not pending.acked or message.payload:
                self.error = "INVALID_ACTION_DONE"
            else:
                pending.done = True
        elif message.msg_type == ACTION_CANCEL_ACK:
            if len(message.payload) != 3 or message.payload[0] not in (0, 1):
                self.error = "MALFORMED_ACTION_CANCEL_ACK"
            elif message.payload[0]:
                pending.failed = True
                pending.error_code = struct.unpack("<H", message.payload[1:])[0] or 6
                self.error = "ACTION_CANCELLED"
            else:
                code = struct.unpack("<H", message.payload[1:])[0]
                self.error = "ACTION_CANCEL_REJECTED_%d" % code
        else:
            if len(message.payload) != 2:
                self.error = "MALFORMED_ACTION_FAILED"
                return
            pending.failed = True
            pending.error_code = struct.unpack("<H", message.payload)[0]
            self.error = "ACTION_FAILED_%s" % ERROR_NAMES.get(
                pending.error_code, str(pending.error_code))

    def poll(self, data, now):
        for message in self.framer.feed(data, now):
            self.receive(message, now)
        pending = self.pending
        if pending is None or pending.done or pending.failed or self.error:
            return
        if pending.cancel_requested_at is not None:
            if now - pending.cancel_requested_at > self.feedback_timeout:
                self.error = "ACTION_CANCEL_TIMEOUT"
            return
        elapsed = now - pending.sent_at
        if not pending.acked and elapsed >= self.ack_timeout:
            if self.retries >= self.max_retries:
                self.error = "ACTION_ACK_TIMEOUT"
            else:
                self.retries += 1
                self._send_message(pending.message, now, "tx_retry")
                pending.sent_at = now
            return
        if pending.acked and elapsed >= self.action_timeout:
            self.error = "ACTION_TIMEOUT"
        elif now - pending.last_feedback_at > self.feedback_timeout:
            self.error = "FEEDBACK_LOST"

    def send_chassis(self, vx_mm_s, vy_mm_s, wz_mrad_s, now):
        self._send(encode_velocity(vx_mm_s, vy_mm_s, wz_mrad_s), now, "chassis_tx")

    def send_stop(self, now):
        self._send(encode_stop(), now, "stop_tx")

    def cancel_pending(self, now):
        pending = self.pending
        if pending is None or pending.done or pending.failed or pending.cancel_requested_at is not None:
            return False
        self._send_message(Message(ACTION_CANCEL, pending.message.sequence_id,
                                  pending.message.action_id, b""), now, "action_cancel")
        pending.cancel_requested_at = now
        pending.last_feedback_at = now
        return True
