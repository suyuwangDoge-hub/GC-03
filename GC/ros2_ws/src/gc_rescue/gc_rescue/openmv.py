"""OpenMV framed protocol, request matching, and multi-frame verification."""
from collections import deque
from dataclasses import dataclass
import json
import math
import struct

from .protocol import VERSION, crc16

MAGIC = b"\xa5\x5a"
REQUEST, RESULT = 0x31, 0x32
HEADER = struct.Struct("<BBHH")  # version, type, sequence, payload length
CLASSES = {"ordinary", "core", "injured", "danger"}


def encode(kind, sequence, payload):
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=True).encode("ascii")
    if (len(body) > 1024 or type(sequence) is not int or not 0 <= sequence <= 65535
            or type(kind) is not int or not 0 <= kind <= 255):
        raise ValueError("OPENMV_FRAME_RANGE")
    raw = HEADER.pack(VERSION, kind, sequence, len(body)) + body
    return MAGIC + raw + struct.pack("<H", crc16(raw))


class Decoder:
    def __init__(self, max_buffer=4096, partial_timeout=0.1):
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
        frames = []
        while self.buffer:
            start = self.buffer.find(MAGIC)
            if start < 0:
                self.buffer[:] = self.buffer[-1:] if self.buffer[-1] == MAGIC[0] else b""
                break
            if start:
                del self.buffer[:start]
            if len(self.buffer) < 2 + HEADER.size:
                break
            version, kind, seq, length = HEADER.unpack(self.buffer[2:2 + HEADER.size])
            if version != VERSION or length > 1024:
                del self.buffer[0]
                self.errors += 1
                continue
            total = 2 + HEADER.size + length + 2
            if len(self.buffer) < total:
                break
            raw = bytes(self.buffer[2:total - 2])
            if crc16(raw) != struct.unpack("<H", self.buffer[total - 2:total])[0]:
                del self.buffer[0]
                self.errors += 1
                continue
            try:
                payload = json.loads(bytes(self.buffer[2 + HEADER.size:total - 2]).decode("ascii"))
            except (UnicodeError, ValueError):
                del self.buffer[:total]
                self.errors += 1
                continue
            frames.append((kind, seq, payload))
            del self.buffer[:total]
        if self.buffer and self.partial_at is None:
            self.partial_at = now
        elif not self.buffer:
            self.partial_at = None
        return frames


@dataclass(frozen=True)
class Verification:
    task_id: int
    status: str
    reason: str
    counts: dict
    count: int
    confidence: float
    frame_seq: int
    received_at: float
    stable_frames: int = 0
    purpose: str = "PICK"
    destination: str = "NONE"
    target_id: int = 0
    placement_confirmed: bool = False
    inside_own_zone: bool = False
    on_barrier: bool = False


class Verifier:
    def __init__(self, send, log=lambda event: None, stable_frames=3,
                 max_age=0.5, min_confidence=0.7):
        self.send, self.log = send, log
        self.stable_frames, self.max_age = stable_frames, max_age
        self.min_confidence = min_confidence
        if (type(stable_frames) is not int or stable_frames < 1
                or not math.isfinite(max_age) or max_age <= 0
                or not math.isfinite(min_confidence) or not 0 <= min_confidence <= 1):
            raise ValueError("OPENMV_VERIFIER_CONFIG")
        self.decoder = Decoder()
        self.requested = None
        self.request_seq = 0
        self.last_transport_seq = None
        self.last_frame_seq = None
        self.last_capture_ms = None
        self.candidate, self.streak = None, 0
        self.current = None
        self.errors = 0

    def request(self, task_id, mode, allowed_classes, min_count, max_count, now, *,
                purpose="PICK", destination="NONE", target_id=0, expected_class=""):
        if type(task_id) is not int or task_id < 1 or mode not in ("A", "B", "C"):
            raise ValueError("VERIFY_REQUEST")
        allowed = sorted(set(allowed_classes))
        if not allowed or set(allowed) - CLASSES or not (0 <= min_count <= max_count <= 3):
            raise ValueError("VERIFY_RULES")
        if purpose not in ("PICK", "PLACEMENT"):
            raise ValueError("VERIFY_PURPOSE")
        if purpose == "PLACEMENT" and (
                destination not in ("MATERIALS", "CASUALTY")
                or type(target_id) is not int or target_id < 0
                or expected_class not in CLASSES):
            raise ValueError("PLACEMENT_VERIFY_REQUEST")
        if purpose == "PICK" and (destination != "NONE" or target_id != 0 or expected_class):
            raise ValueError("PICK_VERIFY_REQUEST")
        body = {"type": "VERIFY_REQUEST", "task_id": task_id, "mode": mode,
                "allowed_classes": allowed, "min_count": min_count, "max_count": max_count,
                "purpose": purpose, "destination": destination,
                "target_id": target_id, "expected_class": expected_class}
        self.request_seq = (self.request_seq + 1) & 0xFFFF
        wire = encode(REQUEST, self.request_seq, body)
        if self.send(wire) != len(wire):
            raise OSError("OPENMV_SHORT_WRITE")
        self.requested = body
        self.last_transport_seq = self.last_frame_seq = self.last_capture_ms = None
        self.candidate, self.streak, self.current = None, 0, None
        self.log({"event": "openmv_request", "t": now, **body})

    def feed(self, data, now):
        for kind, transport_seq, payload in self.decoder.feed(data, now):
            if kind != RESULT or not isinstance(payload, dict) or payload.get("type") != "VERIFY_RESULT":
                self.decoder.errors += 1
                continue
            if self.requested is None or payload.get("task_id") != self.requested["task_id"]:
                self.decoder.errors += 1
                continue
            frame_seq, capture_ms = payload.get("frame_seq"), payload.get("capture_time_ms")
            if type(frame_seq) is not int or frame_seq < 0 or type(capture_ms) is not int or capture_ms < 0:
                self.decoder.errors += 1
                continue
            if self.last_transport_seq is not None and not newer_u16(transport_seq, self.last_transport_seq):
                self.decoder.errors += 1
                continue
            if self.last_frame_seq is not None and not newer_u16(frame_seq & 0xFFFF, self.last_frame_seq & 0xFFFF):
                self.decoder.errors += 1
                continue
            if self.last_capture_ms is not None and capture_ms < self.last_capture_ms:
                self.decoder.errors += 1
                continue
            self.last_transport_seq, self.last_frame_seq, self.last_capture_ms = transport_seq, frame_seq, capture_ms
            result = self._validate(payload, now)
            key = (result.status, tuple(sorted(result.counts.items())), result.count,
                   round(result.confidence, 3), result.reason, result.purpose,
                   result.destination, result.target_id, result.placement_confirmed,
                   result.inside_own_zone, result.on_barrier)
            if result.status == "UNKNOWN":
                self.candidate, self.streak = None, 0
            elif key == self.candidate:
                self.streak += 1
            else:
                self.candidate, self.streak = key, 1
            self.current = Verification(**{**result.__dict__, "stable_frames": self.streak})
            self.log({"event": "openmv_result", "t": now, **self.current.__dict__})

    def _validate(self, payload, now):
        task_id, seq = payload["task_id"], payload["frame_seq"]
        if type(task_id) is not int or type(seq) is not int:
            return Verification(0, "UNKNOWN", "MALFORMED_TASK_OR_SEQUENCE", {}, 0, 0.0, -1, now)
        if self.requested["purpose"] == "PLACEMENT":
            return self._validate_placement(payload, now, task_id, seq)
        counts = payload.get("class_counts")
        confidences = payload.get("class_confidence")
        if (not isinstance(counts, dict) or set(counts) - CLASSES
                or any(type(v) is not int or v < 0 or v > 3 for v in counts.values())
                or not isinstance(confidences, dict) or set(confidences) - CLASSES
                or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in confidences.values())):
            return Verification(task_id, "UNKNOWN", "MALFORMED_COUNTS", {}, 0, 0.0, seq, now)
        norm = {name: counts.get(name, 0) for name in sorted(CLASSES)}
        total = sum(norm.values())
        confidence = min((float(confidences.get(k, 0)) for k, n in norm.items() if n), default=0.0)
        if payload.get("quality") != "OK" or total == 0 or confidence < self.min_confidence:
            status, reason = ("EMPTY", "NO_OBJECT") if total == 0 and payload.get("quality") == "OK" else ("UNKNOWN", "LOW_QUALITY_OR_CONFIDENCE")
        elif norm["danger"]:
            status, reason = "DANGER", "DANGER_CLASS"
        else:
            found = {k for k, n in norm.items() if n}
            allowed = set(self.requested["allowed_classes"])
            if found - allowed:
                status, reason = "WRONG_CLASS", "CLASS_NOT_ALLOWED"
            elif total > self.requested["max_count"]:
                status, reason = "OVER_COUNT", "MAX_COUNT_EXCEEDED"
            elif total < self.requested["min_count"]:
                status, reason = "EMPTY", "BELOW_MIN_COUNT"
            else:
                status, reason = "OK", "MATCH"
        return Verification(task_id, status, reason, norm, total, confidence, seq, now,
                            purpose="PICK")

    def _validate_placement(self, payload, now, task_id, seq):
        requested = self.requested
        destination = payload.get("destination")
        target_id = payload.get("target_id")
        confidence = payload.get("placement_confidence")
        confirmed = payload.get("placement_confirmed")
        inside = payload.get("inside_own_zone")
        barrier = payload.get("on_barrier")
        if (payload.get("purpose") != "PLACEMENT"
                or destination != requested["destination"]
                or type(target_id) is not int or target_id != requested["target_id"]
                or type(confirmed) is not bool or type(inside) is not bool
                or type(barrier) is not bool or type(confidence) not in (int, float)
                or not math.isfinite(confidence) or not 0 <= confidence <= 1):
            return Verification(task_id, "UNKNOWN", "PLACEMENT_RESULT_INVALID", {}, 0,
                                0.0, seq, now, purpose="PLACEMENT",
                                destination=requested["destination"],
                                target_id=requested["target_id"])
        if payload.get("quality") != "OK" or confidence < self.min_confidence:
            status, reason = "UNKNOWN", "PLACEMENT_QUALITY_LOW"
        elif confirmed and inside and not barrier:
            status, reason = "OK", "PLACEMENT_CONFIRMED"
        else:
            status, reason = "PLACEMENT_FAILED", "PLACEMENT_OUTSIDE_OR_ON_BARRIER"
        return Verification(task_id, status, reason, {}, 0, float(confidence), seq, now,
                            purpose="PLACEMENT", destination=destination,
                            target_id=target_id, placement_confirmed=confirmed,
                            inside_own_zone=inside, on_barrier=barrier)

    def snapshot(self, now):
        if (self.current is None or now < self.current.received_at
                or now - self.current.received_at > self.max_age):
            requested = self.requested or {}
            return Verification(self.requested["task_id"] if self.requested else 0,
                                "UNKNOWN", "DISCONNECTED_OR_STALE", {}, 0, 0.0, -1, now, 0,
                                purpose=requested.get("purpose", "PICK"),
                                destination=requested.get("destination", "NONE"),
                                target_id=requested.get("target_id", 0))
        if self.current.status in ("OK", "PLACEMENT_FAILED") and self.streak < self.stable_frames:
            return Verification(**{**self.current.__dict__, "status": "UNKNOWN",
                                   "reason": "WAITING_STABLE_FRAMES"})
        return self.current


def newer_u16(value, previous):
    delta = (value - previous) & 0xFFFF
    return 0 < delta < 0x8000
