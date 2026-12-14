"""Camera observations, tracking, and competition target selection."""
from collections import Counter
from dataclasses import dataclass, field
import math

from .perception import PERCEPTION_MODES

MATERIALS = ("ordinary", "core", "injured", "danger")


def finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def center(box):
    return box[0] + box[2] / 2, box[1] + box[3] / 2


def contains(rect, point):
    x, y, w, h = rect
    return x <= point[0] <= x + w and y <= point[1] <= y + h


def valid_box(box, size):
    return (isinstance(box, (tuple, list)) and len(box) == 4 and all(finite(v) for v in box)
            and box[0] >= 0 and box[1] >= 0 and box[2] > 0 and box[3] > 0
            and box[0] + box[2] <= size[0] and box[1] + box[3] <= size[1])


@dataclass
class Detection:
    label: str
    bbox: tuple
    score: float
    tid: int = None
    hits: int = 0
    confirmed: bool = False
    ambiguous: bool = False

    @property
    def point(self):
        return center(self.bbox)


@dataclass
class Frame:
    frame_id: int
    at: float
    detections: list = field(default_factory=list)
    obstacles: list = field(default_factory=list)
    roi_visible: bool = True
    quality: str = "OK"
    width: int = 0
    height: int = 0
    purple_regions: list = field(default_factory=list)
    docking: dict = field(default_factory=dict)
    perception_mode: str = None

    @classmethod
    def from_dict(cls, raw, camera_size):
        if not isinstance(raw, dict) or any(k in raw for k in ("success", "delivered", "valid_combo")):
            raise ValueError("RAW_OBSERVATIONS_ONLY")
        if (not isinstance(camera_size, (tuple, list)) or len(camera_size) != 2
                or any(type(v) is not int or v <= 0 for v in camera_size)):
            raise ValueError("CAMERA_SIZE")
        if type(raw.get("frame_id")) is not int or raw["frame_id"] < 0 or not finite(raw.get("at")):
            raise ValueError("FRAME_ID_OR_TIME")
        if type(raw.get("quality", "OK")) is not str or raw.get("quality", "OK") not in ("OK", "DEGRADED", "INVALID"):
            raise ValueError("FRAME_QUALITY")
        if type(raw.get("roi_visible", True)) is not bool:
            raise ValueError("ROI_VISIBILITY")
        mode = raw.get("perception_mode")
        if mode is not None and mode not in PERCEPTION_MODES:
            raise ValueError("PERCEPTION_MODE")
        for key, limit in (("detections", 128), ("obstacles", 128),
                           ("purple_regions", 32)):
            if not isinstance(raw.get(key, []), list) or len(raw.get(key, [])) > limit:
                raise ValueError("INVALID_" + key.upper())
        detections = []
        for item in raw.get("detections", []):
            if (not isinstance(item, dict) or item.get("label") not in MATERIALS
                    or not valid_box(item.get("bbox"), camera_size)
                    or not finite(item.get("score")) or not 0 <= item["score"] <= 1):
                raise ValueError("DETECTION")
            detections.append(Detection(item["label"], tuple(item["bbox"]), float(item["score"])))
        obstacles = [tuple(b) for b in raw.get("obstacles", [])]
        if len(obstacles) > 128 or not all(valid_box(b, camera_size) for b in obstacles):
            raise ValueError("OBSTACLE")
        purple_regions = [tuple(b) for b in raw.get("purple_regions", [])]
        if not all(valid_box(b, camera_size) for b in purple_regions):
            raise ValueError("PURPLE_REGION")
        docking = raw.get("docking", {})
        if (not isinstance(docking, dict) or set(docking)-{
                "left_midpoint", "right_midpoint", "purple_edges", "divider"}):
            raise ValueError("DOCKING_OBSERVATION")
        docking = dict(docking)
        def image_point(point):
            return (isinstance(point, (list, tuple)) and len(point) == 2
                    and all(finite(v) for v in point)
                    and 0 <= point[0] < camera_size[0] and 0 <= point[1] < camera_size[1])
        def image_line(line):
            return (isinstance(line, (list, tuple)) and len(line) == 4
                    and image_point(line[:2]) and image_point(line[2:])
                    and tuple(line[:2]) != tuple(line[2:]))
        for name in ("left_midpoint", "right_midpoint"):
            if docking.get(name) is not None and not image_point(docking[name]):
                raise ValueError("DOCKING_"+name.upper())
        edges = docking.get("purple_edges", [])
        if (not isinstance(edges, list) or len(edges) > 64
                or not all(image_line(edge) for edge in edges)):
            raise ValueError("DOCKING_PURPLE_EDGES")
        if docking.get("divider") is not None and not image_line(docking["divider"]):
            raise ValueError("DOCKING_DIVIDER")
        return cls(raw["frame_id"], float(raw["at"]), detections, obstacles,
                   raw.get("roi_visible", True), raw.get("quality", "OK"),
                   camera_size[0], camera_size[1], purple_regions, docking, mode)


class Tracker:
    def __init__(self, confirm_frames=4, gate_px=55, max_gap_s=0.6,
                 smoothing_alpha=0.45):
        self.confirm_frames, self.gate_px, self.max_gap_s = confirm_frames, gate_px, max_gap_s
        self.smoothing_alpha = min(1.0, max(0.05, float(smoothing_alpha)))
        self.next_id, self.tracks = 1, {}

    def clear(self):
        self.tracks.clear()

    def update(self, frame):
        if not isinstance(frame, Frame):
            raise TypeError("FRAME_REQUIRED")
        self.tracks = {tid: item for tid, item in self.tracks.items()
                       if 0 <= frame.at - item["at"] <= self.max_gap_s}
        # Resolve globally nearest one-to-one pairs; a greedy first match can
        # swap identities when two same-class objects cross in one frame.
        pairs = []
        for index, det in enumerate(frame.detections):
            for tid, old in self.tracks.items():
                if old["label"] == det.label:
                    distance = math.dist(det.point, old["point"])
                    if distance <= self.gate_px:
                        pairs.append((distance, index, tid))
        used_detections, used_tracks = set(), set()
        matches = {}
        for distance, index, tid in sorted(pairs):
            if index not in used_detections and tid not in used_tracks:
                matches[index] = tid
                used_detections.add(index)
                used_tracks.add(tid)
        for index, det in enumerate(frame.detections):
            if index in matches:
                det.tid = matches[index]
                det.hits = self.tracks[det.tid]["hits"] + 1
                old_point = self.tracks[det.tid]["point"]
                current_point = det.point
                alpha = self.smoothing_alpha
                smoothed = (old_point[0] + alpha * (current_point[0] - old_point[0]),
                            old_point[1] + alpha * (current_point[1] - old_point[1]))
                if frame.width:
                    smoothed = (min(max(smoothed[0], det.bbox[2] / 2),
                                    frame.width - det.bbox[2] / 2), smoothed[1])
                if frame.height:
                    smoothed = (smoothed[0], min(max(smoothed[1], det.bbox[3] / 2),
                                                frame.height - det.bbox[3] / 2))
                det.bbox = (smoothed[0] - det.bbox[2] / 2,
                            smoothed[1] - det.bbox[3] / 2,
                            det.bbox[2], det.bbox[3])
                nearby = sorted(math.dist(det.point, old["point"])
                                for old in self.tracks.values()
                                if old["label"] == det.label
                                and math.dist(det.point, old["point"]) <= self.gate_px)
                det.ambiguous = len(nearby) > 1 and nearby[1] - nearby[0] < 10
            else:
                det.tid, det.hits = self.next_id, 1
                self.next_id += 1
            det.confirmed = det.hits >= self.confirm_frames
            self.tracks[det.tid] = {"label": det.label, "point": det.point,
                                    "at": frame.at, "hits": det.hits}


def usable(detection, confidence=0.65):
    return (detection.label in MATERIALS and detection.confirmed and not detection.ambiguous
            and detection.score >= confidence)


def choose_target(frame, *, first_trip_done, active_mode=None, confidence=0.65):
    """Return (mode, target), preserving A, C-priority, then B collection rules."""
    candidates = [d for d in frame.detections if usable(d, confidence) and d.label != "danger"]
    if not first_trip_done:
        mode, allowed = "A", {"ordinary"}
    elif active_mode:
        mode = active_mode
        allowed = {"A": {"ordinary"}, "B": {"ordinary", "core"}, "C": {"injured"}}[mode]
    else:
        injured = [d for d in candidates if d.label == "injured"]
        mode, allowed = ("C", {"injured"}) if injured else ("B", {"ordinary", "core"})
    candidates = [d for d in candidates if d.label in allowed]
    if not candidates:
        return mode, None
    return mode, min(candidates, key=lambda d: (-d.point[1], d.tid))
