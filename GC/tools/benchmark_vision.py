"""Offline timing of the real MaterialVision image callback, without ROS or a camera.

Only ROS imports/construction are replaced. Image processing and JSON encoding run
from the actual source. Baselines load BOTH vision_node.py and docking_vision.py
from the requested local Git revision. Results are host CPU measurements, not
AX650 capture FPS, ROS transport latency, or real-scene accuracy certification.
"""
import argparse
import ast
import json
import math
import os
from pathlib import Path
import platform
import shutil
import statistics
import subprocess
import sys
import time
from types import SimpleNamespace

import cv2
import numpy as np
import yaml


GC_ROOT = Path(__file__).resolve().parents[1]
NODE_RELATIVE = Path("ros2_ws/src/gc_robot_control/gc_robot_control/vision_node.py")
DOCKING_RELATIVE = Path("ros2_ws/src/gc_rescue/gc_rescue/docking_vision.py")
PERCEPTION_MODES = ("materials", "docking", "verify_first_green", "idle")
CORE_SOURCE = GC_ROOT / "ros2_ws/src/gc_rescue"
if str(CORE_SOURCE) not in sys.path:
    sys.path.insert(0, str(CORE_SOURCE))
from gc_rescue.image_processing import brightness_lut
from gc_rescue.perception import perception_mode_for_phase


class _Message:
    def __init__(self):
        self.data = ""


class _Sink:
    """Keep one JSON string; decode only outside the timed callback."""
    def __init__(self):
        self.last_json = None

    def publish(self, message):
        self.last_json = message.data

    @property
    def last(self):
        return json.loads(self.last_json) if self.last_json is not None else None


class _Logger:
    def error(self, message):
        pass

    warning = warn = info = debug = error


class _Clock:
    def now(self):
        return SimpleNamespace(nanoseconds=time.time_ns())


class _Node:
    def get_logger(self):
        return _Logger()

    def get_clock(self):
        return _Clock()

    @property
    def last_output(self):
        return self.observation_pub.last

    @property
    def _last_output(self):
        return self.last_output


def load_detector(node_source, docking_source, config_path, mode="materials"):
    """Load genuine callback methods with small ROS stubs; never construct a node.

    This public helper is also used by offline correctness tests. The returned
    instance exposes .last_output and .observation_pub.last as decoded dictionaries.
    A zero image timestamp avoids pretending there was real capture/ROS transport.
    Explicit mode bypasses ROS state subscriptions. Legacy baseline code ignores
    the attribute and continues to execute its original full per-frame pipeline.
    """
    if mode not in PERCEPTION_MODES:
        raise ValueError("Unknown offline perception mode: " + str(mode))
    docking_namespace = {"__name__": "offline_docking"}
    exec(compile(docking_source, "<docking_vision>", "exec"), docking_namespace)
    tree = ast.parse(node_source, filename="<vision_node>")
    kept = []
    for item in tree.body:
        if isinstance(item, (ast.Assign, ast.AnnAssign)):
            kept.append(item)
        elif isinstance(item, ast.FunctionDef) and item.name != "main":
            kept.append(item)
        elif isinstance(item, ast.ClassDef) and item.name == "MaterialVision":
            kept.append(item)
    namespace = {
        "__name__": "offline_material_vision", "Node": _Node,
        "String": _Message, "Bool": _Message, "Image": SimpleNamespace,
        "json": json, "math": math, "time": time, "Path": Path,
        "cv2": cv2, "np": np, "yaml": yaml,
        "detect_docking": docking_namespace["detect_docking"],
        "brightness_lut": brightness_lut,
        "mode_for_phase": perception_mode_for_phase,
    }
    executable = ast.Module(body=kept, type_ignores=[])
    exec(compile(executable, "<vision_node>", "exec"), namespace)
    detector_class = namespace["MaterialVision"]
    detector = detector_class.__new__(detector_class)
    detector.config, detector.thresholds = {}, {}
    detector.config_error, detector.frame_id = "", 0
    detector._perception_mode = mode
    detector.observation_pub, detector.ready_pub = _Sink(), _Sink()
    detector._load_config(str(config_path))
    if detector.config_error:
        raise ValueError("Vision configuration failed: " + detector.config_error)
    return detector


def image_message(rgb, encoding="rgb8"):
    """Create an image-shaped object; payload assembly stays outside timing."""
    pixels = np.ascontiguousarray(rgb)
    height, width = pixels.shape[:2]
    return SimpleNamespace(
        width=width, height=height, step=width * 3, encoding=encoding,
        data=pixels.tobytes(),
        header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)))


def _hsv_color(config, name):
    item = config["thresholds"][name]
    return tuple(int((lo + hi) // 2) for lo, hi in zip(item["lower"], item["upper"]))


def synthetic_scenes(config, seed=650):
    """Fixed-size/seed stress cases, using the configured colors without edits."""
    width, height = config["camera"]["image_size"]
    if width < 320 or height < 240:
        raise ValueError("Synthetic scene requires at least 320x240 pixels")
    sx, sy = width / 1440, height / 1080

    def point(x, y):
        return round(x * sx), round(y * sy)

    # White V=255 is outside every current threshold. Black backgrounds would
    # silently create an unintended full-frame core/black mask.
    blank = np.zeros((height, width, 3), np.uint8)
    blank[:, :, 2] = 255
    for label, bounds in [
            ("ordinary", (60, 60, 150, 160)),
            ("injured", (420, 70, 520, 160)),
            ("danger", (1070, 70, 1170, 160))]:
        cv2.rectangle(blank, point(*bounds[:2]), point(*bounds[2:]),
                      _hsv_color(config, label), -1)
    triangle = np.asarray([point(250, 70), point(190, 180), point(310, 180)], np.int32)
    cv2.fillPoly(blank, [triangle], _hsv_color(config, "core"))
    scenes = [("white_no_purple", blank.copy(),
               "No purple border: no docking divider expected.")]
    normal = blank.copy()
    cv2.rectangle(normal, point(180, 300), point(1260, 840),
                  _hsv_color(config, "purple"), max(2, round(12 * sx)))
    cv2.line(normal, point(720, 312), point(720, 828),
             _hsv_color(config, "core"), max(1, round(5 * sx)))
    scenes.append(("normal_border_divider", normal,
                   "Purple border and a narrow centered divider: both half midpoints expected."))
    x0, y0 = point(193, 313)
    x1, y1 = point(1247, 827)
    broad = normal.copy()
    broad[y0:y1, x0:x1] = _hsv_color(config, "core")
    scenes.append(("broad_black", broad,
                   "Broad black fill must not be accepted as a thin divider."))
    rng = np.random.default_rng(seed)
    for density in (.2, .8):
        noisy = normal.copy()
        region = noisy[y0:y1, x0:x1]
        region[:] = (0, 0, 255)
        region[rng.random(region.shape[:2]) < density] = _hsv_color(config, "core")
        scenes.append(("noisy_black_%d" % round(density * 100), noisy,
                       "Stress-only random black pixels; compare geometry, not FPS alone."))
    # Scene colors describe the pixels consumed by HSV detection. Invert the
    # configured monotonic lookup to synthesize darker camera inputs. This
    # keeps dense-black stress cases dense after the requested brightening;
    # simply applying new gamma to old synthetic colors can remove black from
    # its threshold and falsely make the hotspot disappear.
    lut = np.asarray(brightness_lut(config.get("image_processing")), dtype=np.int16)
    inverse = np.abs(lut[:, None] - np.arange(256)[None, :]).argmin(axis=0).astype(np.uint8)
    return [(name, inverse[cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)], note)
            for name, hsv, note in scenes]


def _git_sources(revision):
    root = GC_ROOT.parent
    sources = []
    for relative in (NODE_RELATIVE, DOCKING_RELATIVE):
        reference = revision + ":GC/" + relative.as_posix()
        command = ["git", "-C", str(root), "show", reference]
        # RTK is used when available, but this standalone tool also runs on the
        # AX650 where RTK is not required to benchmark a local Git revision.
        if shutil.which("rtk"):
            command = ["rtk", "proxy"] + command
        completed = subprocess.run(command, capture_output=True, check=False)
        if completed.returncode:
            raise ValueError("Cannot load local baseline %s: %s" %
                             (reference, completed.stderr.decode("utf-8", errors="replace")))
        sources.append(completed.stdout.decode("utf-8-sig"))
    return sources


def _stats(values):
    return {"p50_ms": float(np.percentile(values, 50)),
            "p95_ms": float(np.percentile(values, 95)),
            "mean_ms": statistics.fmean(values), "max_ms": max(values),
            "callback_fps_from_p50": 1000 / float(np.percentile(values, 50))}


def _run(detector, message, warmup, iterations):
    for _ in range(warmup):
        detector._image(message)
    elapsed, stages = [], {}
    for _ in range(iterations):
        started = time.perf_counter_ns()
        detector._image(message)
        elapsed.append((time.perf_counter_ns() - started) / 1e6)
        # JSON inspection happens after timing. The callback's own JSON encode
        # remains inside timing, while no real ROS serialization is performed.
        for key, value in detector.last_output.get("timing_ms", {}).items():
            if isinstance(value, (int, float)):
                stages.setdefault(key, []).append(value)
    output = detector.last_output
    if output.get("quality") != "OK":
        raise RuntimeError("Image callback rejected benchmark frame: " + str(output))
    return {**_stats(elapsed), "iterations": iterations,
            "stage_p50_ms": {key: float(np.median(value)) for key, value in stages.items()},
            "output": {key: output.get(key) for key in (
                "quality", "roi_visible", "camera_size", "perception_mode", "detections", "obstacles",
                "purple_regions", "docking")}}


def _compare(before, after, mode):
    old, new = before["output"], after["output"]
    changed = [key for key in old if old[key] != new[key]]
    deltas = {}
    for key in ("left_midpoint", "right_midpoint"):
        a, b = (old.get("docking") or {}).get(key), (new.get("docking") or {}).get(key)
        deltas[key] = math.dist(a, b) if a is not None and b is not None else None
    expected_inactive = {
        "materials": ["purple_regions", "docking"],
        "docking": ["detections", "obstacles", "purple_regions"],
        "verify_first_green": ["obstacles", "docking"],
        "idle": ["detections", "obstacles", "purple_regions", "docking"],
    }[mode]
    active_labels = {"materials": {"ordinary", "core", "injured", "danger"},
                     "verify_first_green": {"ordinary"}, "docking": set(), "idle": set()}[mode]
    return {"speedup_p50": before["p50_ms"] / after["p50_ms"],
            "changed_output_fields": changed,
            "intentional_inactive_output_fields": expected_inactive,
            "comparison_note": "Baseline computes every detector on the same brightness-corrected pixels; "
            "its lookup is outside baseline timing. Current timing includes its lookup and requested mode only.",
            "material_and_obstacle_outputs_equal": all(old[k] == new[k] for k in (
                "detections", "obstacles")),
            "active_material_detections_equal":
            [d for d in old["detections"] if d["label"] in active_labels] ==
            [d for d in new["detections"] if d["label"] in active_labels],
            "purple_regions_equal": old["purple_regions"] == new["purple_regions"],
            "midpoint_delta_px_when_both_present": deltas,
            "divider_presence_changed": ((old.get("docking") or {}).get("divider") is None)
            != ((new.get("docking") or {}).get("divider") is None)}


def main(args=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=GC_ROOT / "config/vision.yaml")
    parser.add_argument("--iterations", type=int, default=30,
                        help="Timed callbacks per case (default: 30)")
    parser.add_argument("--warmup", type=int, default=5,
                        help="Untimed warmup callbacks per case (default: 5)")
    parser.add_argument("--threads", type=int, default=1,
                        help="OpenCV CPU threads; 1 gives a reproducible serial baseline")
    parser.add_argument("--seed", type=int, default=650)
    parser.add_argument("--mode", choices=(*PERCEPTION_MODES, "all"), default="all",
                        help="Current state-selected detection mode; old baseline still computes all detectors")
    parser.add_argument("--image", type=Path,
                        help="Additional real image; never substitutes for live-camera testing")
    parser.add_argument("--baseline-ref", help="Local Git revision, e.g. 3403fca; no network fetch")
    parser.add_argument("--output", type=Path, help="Save JSON report; parent directory is created")
    parsed = parser.parse_args(args)
    if parsed.iterations < 1 or parsed.warmup < 0 or parsed.threads < 1:
        parser.error("iterations/threads must be positive and warmup must be nonnegative")
    cv2.setNumThreads(parsed.threads)
    config = yaml.safe_load(parsed.config.read_text(encoding="utf-8-sig"))
    scenes = synthetic_scenes(config, parsed.seed)
    if parsed.image:
        bgr = cv2.imdecode(np.fromfile(str(parsed.image), dtype=np.uint8), cv2.IMREAD_COLOR)
        if bgr is None:
            parser.error("Cannot read --image")
        scenes.append(("input_image", cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB),
                       "Offline user image; no ground-truth accuracy is inferred."))
    current_sources = [(GC_ROOT / relative).read_text(encoding="utf-8-sig")
                       for relative in (NODE_RELATIVE, DOCKING_RELATIVE)]
    modes = PERCEPTION_MODES if parsed.mode == "all" else (parsed.mode,)
    detectors = {mode: load_detector(*current_sources, parsed.config, mode=mode)
                 for mode in modes}
    baseline = None
    if parsed.baseline_ref:
        baseline = load_detector(*_git_sources(parsed.baseline_ref), parsed.config)
        if "_brightness_lut" in baseline.__dict__:
            parser.error("--baseline-ref must be a revision before brightness preprocessing was added")
    report = {
        "measurement": "Real callback CPU time including JSON encoding; no ROS transport or camera.",
        "warning": "Host/synthetic results are not AX650 capture FPS or real-scene accuracy validation.",
        "environment": {"platform": platform.platform(), "machine": platform.machine(),
                        "processor": platform.processor(), "logical_cpus": os.cpu_count(),
                        "python": platform.python_version(), "opencv": cv2.__version__,
                        "numpy": np.__version__, "opencv_threads": cv2.getNumThreads()},
        "baseline_ref": parsed.baseline_ref, "seed": parsed.seed, "requested_mode": parsed.mode,
        "baseline_mode_note": "Pre-state-selection revisions ignore --mode and compute their full pipeline.",
        "baseline_input_note": "baseline_raw receives raw synthetic camera pixels. baseline receives the "
        "same corrected pixels as current HSV, but correction is outside its timed callback. Current includes "
        "correction. Compare active output fields using baseline, not baseline_raw.",
        "synthetic_scene_space": "Geometry/colors constructed in processed space, nearest inverse of the "
        "configured lookup generates raw camera pixels. No real-scene color calibration is inferred.",
        "scene_truth_note": "Divider expectations describe scene geometry; inactive detector modes intentionally omit it.",
        "config": str(parsed.config), "configured_exposure_us": config["camera"]["exposure_us"],
        "image_processing": config.get("image_processing", {}),
        "cases": {},
    }
    for name, rgb, note in scenes:
        message = image_message(rgb)
        case = {"size": [message.width, message.height], "note": note}
        if baseline is not None:
            cv2.setRNGSeed(parsed.seed)
            case["baseline_raw"] = _run(baseline, message, parsed.warmup, parsed.iterations)
            lut = np.asarray(brightness_lut(config.get("image_processing")), dtype=np.uint8)
            corrected_message = image_message(cv2.LUT(rgb, lut))
            cv2.setRNGSeed(parsed.seed)
            case["baseline"] = _run(baseline, corrected_message, parsed.warmup, parsed.iterations)
        case["modes"] = {}
        for mode, detector in detectors.items():
            cv2.setRNGSeed(parsed.seed)
            mode_case = {"current": _run(detector, message, parsed.warmup, parsed.iterations)}
            if baseline is not None:
                mode_case["comparison"] = _compare(case["baseline"], mode_case["current"], mode)
            case["modes"][mode] = mode_case
        report["cases"][name] = case
    serialized = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    if parsed.output:
        parsed.output.parent.mkdir(parents=True, exist_ok=True)
        parsed.output.write_text(serialized, encoding="utf-8")
    print(serialized, end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
