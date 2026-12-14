"""HIK color-threshold detector; it publishes observations, never mission decisions."""
import json
import math
import time
from pathlib import Path

import cv2
import numpy as np
import rclpy
import yaml
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from gc_rescue.docking_vision import detect_docking


MATERIAL_LABELS = ("ordinary", "core", "injured", "danger")
COLOR_LABELS = MATERIAL_LABELS + ("purple",)


def valid_roi(roi, width, height):
    return (isinstance(roi, (list, tuple)) and len(roi) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in roi)
            and roi[0] >= 0 and roi[1] >= 0 and roi[2] > 0 and roi[3] > 0
            and roi[0] + roi[2] <= width and roi[1] + roi[3] <= height)


class MaterialVision(Node):
    def __init__(self):
        super().__init__("material_vision")
        # 必填：ROI/HSV 配置文件绝对路径；启动时读取，保存标定后需重启本节点。
        self.declare_parameter("vision_config", "")
        config_path = self.get_parameter("vision_config").value
        self.config = {}
        self.config_error = ""
        self.thresholds = {}
        self.frame_id = 0
        self._load_config(config_path)
        self.observation_pub = self.create_publisher(String, "/gc/vision/observations", 5)
        self.ready_pub = self.create_publisher(Bool, "/gc/vision/ready", 10)
        self.create_subscription(Image, "/hik/image_raw", self._image,
                                 qos_profile_sensor_data)
        self.ready_timer = self.create_timer(0.5, self._publish_ready)

    def _load_config(self, config_path):
        try:
            if not config_path:
                raise ValueError("VISION_CONFIG_PATH_REQUIRED")
            self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            thresholds = self.config.get("thresholds", {})
            for label in COLOR_LABELS:
                item = thresholds.get(label, {})
                lower, upper = item.get("lower"), item.get("upper")
                if (item.get("enabled") is True and isinstance(lower, list)
                        and isinstance(upper, list) and len(lower) == 3 and len(upper) == 3
                        and all(type(v) is int for v in lower + upper)
                        and all(0 <= lo <= hi <= limit
                                for lo, hi, limit in zip(lower, upper, (179, 255, 255)))):
                    self.thresholds[label] = (
                        np.asarray(lower, dtype=np.uint8), np.asarray(upper, dtype=np.uint8))
            missing = sorted(set(COLOR_LABELS) - set(self.thresholds))
            if missing:
                raise ValueError("UNCALIBRATED_THRESHOLDS:" + ",".join(missing))
            self.config_error = ""
        except Exception as exc:
            self.config_error = str(exc)
            self.get_logger().error("HIK vision is not armed: %s" % self.config_error)

    def _publish_ready(self):
        msg = Bool()
        msg.data = not self.config_error
        self.ready_pub.publish(msg)

    def _publish_invalid(self, image, reason):
        raw = {
            "frame_id": self.frame_id,
            "at": time.monotonic(),
            "quality": "INVALID",
            "roi_visible": False,
            "detections": [],
            "obstacles": [],
            "purple_regions": [],
            "error": reason,
        }
        raw["camera_size"] = [int(image.width), int(image.height)]
        msg = String()
        msg.data = json.dumps(raw, ensure_ascii=True, separators=(",", ":"))
        self.observation_pub.publish(msg)

    def _find_regions(self, mask):
        result = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        return result[-2]

    def _triangle(self, contour, area):
        shape_cfg = self.config.get("black_triangle", {})
        perimeter = cv2.arcLength(contour, True)
        if perimeter <= 0:
            return False
        polygon = cv2.approxPolyDP(contour, 0.04 * perimeter, True)
        vertices = len(polygon)
        if not (shape_cfg.get("min_vertices", 3) <= vertices
                <= shape_cfg.get("max_vertices", 3)):
            return False
        hull_area = cv2.contourArea(cv2.convexHull(contour))
        solidity = area / hull_area if hull_area > 0 else 0.0
        return solidity >= float(shape_cfg.get("min_solidity", 0.55))

    def _image(self, image):
        self.frame_id += 1
        if self.config_error:
            self._publish_invalid(image, self.config_error)
            return
        try:
            width, height = int(image.width), int(image.height)
            channels = 3 if image.encoding in ("rgb8", "bgr8") else 0
            if width <= 0 or height <= 0 or not channels:
                raise ValueError("EXPECTED_RGB8_OR_BGR8_IMAGE")
            step = int(image.step)
            raw_image = np.frombuffer(image.data, dtype=np.uint8)
            rows = raw_image[:height * step].reshape(height, step)
            pixels = rows[:, :width * channels].reshape(height, width, channels)
            rgb = pixels if image.encoding == "rgb8" else cv2.cvtColor(
                pixels, cv2.COLOR_BGR2RGB)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)

            detections = []
            purple_regions = []
            docking_masks = {}
            min_areas = self.config.get("minimum_area_px", {})
            for label in COLOR_LABELS:
                lower, upper = self.thresholds[label]
                mask = cv2.inRange(hsv, lower, upper)
                if label in ("core", "purple"):
                    docking_masks[label] = mask
                contours = self._find_regions(mask)
                if label == "purple":
                    if contours:
                        # The outer contour of a purple border encloses its interior.
                        # Keep its largest region; isolated color specks cannot replace it.
                        contour = max(contours, key=cv2.contourArea)
                        x, y, w, h = cv2.boundingRect(contour)
                        if w > 0 and h > 0:
                            purple_regions.append([int(x), int(y), int(w), int(h)])
                    continue

                minimum = float(min_areas.get(label, 80))
                for contour in contours:
                    area = float(cv2.contourArea(contour))
                    if area < minimum:
                        continue
                    if label == "core" and not self._triangle(contour, area):
                        continue
                    x, y, w, h = cv2.boundingRect(contour)
                    if w <= 0 or h <= 0:
                        continue
                    score = min(0.99, 0.78 + 0.2 * min(1.0, area / max(minimum, 1.0)))
                    detections.append({"label": label, "bbox": [int(x), int(y), int(w), int(h)],
                                       "score": float(score)})

            roi = self.config.get("grasp_roi_px")
            obstacles = [item["bbox"] for item in detections if item["label"] == "danger"]
            raw = {
                "frame_id": self.frame_id,
                "at": time.monotonic(),
                "quality": "OK",
                "roi_visible": valid_roi(roi, width, height),
                "detections": detections[:128],
                "obstacles": obstacles[:128],
                "purple_regions": purple_regions[:32],
                "docking": detect_docking(
                    hsv, docking_masks["purple"], docking_masks["core"], self.config),
                "camera_size": [width, height],
            }
        except Exception as exc:
            self._publish_invalid(image, str(exc))
            return
        msg = String()
        msg.data = json.dumps(raw, ensure_ascii=True, allow_nan=False,
                              separators=(",", ":"))
        self.observation_pub.publish(msg)


def main(args=None):
    rclpy.init(args=args)
    node = MaterialVision()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
