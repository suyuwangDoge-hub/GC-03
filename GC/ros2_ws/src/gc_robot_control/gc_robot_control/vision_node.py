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
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image
from std_msgs.msg import Bool, String
from gc_rescue.docking_vision import detect_docking
from gc_rescue.image_processing import brightness_lut
from gc_rescue.perception import perception_mode_for_phase as mode_for_phase


MATERIAL_LABELS = ("ordinary", "core", "injured", "danger")
COLOR_LABELS = MATERIAL_LABELS + ("purple",)
MODE_LABELS = {"materials": MATERIAL_LABELS, "docking": ("purple", "core"),
               "verify_first_green": ("ordinary", "purple"), "idle": ()}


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
        # auto 随 G 的 /mission/context 切换；独立预览明确选 materials/docking/核查模式。
        self._perception_mode = self.declare_parameter("perception_mode", "auto").value
        if self._perception_mode not in ("auto", *MODE_LABELS):
            raise ValueError("UNKNOWN_PERCEPTION_MODE")
        # s；上下文超过此时间就只发 idle 有效帧，等待 G 新状态，不能擅自恢复全量识别。
        self._context_timeout_s = float(self.declare_parameter("context_timeout_s", 1.0).value)
        if not math.isfinite(self._context_timeout_s) or self._context_timeout_s <= 0:
            raise ValueError("INVALID_CONTEXT_TIMEOUT")
        self._context_phase, self._context_mode, self._context_at = "", "idle", None
        self.config = {}
        self.config_error = ""
        self.thresholds = {}
        self.frame_id = 0
        self._load_config(config_path)
        # 这里只传当前帧观测：慢订阅者保留最新一帧；动作/导航事件不使用此策略。
        self.observation_pub = self.create_publisher(String, "/gc/vision/observations", 1)
        self.ready_pub = self.create_publisher(Bool, "/gc/vision/ready", 10)
        image_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT,
                               durability=DurabilityPolicy.VOLATILE)
        self.create_subscription(Image, "/hik/image_raw", self._image, image_qos)
        self.create_subscription(String, "/mission/context", self._context, 1)
        self.ready_timer = self.create_timer(0.5, self._publish_ready)

    def _context(self, message):
        try:
            context = json.loads(message.data)
            phase = context["phase"]
            if not isinstance(phase, str):
                raise ValueError("CONTEXT_PHASE")
            mode = context.get("perception_mode", mode_for_phase(phase))
            if mode not in MODE_LABELS:
                raise ValueError("CONTEXT_PERCEPTION_MODE")
        except (ValueError, TypeError, KeyError):
            self._context_phase, self._context_mode, self._context_at = "", "idle", None
            return
        self._context_phase, self._context_mode = phase, mode
        self._context_at = time.monotonic()

    def _mode(self):
        mode = getattr(self, "_perception_mode", "materials")
        if mode != "auto":
            return mode
        at = getattr(self, "_context_at", None)
        if at is None or not 0 <= time.monotonic()-at <= self._context_timeout_s:
            return "idle"
        return self._context_mode

    def _load_config(self, config_path):
        try:
            if not config_path:
                raise ValueError("VISION_CONFIG_PATH_REQUIRED")
            self.config = yaml.safe_load(Path(config_path).read_text(encoding="utf-8")) or {}
            self._mask_buffers = {}  # 五类单通道工作区按分辨率复用，不持有过去的图像帧。
            # 标阈值工具与正式识别共用 8 位查表；每次加载配置计算一次，不逐帧做幂运算。
            self._brightness_lut = np.asarray(
                brightness_lut(self.config.get("image_processing")), dtype=np.uint8)
            self._brightness_identity = bool(np.array_equal(
                self._brightness_lut, np.arange(256, dtype=np.uint8)))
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

    def _publish_invalid(self, image, reason, at=None):
        raw = {
            "frame_id": self.frame_id,
            "at": time.monotonic() if at is None else at,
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

    def _find_regions(self, mask, minimum=0):
        # 盐椒黑点会让 findContours 建立数万个 Python 轮廓对象。仅在高边界
        # 密度图上先按连通域包围盒过滤：轮廓面积不可能大于其包围盒面积，
        # 所以只删绝不可能达到原面积门限的碎点，不按像素总数删空心物料。
        if (minimum > 0 and mask.shape[1] > 1
                and cv2.countNonZero(cv2.absdiff(mask[:, 1:], mask[:, :-1])) > mask.size // 20):
            _, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            keep = (stats[:, cv2.CC_STAT_WIDTH].astype(np.int64)
                    * stats[:, cv2.CC_STAT_HEIGHT]) >= minimum
            keep[0] = False
            mask = keep[labels].astype(np.uint8) * 255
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
        received_at = time.monotonic()
        started = time.perf_counter()
        # ROS 同一时钟域的非零时间戳用于估算发布端之后的图像年龄。
        # 无时间戳或时钟不一致时保留回调开始时刻，不把处理完成时刻冒充采图时刻。
        source_age = None
        stamp = getattr(getattr(image, "header", None), "stamp", None)
        if stamp is not None:
            stamp_ns = int(stamp.sec) * 1000000000 + int(stamp.nanosec)
            if stamp_ns > 0:
                age_ns = self.get_clock().now().nanoseconds - stamp_ns
                if age_ns >= 0:
                    source_age = age_ns / 1e9
        frame_at = received_at - (source_age or 0.0)
        self.frame_id += 1
        if self.config_error:
            self._publish_invalid(image, self.config_error, frame_at)
            return
        try:
            # 过期图像不再消耗整帧识别预算；原有停靠新鲜度门限保持不变（默认 0.3s）。
            maximum_age = float(self.config.get("docking", {}).get("frame_timeout_s", .3))
            if source_age is not None and source_age > maximum_age:
                raise ValueError("STALE_SOURCE_IMAGE")
            width, height = int(image.width), int(image.height)
            channels = 3 if image.encoding in ("rgb8", "bgr8") else 0
            if width <= 0 or height <= 0 or not channels:
                raise ValueError("EXPECTED_RGB8_OR_BGR8_IMAGE")
            step = int(image.step)
            if step < width * channels:
                raise ValueError("IMAGE_STEP_TOO_SMALL")
            raw_image = np.frombuffer(image.data, dtype=np.uint8)
            rows = raw_image[:height * step].reshape(height, step)
            pixels = rows[:, :width * channels].reshape(height, width, channels)
            mode = self._mode()
            labels = MODE_LABELS[mode]
            # 与标定预览/采样使用完全相同的 gamma/gain；导航 idle 阶段跳过全图处理。
            if labels and not self._brightness_identity:
                pixels = cv2.LUT(pixels, self._brightness_lut)
            brightness_done = time.perf_counter()
            # BGR 输入直接转 HSV，避免 BGR→RGB→HSV 的第二次全图复制/转换。
            hsv = (cv2.cvtColor(pixels, cv2.COLOR_RGB2HSV if image.encoding == "rgb8"
                                else cv2.COLOR_BGR2HSV) if labels else None)
            hsv_done = time.perf_counter()

            detections = []
            purple_regions = []
            docking_masks = {}
            min_areas = self.config.get("minimum_area_px", {})
            for label in labels:
                lower, upper = self.thresholds[label]
                mask = self._mask_buffers.get(label)
                if mask is None or mask.shape != (height, width):
                    mask = np.empty((height, width), dtype=np.uint8)
                    self._mask_buffers[label] = mask
                cv2.inRange(hsv, lower, upper, dst=mask)
                if label in ("core", "purple"):
                    docking_masks[label] = mask
                # 停靠只需要紫/黑二值几何，不为整片暗地板寻找成千上万个物料轮廓。
                if mode == "docking":
                    continue
                minimum = float(min_areas.get(label, 80))
                contours = self._find_regions(mask, 0 if label == "purple" else minimum)
                if label == "purple":
                    if contours:
                        # The outer contour of a purple border encloses its interior.
                        # Keep its largest region; isolated color specks cannot replace it.
                        contour = max(contours, key=cv2.contourArea)
                        x, y, w, h = cv2.boundingRect(contour)
                        if w > 0 and h > 0:
                            purple_regions.append([int(x), int(y), int(w), int(h)])
                    continue

                for contour in contours:
                    # 少于三个点的闭合轮廓面积恒为零；正面积门限下可省去逐个 OpenCV 调用。
                    if minimum > 0 and len(contour) < 3:
                        continue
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

            colors_done = time.perf_counter()
            docking = (detect_docking(hsv, docking_masks["purple"], docking_masks["core"],
                                      self.config) if mode == "docking" else
                       {"left_midpoint": None, "right_midpoint": None,
                        "purple_edges": [], "divider": None})
            docking_done = time.perf_counter()
            roi = self.config.get("grasp_roi_px")
            obstacles = [item["bbox"] for item in detections if item["label"] == "danger"]
            raw = {
                "frame_id": self.frame_id,
                "at": frame_at,
                "quality": "OK",
                "perception_mode": mode,
                "roi_visible": valid_roi(roi, width, height),
                "detections": detections[:128],
                "obstacles": obstacles[:128],
                "purple_regions": purple_regions[:32],
                "docking": docking,
                "camera_size": [width, height],
                # 毫秒；处理耗时不含 JSON 编码/ROS 发布，source_age 也不是光子到显示延迟。
                "timing_ms": {"brightness": (brightness_done-started)*1000,
                              "hsv": (hsv_done-brightness_done)*1000,
                              "colors": (colors_done-hsv_done)*1000,
                              "docking": (docking_done-colors_done)*1000,
                              "processing": (docking_done-started)*1000,
                              "source_age": None if source_age is None else source_age*1000},
            }
        except Exception as exc:
            self._publish_invalid(image, str(exc), frame_at)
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
