"""Live HIK ROI and HSV calibration using the installed MVS SDK, Tk and Pillow."""
import copy
import ctypes
from datetime import datetime
import json
import math
import os
from pathlib import Path
import platform
import shutil
import sys
import tempfile
import threading
import time
import tkinter as tk
from tkinter import messagebox, ttk

from PIL import Image, ImageTk
import cv2
import numpy as np


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ros2_ws" / "src" / "gc_rescue"))
from gc_rescue.image_processing import brightness_lut

CONFIG_PATH = ROOT / "config" / "vision.yaml"
DLL_HANDLES = []
EXPOSURE_US = 20000.0  # μs；手动曝光，预览提亮由下面的 gamma/gain 软件查表完成。
ROI_NAMES = {
    "grasp_roi_px": "① ROI1 取料：停车闭爪位置",
    "roi2_px": "② ROI2 投放：所选半区入口中点对准框",
    "roi3_px": "③ ROI3 投放：后端横向紫边停车框",
}
ROI_HELP = {
    "grasp_roi_px": "物料中心进入此框后，停车并用新帧复核，再闭爪。",
    "roi2_px": "A/B 取左紫边与黑分隔线的中点；C 取黑线与右紫边的中点。中点进入此框后结束横移。",
    "roi3_px": "ROI2 对准后直行；后端横向紫边进入此框后停车，收到真实停稳反馈才开爪。",
}
ROI_COLORS = {"grasp_roi_px": "#00ff00", "roi2_px": "#ffff00", "roi3_px": "#ff55ff"}
DOCKING_DEFAULTS = {
    "lateral_mps": 0.03, "forward_mps": 0.04, "confirm_frames": 4,
    "frame_timeout_s": 0.3, "feedback_timeout_s": 0.3,
    "align_timeout_s": 20.0, "forward_timeout_s": 15.0, "rear_gate_px": 60,
}
COLOR_NAMES = {
    "ordinary": "首件/普通绿块",
    "core": "黑色：三角物料 / 安全区细分隔线",
    "injured": "橙色物料",
    "danger": "蓝色危险物",
    "purple": "紫色安全区边框",
}
DEFAULT_TOLERANCE = {
    "ordinary": (8, 90, 100),
    "core": (90, 255, 65),
    "injured": (8, 100, 100),
    "danger": (10, 100, 100),
    "purple": (8, 100, 100),
}


def valid_roi(roi, size):
    return (isinstance(roi, (list, tuple)) and len(roi) == 4
            and all(type(v) in (int, float) and math.isfinite(v) for v in roi)
            and roi[0] >= 0 and roi[1] >= 0 and roi[2] > 0 and roi[3] > 0
            and roi[0] + roi[2] <= size[0] and roi[1] + roi[3] <= size[1])


def canvas_to_image(box, x, y):
    if box is None:
        return None
    left, top, shown_width, shown_height, full_width, full_height = box
    if not (left <= x <= left + shown_width and top <= y <= top + shown_height):
        return None
    px = int((x - left) * full_width / shown_width)
    py = int((y - top) * full_height / shown_height)
    return min(max(px, 0), full_width - 1), min(max(py, 0), full_height - 1)


def configure_exposure(cam, float_type, enum_type):
    """Set and read back the manual exposure before accepting calibration frames."""
    for feature, value in (("ExposureAuto", 0),):
        rc = cam.MV_CC_SetEnumValue(feature, value)
        if rc != 0:
            raise RuntimeError("关闭自动曝光失败：0x%08X" % rc)
    rc = cam.MV_CC_SetFloatValue("ExposureTime", EXPOSURE_US)
    if rc != 0:
        raise RuntimeError("设置 %.0f μs 曝光失败：0x%08X" % (EXPOSURE_US, rc))
    auto = enum_type()
    rc = cam.MV_CC_GetEnumValue("ExposureAuto", auto)
    if rc != 0 or auto.nCurValue != 0:
        raise RuntimeError("自动曝光关闭状态未通过读回检查")
    exposure = float_type()
    rc = cam.MV_CC_GetFloatValue("ExposureTime", exposure)
    actual = float(exposure.fCurValue)
    if rc != 0 or not math.isfinite(actual) or abs(actual - EXPOSURE_US) > 1.0:
        raise RuntimeError("曝光读回不为 %.0f μs（读回 %s，状态 0x%08X）" % (EXPOSURE_US, actual, rc))
    return actual


def configure_capture_queue(cam, latest_only):
    """Keep only the newest SDK frame instead of displaying an aging FIFO."""
    for name, value in (("MV_CC_SetImageNodeNum", 2),
                        ("MV_CC_SetGrabStrategy", latest_only)):
        rc = getattr(cam, name)(value)
        if rc != 0:
            raise RuntimeError("MVS 最新帧策略设置失败 %s: 0x%08X" % (name, rc))


def save_calibration_patch(path, config, keys, camera_metadata):
    """Merge only selected edits, back up the previous file, then atomically replace it."""
    path = Path(path)
    merged = (json.loads(path.read_text(encoding="utf-8-sig")) if path.exists()
              else copy.deepcopy(config))
    if not isinstance(merged, dict):
        raise ValueError("标定配置必须是 JSON 对象")
    for key in keys:
        if key in ROI_NAMES:
            if key not in config:
                raise ValueError("缺少当前 ROI 数据：" + key)
            merged[key] = copy.deepcopy(config[key])
        elif key in COLOR_NAMES:
            merged.setdefault("thresholds", {})[key] = copy.deepcopy(config["thresholds"][key])
        elif key == "image_processing":
            brightness_lut(config[key])  # 验证后与颜色阈值一起原子保存，不能只保存预览效果。
            merged[key] = copy.deepcopy(config[key])
        else:
            raise ValueError("未知标定项：" + key)
    merged.setdefault("camera", {}).update(camera_metadata)
    path.parent.mkdir(parents=True, exist_ok=True)
    backup = None
    if path.exists():
        project_dir = path.parent.parent if path.parent.name == "config" else path.parent
        backup_dir = project_dir / "backups" / "vision_calibration"
        backup_dir.mkdir(parents=True, exist_ok=True)
        backup = backup_dir / (path.name + "." + datetime.now().strftime("%Y%m%d_%H%M%S_%f") + ".bak")
        shutil.copy2(path, backup)
    temp_path = None
    try:
        with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent,
                                         prefix=path.name + ".", suffix=".tmp", delete=False) as stream:
            temp_path = Path(stream.name)
            json.dump(merged, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temp_path, path)
    finally:
        if temp_path is not None and temp_path.exists():
            temp_path.unlink()
    return merged, backup


def discover_sdk_paths(platform_name=None, environ=None, machine=None):
    """Find the SDK's Python wrapper for Windows or Linux without loading hardware."""
    platform_name = sys.platform if platform_name is None else platform_name
    environ = os.environ if environ is None else environ
    windows = platform_name.startswith("win")
    default_root = Path(r"D:\MVS") if windows else ROOT / "vendor" / "MVS"
    sdk_root = Path(environ.get("MVS_ROOT") or default_root).expanduser()
    if windows:
        candidates = [sdk_root / "Development/Samples/Python/MvImport",
                      sdk_root / "Samples/Python/MvImport"]
        runtime = Path(environ.get("MVS_RUNTIME") or
                       r"C:\Program Files (x86)\Common Files\MVS\Runtime\Win64_x64")
    else:
        arch = (machine or platform.machine()).lower()
        arm = arch in ("aarch64", "arm64")
        arch_dirs = ("aarch64", "arm64", "64") if arm else ("64", "x86_64", "aarch64")
        candidates = [sdk_root / "Samples" / part / "Python/MvImport" for part in arch_dirs]
        candidates.extend([sdk_root / "Samples/Python/MvImport",
                           sdk_root / "Development/Samples/Python/MvImport"])
        runtime = None
    wrapper_dir = next((path for path in candidates
                        if (path / "MvCameraControl_class.py").is_file()), None)
    if wrapper_dir is None:
        raise RuntimeError("找不到海康 MVS Python SDK（MVS_ROOT=%s），检查目录：%s" % (
            sdk_root, "; ".join(str(path) for path in candidates)))
    return sdk_root, wrapper_dir, runtime


def load_sdk():
    sdk_root, wrapper_dir, windows_runtime = discover_sdk_paths()
    if windows_runtime is not None:
        if not windows_runtime.is_dir():
            raise RuntimeError("找不到海康 MVS Windows 运行库: %s" % windows_runtime)
        if hasattr(os, "add_dll_directory"):
            DLL_HANDLES.append(os.add_dll_directory(str(windows_runtime)))
    else:
        # Linux's wrapper uses the MVS runtime environment; dependencies must also
        # be in LD_LIBRARY_PATH before starting Python (see the AX650 launcher).
        os.environ.setdefault("MVCAM_SDK_PATH", str(sdk_root))
        os.environ.setdefault("MVCAM_COMMON_RUNENV", str(sdk_root / "lib"))
        os.environ.setdefault("MVCAM_SOFTWARE_LIBENV", str(sdk_root / "lib"))
        os.environ.setdefault("MVCAM_GENICAM_CLPROTOCOL", str(sdk_root / "lib/CLProtocol"))
    if str(wrapper_dir) not in sys.path:
        sys.path.insert(0, str(wrapper_dir))
    from CameraParams_const import MV_ACCESS_Exclusive, MV_GIGE_DEVICE, MV_USB_DEVICE
    from CameraParams_header import (MV_CC_DEVICE_INFO, MV_CC_DEVICE_INFO_LIST,
                                     MV_CC_PIXEL_CONVERT_PARAM_EX, MV_FRAME_OUT,
                                     MVCC_FLOATVALUE, MVCC_ENUMVALUE,
                                     MV_GrabStrategy_LatestImagesOnly)
    from MvCameraControl_class import MvCamera
    from PixelType_header import PixelType_Gvsp_RGB8_Packed
    return (MvCamera, MV_CC_DEVICE_INFO, MV_CC_DEVICE_INFO_LIST,
            MV_CC_PIXEL_CONVERT_PARAM_EX, MV_FRAME_OUT, MV_ACCESS_Exclusive,
            MV_GIGE_DEVICE, MV_USB_DEVICE, PixelType_Gvsp_RGB8_Packed,
            MVCC_FLOATVALUE, MVCC_ENUMVALUE, MV_GrabStrategy_LatestImagesOnly)


def decode_field(value):
    try:
        return bytes(value).split(b"\0", 1)[0].decode("utf-8", "replace")
    except Exception:
        return ""


class HikCapture:
    def __init__(self, publish_frame, publish_status, camera_config):
        self.publish_frame = publish_frame
        self.publish_status = publish_status
        self.stop_event = threading.Event()
        self.thread = threading.Thread(target=self._run, name="hik-capture", daemon=True)
        self.cam = None
        self.started = False
        self.initialized = False
        self.device_info = ""
        self.camera_config = dict(camera_config)
        self.serial = self.model = ""
        self.exposure_readback = None
        self.last_frame_at = 0.0

    def start(self):
        self.thread.start()

    def stop(self):
        self.stop_event.set()
        if self.thread.is_alive():
            self.thread.join(timeout=2.0)

    def _run(self):
        try:
            (MvCamera, device_info_type, device_list_type, convert_type, frame_type,
             access_exclusive, gige_device, usb_device, rgb_pixel, float_type, enum_type,
             latest_only) = load_sdk()
            rc = MvCamera.MV_CC_Initialize()
            if rc != 0:
                raise RuntimeError("MVS SDK initialize failed: 0x%08X" % rc)
            self.initialized = True
            devices = device_list_type()
            rc = MvCamera.MV_CC_EnumDevices(gige_device | usb_device, devices)
            if rc != 0:
                raise RuntimeError("MVS device enumeration failed: 0x%08X" % rc)
            if devices.nDeviceNum < 1:
                raise RuntimeError("MVS 未枚举到海康相机，请检查 USB 线和相机供电")
            selected = None
            serial = ""
            model = ""
            for index in range(devices.nDeviceNum):
                info = ctypes.cast(devices.pDeviceInfo[index],
                                   ctypes.POINTER(device_info_type)).contents
                if info.nTLayerType == usb_device:
                    details = info.SpecialInfo.stUsb3VInfo
                elif info.nTLayerType == gige_device:
                    details = info.SpecialInfo.stGigEInfo
                else:
                    continue
                candidate_model = decode_field(details.chModelName)
                candidate_serial = decode_field(details.chSerialNumber)
                expected_serial = self.camera_config.get("serial", "")
                if expected_serial and candidate_serial != expected_serial:
                    continue
                selected, model, serial = info, candidate_model or "HIK camera", candidate_serial
                break

            if selected is None:
                raise RuntimeError("未找到配置中的海康序列号：" + self.camera_config.get("serial", ""))

            self.cam = MvCamera()
            rc = self.cam.MV_CC_CreateHandle(selected)
            if rc != 0:
                raise RuntimeError("MVS create camera handle failed: 0x%08X" % rc)
            rc = self.cam.MV_CC_OpenDevice(access_exclusive, 0)
            if rc != 0:
                raise RuntimeError("无法独占打开相机 (MVS 0x%08X)。关闭 MVS 预览窗口后重试。" % rc)
            rc = self.cam.MV_CC_SetEnumValue("TriggerMode", 0)
            if rc != 0:
                raise RuntimeError("设置连续采图失败: 0x%08X" % rc)
            self.exposure_readback = configure_exposure(self.cam, float_type, enum_type)
            configure_capture_queue(self.cam, latest_only)
            self.model, self.serial = model, serial
            rc = self.cam.MV_CC_StartGrabbing()
            if rc != 0:
                raise RuntimeError("MVS start grabbing failed: 0x%08X" % rc)
            self.started = True
            self.device_info = "%s  SN:%s  手动曝光 %.0f μs" % (
                model, serial or "unknown", self.exposure_readback)
            self.publish_status("实时采图中：" + self.device_info)
            output = None
            output_size = 0
            while not self.stop_event.is_set():
                frame = frame_type()
                rc = self.cam.MV_CC_GetImageBuffer(frame, 300)
                if rc != 0:
                    continue
                try:
                    width = int(frame.stFrameInfo.nWidth)
                    height = int(frame.stFrameInfo.nHeight)
                    size = width * height * 3
                    if output is None or output_size != size:
                        output = (ctypes.c_ubyte * size)()
                        output_size = size
                    params = convert_type()
                    params.nWidth = width
                    params.nHeight = height
                    params.pSrcData = frame.pBufAddr
                    params.nSrcDataLen = frame.stFrameInfo.nFrameLen
                    params.enSrcPixelType = frame.stFrameInfo.enPixelType
                    params.enDstPixelType = rgb_pixel
                    params.pDstBuffer = output
                    params.nDstBufferSize = size
                    convert_rc = self.cam.MV_CC_ConvertPixelTypeEx(params)
                    if convert_rc != 0:
                        self.publish_status("MVS 像素转换失败：0x%08X" % convert_rc)
                        continue
                    if int(params.nDstLen) != size:
                        self.publish_status("MVS 像素转换长度错误，丢弃当前帧")
                        continue
                    image_bytes = ctypes.string_at(params.pDstBuffer,
                                                   int(params.nDstLen or size))
                    image = Image.frombytes("RGB", (width, height), image_bytes)
                    self.last_frame_at = time.monotonic()
                    self.publish_frame(image, self.device_info)
                finally:
                    self.cam.MV_CC_FreeImageBuffer(frame)
        except Exception as exc:
            self.publish_status("相机连接失败：%s" % exc)
        finally:
            self.exposure_readback = None
            if self.cam is not None:
                if self.started:
                    self.cam.MV_CC_StopGrabbing()
                self.cam.MV_CC_CloseDevice()
                self.cam.MV_CC_DestroyHandle()
            if self.initialized:
                try:
                    MvCamera.MV_CC_Finalize()
                except Exception:
                    pass
            self.publish_status("相机已断开")


class Calibrator:
    def __init__(self, root):
        self.root = root
        self.root.title("海康相机 ROI 与颜色阈值标定")
        self.root.geometry("1180x900")
        self.lock = threading.Lock()
        self.current_image = None
        self.preview_image = self.sample_image = None
        self.processed_source = self.processed_image = None
        self.processed_settings = None
        self.preview_info = "等待相机"
        self.device_info = ""
        self.display_image = None
        self.canvas_box = None
        self.drag_start = None
        self.drag_end = None
        self.drag_rect = None
        self.pending_sample = None
        self.sample_hsv = None
        self.sample_color = None
        self.status_log_path = ROOT / "logs" / ("hik_roi_calibrator_%d.status.log" % os.getpid())
        self.last_logged_status = ""
        self.fps_frames = 0
        self.fps_started = time.monotonic()
        self.fps = 0.0
        self.next_retry_at = time.monotonic() + 1.5
        self.config = self._load_config()
        self.config.setdefault("image_processing", {"gamma": 1.0, "gain": 1.0})
        self.brightness_table = brightness_lut(self.config["image_processing"])
        self.dirty = set()
        self.stale_color_edits = set()
        self.mode_labels = {**ROI_NAMES, **COLOR_NAMES}
        self.mode_keys = {label: key for key, label in self.mode_labels.items()}

        top = ttk.Frame(root, padding=8)
        top.pack(fill="x")
        ttk.Label(top, text="当前框选").pack(side="left")
        self.mode = tk.StringVar(value=ROI_NAMES["grasp_roi_px"])
        self.mode_menu = ttk.Combobox(top, textvariable=self.mode, state="readonly", width=43,
                                      values=list(self.mode_labels.values()))
        self.mode_menu.pack(side="left", padx=(6, 14))
        self.mode_menu.bind("<<ComboboxSelected>>", self._mode_changed)
        ttk.Button(top, text="下一项", command=self._next_item).pack(side="left", padx=4)
        ttk.Button(top, text="保存当前项", command=lambda: self._save(current_only=True)).pack(side="left", padx=4)
        ttk.Button(top, text="保存全部修改", command=self._save).pack(side="left", padx=4)
        ttk.Button(top, text="重新连接相机", command=self._reconnect).pack(side="left", padx=4)
        brightness_row = ttk.Frame(root, padding=(8, 0))
        brightness_row.pack(fill="x")
        self.brightness_scales = {}
        for title, key in (("Gamma（>1 提亮）", "gamma"), ("软件增益", "gain")):
            ttk.Label(brightness_row, text=title).pack(side="left")
            scale = tk.Scale(brightness_row, from_=0.25, to=4.0, resolution=0.05,
                             orient="horizontal", length=180, showvalue=True)
            scale.set(self.config["image_processing"].get(key, 1.0))
            scale.configure(command=self._brightness_changed)
            scale.pack(side="left", padx=(0, 8))
            self.brightness_scales[key] = scale
        ttk.Button(brightness_row, text="恢复原亮度", command=self._reset_brightness).pack(side="left", padx=4)
        ttk.Button(brightness_row, text="保存亮度", command=lambda: self._save(processing_only=True)).pack(side="left", padx=4)
        ttk.Label(root, text="先调亮度，再重标五类颜色；预览、HSV 取样与正式识别使用同一套参数。",
                  padding=(8, 2)).pack(fill="x")
        thresholds_row = ttk.Frame(root, padding=(8, 0))
        thresholds_row.pack(fill="x")
        self.tolerance_scales = {}
        for title, key, maximum, default in (("H±", "h", 90, 8),
                                            ("S±", "s", 255, 100),
                                            ("V±", "v", 255, 100)):
            ttk.Label(thresholds_row, text=title).pack(side="left")
            scale = tk.Scale(thresholds_row, from_=0, to=maximum, orient="horizontal", length=115,
                             showvalue=True, command=lambda _v: self._refresh_threshold_text())
            scale.set(default)
            scale.pack(side="left", padx=(0, 6))
            self.tolerance_scales[key] = scale
        self.apply_button = ttk.Button(thresholds_row, text="应用采样阈值", command=self._apply_threshold)
        self.apply_button.pack(side="left", padx=4)

        self.status = ttk.Label(root, text="正在连接海康 MVS…", padding=(8, 2))
        self.status.pack(fill="x")
        self.threshold_status = ttk.Label(root, text="" , padding=(8, 2))
        self.threshold_status.pack(fill="x")
        self.completion_status = ttk.Label(root, text="", padding=(8, 2))
        self.completion_status.pack(fill="x")
        self.canvas = tk.Canvas(root, width=1150, height=770, background="#202020",
                                highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True, padx=8, pady=8)
        self.canvas.bind("<ButtonPress-1>", self._mouse_down)
        self.canvas.bind("<B1-Motion>", self._mouse_move)
        self.canvas.bind("<ButtonRelease-1>", self._mouse_up)

        self._mode_changed()
        self.capture = HikCapture(self._new_frame, self._set_status, self.config.get("camera", {}))
        self.capture.start()
        self.root.protocol("WM_DELETE_WINDOW", self._close)
        self.root.after(30, self._refresh)

    def _load_config(self):
        if CONFIG_PATH.exists():
            config = json.loads(CONFIG_PATH.read_text(encoding="utf-8-sig"))
            if not isinstance(config, dict):
                raise ValueError("标定配置必须是 JSON 对象")
            for key in ROI_NAMES:
                config.setdefault(key, None)
            config.setdefault("docking", copy.deepcopy(DOCKING_DEFAULTS))
            return config
        return {
            "camera": {"expected_model": "MV-CA016-10UC", "serial": "", "color_space": "HSV",
                       "exposure_us": int(EXPOSURE_US)},
            "image_processing": {"gamma": 1.6, "gain": 1.0},
            "grasp_roi_px": None,
            "roi2_px": None,
            "roi3_px": None,
            "thresholds": {name: {"enabled": False, "lower": None, "upper": None}
                           for name in COLOR_NAMES},
            "minimum_area_px": {name: 80 for name in COLOR_NAMES if name != "purple"},
            "black_triangle": {"min_vertices": 3, "max_vertices": 3, "min_solidity": 0.55},
            "tracking": {"smoothing_alpha": 0.45, "gate_px": 55},
            "docking": copy.deepcopy(DOCKING_DEFAULTS),
        }

    def _new_frame(self, image, device_info):
        with self.lock:
            self.current_image = image
            self.device_info = device_info
            if self.fps_frames == 0:
                self._log_status("LIVE_FRAME %dx%d %s" % (image.width, image.height, device_info))
            self.fps_frames += 1
            now = time.monotonic()
            if now - self.fps_started >= 1.0:
                self.fps = self.fps_frames / (now - self.fps_started)
                self.fps_frames = 0
                self.fps_started = now

    def _set_status(self, text):
        self.preview_info = text
        self._log_status(text)

    def _log_status(self, text):
        if text == self.last_logged_status:
            return
        self.last_logged_status = text
        try:
            self.status_log_path.parent.mkdir(parents=True, exist_ok=True)
            with self.status_log_path.open("a", encoding="utf-8") as stream:
                stream.write("%.3f %s\n" % (time.time(), text))
        except OSError:
            pass

    def _reconnect(self):
        self.capture.stop()
        if self.capture.thread.is_alive():
            self.preview_info = "采图线程尚未释放，请稍后重连"
            return
        self.preview_info = "重新连接海康相机…"
        self.capture = HikCapture(self._new_frame, self._set_status, self.config.get("camera", {}))
        self.capture.start()

    def _selected_key(self):
        return self.mode_keys[self.mode.get()]

    def _brightness_changed(self, _value=None):
        if len(self.brightness_scales) != 2:
            return
        settings = {key: float(scale.get()) for key, scale in self.brightness_scales.items()}
        if settings == self.config.get("image_processing"):
            return
        self.brightness_table = brightness_lut(settings)
        self.config["image_processing"] = settings
        self.stale_color_edits = self.dirty & set(COLOR_NAMES)
        self.dirty.add("image_processing")
        # 旧样本/正在拖动的选区来自旧亮度，不能应用到新参数下的阈值。
        self.sample_hsv = self.sample_color = self.pending_sample = self.sample_image = None
        self.preview_image = None  # 新亮度尚未绘制时，不能从旧预览开始颜色框选。
        self.drag_start = self.drag_end = None
        self.preview_info = "亮度已改变，请在新画面重新采样五类颜色并保存。"
        self._refresh_threshold_text()

    def _reset_brightness(self):
        for scale in self.brightness_scales.values():
            scale.set(1.0)
        self._brightness_changed()

    def _processed_current(self):
        with self.lock:
            source = self.current_image  # SDK 每帧新建 PIL 图，发布后不修改；无需整帧 copy。
        if source is None:
            return None
        settings = tuple(self.brightness_table)
        if source is not self.processed_source or settings != self.processed_settings:
            self.processed_source = source
            self.processed_settings = settings
            self.processed_image = source.point(self.brightness_table * 3)
        return self.processed_image

    def _next_item(self):
        keys = list(self.mode_labels)
        selected = keys[(keys.index(self._selected_key()) + 1) % len(keys)]
        self.mode.set(self.mode_labels[selected])
        self._mode_changed()

    def _mode_changed(self, _event=None):
        self.drag_start = self.drag_end = self.sample_image = None
        selected = self._selected_key()
        if selected in DEFAULT_TOLERANCE:
            h, s, v = DEFAULT_TOLERANCE[selected]
            self.tolerance_scales["h"].set(h)
            self.tolerance_scales["s"].set(s)
            self.tolerance_scales["v"].set(v)
        self.apply_button.configure(state="disabled" if selected in ROI_NAMES else "normal")
        self._refresh_threshold_text()

    def _canvas_transform(self):
        if self.canvas_box is None:
            return None
        return self.canvas_box

    def _to_image(self, x, y):
        return canvas_to_image(self._canvas_transform(), x, y)

    def _mouse_down(self, event):
        if self.preview_image is None:
            return
        point = self._to_image(event.x, event.y)
        if point is None:
            return
        self.drag_start = point
        self.drag_end = point
        self.sample_image = self.preview_image  # 固定鼠标按下时看到的原尺寸处理帧。

    def _mouse_move(self, event):
        if self.drag_start is None:
            return
        end = self._to_image(event.x, event.y)
        if end is not None:
            self.drag_end = end

    def _mouse_up(self, event):
        if self.drag_start is None:
            return
        end = self._to_image(event.x, event.y)
        start = self.drag_start
        self.drag_start = None
        self.drag_end = None
        if end is None or self.current_image is None:
            return
        x1, x2 = sorted((start[0], end[0]))
        y1, y2 = sorted((start[1], end[1]))
        if x2 - x1 < 2 or y2 - y1 < 2:
            return
        key = self._selected_key()
        if key in ROI_NAMES:
            self.config[key] = [x1, y1, x2 - x1, y2 - y1]
            self.dirty.add(key)
            self.preview_info = "%s 已标注：%s；保存后点“下一项”" % (ROI_NAMES[key], self.config[key])
            self._refresh_threshold_text()
        else:
            self._sample_patch(key, (x1, y1, x2, y2), image=self.sample_image)
        self.sample_image = None

    def _image_to_canvas(self, point):
        left, top, shown_width, shown_height, full_width, full_height = self.canvas_box
        return left + point[0] * shown_width / full_width, top + point[1] * shown_height / full_height

    def _sample_patch(self, key, rect, image=None):
        image = self._processed_current() if image is None else image
        if image is None:
            return
        x1, y1, x2, y2 = rect
        stride = max(1, max(x2 - x1, y2 - y1) // 48)
        pixels = np.asarray(image.crop(rect))[::stride, ::stride]
        if not pixels.size:
            return
        # 使用与正式识别完全相同的 OpenCV 量化，避免 colorsys 的向下取整差异。
        hsv = cv2.cvtColor(np.ascontiguousarray(pixels), cv2.COLOR_RGB2HSV).reshape(-1, 3)
        self.sample_hsv = tuple(int(value) for value in np.median(hsv, axis=0))
        self.sample_color = key
        self.pending_sample = {"rect": rect, "hsv": self.sample_hsv}
        self.preview_info = "%s 样本 HSV(OpenCV)=%s，共 %d 个采样像素" % (
            COLOR_NAMES[key], self.sample_hsv, len(hsv))
        self._refresh_threshold_text()

    def _apply_threshold(self):
        if self.sample_hsv is None or self.sample_color != self._selected_key():
            messagebox.showinfo("需要采样", "先在实时画面中框选当前颜色的一块物料/边框。")
            return
        h, s, v = self.sample_hsv
        th = int(self.tolerance_scales["h"].get())
        ts = int(self.tolerance_scales["s"].get())
        tv = int(self.tolerance_scales["v"].get())
        low = [max(0, h - th), max(0, s - ts), max(0, v - tv)]
        high = [min(179, h + th), min(255, s + ts), min(255, v + tv)]
        if self.sample_color == "core":
            low[0], high[0] = 0, 179
        self.config.setdefault("thresholds", {})[self.sample_color] = {
            "enabled": True, "lower": low, "upper": high,
            "sample_hsv": [h, s, v], "tolerance": [th, ts, tv],
            "image_processing": copy.deepcopy(self.config["image_processing"]),
        }
        self.dirty.add(self.sample_color)
        self.stale_color_edits.discard(self.sample_color)
        self._refresh_threshold_text()

    def _refresh_threshold_text(self):
        if not hasattr(self, "threshold_status"):
            return
        key = self._selected_key()
        if key in ROI_NAMES:
            self.threshold_status.configure(text="%s：%s。%s" % (
                ROI_NAMES[key], self.config.get(key), ROI_HELP[key]))
            self._refresh_completion()
            return
        threshold = self.config.get("thresholds", {}).get(key, {})
        sample = threshold.get("sample_hsv")
        lower, upper = threshold.get("lower"), threshold.get("upper")
        self.threshold_status.configure(
            text="%s | 样本 HSV=%s | lower=%s upper=%s | 已启用=%s" %
                 (COLOR_NAMES.get(key, key), sample, lower, upper,
                  threshold.get("enabled", False)))
        self._refresh_completion()

    def _refresh_completion(self):
        if not hasattr(self, "completion_status"):
            return
        states = []
        for i, key in enumerate(ROI_NAMES, 1):
            state = "待保存" if key in self.dirty else "已保存" if self.config.get(key) else "未标注"
            states.append("ROI%d %s" % (i, state))
        colors = sum(bool(self.config.get("thresholds", {}).get(k, {}).get("enabled"))
                     for k in COLOR_NAMES)
        current_colors = sum(
            self.config.get("thresholds", {}).get(k, {}).get("image_processing")
            == self.config["image_processing"] for k in COLOR_NAMES)
        self.completion_status.configure(text=" | ".join(states) + " | 颜色启用 %d/5 | 当前亮度重采样 %d/5 | 未保存项 %d" % (
            colors, current_colors, len(self.dirty)))

    def _refresh(self):
        now = time.monotonic()
        if (not self.capture.thread.is_alive() and now >= self.next_retry_at):
            self.capture = HikCapture(self._new_frame, self._set_status, self.config.get("camera", {}))
            self.capture.start()
            self.next_retry_at = now + 3.0
        image = self._processed_current()
        self.preview_image = image
        with self.lock:
            fps = self.fps
            device = self.device_info
        self.status.configure(text="%s | %s | 采图 %.1f FPS | %s" %
                              (device or "海康相机等待中", self.preview_info, fps,
                               "ROI/阈值仅点击保存后写入配置"))
        self.canvas.delete("all")
        if image is not None:
            width, height = image.size
            cw, ch = max(1, self.canvas.winfo_width()), max(1, self.canvas.winfo_height())
            scale = min(cw / width, ch / height)
            shown = image.resize((max(1, int(width * scale)), max(1, int(height * scale))))
            self.display_image = ImageTk.PhotoImage(shown)
            left, top = (cw - shown.width) / 2, (ch - shown.height) / 2
            self.canvas.create_image(left, top, anchor="nw", image=self.display_image)
            self.canvas_box = (left, top, shown.width, shown.height, width, height)
            for i, key in enumerate(ROI_NAMES, 1):
                roi = self.config.get(key)
                if not valid_roi(roi, (width, height)):
                    continue
                x, y = self._image_to_canvas((roi[0], roi[1]))
                x2, y2 = self._image_to_canvas((roi[0] + roi[2], roi[1] + roi[3]))
                color = ROI_COLORS[key]
                self.canvas.create_rectangle(x, y, x2, y2, outline=color, width=3)
                self.canvas.create_text(x + 5, y + 5, anchor="nw", fill=color, text="ROI%d" % i)
            if self.drag_start is not None and self.drag_end is not None:
                x, y = self._image_to_canvas(self.drag_start)
                x2, y2 = self._image_to_canvas(self.drag_end)
                self.canvas.create_rectangle(x, y, x2, y2, outline="#00ffff", width=2)
        else:
            self.canvas_box = None
            self.canvas.create_text(575, 385, fill="white", text=self.preview_info,
                                    width=900, font=("Microsoft YaHei UI", 14))
        # 约 30 Hz 的界面刷新预算包含本次绘图时间，不固定再等 40ms 限为 25Hz。
        delay_ms = max(1, round(1000 / 30 - (time.monotonic() - now) * 1000))
        self.root.after(delay_ms, self._refresh)

    def _save(self, current_only=False, processing_only=False):
        selected = self._selected_key()
        keys = ({"image_processing"} & self.dirty) if processing_only else (
            ({selected} & self.dirty) if current_only else set(self.dirty))
        # 保存颜色时一定同时带上生成该阈值的亮度参数，避免运行时亮度不同。
        if keys & set(COLOR_NAMES):
            keys.add("image_processing")
        if not keys:
            messagebox.showinfo("没有修改", "当前没有需要保存的标定修改。")
            return
        try:
            if keys & self.stale_color_edits:
                raise ValueError("亮度改变前生成的未保存颜色阈值需重新采样：" + ", ".join(sorted(keys & self.stale_color_edits)))
            if (self.current_image is None or not self.capture.thread.is_alive()
                    or self.capture.exposure_readback is None
                    or time.monotonic() - self.capture.last_frame_at > 1.0):
                raise ValueError("需要当前真实画面，且手动 %.0f μs 曝光已读回确认。请先连接相机。" % EXPOSURE_US)
            size = self.current_image.size
            saved_size = self.config.get("camera", {}).get("image_size")
            if saved_size and list(size) != list(saved_size):
                raise ValueError("当前图像尺寸与已标定尺寸不同，请先统一相机分辨率后再标定。")
            for key in keys & set(ROI_NAMES):
                if not valid_roi(self.config.get(key), size):
                    raise ValueError("ROI 无效或超出当前图像：" + key)
            metadata = {"serial": self.capture.serial, "color_space": "HSV",
                        "image_size": list(size), "exposure_us": int(EXPOSURE_US),
                        "exposure_actual_us": self.capture.exposure_readback}
            merged, backup = save_calibration_patch(CONFIG_PATH, self.config, keys, metadata)
            self.config["camera"] = merged["camera"]
            self.dirty.difference_update(keys)
            self._refresh_threshold_text()
            self.preview_info = "已保存：%s；其它未标注项和未保存修改保留" % ", ".join(sorted(keys))
            messagebox.showinfo("已保存", "标定配置：\n%s\n\n原配置备份：\n%s\n\n部署后需同步配置。" % (
                CONFIG_PATH, backup or "首次保存，无旧配置"))
        except (OSError, ValueError, KeyError) as exc:
            messagebox.showerror("保存失败", str(exc))

    def _close(self):
        self.capture.stop()
        self.root.destroy()


def main():
    root = tk.Tk()
    Calibrator(root)
    root.mainloop()


if __name__ == "__main__":
    main()
