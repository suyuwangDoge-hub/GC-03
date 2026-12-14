"""Offline checks for calibration coordinates and lossless independent saves."""
import copy
import importlib.util
import json
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import patch


spec = importlib.util.spec_from_file_location(
    "hik_roi_calibrator", Path(__file__).with_name("hik_roi_calibrator.py"))
calibration = importlib.util.module_from_spec(spec)
spec.loader.exec_module(calibration)


class Value:
    fCurValue = 0.0
    nCurValue = -1


class FakeCamera:
    def __init__(self, actual=20000.0, auto=0):
        self.actual, self.auto = actual, auto
        self.calls = []

    def MV_CC_SetEnumValue(self, key, value):
        self.calls.append((key, value))
        return 0

    def MV_CC_SetFloatValue(self, key, value):
        self.calls.append((key, value))
        return 0

    def MV_CC_GetEnumValue(self, key, result):
        result.nCurValue = self.auto
        return 0

    def MV_CC_GetFloatValue(self, key, result):
        result.fCurValue = self.actual
        return 0


class CalibrationTests(unittest.TestCase):
    def test_capture_queue_keeps_newest_and_rejects_failed_configuration(self):
        from unittest.mock import Mock
        camera = Mock()
        camera.MV_CC_SetImageNodeNum.return_value = 0
        camera.MV_CC_SetGrabStrategy.return_value = 0
        calibration.configure_capture_queue(camera, 1)
        camera.MV_CC_SetImageNodeNum.assert_called_once_with(2)
        camera.MV_CC_SetGrabStrategy.assert_called_once_with(1)
        camera.MV_CC_SetImageNodeNum.return_value = 1
        camera.MV_CC_SetGrabStrategy.reset_mock()
        with self.assertRaisesRegex(RuntimeError, "MV_CC_SetImageNodeNum"):
            calibration.configure_capture_queue(camera, 1)
        camera.MV_CC_SetGrabStrategy.assert_not_called()

    def test_linux_arm64_sdk_layout_does_not_require_windows_runtime(self):
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            wrapper = sdk / "Samples/aarch64/Python/MvImport"
            wrapper.mkdir(parents=True)
            (wrapper / "MvCameraControl_class.py").write_text("# wrapper", encoding="utf-8")
            root, found, runtime = calibration.discover_sdk_paths(
                platform_name="linux", environ={"MVS_ROOT": str(sdk), "MVS_RUNTIME": "missing-win-dlls"},
                machine="aarch64")
            self.assertEqual((root, found), (sdk, wrapper))
            self.assertIsNone(runtime)

    def test_linux_default_sdk_is_under_deployed_project(self):
        with tempfile.TemporaryDirectory() as temp:
            project = Path(temp)
            wrapper = project / "vendor/MVS/Samples/aarch64/Python/MvImport"
            wrapper.mkdir(parents=True)
            (wrapper / "MvCameraControl_class.py").write_text("# wrapper", encoding="utf-8")
            with patch.object(calibration, "ROOT", project):
                root, found, runtime = calibration.discover_sdk_paths("linux", {}, "aarch64")
            self.assertEqual(root, project / "vendor/MVS")
            self.assertEqual(found, wrapper)
            self.assertIsNone(runtime)

    def test_windows_development_sdk_layout_still_supported(self):
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            wrapper = sdk / "Development/Samples/Python/MvImport"
            wrapper.mkdir(parents=True)
            (wrapper / "MvCameraControl_class.py").write_text("# wrapper", encoding="utf-8")
            runtime = sdk / "runtime"
            root, found, native_runtime = calibration.discover_sdk_paths(
                "win32", {"MVS_ROOT": str(sdk), "MVS_RUNTIME": str(runtime)})
            self.assertEqual((root, found, native_runtime), (sdk, wrapper, runtime))

    def test_linux_sdk_prefers_matching_architecture(self):
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            for arch in ("64", "aarch64"):
                wrapper = sdk / "Samples" / arch / "Python/MvImport"
                wrapper.mkdir(parents=True)
                (wrapper / "MvCameraControl_class.py").write_text("# wrapper", encoding="utf-8")
            arm = calibration.discover_sdk_paths("linux", {"MVS_ROOT": str(sdk)}, "aarch64")[1]
            x64 = calibration.discover_sdk_paths("linux", {"MVS_ROOT": str(sdk)}, "x86_64")[1]
            self.assertEqual(arm, sdk / "Samples/aarch64/Python/MvImport")
            self.assertEqual(x64, sdk / "Samples/64/Python/MvImport")

    def test_empty_sdk_wrapper_directory_is_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            sdk = Path(temp)
            (sdk / "Samples/aarch64/Python/MvImport").mkdir(parents=True)
            with self.assertRaisesRegex(RuntimeError, "MVS_ROOT="):
                calibration.discover_sdk_paths("linux", {"MVS_ROOT": str(sdk)}, "aarch64")

    def test_letterbox_coordinates_use_original_1440_by_1080_pixels(self):
        box = (50, 25, 720, 540, 1440, 1080)
        self.assertEqual(calibration.canvas_to_image(box, 410, 295), (720, 540))
        self.assertEqual(calibration.canvas_to_image(box, 770, 565), (1439, 1079))
        self.assertIsNone(calibration.canvas_to_image(box, 49, 295))

    def test_manual_exposure_is_set_and_verified_before_use(self):
        camera = FakeCamera()
        self.assertEqual(calibration.configure_exposure(camera, Value, Value), 20000)
        self.assertEqual(camera.calls, [("ExposureAuto", 0), ("ExposureTime", 20000.0)])

    def test_wrong_exposure_or_auto_mode_cannot_be_accepted(self):
        for camera in (FakeCamera(actual=60000), FakeCamera(auto=1)):
            with self.subTest(actual=camera.actual, auto=camera.auto):
                with self.assertRaises(RuntimeError):
                    calibration.configure_exposure(camera, Value, Value)

    def test_independent_roi_save_preserves_other_rois_colors_and_external_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "config" / "vision.yaml"
            path.parent.mkdir()
            original = {"camera": {"expected_model": "HIK", "serial": "original"},
                        "grasp_roi_px": [10, 20, 30, 40], "roi2_px": None,
                        "roi3_px": [1, 2, 3, 4],
                        "thresholds": {"ordinary": {"lower": [61, 58, 0]}}}
            editing = copy.deepcopy(original)
            editing["roi2_px"] = [40, 50, 60, 70]
            editing["roi3_px"] = None  # Pending unsaved data must not erase saved ROI3.
            original["future_external_parameter"] = 42
            old_bytes = json.dumps(original).encode("utf-8")
            path.write_bytes(old_bytes)
            result, backup = calibration.save_calibration_patch(
                path, editing, {"roi2_px"}, {"exposure_us": 20000})
            self.assertEqual(result["roi2_px"], editing["roi2_px"])
            self.assertEqual(result["roi3_px"], original["roi3_px"])
            self.assertEqual(result["grasp_roi_px"], original["grasp_roi_px"])
            self.assertEqual(result["thresholds"], original["thresholds"])
            self.assertEqual(result["future_external_parameter"], 42)
            self.assertEqual(result["camera"]["expected_model"], "HIK")
            self.assertEqual(backup.read_bytes(), old_bytes)
            self.assertEqual(json.loads(path.read_text(encoding="utf-8")), result)
            self.assertFalse(list(path.parent.glob("*.tmp")))

    def test_missing_new_roi_does_not_overwrite_existing_roi_when_saving_color(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vision.yaml"
            old = {"roi2_px": [2, 2, 20, 20], "roi3_px": None,
                   "thresholds": {"ordinary": {"enabled": True}}}
            path.write_text(json.dumps(old), encoding="utf-8")
            pending = {"thresholds": {"ordinary": {"enabled": True, "lower": [61, 58, 0]}}}
            result, _ = calibration.save_calibration_patch(path, pending, {"ordinary"}, {})
            self.assertEqual(result["roi2_px"], old["roi2_px"])
            self.assertIsNone(result["roi3_px"])

    def test_invalid_existing_config_is_not_overwritten(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vision.yaml"
            path.write_text("broken configuration", encoding="utf-8")
            with self.assertRaises(json.JSONDecodeError):
                calibration.save_calibration_patch(path, {"roi2_px": [1, 1, 2, 2]}, {"roi2_px"}, {})
            self.assertEqual(path.read_text(encoding="utf-8"), "broken configuration")

    def test_brightness_is_applied_before_sampling_and_does_not_mutate_raw_pixels(self):
        c = calibration.Calibrator.__new__(calibration.Calibrator)
        c.lock = threading.Lock()
        c.current_image = calibration.Image.new("RGB", (4, 4), (32, 32, 32))
        c.brightness_table = calibration.brightness_lut({"gamma": 2., "gain": 1.})
        c.processed_source = c.processed_image = c.processed_settings = None
        c._refresh_threshold_text = lambda: None
        first = c._processed_current()
        self.assertIs(c._processed_current(), first)
        c._sample_patch("ordinary", (0, 0, 4, 4))
        self.assertEqual(c.sample_hsv, (0, 0, c.brightness_table[32]))
        self.assertGreater(c.sample_hsv[2], 32)
        self.assertEqual(c.current_image.getpixel((0, 0)), (32, 32, 32))
        c.brightness_table = calibration.brightness_lut()
        self.assertIsNot(c._processed_current(), first)
        self.assertEqual(c._processed_current().getpixel((0, 0)), (32, 32, 32))

    def test_brightness_change_discards_samples_and_pending_drag(self):
        class Scale:
            def __init__(self, value): self.value = value
            def get(self): return self.value
        c = calibration.Calibrator.__new__(calibration.Calibrator)
        c.brightness_scales = {"gamma": Scale(1.6), "gain": Scale(1.0)}
        c.config, c.dirty = {"image_processing": {"gamma": 1., "gain": 1.}}, set()
        c.sample_hsv, c.sample_color, c.pending_sample = (0, 0, 32), "core", {}
        c.sample_image, c.drag_start, c.drag_end = object(), (0, 0), (2, 2)
        c._refresh_threshold_text = lambda: None
        c._brightness_changed()
        self.assertEqual(c.config["image_processing"], {"gamma": 1.6, "gain": 1.})
        self.assertIn("image_processing", c.dirty)
        for field in ("sample_hsv", "sample_color", "pending_sample", "sample_image", "drag_start", "drag_end"):
            self.assertIsNone(getattr(c, field))

    def test_saving_brightness_and_color_preserves_roi_and_external_fields(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vision.yaml"
            old = {"roi2_px": [2, 2, 20, 20], "external": 42,
                   "thresholds": {"ordinary": {"lower": [61, 58, 0]}, "core": {"upper": [179, 255, 72]}}}
            path.write_text(json.dumps(old), encoding="utf-8")
            pending = {"image_processing": {"gamma": 1.6, "gain": 1.},
                       "thresholds": {"ordinary": {"lower": [60, 70, 10]}}}
            result, backup = calibration.save_calibration_patch(
                path, pending, {"ordinary", "image_processing"}, {"exposure_us": 20000})
            self.assertEqual(result["image_processing"], pending["image_processing"])
            self.assertEqual(result["thresholds"]["ordinary"], pending["thresholds"]["ordinary"])
            self.assertEqual(result["thresholds"]["core"], old["thresholds"]["core"])
            self.assertEqual(result["roi2_px"], old["roi2_px"])
            self.assertEqual(result["external"], 42)
            self.assertEqual(json.loads(backup.read_text(encoding="utf-8")), old)

    def test_invalid_brightness_is_rejected_before_file_changes(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "vision.yaml"
            path.write_text('{"external": 42}', encoding="utf-8")
            for settings in ({"gamma": 0}, {"gain": float("nan")}, {"gamma": True}, []):
                with self.assertRaises(ValueError):
                    calibration.save_calibration_patch(path, {"image_processing": settings}, {"image_processing"}, {})
                self.assertEqual(path.read_text(encoding="utf-8"), '{"external": 42}')


if __name__ == "__main__":
    unittest.main()
