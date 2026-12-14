"""CPU callback checks; no ROS runtime, camera or serial device is opened."""
import importlib.util
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace as NS
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image


TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent
spec = importlib.util.spec_from_file_location("vision_benchmark", TOOLS / "benchmark_vision.py")
benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(benchmark)


class ProcessingTests(unittest.TestCase):
    def setUp(self):
        node = (ROOT / "ros2_ws/src/gc_robot_control/gc_robot_control/vision_node.py").read_text(
            encoding="utf-8")
        docking = (ROOT / "ros2_ws/src/gc_rescue/gc_rescue/docking_vision.py").read_text(
            encoding="utf-8")
        self.node = benchmark.load_detector(node, docking, ROOT / "config/vision.yaml")
        self.rgb = np.full((96, 128, 3), 255, dtype=np.uint8)
        hsv = np.uint8([[[69, 148, 67]]])
        green = cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)[0, 0]
        self.rgb[30:50, 45:65] = green

    def image(self, pixels=None, encoding="rgb8", padding=0, stamp_ns=0):
        pixels = self.rgb if pixels is None else pixels
        h, w = pixels.shape[:2]
        rows = np.zeros((h, w * 3 + padding), dtype=np.uint8)
        rows[:, :w * 3] = pixels.reshape(h, w * 3)
        return NS(width=w, height=h, step=rows.shape[1], encoding=encoding,
                  data=rows.tobytes(), header=NS(stamp=NS(
                      sec=stamp_ns // 1000000000, nanosec=stamp_ns % 1000000000)))

    def test_rgb_bgr_and_padded_rows_keep_same_detections(self):
        results = []
        for image in (self.image(), self.image(padding=7),
                      self.image(self.rgb[:, :, ::-1], "bgr8", 11)):
            self.node._image(image)
            raw = self.node.last_output
            self.assertEqual(raw["quality"], "OK")
            results.append((raw["detections"], raw["docking"]))
        self.assertEqual(results[0], results[1])
        self.assertEqual(results[0], results[2])
        self.assertIn("ordinary", [d["label"] for d in results[0][0]])

    def test_mask_workspaces_are_reused_and_replaced_after_size_change(self):
        self.node._image(self.image())
        old = dict(self.node._mask_buffers)
        self.node._image(self.image())
        for label in old:
            self.assertIs(old[label], self.node._mask_buffers[label])
        self.node._image(self.image(np.full((64, 80, 3), 255, dtype=np.uint8)))
        for label in old:
            self.assertIsNot(old[label], self.node._mask_buffers[label])
            self.assertEqual(self.node._mask_buffers[label].shape, (64, 80))

    def test_frame_age_uses_source_stamp_and_callback_start(self):
        self.node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=20000000000))
        with patch("time.monotonic", return_value=100.):
            self.node._image(self.image(stamp_ns=19950000000))
        raw = self.node.last_output
        self.assertEqual(raw["quality"], "OK")
        self.assertAlmostEqual(raw["at"], 99.95)
        self.assertAlmostEqual(raw["timing_ms"]["source_age"], 50.)

    def test_stale_source_is_rejected_before_color_processing(self):
        self.node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=20000000000))
        with patch("time.monotonic", return_value=100.), patch.object(
                cv2, "inRange", side_effect=AssertionError("old pixels were processed")):
            self.node._image(self.image(stamp_ns=19000000000))
        raw = self.node.last_output
        self.assertEqual(raw["quality"], "INVALID")
        self.assertEqual(raw["error"], "STALE_SOURCE_IMAGE")
        self.assertAlmostEqual(raw["at"], 99.)

    def test_missing_or_future_stamp_does_not_invent_latency(self):
        self.node.get_clock = lambda: NS(now=lambda: NS(nanoseconds=20000000000))
        for stamp in (0, 21000000000):
            with self.subTest(stamp=stamp), patch("time.monotonic", return_value=100.):
                self.node._image(self.image(stamp_ns=stamp))
            self.assertEqual(self.node.last_output["quality"], "OK")
            self.assertEqual(self.node.last_output["at"], 100.)
            self.assertIsNone(self.node.last_output["timing_ms"]["source_age"])

    def test_truncated_image_fails_without_publishing_detections(self):
        image = self.image()
        image.data = image.data[:5]
        self.node._image(image)
        self.assertEqual(self.node.last_output["quality"], "INVALID")
        self.assertEqual(self.node.last_output["detections"], [])

    def test_preview_and_live_lookup_match_for_rgb_and_bgr(self):
        rng = np.random.default_rng(20000)
        pixels = rng.integers(0, 256, (29, 41, 3), dtype=np.uint8)
        for settings in ({}, {"gamma": 1.6, "gain": 1.0},
                         {"gamma": .7, "gain": 1.25}, {"gamma": 4., "gain": 4.}):
            with self.subTest(settings=settings):
                table = benchmark.brightness_lut(settings)
                preview = np.asarray(Image.fromarray(pixels).point(table * 3))
                live = cv2.LUT(pixels, np.asarray(table, dtype=np.uint8))
                self.assertTrue(np.array_equal(preview, live))
                bgr = cv2.LUT(pixels[:, :, ::-1], np.asarray(table, dtype=np.uint8))
                self.assertTrue(np.array_equal(preview, bgr[:, :, ::-1]))

    def test_live_callback_converts_brightened_pixels_to_hsv(self):
        table = benchmark.brightness_lut({"gamma": 1.6, "gain": 1.0})
        self.node._brightness_lut = np.asarray(table, dtype=np.uint8)
        self.node._brightness_identity = False
        original = cv2.cvtColor
        with patch.object(cv2, "cvtColor", wraps=original) as convert:
            self.node._image(self.image())
        self.assertEqual(self.node.last_output["quality"], "OK")
        processed = convert.call_args_list[0].args[0]
        expected = np.asarray(Image.fromarray(self.rgb).point(table * 3))
        self.assertTrue(np.array_equal(processed, expected))
        self.assertIn("brightness", self.node.last_output["timing_ms"])

    def test_each_mode_only_runs_its_required_color_masks(self):
        for mode, expected_count, docking_calls in (
                ("materials", 4, 0), ("docking", 2, 1),
                ("verify_first_green", 2, 0), ("idle", 0, 0)):
            with self.subTest(mode=mode):
                self.node._perception_mode = mode
                environment = self.node._image.__globals__
                real_docking = environment["detect_docking"]
                with patch.object(cv2, "inRange", wraps=cv2.inRange) as mask, \
                        patch.dict(environment, {"detect_docking": unittest.mock.Mock(
                            wraps=real_docking)}):
                    self.node._image(self.image())
                    self.assertEqual(mask.call_count, expected_count)
                    self.assertEqual(environment["detect_docking"].call_count, docking_calls)
                raw = self.node.last_output
                self.assertEqual(raw["quality"], "OK")
                self.assertEqual(raw["perception_mode"], mode)
                if mode in ("docking", "idle"):
                    self.assertEqual(raw["detections"], [])
                if mode != "docking":
                    self.assertEqual(raw["docking"]["purple_edges"], [])

    def test_idle_skips_brightness_hsv_masks_and_lines(self):
        self.node._perception_mode = "idle"
        self.node._brightness_identity = False
        with patch.object(cv2, "LUT", side_effect=AssertionError("LUT in idle")), \
                patch.object(cv2, "cvtColor", side_effect=AssertionError("HSV in idle")), \
                patch.object(cv2, "inRange", side_effect=AssertionError("mask in idle")):
            self.node._image(self.image())
        self.assertEqual(self.node.last_output["quality"], "OK")
        self.assertEqual(self.node.last_output["perception_mode"], "idle")

    def test_auto_mode_accepts_explicit_mode_and_g_phase_fallback(self):
        self.node._perception_mode = "auto"
        self.node._context_timeout_s = 1.0
        with patch("time.monotonic", return_value=10.):
            self.node._context(NS(data=json.dumps({"phase": "SEARCH"})))
            self.assertEqual(self.node._mode(), "materials")
            self.node._context(NS(data=json.dumps({"phase": "PICKUP",
                                                   "perception_mode": "verify_first_green"})))
            self.assertEqual(self.node._mode(), "verify_first_green")
        with patch("time.monotonic", return_value=11.01):
            self.assertEqual(self.node._mode(), "idle")
        with patch("time.monotonic", return_value=10.):
            for value in ("unknown", [], None):
                self.node._context(NS(data=json.dumps({"phase": "PICKUP",
                                                       "perception_mode": value})))
                self.assertEqual(self.node._mode(), "idle")

    def test_invalid_brightness_is_rejected_at_configuration_load(self):
        config = json.loads((ROOT / "config/vision.yaml").read_text(encoding="utf-8"))
        config["image_processing"] = {"gamma": 0, "gain": 1}
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory) / "invalid.json"
            target.write_text(json.dumps(config), encoding="utf-8")
            self.node._load_config(target)
        self.assertIn("IMAGE_PROCESSING_GAMMA_OUT_OF_RANGE", self.node.config_error)
        self.node._image(self.image())
        self.assertEqual(self.node.last_output["quality"], "INVALID")
        self.assertEqual(self.node.last_output["detections"], [])

    def test_step_smaller_than_row_is_rejected(self):
        image = self.image()
        image.step = image.width * 3 - 1
        self.node._image(image)
        self.assertEqual(self.node.last_output["error"], "IMAGE_STEP_TOO_SMALL")

    def test_noise_prefilter_preserves_external_area_and_hollow_objects(self):
        rng = np.random.default_rng(30)
        mask = (rng.random((240, 320)) < .2).astype(np.uint8) * 255
        # Hollow 21x21 outline has only 80 foreground pixels but encloses
        # contour area 400. Pixel-count filtering would reject larger hollow
        # outlines incorrectly; bounding-box filtering must retain them.
        mask[20:65, 20:65] = 0
        cv2.rectangle(mask, (30, 30), (50, 50), 255, 1)
        cv2.fillPoly(mask, [np.array([[140, 70], [110, 150], [180, 150]])], 255)
        cv2.rectangle(mask, (210, 170), (260, 210), 255, -1)
        for minimum in (80, 100, 300):
            with self.subTest(minimum=minimum):
                old = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
                new = self.node._find_regions(mask, minimum)
                describe = lambda contours: [(cv2.boundingRect(c), cv2.contourArea(c), c.tolist())
                                              for c in contours if cv2.contourArea(c) >= minimum]
                self.assertEqual(describe(old), describe(new))

    def test_noise_prefilter_preserves_nested_thin_and_diagonal_contours(self):
        rng = np.random.default_rng(1440)
        for kind in ("nested", "thin_triangle", "diagonal"):
            with self.subTest(kind=kind):
                mask = (rng.random((240, 320)) < .2).astype(np.uint8) * 255
                mask[15:215, 15:305] = 0
                if kind == "nested":
                    cv2.rectangle(mask, (30, 30), (280, 190), 255, 1)
                    cv2.rectangle(mask, (75, 75), (220, 145), 255, 1)
                    cv2.rectangle(mask, (110, 100), (114, 104), 255, -1)
                elif kind == "thin_triangle":
                    cv2.polylines(mask, [np.array([[150, 50], [130, 95], [175, 95]])],
                                  True, 255, 1)
                else:
                    # Consecutive diagonal-only contacts must retain OpenCV's
                    # eight-connected contour grouping and point ordering.
                    for number in range(8):
                        x, y = 40 + 8 * number, 40 + 8 * number
                        cv2.rectangle(mask, (x, y), (x+7, y+7), 255, -1)
                for minimum in (80, 200, 500):
                    old = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
                    new = self.node._find_regions(mask, minimum)
                    active = lambda contours: [c.tolist() for c in contours
                                               if cv2.contourArea(c) >= minimum]
                    self.assertEqual(active(old), active(new))


if __name__ == "__main__":
    unittest.main()
