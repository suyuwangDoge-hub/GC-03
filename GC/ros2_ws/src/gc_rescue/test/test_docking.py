"""Docking observations and physical-stop gates, without ROS or robot movement."""
import math
import unittest

from gc_rescue.core import Frame
from gc_rescue.docking import DockingController, segment_in_roi


ZERO = (0., 0., 0.)


def settings():
    return {'roi2_px': [150, 290, 100, 30], 'roi3_px': [100, 380, 300, 30],
            'docking': {'confirm_frames': 2}}


def frame(number, at, rear=100., front=300., left=(200., 300.), right=(400., 300.)):
    edges = [[100., rear, 500., rear], [100., front, 500., front]]
    return Frame(number, at, width=640, height=480, docking={
        'left_midpoint': left, 'right_midpoint': right,
        'purple_edges': edges, 'divider': [300., rear, 300., front]})


class DockingControlTest(unittest.TestCase):
    def controller(self, side='left'):
        c = DockingController(settings())
        self.assertTrue(c.start(side, 7))
        return c

    def forward(self):
        c = self.controller()
        c.step(frame(1, 1.), 1., True, True, 1.)
        c.step(frame(2, 1.05), 1.05, True, True, 1.05)
        self.assertEqual(c.phase, 'ALIGN_STOP')
        self.assertEqual(c.step(frame(3, 1.1), 1.1, True, True, 1.1), ZERO)
        self.assertEqual(c.phase, 'FORWARD')
        return c

    def rear_stop(self):
        c = self.forward()
        for number, at, rear, front in (
                (4, 1.15, 150, 330), (5, 1.20, 200, 360),
                (6, 1.25, 250, 400), (7, 1.30, 300, 440),
                (8, 1.35, 350, 470), (9, 1.40, 385, 475)):
            command = c.step(frame(number, at, rear, front), at, False, True, at)
            if rear < 380:
                self.assertEqual(command, (.04, 0., 0.))
            else:
                self.assertEqual(command, ZERO)
        self.assertEqual(c.phase, 'REAR_STOP')
        return c

    def test_missing_calibration_stays_held(self):
        c = DockingController({'roi2_px': None, 'roi3_px': None})
        self.assertFalse(c.configured)
        self.assertFalse(c.start('left', 1))
        self.assertEqual(c.step(None, 1., True, True, 1.), ZERO)
        self.assertEqual(c.reason, 'ROI2_NOT_CONFIGURED')

    def test_missing_or_invalid_config_does_not_raise(self):
        for cfg in (None, {}, {'roi2_px': [0, 0, 1, 1]},
                    {'roi2_px': [0, 0, 1, 1], 'roi3_px': [0, 0, 1, 1],
                     'docking': {'forward_mps': math.nan}}):
            self.assertFalse(DockingController(cfg).configured)

    def test_lateral_only_and_correct_selected_half(self):
        c = self.controller()
        command = c.step(frame(1, 1., left=(80., 300.)), 1., True, True, 1.)
        self.assertEqual(command, (0., .03, 0.))
        c = self.controller('right')
        command = c.step(frame(1, 1.), 1., True, True, 1.)
        self.assertEqual(command, (0., -.03, 0.))

    def test_vertical_mismatch_does_not_cause_forward_motion(self):
        c = self.controller()
        self.assertEqual(c.step(frame(1, 1., left=(200., 280.)), 1., True, True, 1.), ZERO)
        self.assertEqual(c.phase, 'ALIGN')
        self.assertEqual(c.reason, 'ENTRANCE_OUTSIDE_ROI2_HEIGHT')

    def test_repeated_frame_cannot_confirm_alignment(self):
        c = self.controller()
        f = frame(1, 1.)
        for now in (1., 1.03, 1.06):
            c.step(f, now, True, True, now)
        self.assertEqual(c.phase, 'ALIGN')

    def test_alignment_requires_post_command_stopped_feedback(self):
        c = self.controller()
        c.step(frame(1, 1.), 1., True, True, 1.)
        c.step(frame(2, 1.05), 1.05, True, True, 1.05)
        for timestamp in (None, 1.05):
            self.assertEqual(c.step(frame(2, 1.05), 1.07, True, True, timestamp), ZERO)
            self.assertEqual(c.phase, 'ALIGN_STOP')
        self.assertEqual(c.step(frame(2, 1.05), 1.08, True, True, 1.08), ZERO)
        self.assertEqual(c.reason, 'WAIT_POST_STOP_IMAGE')
        c.step(frame(4, 1.1), 1.1, False, True, 1.1)
        self.assertEqual(c.phase, 'ALIGN_STOP')
        c.step(frame(5, 1.15), 1.15, True, True, 1.15)
        self.assertEqual(c.phase, 'FORWARD')

    def test_distinct_rear_and_front_required_before_forward(self):
        c = self.controller()
        for number, now in ((1, 1.), (2, 1.05), (3, 1.1)):
            f = frame(number, now)
            f.docking['purple_edges'] = [[100., 300., 500., 300.]]
            self.assertEqual(c.step(f, now, True, True, now), ZERO)
        self.assertEqual(c.phase, 'ALIGN_STOP')
        self.assertEqual(c.reason, 'REAR_FRONT_PAIR_NOT_VISIBLE')

    def test_rear_loss_cannot_switch_to_front(self):
        c = self.forward()
        f = frame(4, 1.15)
        f.docking['purple_edges'] = [[100., 300., 500., 300.]]
        self.assertEqual(c.step(f, 1.15, False, True, 1.15), ZERO)
        self.assertEqual(c.phase, 'HOLD')
        self.assertEqual(c.reason, 'REAR_PURPLE_EDGE_LOST')

    def test_roi3_stops_first_then_requires_unique_frames_and_new_status(self):
        c = self.rear_stop()
        repeated = frame(9, 1.4, 385, 475)
        c.step(repeated, 1.41, True, True, 1.41)
        self.assertEqual(c.phase, 'REAR_STOP')
        new = frame(10, 1.45, 385, 475)
        c.step(new, 1.45, True, True, 1.40)
        self.assertEqual(c.phase, 'REAR_STOP')
        self.assertEqual(c.reason, 'WAIT_POST_STOP_FEEDBACK')
        self.assertEqual(c.step(new, 1.46, True, True, 1.46), ZERO)
        self.assertEqual(c.phase, 'DONE')

    def test_image_or_feedback_expiry_stops_immediately(self):
        for source in ('image', 'feedback', 'feedback_timestamp'):
            c = self.forward()
            f = frame(4, 1.15, 110, 310)
            now, flag, stamp = 1.15, True, 1.15
            if source == 'image':
                f.at = .8
            elif source == 'feedback':
                flag = False
            else:
                stamp = .8
            self.assertEqual(c.step(f, now, False, flag, stamp), ZERO)
            self.assertEqual(c.phase, 'HOLD')

    def test_segment_intersection_rejects_point_and_short_touches(self):
        roi = [100., 100., 100., 50.]
        self.assertEqual(segment_in_roi((0, 100, 100, 100), roi), 0.)
        self.assertAlmostEqual(segment_in_roi((0, 120, 105, 120), roi), 5.)
        self.assertAlmostEqual(segment_in_roi((0, 120, 300, 120), roi), 100.)
        self.assertEqual(segment_in_roi((90, 90, 99, 99), roi), 0.)


class DockingFrameTest(unittest.TestCase):
    def raw(self):
        return {'frame_id': 1, 'at': 1., 'camera_size': [640, 480], 'detections': [],
                'docking': {'left_midpoint': [200, 300], 'right_midpoint': [400, 300],
                            'purple_edges': [[100, 100, 500, 100], [100, 300, 500, 300]],
                            'divider': [300, 100, 300, 300]}}

    def test_optional_field_keeps_old_observations_compatible(self):
        raw = self.raw()
        del raw['docking']
        self.assertEqual(Frame.from_dict(raw, [640, 480]).docking, {})

    def test_raw_geometry_is_preserved(self):
        raw = self.raw()
        self.assertEqual(Frame.from_dict(raw, [640, 480]).docking, raw['docking'])

    def test_invalid_or_command_shaped_geometry_is_rejected(self):
        for update in ({'left_midpoint': [math.nan, 300]},
                       {'right_midpoint': [640, 300]},
                       {'purple_edges': [[0, 0, 0, 0]]},
                       {'divider': [0, 0, 1, 480]}, {'vx': 0.1}):
            raw = self.raw()
            raw['docking'].update(update)
            with self.assertRaises(ValueError):
                Frame.from_dict(raw, [640, 480])


try:
    import cv2
    import numpy as np
    from gc_rescue.docking_vision import detect_docking, _black_widths
except ImportError:
    cv2 = np = detect_docking = None


@unittest.skipIf(cv2 is None, 'OpenCV/numpy runtime required for synthetic images')
class DockingVisionTest(unittest.TestCase):
    def scene(self):
        hsv = np.zeros((480, 640, 3), dtype=np.uint8)
        purple = np.zeros((480, 640), dtype=np.uint8)
        black = np.zeros_like(purple)
        cv2.rectangle(purple, (100, 80), (540, 360), 255, 7)
        return hsv, purple, black

    def test_thin_divider_produces_half_midpoints_not_whole_frame_center(self):
        hsv, purple, black = self.scene()
        cv2.line(black, (380, 84), (380, 356), 255, 5)
        result = detect_docking(hsv, purple, black, {})
        self.assertIsNotNone(result['divider'])
        self.assertAlmostEqual(result['left_midpoint'][0], 240., delta=8.)
        self.assertAlmostEqual(result['right_midpoint'][0], 460., delta=8.)
        self.assertAlmostEqual(result['left_midpoint'][1], 360., delta=8.)
        self.assertGreaterEqual(len(result['purple_edges']), 2)

    def test_black_triangle_cannot_replace_thin_divider(self):
        hsv, purple, black = self.scene()
        cv2.fillPoly(black, [np.array([[320, 85], [230, 355], [410, 355]])], 255)
        result = detect_docking(hsv, purple, black, {})
        self.assertIsNone(result['left_midpoint'])
        self.assertIsNone(result['right_midpoint'])

    def test_purple_below_black_threshold_is_not_the_divider(self):
        hsv, purple, black = self.scene()
        black[:] = purple
        result = detect_docking(hsv, purple, black, {})
        self.assertIsNone(result['divider'])
        self.assertIsNone(result['left_midpoint'])

    def test_observations_fit_frame_schema_without_changing_config(self):
        hsv, purple, black = self.scene()
        cv2.line(black, (320, 84), (320, 356), 255, 5)
        cfg = settings()
        result = detect_docking(hsv, purple, black, cfg)
        raw = {'frame_id': 1, 'at': 1., 'docking': result}
        self.assertEqual(Frame.from_dict(raw, [640, 480]).docking, result)
        self.assertEqual(cfg, settings())

    def test_no_purple_does_not_run_edge_or_line_extraction(self):
        from unittest.mock import patch
        hsv = np.zeros((480, 640, 3), dtype=np.uint8)
        empty = np.zeros((480, 640), dtype=np.uint8)
        with patch('gc_rescue.docking_vision.cv2.Canny') as edges, \
                patch('gc_rescue.docking_vision.cv2.HoughLinesP') as lines:
            result = detect_docking(hsv, empty, empty, {})
        self.assertIsNone(result['divider'])
        self.assertEqual(result['purple_edges'], [])
        edges.assert_not_called()
        lines.assert_not_called()

    def test_multiple_thin_widths_and_perspective_slopes_keep_half_geometry(self):
        cases = [(1, 380, 380)] + [(thickness, top_x, bottom_x)
                 for thickness in (3, 7, 13)
                 for top_x, bottom_x in ((380, 380), (280, 380), (380, 280))]
        for thickness, top_x, bottom_x in cases:
            with self.subTest(thickness=thickness, top_x=top_x, bottom_x=bottom_x):
                hsv, purple, black = self.scene()
                cv2.line(black, (top_x, 84), (bottom_x, 356), 255, thickness)
                result = detect_docking(hsv, purple, black, {})
                self.assertIsNotNone(result['divider'])
                projected = top_x + (bottom_x-top_x)*(360-84)/(356-84)
                self.assertAlmostEqual(result['left_midpoint'][0], (100+projected)/2, delta=8.)
                self.assertAlmostEqual(result['right_midpoint'][0], (540+projected)/2, delta=8.)

    def test_dense_black_background_cannot_become_a_thin_divider(self):
        hsv, purple, black = self.scene()
        black[:] = 255
        self.assertIsNone(detect_docking(hsv, purple, black, {})['divider'])
        # Dense black on both sides of a white corridor still has broad black
        # boundaries. They must not replace a missing center divider.
        for top_x, bottom_x in ((380, 380), (300, 380), (380, 300)):
            for thickness in (0, 3, 7, 13, 31):
                with self.subTest(top_x=top_x, bottom_x=bottom_x, thickness=thickness):
                    black[:] = 255
                    cv2.fillPoly(black, [np.array([[top_x-50, 80], [bottom_x-50, 360],
                                                  [bottom_x+50, 360], [top_x+50, 80]])], 0)
                    if thickness:
                        cv2.line(black, (top_x, 84), (bottom_x, 356), 255, thickness)
                    result = detect_docking(hsv, purple, black, {})
                    if thickness in (0, 31):
                        self.assertIsNone(result['divider'])
                    else:
                        self.assertIsNotNone(result['divider'])
                        projected = top_x + (bottom_x-top_x)*(360-84)/(356-84)
                        self.assertAlmostEqual(result['left_midpoint'][0],
                                               (100+projected)/2, delta=8.)
                        self.assertAlmostEqual(result['right_midpoint'][0],
                                               (540+projected)/2, delta=8.)

    def test_short_gap_is_joined_but_missing_middle_does_not_invent_a_divider(self):
        for gap, expected in ((10, True), (100, False)):
            with self.subTest(gap=gap):
                hsv, purple, black = self.scene()
                middle = 220
                cv2.line(black, (380, 84), (380, middle-gap//2), 255, 5)
                cv2.line(black, (380, middle+gap//2), (380, 356), 255, 5)
                result = detect_docking(hsv, purple, black, {})
                self.assertEqual(result['divider'] is not None, expected)

    def test_batch_black_width_matches_scalar_rounding_and_stops_at_first_gap(self):
        # Frozen scalar oracle protects the original rounding, image-boundary
        # and gap semantics while the production implementation is vectorized.
        def reference(mask, x, y, nx, ny, radius):
            height, width = mask.shape
            count = 0
            for direction in (-1, 1):
                for step in range(0 if direction == -1 else 1, radius+1):
                    px, py = round(x+direction*step*nx), round(y+direction*step*ny)
                    if not (0 <= px < width and 0 <= py < height and mask[py, px]):
                        break
                    count += 1
            return count

        rng = np.random.default_rng(943)
        masks = [np.full((23, 31), 255, dtype=np.uint8),
                 (rng.random((23, 31)) < .7).astype(np.uint8)*255]
        samples = [(x, y, nx, ny) for x, y in
                   ((0., 0.), (30., 22.), (10.5, 10.5), (10.5, 11.5), (-.5, 4.5))
                   for nx, ny in ((1., 0.), (0., 1.), (.6, .8), (-.8, .6))]
        samples.extend(tuple(p) for p in rng.uniform((-1, -1, -1, -1),
                                                     (32, 24, 1, 1), (128, 4)))
        for mask in masks:
            for radius in (0, 1, 5, 21):
                actual = _black_widths(mask, samples, radius)
                expected = [reference(mask, *sample, radius) for sample in samples]
                self.assertEqual(actual.tolist(), expected)


if __name__ == '__main__':
    unittest.main()
