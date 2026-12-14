import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.core import Detection, Frame, Tracker, choose_target


class CoreTests(unittest.TestCase):
    def detection(self, label, tid, x=20, y=20):
        return Detection(label, (x, y, 20, 20), 0.9, tid=tid, hits=5, confirmed=True)

    def test_first_trip_is_ordinary_a_and_danger_is_never_selected(self):
        frame = Frame(1, 1.0, [self.detection("danger", 1), self.detection("ordinary", 2)])
        mode, target = choose_target(frame, first_trip_done=False)
        self.assertEqual((mode, target.label), ("A", "ordinary"))

    def test_after_a_injured_has_c_priority_else_b(self):
        injured, normal = self.detection("injured", 1), self.detection("core", 2)
        self.assertEqual(choose_target(Frame(1, 1.0, [normal, injured]),
                                       first_trip_done=True)[0], "C")
        self.assertEqual(choose_target(Frame(2, 1.1, [normal]),
                                       first_trip_done=True)[0], "B")

    def test_purple_regions_do_not_filter_material_target(self):
        target = self.detection("ordinary", 1, 15, 15)
        for region in ((10, 10, 50, 50), (30, 10, 10, 40), (100, 100, 10, 10)):
            with self.subTest(purple_region=region):
                frame = Frame(1, 1.0, [target], purple_regions=[region])
                mode, selected = choose_target(frame, first_trip_done=False)
                self.assertEqual(mode, "A")
                self.assertIs(selected, target)

    def test_danger_alone_cannot_be_selected_in_any_material_mode(self):
        frame = Frame(1, 1.0, [self.detection("danger", 1)])
        for first_done, active_mode in ((False, None), (True, None), (True, "B"), (True, "C")):
            with self.subTest(first_done=first_done, active_mode=active_mode):
                self.assertIsNone(choose_target(frame, first_trip_done=first_done,
                                                active_mode=active_mode)[1])

    def test_unconfirmed_or_ambiguous_detection_is_not_a_target(self):
        for name in ("confirmed", "ambiguous"):
            target = self.detection("ordinary", 1)
            setattr(target, name, name == "ambiguous")
            with self.subTest(field=name):
                self.assertIsNone(choose_target(Frame(1, 1.0, [target]),
                                                first_trip_done=False)[1])

    def test_raw_frame_rejects_decision_fields_and_malformed_boxes(self):
        with self.assertRaisesRegex(ValueError, "RAW_OBSERVATIONS_ONLY"):
            Frame.from_dict({"frame_id": 1, "at": 0.1, "success": True}, (640, 480))
        with self.assertRaisesRegex(ValueError, "DETECTION"):
            Frame.from_dict({"frame_id": 1, "at": 0.1,
                             "detections": [{"label": "ordinary", "bbox": [1, 2], "score": 0.9}]},
                            (640, 480))

    def test_tracker_confirms_only_repeated_track(self):
        tracker = Tracker(confirm_frames=2)
        first = Frame(1, 1.0, [Detection("ordinary", (10, 10, 20, 20), 0.9)])
        second = Frame(2, 1.1, [Detection("ordinary", (11, 10, 20, 20), 0.9)])
        tracker.update(first)
        self.assertFalse(first.detections[0].confirmed)
        tracker.update(second)
        self.assertTrue(second.detections[0].confirmed)
        self.assertEqual(first.detections[0].tid, second.detections[0].tid)


if __name__ == "__main__":
    unittest.main()
