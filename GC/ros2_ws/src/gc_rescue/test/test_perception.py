"""Stage transitions consume only newly captured observations for that stage."""
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.chassis import STOP, VISION, ZERO
from gc_rescue.core import Detection, Frame
from gc_rescue.mission import MissionController
from gc_rescue.perception import perception_mode_for_phase


class StagePerceptionTest(unittest.TestCase):
    def make(self, phase="SEARCH"):
        cfg = {"stage_perception": True, "frame_timeout_s": .5, "confidence": .65,
               "confirm_frames": 2, "search_direction": "right", "search_angular_rps": .3}
        self.chassis = NS(mode=VISION, stopped=True, command=Mock(),
                          request_mode=Mock(return_value=(True, "ACCEPTED")))
        self.controller = MissionController(cfg, NS(error=""), self.chassis,
                                            None, NS(idle=True, status=""))
        self.controller._transition("00", phase, 100.)
        return self.controller

    @staticmethod
    def frame(mode, frame_id=1, at=100.1):
        return Frame(frame_id, at, width=640, height=480, perception_mode=mode)

    def test_shared_mapping_supports_both_mission_entrypoints(self):
        for phase in ("PICKUP", "SET_VISION", "SEARCH", "ALIGN", "ALIGN_RECHECK",
                      "OPEN_FOR_APPROACH", "APPROACH_GRIP", "GRIP_STOP", "GRIP_RECHECK",
                      "CLOSE", "OBSTACLE_BACK"):
            self.assertEqual(perception_mode_for_phase(phase), "materials")
        for phase in ("DOCK_MODE", "DOCK_ALIGN", "DOCK_EXIT_STOP", "DROP_STOP"):
            self.assertEqual(perception_mode_for_phase(phase), "docking")
        self.assertEqual(perception_mode_for_phase("FIRST_GREEN_CHECK"), "verify_first_green")
        for phase in ("WAIT", "WAIT_MATCH", "START_CLOSE", "CARRY", "NAV_DELIVERY", "RELEASE"):
            self.assertEqual(perception_mode_for_phase(phase), "idle")

    def test_frame_preserves_optional_mode_and_rejects_unknown_modes(self):
        raw = {"frame_id": 1, "at": 1.}
        self.assertIsNone(Frame.from_dict(raw, (640, 480)).perception_mode)
        raw["perception_mode"] = "docking"
        self.assertEqual(Frame.from_dict(raw, (640, 480)).perception_mode, "docking")
        for invalid in ("all", 1, [], {}):
            raw["perception_mode"] = invalid
            with self.assertRaisesRegex(ValueError, "PERCEPTION_MODE"):
                Frame.from_dict(raw, (640, 480))

    def test_wrong_stage_waits_at_zero_without_consuming_frame(self):
        c = self.make()
        c.tick(self.frame("idle"), 100.1)
        self.assertEqual(c.phase, "SEARCH")
        self.assertEqual(c.last_frame_id, -1)
        self.chassis.command.assert_called_once_with(VISION, ZERO, 100.1)
        self.assertTrue(c.perception_waiting)

    def test_matching_mode_requires_capture_after_switch_then_resumes_search(self):
        c = self.make()
        c.tick(self.frame("materials", at=99.99), 100.1)
        self.assertEqual(c.last_frame_id, -1)
        c.tick(self.frame("materials", frame_id=2, at=100.11), 100.12)
        self.assertEqual(c.last_frame_id, 2)
        self.assertEqual(c.no_target_frames, 1)
        self.assertFalse(c.perception_waiting)
        self.assertLess(self.chassis.command.call_args.args[1].angular_z, 0)

    def test_switch_timeout_does_not_wait_forever_on_fresh_wrong_mode(self):
        c = self.make()
        c.tick(self.frame("idle", at=101.01), 101.01)
        self.assertEqual(c.phase, "SAFE_HOLD")
        self.assertEqual(c.reason, "PERCEPTION_MODE_SWITCH_TIMEOUT:materials")

    def test_stale_or_invalid_frames_keep_original_fail_closed_behavior(self):
        for frame in (None, self.frame("materials", at=99.),
                      Frame(1, 100.1, quality="INVALID", perception_mode="materials")):
            c = self.make()
            c.tick(frame, 100.1)
            self.assertEqual((c.phase, c.reason), ("SAFE_HOLD", "PERCEPTION_LOST_OR_INVALID"))

    def test_same_mode_phase_change_preserves_source_capture_gate(self):
        c = self.make()
        c._transition("01", "ALIGN", 100.2)
        self.assertEqual(c.perception_mode_since, 100.)
        c._transition("03", "DOCK_MODE", 100.3)
        self.assertEqual(c.perception_mode_since, 100.3)
        c._transition("03", "DOCK_ALIGN", 100.4)
        self.assertEqual(c.perception_mode_since, 100.3)

    def test_first_green_check_requires_new_stage_frames_after_open_done(self):
        c = self.make("FIRST_GREEN_CHECK")
        c.task = {"id": 7, "mode": "A"}
        for mode, at in (("materials", 100.1), ("verify_first_green", 99.99)):
            frame = self.frame(mode, at=at)
            frame.detections = [Detection("ordinary", (10, 10, 20, 20), .99, confirmed=True)]
            frame.purple_regions = [(0, 0, 100, 100)]
            c.tick(frame, 100.1)
            self.assertEqual(c.delivery_check_frames, 0)
            self.assertFalse(c.placement_confirmed)
        for frame_id, at in ((2, 100.2), (2, 100.2), (3, 100.3)):
            frame = self.frame("verify_first_green", frame_id, at)
            frame.detections = [Detection("ordinary", (10, 10, 20, 20), .99, confirmed=True)]
            frame.purple_regions = [(0, 0, 100, 100)]
            c.tick(frame, at)
            if frame_id == 2:
                self.assertEqual(c.delivery_check_frames, 1)
                self.assertFalse(c.placement_confirmed)
        self.assertEqual(c.phase, "RETURN_MODE")
        self.assertTrue(c.placement_confirmed)


if __name__ == "__main__":
    unittest.main()
