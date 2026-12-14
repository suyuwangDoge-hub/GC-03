import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.chassis import STOP, VISION
from gc_rescue.core import Detection, Frame
from gc_rescue.mission import MissionController


class FakeActions:
    error = ""
    def __init__(self): self.requests = []
    def request(self, command, value, now):
        self.requests.append((command, value, now))
        return len(self.requests)
    def status(self, token): return "PENDING"


class FakeChassis:
    def __init__(self):
        self.mode, self.stopped, self.requests, self.commands = STOP, True, [], []
    def command(self, *args):
        self.commands.append(args)
        return True
    def request_mode(self, mode, now, **kwargs):
        self.requests.append((mode, now, kwargs))
        self.mode = mode
        return True, "ALREADY_ACTIVE"


class FakeMotion:
    def __init__(self): self.status, self.requests = "", []
    def request(self, *args):
        self.requests.append(args)
        return len(self.requests)


class FakeNavigation:
    idle, status, reason = True, "", ""
    def __init__(self): self.contexts, self.goals = [], []
    def set_match_context(self, team, zone):
        self.contexts.append((team, zone))
        return True
    def send_goal(self, goal, task_id, frame, goal_id):
        self.goals.append((goal, task_id, frame, goal_id))
        return True
    def cancel(self): self.idle = True


class FakeVerifier:
    def request(self, *args, **kwargs): pass
    def snapshot(self, now):
        from gc_rescue.openmv import Verification
        return Verification(0, "UNKNOWN", "OFFLINE", {}, 0, 0.0, -1, now, 0)


def config(armed=False):
    return {
        "frame_timeout_s": 0.5, "confidence": 0.65, "camera_center_x": None,
        "fine_center_px": 5, "confirm_frames": 4, "fine_turn_min_deg": 0.5,
        "fine_turn_max_deg": 5, "fine_turn_max_tries": 3, "pixel_to_deg": 1.0,
        "turn_sign": -1, "search_direction": "right", "search_timeout_s": 45,
        "search_linear_mps": 0.05, "search_angular_rps": 0.3, "search_rotation_s": 1,
        "purple_filter_margin_px": 18, "front_roi_px": [1, 1, 10, 10],
        "capture_roi_px": [1, 1, 10, 10], "approach_mps": 0.04,
        "obstacle_back_m": 0.08, "obstacle_turn_deg": 20, "retreat_mps": 0.04,
        "openmv_stable_frames": 3, "openmv_timeout_s": 2,
        "navigation": {"frame_id": "map", "team_goals": {
            "red": {"safe_zone": None, "dropoff": {"materials": None, "casualty": None}},
            "blue": {"safe_zone": None, "dropoff": {"materials": None, "casualty": None}}},
            "return_goal": None},
        "arming": {"model_verified": armed, "hik_camera_verified": armed,
                   "material_colors_verified": armed, "camera_geometry_verified": armed,
                   "mechanism_verified": armed, "openmv_verified": armed,
                   "mcu_v2_verified": armed, "navigation_goals_verified": armed,
                   "journal_ready": armed},
    }


class MissionTests(unittest.TestCase):
    def make_controller(self, cfg=None):
        self.actions, self.chassis = FakeActions(), FakeChassis()
        self.navigation = FakeNavigation()
        self.controller = MissionController(cfg or config(), self.actions, self.chassis,
                                            FakeMotion(), self.navigation, FakeVerifier())
        return self.controller

    def make_alignment_controller(self):
        cfg = config()
        cfg.update({"camera_center_x": 720, "fine_center_px": 8,
                    "coarse_center_px": 30, "fine_turn_min_deg": 0.1,
                    "fine_turn_max_deg": 10.0, "fine_turn_max_tries": 7,
                    "pixel_to_deg": 0.03108850, "turn_sign": -1,
                    "grasp_roi_px": [333, 823, 1041, 245]})
        controller = self.make_controller(cfg)
        controller.state, controller.phase = "01", "ALIGN"
        controller.target_id, controller.reserved_mode = 1, "A"
        return controller

    @staticmethod
    def alignment_frame(dx, frame_id=1, at=1.0):
        target = Detection("ordinary", (720 + dx - 10, 200, 20, 20), 0.99,
                           tid=1, hits=4, confirmed=True)
        return Frame(frame_id, at, [target], width=1440, height=1080)

    def test_small_alignment_errors_request_calibrated_subdegree_turns_in_both_directions(self):
        for dx, expected in ((15, -0.4663275), (-15, 0.4663275)):
            with self.subTest(dx=dx):
                c = self.make_alignment_controller()
                c._vision_step(self.alignment_frame(dx), 1.0)
                kind, degrees, task_id = c.motion.requests[0]
                self.assertEqual(kind, "ROTATE_DEG")
                self.assertAlmostEqual(degrees, expected)
                self.assertLess(abs(degrees), 1.0)
                self.assertEqual(task_id, c.task_id)
                self.assertEqual(c.align_tries, 1)

    def test_alignment_above_coarse_threshold_still_uses_calibrated_turn(self):
        c = self.make_alignment_controller()
        c._vision_step(self.alignment_frame(50), 1.0)
        self.assertAlmostEqual(c.motion.requests[0][1], -1.554425)

    def test_large_alignment_errors_are_capped_at_ten_degrees_with_correct_direction(self):
        for dx, expected in ((400, -10.0), (-400, 10.0)):
            with self.subTest(dx=dx):
                c = self.make_alignment_controller()
                c._vision_step(self.alignment_frame(dx), 1.0)
                self.assertEqual(c.motion.requests[0][1], expected)

    def test_alignment_turn_respects_configured_protocol_minimum(self):
        c = self.make_alignment_controller()
        c.cfg["fine_center_px"] = 0.5
        c._vision_step(self.alignment_frame(1), 1.0)
        self.assertEqual(c.motion.requests[0][1], -0.1)

    def test_aligned_target_requires_stable_frames_and_does_not_request_minimum_turn(self):
        for dx in (-8, 0, 8):
            with self.subTest(dx=dx):
                c = self.make_alignment_controller()
                for frame_id in range(1, c.cfg["confirm_frames"] + 1):
                    c._vision_step(self.alignment_frame(dx, frame_id), 1.0)
                self.assertEqual(c.phase, "OPEN_FOR_APPROACH")
                self.assertEqual(c.motion.requests, [])
                self.assertEqual(c.align_tries, 0)

    def test_pending_alignment_motion_does_not_consume_more_attempts_or_change_turn(self):
        c = self.make_alignment_controller()
        c._vision_step(self.alignment_frame(15), 1.0)
        for frame_id, dx in ((2, -50), (3, 15), (4, 50)):
            c._vision_step(self.alignment_frame(dx, frame_id), 1.0 + frame_id * 0.01)
        self.assertEqual(len(c.motion.requests), 1)
        self.assertAlmostEqual(c.motion.requests[0][1], -0.4663275)
        self.assertEqual(c.align_tries, 1)

    def test_seventh_alignment_turn_is_allowed_but_eighth_is_held(self):
        c = self.make_alignment_controller()
        c.align_tries = 6
        c._vision_step(self.alignment_frame(15), 1.0)
        self.assertEqual(c.align_tries, 7)
        self.assertEqual(len(c.motion.requests), 1)

        # Finish the measured movement and restore visual ownership before
        # presenting another off-center frame. Polling the same movement is
        # not an additional correction attempt.
        c.on_motion_result(c.motion_token, "DONE")
        c._vision_step(self.alignment_frame(15, 2, 1.1), 1.1)
        c.on_mode_result(VISION, True, True)
        c._vision_step(self.alignment_frame(15, 3, 1.2), 1.2)
        self.assertEqual(c.phase, "ALIGN_RECHECK")
        c._vision_step(self.alignment_frame(15, 4, 1.3), 1.3)
        c._vision_step(self.alignment_frame(15, 5, 1.4), 1.4)
        self.assertEqual(c.phase, "SAFE_HOLD")
        self.assertEqual(c.reason, "ALIGNMENT_LIMIT")
        self.assertEqual(len(c.motion.requests), 1)
        self.assertEqual(c.align_tries, 7)

    def test_approach_with_small_heading_changes_keeps_driving_straight(self):
        for dx in (-50, -15, 15, 50):
            with self.subTest(dx=dx):
                c = self.make_alignment_controller()
                c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
                c._vision_step(self.alignment_frame(dx), 1.0)
                self.assertEqual(c.phase, "APPROACH_GRIP")
                self.assertEqual(c.motion.requests, [])
                source, cmd, _ = c.chassis.commands[-1]
                self.assertEqual(source, VISION)
                self.assertEqual((cmd.linear_x, cmd.linear_y, cmd.angular_z), (0.04, 0, 0))

    def test_approach_large_heading_change_stops_before_realigning_without_resetting_limit(self):
        for dx in (-100, 100):
            with self.subTest(dx=dx):
                c = self.make_alignment_controller()
                c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
                c.align_tries = 3
                c.stable_frames = {("aligned", 1): (4, 10)}
                c._vision_step(self.alignment_frame(dx), 1.0)
                self.assertEqual(c.phase, "ALIGN")
                self.assertEqual(c.reason, "APPROACH_ANGLE_CHANGED")
                self.assertEqual(c.align_tries, 3)
                self.assertEqual(c.stable_frames, {})
                self.assertEqual(c.motion.requests, [])
                cmd = c.chassis.commands[-1][1]
                self.assertEqual((cmd.linear_x, cmd.linear_y, cmd.angular_z), (0, 0, 0))

    def test_approach_realign_threshold_is_configurable(self):
        c = self.make_alignment_controller()
        c.cfg["approach_realign_deg"] = 5.0
        c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
        c._vision_step(self.alignment_frame(100), 1.0)
        self.assertEqual(c.phase, "APPROACH_GRIP")
        self.assertEqual(c.chassis.commands[-1][1].linear_x, 0.04)

    def test_approach_target_loss_keeps_existing_safe_hold(self):
        c = self.make_alignment_controller()
        c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
        frame = self.alignment_frame(15)
        frame.detections = []
        c._vision_step(frame, 1.0)
        self.assertEqual((c.phase, c.reason), ("SAFE_HOLD", "TARGET_LOST_BEFORE_GRASP_ROI"))
        self.assertEqual(c.actions.requests, [])
        self.assertEqual(c.motion.requests, [])

    def test_grasp_roi_still_stops_and_rechecks_a_small_heading_change(self):
        c = self.make_alignment_controller()
        c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
        frame = self.alignment_frame(15)
        frame.detections[0].bbox = (725, 900, 20, 20)
        c._vision_step(frame, 1.0)
        self.assertEqual(c.phase, "GRIP_STOP")
        self.assertEqual(c.actions.requests, [])
        cmd = c.chassis.commands[-1][1]
        self.assertEqual((cmd.linear_x, cmd.linear_y, cmd.angular_z), (0, 0, 0))

    def test_grasp_recheck_rejects_large_lateral_jump_even_if_still_inside_roi(self):
        c = self.make_alignment_controller()
        c.phase, c.chassis.mode = "GRIP_RECHECK", VISION
        frame = self.alignment_frame(100)
        frame.detections[0].bbox = (810, 900, 20, 20)
        c._vision_step(frame, 1.0)
        self.assertEqual(c.phase, "ALIGN")
        self.assertEqual(c.actions.requests, [])

    def test_visible_obstacle_takes_priority_over_large_approach_heading_change(self):
        c = self.make_alignment_controller()
        c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
        frame = self.alignment_frame(100)
        frame.obstacles = [(100, 100, 40, 40)]
        c.tick(frame, 1.0)
        self.assertEqual(c.phase, "OBSTACLE_STOP")
        self.assertEqual(c.reason, "VISIBLE_OBSTACLE")
        self.assertEqual(c.motion.requests, [])
        self.assertEqual(c.align_tries, 0)

    def test_invalid_approach_angle_configuration_stops_instead_of_driving(self):
        c = self.make_alignment_controller()
        c.cfg["approach_realign_deg"] = float("nan")
        c.phase, c.chassis.mode = "APPROACH_GRIP", VISION
        c._vision_step(self.alignment_frame(15), 1.0)
        self.assertEqual((c.phase, c.reason), ("SAFE_HOLD", "APPROACH_ALIGNMENT_CONFIG_INVALID"))
        cmd = c.chassis.commands[-1][1]
        self.assertEqual((cmd.linear_x, cmd.linear_y, cmd.angular_z), (0, 0, 0))

    def test_start_context_is_sent_before_readiness_gate_and_no_action_is_started(self):
        c = self.make_controller()
        c.phase = "WAIT_MATCH"
        self.assertTrue(c.on_match_data("red", 3, start=True))
        c.tick(None, 1.0)
        self.assertEqual(self.navigation.contexts, [("red", 3)])
        self.assertEqual(c.phase, "SAFE_HOLD")
        self.assertTrue(c.reason.startswith("NOT_ARMED:"))
        self.assertEqual(self.actions.requests, [])

    def test_navigation_context_waits_for_start_event(self):
        c = self.make_controller()
        c.phase = "WAIT_MATCH"
        c.on_match_data("blue", 2, start=False)
        c.tick(None, 1.0)
        self.assertEqual(self.navigation.contexts, [])
        self.assertEqual(c.phase, "WAIT_MATCH")

    def test_stale_goal_result_cannot_complete_new_navigation_goal(self):
        c = self.make_controller()
        c.nav_task_id, c.nav_goal_id = 10, 4
        c.on_nav_result(10, 3, "SUCCEEDED")
        self.assertEqual(c.navigation.status, "")
        c.on_nav_result(10, 4, "SUCCEEDED")
        self.assertEqual(c.navigation.status, "SUCCEEDED")
        self.assertTrue(c.navigation.idle)

    def test_team_and_zone_are_locked_after_start(self):
        c = self.make_controller()
        c.on_match_data("blue", 2, start=True)
        self.assertFalse(c.on_match_data("red", 2, start=True))
        self.assertFalse(c.on_match_data("blue", 4, start=True))
        self.assertEqual((c.team, c.start_zone), ("blue", 2))


if __name__ == "__main__":
    unittest.main()
