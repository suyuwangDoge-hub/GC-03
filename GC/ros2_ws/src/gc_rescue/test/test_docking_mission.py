"""Pure mission handover tests; no ROS graph, camera, serial or motors."""
from pathlib import Path
import sys
import unittest
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.chassis import STOP, VISION
from gc_rescue.mission import MissionController
from gc_rescue.protocol import GRIP


class Actions:
    error = ""

    def __init__(self):
        self.requests = []
        self.reply = "PENDING"

    def request(self, command, value, now):
        self.requests.append((command, value))
        return len(self.requests)

    def status(self, token):
        return self.reply


class Chassis:
    mode, stopped, navigation_active = STOP, True, False
    last_feedback_at, healthy = 10.0, True

    def command(self, source, twist, now):
        self.last = twist

    def request_mode(self, mode, now, **kwargs):
        self.mode = mode
        return True, "TEST_GRANTED"

    def feedback_fresh(self, now, timeout):
        return self.healthy and 0 <= now-self.last_feedback_at <= timeout


class HandoverTest(unittest.TestCase):
    def make(self, mode="B"):
        vision = {"camera": {"image_size": [640, 480]},
                  "roi2_px": [200, 150, 200, 100], "roi3_px": [100, 300, 400, 40],
                  "docking": {"confirm_frames": 2}}
        self.actions, self.chassis = Actions(), Chassis()
        nav = SimpleNamespace(status="ACTIVE", reason="", idle=True)
        c = MissionController({"vision": vision, "frame_timeout_s": .5, "confirm_frames": 2},
                              self.actions, self.chassis, None, nav)
        c.task = {"id": 7, "mode": mode}
        return c

    def test_nav_success_alone_never_opens_gripper(self):
        c = self.make()
        c.phase = "NAV_DELIVERY"
        for status in ("SUCCEEDED", "WAITING_PLACEMENT"):
            c.navigation.status = status
            c._navigation_step(10.0)
            self.assertEqual(c.phase, "NAV_DELIVERY")
        c.navigation.status = "ARRIVED_ENTRY"
        c._navigation_step(10.0)
        self.assertEqual(c.phase, "NAV_STOP")
        self.assertEqual(self.actions.requests, [])

    def test_rear_stop_still_requires_stop_mode_before_release(self):
        c = self.make()
        c.phase = "DOCK_EXIT_STOP"
        self.chassis.mode = VISION
        self.chassis.stopped = False
        c._navigation_step(10.0)
        self.assertEqual(c.phase, "DOCK_EXIT_STOP")
        self.assertEqual(self.actions.requests, [])
        self.chassis.stopped = True
        c._navigation_step(10.0)
        self.assertEqual(c.phase, "PLACE_OPEN")

    def test_release_completion_finishes_without_external_delivery_result(self):
        c = self.make()
        c.phase = "PLACE_OPEN"
        c._navigation_step(10.0)
        self.assertEqual(self.actions.requests, [(GRIP, 0)])
        self.actions.reply = "DONE"
        c._navigation_step(10.1)
        self.assertEqual(c.phase, "RETURN_MODE")
        self.assertTrue(c.placement_confirmed)

    def test_first_green_still_requires_camera_check_after_release(self):
        c = self.make("A")
        c.phase = "PLACE_OPEN"
        c._navigation_step(10.0)
        self.actions.reply = "DONE"
        c._navigation_step(10.1)
        self.assertEqual(c.phase, "FIRST_GREEN_CHECK")
        self.assertFalse(c.first_done)
        self.assertFalse(c.placement_confirmed)

    def test_expired_mcu_feedback_prevents_release(self):
        c = self.make()
        c.phase = "PLACE_OPEN"
        c._navigation_step(11.0)
        self.assertEqual(c.phase, "SAFE_HOLD")
        self.assertEqual(self.actions.requests, [])


if __name__ == "__main__":
    unittest.main()
