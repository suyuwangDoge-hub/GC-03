import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gc_rescue.chassis import ChassisManager, NAVIGATION, STOP, VISION, Twist, ZERO


class ChassisTests(unittest.TestCase):
    def test_mode_handoff_requires_new_zero_feedback(self):
        manager = ChassisManager()
        manager.set_health(camera=True)
        manager.mcu_feedback(True, 1.0)
        accepted, _ = manager.request_mode(VISION, 1.1)
        self.assertTrue(accepted)
        self.assertEqual(manager.tick(1.2), ZERO)
        self.assertEqual(manager.mode, STOP)
        manager.mcu_feedback(True, 1.21)
        manager.tick(1.22)
        self.assertEqual(manager.mode, VISION)

    def test_only_granted_source_controls_and_velocity_is_limited(self):
        manager = ChassisManager(max_linear=0.2, max_angular=0.5)
        manager.set_health(camera=True)
        manager.mcu_feedback(True, 0.0)
        manager.request_mode(VISION, 0.1)
        manager.mcu_feedback(True, 0.11)
        manager.tick(0.12)
        self.assertFalse(manager.command(NAVIGATION, Twist(0.1, 0, 0), 0.13))
        self.assertTrue(manager.command(VISION, Twist(2.0, 0, 1.0), 0.13))
        output = manager.tick(0.14)
        self.assertEqual(output, Twist(0.2, 0, 0.5))

    def test_stale_source_and_remote_control_force_stop(self):
        manager = ChassisManager(command_timeout=0.2)
        manager.set_health(camera=True)
        manager.mcu_feedback(True, 0.0)
        manager.request_mode(VISION, 0.01)
        manager.mcu_feedback(True, 0.02)
        manager.tick(0.03)
        manager.command(VISION, Twist(0.1, 0, 0), 0.04)
        self.assertEqual(manager.tick(0.3), ZERO)
        self.assertEqual(manager.mode, STOP)
        manager.mcu_feedback(True, 0.31, rc_active=True)
        self.assertEqual(manager.tick(0.32), ZERO)
        self.assertEqual(manager.request_mode(VISION, 0.33)[0], False)

    def test_navigation_handoff_requires_goal_cancel_confirmation(self):
        manager = ChassisManager()
        manager.set_health(nav=True, scan=True, odom=True, tf=True)
        manager.mcu_feedback(True, 0.0)
        manager.request_mode(NAVIGATION, 0.01)
        manager.mcu_feedback(True, 0.02)
        manager.tick(0.03)
        self.assertEqual(manager.request_mode(STOP, 0.04)[1], "NAVIGATION_GOAL_NOT_CANCELLED")


if __name__ == "__main__":
    unittest.main()
