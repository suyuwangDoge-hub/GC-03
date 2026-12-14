"""Execute the real G handoff methods with test ports, without ROS or hardware.

Only the selected methods are compiled from rescue_match.py's AST. This does
not import a fake rclpy runtime, start a ROS node, or open any device.
"""
import ast
import json
import math
from pathlib import Path
import sys
from types import SimpleNamespace as NS
import unittest
from unittest.mock import Mock


ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT/'GC/ros2_ws/src/gc_rescue'))
from gc_rescue.core import Frame, Tracker
from gc_rescue.perception import PERCEPTION_SWITCH_TIMEOUT_S, perception_mode_for_phase


class TestTwist:
    def __init__(self):
        self.linear = NS(x=0., y=0.)
        self.angular = NS(z=0.)


def handoff_methods():
    source = ROOT/'integration/G/rescue_match.py'
    module = ast.parse(source.read_text(encoding='utf-8'))
    original = next(item for item in module.body
                    if isinstance(item, ast.ClassDef) and item.name == 'Match')
    methods = [item for item in original.body if isinstance(item, ast.FunctionDef)
               and item.name in ('on_frame', 'change', 'perception_blocker', 'tick')]
    mapping = next(item for item in module.body if isinstance(item, ast.FunctionDef)
                   and item.name == 'perception_for_phase')
    harness = ast.ClassDef(name='Harness', bases=[], keywords=[], body=methods, decorator_list=[])
    compiled = ast.fix_missing_locations(ast.Module(body=[mapping, harness], type_ignores=[]))
    namespace = dict(Frame=Frame, ZERO=(0., 0., 0.), json=json, math=math,
                     perception_mode_for_phase=perception_mode_for_phase,
                     PERCEPTION_SWITCH_TIMEOUT_S=PERCEPTION_SWITCH_TIMEOUT_S,
                     Twist=TestTwist, UInt8=lambda **kwargs: NS(**kwargs),
                     String=lambda **kwargs: NS(**kwargs), ROTATE_MDEG=2,
                     enters_bay=Mock(return_value=False), obstructed=Mock(return_value=False))
    exec(compile(compiled, str(source)+' [handoff methods]', 'exec'), namespace)
    return namespace


class PerceptionHandoffTest(unittest.TestCase):
    def setUp(self):
        self.code = handoff_methods()
        self.node = self.code['Harness']()
        node = self.node
        self.now = 100.1
        self.code['time'] = NS(monotonic=lambda: self.now)
        node.state, node.changed = 'CARRY', 99.
        node.perception_mode_since, node.last_tick = 99., 100.
        node.frame_mode, node.vision_waiting = 'idle', False
        node.frame = Frame(1, 100.05, width=1440, height=1080)
        node.reason, node.output = '', (0., 0., 0.)
        node.blocker = Mock(return_value='')
        node.advance = Mock(return_value=(0., 0., 0.))
        node.cfg = {'match_seconds': 180., 'acceleration': .3, 'bay_margin': .02}
        node.started = 95.
        node.mcu = NS(active_request=None)
        node.phase, node.velocity, node.context_pub = Mock(), Mock(), Mock()
        node.get_logger = Mock(return_value=Mock())
        node.last_report = -math.inf
        node.trip, node.zone, node.team, node.slot = 1, 1, 1, ''
        node.cargo_task = None
        node.first_done = node.placement_confirmed = False
        node.docking = NS(phase='ALIGN', reason='')
        node.pickup = NS(controller=NS(phase='SEARCH'))
        node.end = Mock(side_effect=self.end)

    def end(self, reason):
        self.node.state, self.node.reason = 'END', reason

    def select(self, phase):
        self.node.change(phase, self.now)

    def fresh(self, mode, at=None):
        self.node.frame = Frame(2, self.now if at is None else at, width=1440, height=1080)
        self.node.frame_mode = mode

    def test_phase_modes_include_idle_bootstrap_and_docking_stop(self):
        expected = {'WAIT': 'idle', 'READY': 'idle', 'CARRY': 'idle', 'RELEASE': 'idle',
                    'PICKUP': 'materials', 'DOCK_ALIGN': 'docking', 'DOCK_FORWARD': 'docking',
                    'DOCK_STOP': 'docking', 'DOCK_HOLD': 'docking', 'DROP_STOP': 'docking',
                    'FIRST_GREEN_CHECK': 'verify_first_green'}
        for phase, mode in expected.items():
            self.assertEqual(self.code['perception_for_phase'](phase), mode)

    def test_previous_material_frame_stops_without_consuming_or_latching_hold(self):
        self.select('DOCK_ALIGN')
        self.fresh('materials')
        self.node.tick()
        self.node.advance.assert_not_called()
        self.node.end.assert_not_called()
        self.assertEqual(self.node.state, 'DOCK_ALIGN')
        self.assertEqual(self.node.output, (0., 0., 0.))
        context = json.loads(self.node.context_pub.publish.call_args.args[0].data)
        self.assertEqual(context['phase'], 'DOCK_ALIGN')

    def test_matching_mode_still_requires_post_switch_source_frame(self):
        self.select('DOCK_ALIGN')
        self.fresh('docking', at=self.now-.04)
        self.node.tick()
        self.node.advance.assert_not_called()
        self.now += .05
        self.fresh('docking')
        self.node.tick()
        self.node.advance.assert_called_once()
        self.assertFalse(self.node.vision_waiting)
        self.assertEqual(self.node.reason, '')

    def test_same_mode_state_changes_do_not_restart_capture_gate(self):
        self.select('DOCK_ALIGN')
        since = self.node.perception_mode_since
        self.now += .1
        self.fresh('docking', at=self.now-.02)
        self.select('DOCK_STOP')
        self.assertEqual(self.node.perception_mode_since, since)
        self.assertEqual(self.node.perception_blocker(), '')
        self.select('DROP_STOP')
        self.assertEqual(self.node.perception_mode_since, since)

    def test_missing_legacy_mode_is_not_assumed_full_and_times_out(self):
        self.select('PICKUP')
        raw = {'frame_id': 3, 'at': self.now, 'camera_size': [1440, 1080], 'quality': 'OK'}
        self.node.on_frame(NS(data=json.dumps(raw)))
        self.assertIsNotNone(self.node.frame)
        self.assertIsNone(self.node.frame_mode)
        self.node.tick()
        self.node.end.assert_not_called()
        self.now += 1.01
        raw['at'] = self.now
        self.node.on_frame(NS(data=json.dumps(raw)))
        self.node.tick()
        self.node.end.assert_called_once()
        self.assertIn('vision mode switch timeout', self.node.reason)
        self.assertIn('missing mode', self.node.reason)
        self.node.advance.assert_not_called()

    def test_context_keeps_publishing_while_waiting_for_requested_mode(self):
        self.select('FIRST_GREEN_CHECK')
        for delay in (0., .25, .25):
            self.now += delay
            self.fresh('idle')
            self.node.tick()
        self.assertEqual(self.node.context_pub.publish.call_count, 3)
        self.node.advance.assert_not_called()
        self.node.end.assert_not_called()

    def test_hardware_blocker_remains_effective_during_switch(self):
        self.select('DOCK_ALIGN')
        self.fresh('materials')
        self.node.blocker.return_value = 'missing chassis'
        self.node.tick()
        self.node.end.assert_called_once_with('missing chassis')
        self.node.advance.assert_not_called()

    def test_match_deadline_remains_effective_during_switch(self):
        self.select('FIRST_GREEN_CHECK')
        self.fresh('idle')
        self.node.started = self.now-self.node.cfg['match_seconds']
        self.node.tick()
        self.node.end.assert_called_once_with('match time elapsed')
        self.node.advance.assert_not_called()

    def test_autonomous_turn_keeps_swept_path_guard_during_mode_wait(self):
        self.select('DOCK_ALIGN')
        self.fresh('materials')
        self.node.mcu = NS(active_request=(2, 5000), active_token=1,
                           status=Mock(return_value='STARTED'))
        self.node.body = self.node.loaded = [.154, .130, .128]
        self.node.pose = self.node.odom = (0., 0., 0.)
        self.code['enters_bay'].return_value = True
        self.node.tick()
        self.node.advance.assert_not_called()
        self.node.end.assert_called_once_with('Bay clearance reached')
        self.assertEqual(self.node.output, (0., 0., 0.))


class StandalonePerceptionHandoffTest(unittest.TestCase):
    """Exercise standalone GC's real ROS-boundary methods with in-memory ports."""
    def setUp(self):
        source = ROOT/'GC/ros2_ws/src/gc_robot_control/gc_robot_control/mission_node.py'
        tree = ast.parse(source.read_text(encoding='utf-8'))
        original = next(item for item in tree.body
                        if isinstance(item, ast.ClassDef) and item.name == 'MissionNode')
        methods = [item for item in original.body if isinstance(item, ast.FunctionDef)
                   and item.name in ('_observations', '_tick')]
        harness = ast.ClassDef(name='Harness', bases=[], keywords=[], body=methods,
                               decorator_list=[])
        code = ast.fix_missing_locations(ast.Module(body=[harness], type_ignores=[]))
        self.now = 100.1
        namespace = dict(json=json, Frame=Frame,
                         perception_mode_for_phase=perception_mode_for_phase,
                         String=lambda **kwargs: NS(**kwargs),
                         time=NS(monotonic=lambda: self.now))
        exec(compile(code, str(source)+' [handoff methods]', 'exec'), namespace)
        self.node = namespace['Harness']()
        self.node.controller = NS(phase='SEARCH', perception_mode_since=100., tick=Mock())
        self.node.tracker = Tracker(confirm_frames=2)
        self.node.tracking_mode, self.node.last_tracked_frame_id = None, -1
        self.node.last_observation_error, self.node.frame = '', None
        self.node.get_logger = Mock(return_value=Mock())
        self.node.chassis, self.node.context_pub = Mock(), Mock()
        self.node.last_context_phase, self.node.last_context_at = None, -math.inf

    def observe(self, mode, frame_id, at):
        raw = {'frame_id': frame_id, 'at': at, 'perception_mode': mode,
               'camera_size': [640, 480], 'quality': 'OK',
               'detections': [{'label': 'ordinary', 'bbox': [10, 10, 20, 20], 'score': .99}]}
        self.node._observations(NS(data=json.dumps(raw)))

    def test_delayed_or_wrong_mode_frames_do_not_build_tracks(self):
        self.observe('materials', 1, 99.9)
        self.assertEqual(self.node.tracker.tracks, {})
        self.observe('idle', 2, 100.1)
        self.assertEqual(self.node.tracker.tracks, {})
        self.observe('materials', 3, 100.1)
        self.assertEqual(self.node.frame.detections[0].hits, 1)
        self.observe('materials', 3, 100.1)
        self.assertEqual(self.node.last_tracked_frame_id, 3)
        self.assertEqual(next(iter(self.node.tracker.tracks.values()))['hits'], 1)

    def test_first_green_tracker_restarts_after_material_stage(self):
        self.observe('materials', 1, 100.1)
        self.observe('materials', 2, 100.2)
        self.assertTrue(self.node.frame.detections[0].confirmed)
        self.node.controller.phase = 'FIRST_GREEN_CHECK'
        self.node.controller.perception_mode_since = 100.3
        self.observe('materials', 3, 100.31)
        self.assertEqual(self.node.tracker.tracks, {})
        self.observe('verify_first_green', 4, 100.32)
        self.assertFalse(self.node.frame.detections[0].confirmed)
        self.assertEqual(self.node.frame.detections[0].hits, 1)
        self.observe('verify_first_green', 5, 100.4)
        self.assertTrue(self.node.frame.detections[0].confirmed)

    def test_context_publishes_phase_immediately_and_repeats_every_point_two_seconds(self):
        self.node._tick()
        context = json.loads(self.node.context_pub.publish.call_args.args[0].data)
        self.assertEqual(context, {'phase': 'SEARCH', 'perception_mode': 'materials'})
        self.now += .1
        self.node._tick()
        self.assertEqual(self.node.context_pub.publish.call_count, 1)
        self.node.controller.phase = 'DOCK_ALIGN'
        self.node._tick()
        self.assertEqual(self.node.context_pub.publish.call_count, 2)
        self.assertEqual(json.loads(self.node.context_pub.publish.call_args.args[0].data)
                         ['perception_mode'], 'docking')
        self.now += .21
        self.node._tick()
        self.assertEqual(self.node.context_pub.publish.call_count, 3)


if __name__ == '__main__':
    unittest.main()
