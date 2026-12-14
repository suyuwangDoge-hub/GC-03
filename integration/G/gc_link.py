"""Single-HIK pickup adapter for G's one chassis/IMU owner.

Material selection and image decisions stay in the current gc_rescue controller.
This adapter ends at the stopped pickup handover; G owns delivery and its result.
"""
import math

from gc_rescue.chassis import STOP, VISION
from gc_rescue.core import Tracker
from gc_rescue.mission import MissionController
from gc_rescue.protocol import GRIP, ROTATE_MDEG
from field_motion import ZERO, clip, wrap


class Motion:
    """Report host-measured IMU/odometry completion, never a fabricated MCU DONE."""

    def __init__(self, actions=None):
        self.actions = actions
        self.status = ''
        self.active = False
        self.sequence = 0

    def request(self, kind, value, task_id):
        if self.active:
            raise RuntimeError('Measured motion already active')
        if kind not in ('ROTATE_DEG', 'DRIVE_DISTANCE_M') or not math.isfinite(value):
            raise ValueError('Unsupported measured motion')
        self.kind = kind
        if kind == 'ROTATE_DEG' and self.actions is not None:
            self.token = self.actions.request(ROTATE_MDEG, round(value*1000), self.now)
            self.active, self.status = True, 'ACTIVE'
            return self.token
        self.value = math.radians(value) if kind == 'ROTATE_DEG' else value
        self.start = self.pose
        self.started = self.now
        self.active, self.status = True, 'ACTIVE'
        self.sequence += 1
        return self.sequence

    def step(self, stopped):
        if not self.active:
            return ZERO
        if self.kind == 'ROTATE_DEG' and self.actions is not None:
            self.status = self.actions.status(self.token)
            self.active = self.status != 'DONE' and not self.status.startswith('FAILED')
            return ZERO
        x, y, yaw, _ = self.pose
        x0, y0, yaw0, forward = self.start
        if self.kind == 'ROTATE_DEG':
            error = wrap(yaw0 + self.value - yaw)
            done = abs(error) < math.radians(0.35)
            cmd = (0.0, 0.0, clip(3 * error, 0.35))
        else:
            error = self.value - ((x-x0)*math.cos(forward) + (y-y0)*math.sin(forward))
            done = abs(error) < 0.008
            cmd = (clip(2 * error, 0.08), 0.0, clip(2 * wrap(yaw0-yaw), 0.35))
        if self.now - self.started > 6.0:
            self.active, self.status = False, 'FAILED_TIMEOUT'
            return ZERO
        if done:
            if stopped:
                self.active, self.status = False, 'DONE'
            return ZERO
        return cmd


class Pickup:
    """Adapt current GC pickup to G; no OpenMV, HEAD or inner-claw ROI."""

    def __init__(self, cfg, team, zone, trip, first_done, log, actions=None):
        if team not in (1, 2) or type(first_done) is not bool:
            raise ValueError('Pickup needs the selected team and verified first_done')
        self.mode = VISION
        self.stopped = False
        self.cmd = ZERO
        self.grip = None
        self.error = ''
        self.cargo = None
        self.cargo_task = None
        self.action_sequence = 0
        self.action_value = None
        self.last_tracked_frame_id = -1
        self.motion = Motion(actions)
        tracking = cfg.get('tracking', {})
        self.tracker = Tracker(
            confirm_frames=cfg['confirm_frames'],
            gate_px=tracking.get('gate_px', 55),
            smoothing_alpha=tracking.get('smoothing_alpha', 0.45))
        self.controller = MissionController({**cfg, 'navigation': {}}, actions or self, self,
                                            self.motion, None, log=log)
        c = self.controller
        c.on_match_data('red' if team == 1 else 'blue', zone, start=True)
        c.task_id = trip
        c.first_done = first_done
        c._transition('00', 'SEARCH', 0)

    def command(self, source, twist, now):
        command = twist.linear_x, twist.linear_y, twist.angular_z
        if source != VISION or not all(math.isfinite(v) for v in command):
            raise ValueError('Invalid pickup velocity')
        self.cmd = command if self.mode == VISION else ZERO

    def request_mode(self, mode, now, **unused):
        self.cmd = ZERO
        if mode not in (STOP, VISION):
            return False, 'Delivery is owned by G'
        return True, 'WAITING_FOR_STOPPED_FEEDBACK'

    def request(self, command, value, now):
        if command != GRIP or value not in (0, 1):
            raise ValueError('Only gripper open/close is available')
        if not self.stopped:
            raise RuntimeError('Gripper request before stopped feedback')
        self.cmd = ZERO
        self.action_sequence += 1
        self.action_value = self.grip = value
        self.sent = now
        return self.action_sequence

    def status(self, token):
        if token != self.action_sequence:
            return 'FAILED_STALE_GRIP_TOKEN'
        # These legacy bits report the commanded servo endpoint. They do not
        # prove object capture and are not an ACK/DONE transaction protocol.
        if self.feedback & (2 << self.action_value) and self.now - self.sent >= 0.10:
            self.grip = None
            return 'DONE'
        if self.now - self.sent > 2:
            self.grip = None
            return 'FAILED_SERVO_TIMEOUT'
        return 'ACTIVE'

    def _service_motion(self, now):
        """Continue STOP-owned motion without the vision-mode gate rejecting it."""
        c = self.controller
        kind, value = c.motion_signature
        if c._request_motion(kind, value, now):
            if c.phase in ('ALIGN', 'ALIGN_RECHECK'):
                c._transition('01', 'ALIGN_RECHECK', now, 'ALIGN_TURN_COMPLETE')
            elif c.phase == 'OBSTACLE_BACK':
                c._transition(c.state, 'OBSTACLE_TURN', now)
            elif c.phase == 'OBSTACLE_TURN':
                c._transition('00', 'SEARCH', now, 'OBSTACLE_CLEARED')
            else:
                c._hold(now, 'UNEXPECTED_MEASURED_MOTION_PHASE')

    def step(self, frame, now, odom, yaw, feedback):
        c = self.controller
        self.now = c.now = self.motion.now = now
        self.motion.pose = odom[0], odom[1], yaw, odom[2]
        self.feedback, self.stopped = feedback, bool(feedback & 1)
        if c.mode_request is not None and self.stopped:
            c.on_mode_result(c.mode_request, True, True)

        valid = (frame is not None and frame.quality == 'OK'
                 and 0 <= now-frame.at <= c.cfg['frame_timeout_s'])
        new_frame = valid and frame.frame_id > c.last_frame_id
        if valid and frame.frame_id > self.last_tracked_frame_id:
            self.tracker.update(frame)
            self.last_tracked_frame_id = frame.frame_id

        if not valid:
            c._hold(now, 'PERCEPTION_LOST_OR_INVALID')
        elif c.phase in ('SAFE_HOLD', 'FAULT_HOLD'):
            c.tick(frame, now)
        elif c.phase == 'TO_NAV_STOP':
            # Never enter GC's navigation states: G owns the entire transfer.
            self.cmd = ZERO
            if self.stopped:
                self.cargo = c.task['mode']
                self.cargo_task = dict(c.task)
        elif c.motion_signature is not None:
            if new_frame:
                c._fresh_frame(frame, now)
            self._service_motion(now)
        elif not new_frame and c.phase in ('OPEN_FOR_APPROACH', 'CLOSE'):
            # Action feedback is serviced even between camera frames. These
            # phases use no new visual evidence; ROI recheck still requires a
            # later unique frame in the ordinary controller tick.
            c._vision_step(frame, now)
        else:
            c.tick(frame, now)

        if c.phase in ('SAFE_HOLD', 'FAULT_HOLD'):
            self.error = c.reason or 'Pickup controller held'
            self.cmd = ZERO
            self.motion.active = False
            self.grip = None
            return ZERO
        if self.cargo is not None or c.phase == 'TO_NAV_STOP':
            self.cmd = ZERO
            return ZERO
        if self.motion.active:
            return self.motion.step(self.stopped)
        return self.cmd if self.mode == VISION else ZERO
