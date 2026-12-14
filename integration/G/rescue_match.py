#!/usr/bin/env python3
"""Single owner of mission/cmd_vel. Nav2, GC and the MCU never drive in parallel."""
import json
import math
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped, Twist, Vector3Stamped
from nav2_msgs.action import ComputePathToPose, NavigateToPose
from nav_msgs.msg import OccupancyGrid, Odometry
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan
from std_msgs.msg import Bool, String, UInt8, UInt16
from tf2_ros import Buffer, TransformException, TransformListener
import yaml

from gc_rescue.core import Frame, Tracker, contains
from gc_rescue.docking import DockingController
from gc_rescue.protocol import ROTATE_MDEG
from gc_rescue.perception import PERCEPTION_SWITCH_TIMEOUT_S, perception_mode_for_phase
from gc_robot_control.mission_node import McuActionPort
from field_motion import (ZERO, clip, enters_bay, destination, follow, heading, limit_xy,
                          observation, obstacle_cells, obstructed, wrap)
from gc_link import Pickup


def perception_for_phase(phase):
    return perception_mode_for_phase(phase)


def planar(position, q):
    return (position.x, position.y, math.atan2(2*(q.w*q.z + q.x*q.y), 1-2*(q.y*q.y + q.z*q.z)))


class Match(Node):
    def __init__(self):
        super().__init__('rescue_match')
        self.cfg = {}
        for key in ('point_A', 'point_B', 'point_C', 'point_D', 'loaded_bounds',
                    'observation_radius', 'max_speed', 'max_wz', 'yaw_kp', 'yaw_tolerance',
                    'yaw_gate', 'point_tolerance', 'lookahead', 'acceleration', 'entry_speed',
                    'bay_margin', 'entry_max_travel', 'reverse_distance', 'match_seconds',
                    'first_green_check_timeout_s'):
            self.cfg[key] = self.declare_parameter(key, [0.0] if key in ('point_A', 'point_B', 'point_C', 'point_D')
                                                   or key == 'loaded_bounds' else 0.0).value
        cfg = self.cfg
        for key, val in cfg.items():
            if key.startswith('point_') and key != 'point_tolerance':
                if len(val) != 2 or not all(abs(x) < 1.5 for x in val):
                    raise ValueError(key)
            elif key == 'loaded_bounds':
                if len(val) != 3 or not all(0 < x < 1 for x in val):
                    raise ValueError(key)
            elif not (0 < val < math.inf):
                raise ValueError(key)
        self.body = self.declare_parameter('body_bounds', [.154, .130, .128]).value
        if len(self.body) != 3 or min(self.body) <= 0:
            raise ValueError('body_bounds must enclose base_link')
        self.loaded = [max(a, b) for a, b in zip(self.body, cfg['loaded_bounds'])]
        self.gc = yaml.safe_load(Path(self.declare_parameter('gc_config', '').value)
                                 .read_text(encoding='utf-8'))['mission']
        self.vision_path = self.declare_parameter('vision_config', '').value
        self.vision = yaml.safe_load(Path(self.vision_path).read_text(encoding='utf-8'))
        self.gc['grasp_roi_px'] = self.vision.get('grasp_roi_px')
        self.gc['roi2_px'] = self.vision.get('roi2_px')
        self.gc['roi3_px'] = self.vision.get('roi3_px')
        self.gc['tracking'] = self.vision.get('tracking', {})
        self.expected_image_size = self.vision.get('camera', {}).get('image_size')
        self.docking = DockingController(self.vision)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.nav = ActionClient(self, NavigateToPose, 'navigate_to_pose')
        self.planner = ActionClient(self, ComputePathToPose, 'compute_path_to_pose')
        self.velocity = self.create_publisher(Twist, 'mission/cmd_vel', 1)
        self.phase = self.create_publisher(UInt8, 'mission/phase', 1)
        self.grip = self.create_publisher(UInt8, 'mission/grip', 1)
        self.mcu = McuActionPort(self)
        self.controller = self.action_token = None
        self.context_pub = self.create_publisher(String, 'mission/context', 1)
        self.cargo_pub = self.create_publisher(String, 'gc/navigation/cargo_task', 10)
        self.entry_arrived_pub = self.create_publisher(String, 'gc/navigation/entry_arrived', 10)
        self.create_subscription(UInt16, 'chassis/feedback', self.on_feedback, 1)
        self.create_subscription(UInt8, 'chassis/start_event', self.on_start, 1)
        self.create_subscription(Vector3Stamped, 'imu/euler', self.on_imu, qos_profile_sensor_data)
        self.create_subscription(Odometry, 'odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(LaserScan, 'scan', self.on_scan, qos_profile_sensor_data)
        self.create_subscription(OccupancyGrid, 'local_costmap/costmap', self.on_grid, 1)
        self.create_subscription(PoseWithCovarianceStamped, 'amcl_pose', self.on_pose, qos_profile_sensor_data)
        self.create_subscription(Twist, 'cmd_vel', self.on_nav, 1)
        self.create_subscription(Bool, 'gc/vision/ready', lambda m: self.ready('camera', m), 1)
        self.create_subscription(String, 'gc/vision/observations', self.on_frame, 1)
        self.create_subscription(Bool, 'mission/stop', self.on_stop, 1)
        self.state = 'WAIT'
        self.reason = ''
        self.zone = self.team = 0
        self.localized = False
        self.feedback = self.flags = 0
        self.times = {}
        self.trip, self.slot = 1, ''
        self.frame = self.pickup = None
        self.frame_mode = None
        self.vision_waiting = False
        self.first_done = False
        self.cargo_task = None
        self.entry_arrived_task_id = None
        self.entry_forward_origin = None
        self.release_requested_at = None
        self.placement_confirmed = False
        self.delivery_check_frames = 0
        self.delivery_check_last_frame = -1
        self.delivery_tracker = Tracker(confirm_frames=self.gc['confirm_frames'])
        self.pending = self.goal = None
        self.goal_done = False
        self.path = []
        self.last_grip = None
        self.last_plan = self.last_report = float('-inf')
        self.nav_cmd = self.output = ZERO
        self.last_tick = self.changed = time.monotonic()
        self.perception_mode_since = self.changed
        self.create_timer(0.04, self.tick)

    def ready(self, source, msg):
        self.times[source] = time.monotonic() if msg.data else float('-inf')

    def on_scan(self, m):
        if m.ranges and m.angle_increment > 0:
            self.times['scan'] = time.monotonic()

    def on_imu(self, m):
        if math.isfinite(m.vector.z):
            self.yaw = m.vector.z
            self.times['imu'] = time.monotonic()

    def on_odom(self, m):
        p = m.pose.pose
        self.odom = planar(p.position, p.orientation)
        self.times['odom'] = time.monotonic()

    def on_grid(self, m):
        if m.header.frame_id == 'odom' and m.info.resolution > 0 and len(m.data) == m.info.width*m.info.height:
            self.grid = m
            self.cells = obstacle_cells(m)
            self.times['costmap'] = time.monotonic()

    def on_pose(self, m):
        if self.zone and m.header.frame_id == 'map':
            self.localized = True

    def on_feedback(self, m):
        self.times['chassis'] = time.monotonic()
        self.flags, self.feedback = divmod(m.data, 256)
        zone = (self.feedback >> 3) & 7
        team = 1 + ((self.feedback >> 6) & 1)
        if not self.feedback & 128 or not 1 <= zone <= 4:
            zone = team = 0
        if (zone, team) != (self.zone, self.team):
            if self.state not in ('WAIT', 'READY', 'END'):
                self.end('STM32 reset or selection changed')
                return
            self.zone, self.team = zone, team
            self.localized = False

    def on_start(self, m):
        if self.state != 'READY' or m.data != self.zone*16 + self.team:
            return
        now = time.monotonic()
        if self.blocker(now) or not self.feedback & 1:
            self.end('not ready at start')
            return
        self.started = now
        self.reference = self.yaw
        self.change('START_CLOSE', now)
        self.phase.publish(UInt8(data=2))

    def on_stop(self, m):
        if m.data:
            self.end('operator stop')

    def on_nav(self, m):
        if self.state == 'OBSERVE' and self.goal is not None and not self.goal_done:
            self.nav_cmd = (m.linear.x, m.linear.y, m.angular.z)
            self.times['nav'] = time.monotonic()

    def on_frame(self, m):
        try:
            raw = json.loads(m.data)
            self.frame = Frame.from_dict(raw, raw['camera_size'])
            # 缺少模式的旧全量观测不自动视作“所有模式都可用”。保留合法帧仅用于
            # 原有新鲜度守卫，控制需等待新节点明确标记对应模式的切换后图像。
            mode = raw.get('perception_mode')
            self.frame_mode = mode if isinstance(mode, str) else None
        except (KeyError, ValueError, TypeError) as exc:
            self.frame = None
            self.frame_mode = None
            self.get_logger().warning(f'Invalid GC frame: {exc}', throttle_duration_sec=2.0)

    def perception_blocker(self):
        expected = perception_for_phase(self.state)
        if (self.frame_mode == expected and self.frame is not None
                and self.frame.at >= self.perception_mode_since):
            return ''
        observed = self.frame_mode or 'missing mode'
        return f'waiting for vision mode {expected}; observed {observed}'

    def start_pickup(self, now):
        self.pickup = Pickup(self.gc, self.team, self.zone, self.trip, self.first_done,
                             lambda e: self.get_logger().info('GC ' + e['phase'])
                             if e['event'] == 'state' else None, actions=self.mcu)
        self.controller = self.pickup.controller
        self.change('PICKUP', now)

    def start_reverse(self, now, confirmed):
        self.placement_confirmed = confirmed
        self.reverse_start = self.odom
        self.change('REVERSE', now)

    def blocker(self, now):
        if not self.zone:
            return 'waiting for zone and team'
        if self.flags & 5:
            return 'RC active or encoder error'
        for key, timeout in [('chassis', .3), ('imu', .4), ('scan', .5), ('odom', .5),
                             ('costmap', .8), ('camera', 1.5)]:
            if not 0 <= now - self.times.get(key, -math.inf) <= timeout:
                return 'missing ' + key
        if not self.localized:
            return 'waiting for AMCL'
        try:
            tf = self.tf.lookup_transform('map', 'base_link', rclpy.time.Time())
        except TransformException:
            return 'waiting for map -> base_link'
        if (self.get_clock().now() - rclpy.time.Time.from_msg(tf.header.stamp)).nanoseconds > 1e9:
            return 'stale localization'
        self.pose = planar(tf.transform.translation, tf.transform.rotation)
        if self.state in ('WAIT', 'READY'):
            # Square field symmetry can otherwise make a wrong corner look localized.
            x0 = -1.35 if self.zone <= 2 else 1.35
            y0 = -1.35 if self.zone in (1, 3) else 1.35
            expected = math.pi if self.team == 1 else 0.0
            if math.dist(self.pose[:2], (x0, y0)) > .30 or abs(wrap(expected - self.pose[2])) > .35:
                return 'check AMCL start corner and heading'
        if not self.nav.server_is_ready() or not self.planner.server_is_ready():
            return 'waiting for Nav2'
        if self.frame is None or self.frame.quality != 'OK' or not 0 <= now-self.frame.at <= self.gc['frame_timeout_s']:
            return 'no fresh GC observations'
        if self.state in ('WAIT', 'READY'):
            if not self.feedback & 1:
                return 'wheels not stopped'
            for key in ('hik_camera_verified', 'material_colors_verified', 'camera_geometry_verified',
                        'mechanism_verified', 'docking_geometry_verified', 'navigation_goals_verified'):
                if not self.gc['arming'].get(key):
                    return 'GC calibration required: ' + key
            scale = self.gc['pixel_to_deg']
            if not scale or scale <= 0:
                return 'GC pixel_to_deg missing'
            if self.expected_image_size != [self.frame.width, self.frame.height]:
                return 'GC image size differs from calibrated vision_config'
            for key in ('grasp_roi_px',):
                roi = self.gc[key]
                if not roi or len(roi) != 4:
                    return 'GC calibration required: ' + key
                x, y, w, h = roi
                if x < 0 or y < 0 or w <= 0 or h <= 0 or x+w > self.frame.width or y+h > self.frame.height:
                    return 'GC ROI outside image: ' + key
            if not self.docking.configured:
                return 'GC docking calibration required: ' + self.docking.reason
        return ''

    def change(self, state, now):
        if perception_for_phase(state) != perception_for_phase(self.state):
            self.perception_mode_since = now
        self.state, self.changed = state, now
        self.last_report = float('-inf')
        self.nav_cmd = ZERO
        self.get_logger().info(f'Trip {self.trip} {state} {self.slot}')

    def end(self, reason):
        if self.state == 'END':
            return
        self.reason = reason
        self.change('END', time.monotonic())
        self.velocity.publish(Twist())
        self.phase.publish(UInt8(data=3))
        if self.goal is not None:
            self.goal.cancel_goal_async()
        self.get_logger().warning('Stopped: ' + reason)

    def send_goal(self, now):
        pose = PoseStamped()
        pose.header.frame_id = 'map'
        pose.header.stamp = self.get_clock().now().to_msg()
        x, y, yaw = self.target
        pose.pose.position.x, pose.pose.position.y = x, y
        pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.orientation.w = math.cos(yaw / 2)
        if self.state == 'OBSERVE':
            self.pending = self.nav.send_goal_async(NavigateToPose.Goal(pose=pose))
        else:
            self.pending = self.planner.send_goal_async(ComputePathToPose.Goal(goal=pose))
        self.last_plan = now
        self.goal_done = False
        self.pending.add_done_callback(self.accepted)

    def accepted(self, future):
        self.pending = None
        if future.exception() or not future.result().accepted:
            self.end('Nav2 rejected goal')
            return
        handle = future.result()
        if self.state == 'END':
            handle.cancel_goal_async()
            return
        self.goal = handle
        handle.get_result_async().add_done_callback(self.finished)

    def finished(self, future):
        self.goal = None
        if self.state == 'END':
            return
        if future.exception() or future.result().status != GoalStatus.STATUS_SUCCEEDED:
            self.end('Nav2 goal failed or cancelled')
            return
        if self.state == 'CARRY':
            path = future.result().result.path
            if path.header.frame_id != 'map' or not path.poses:
                self.end('empty or invalid path')
                return
            self.path = [(p.pose.position.x, p.pose.position.y) for p in path.poses]
        self.goal_done = True
        self.nav_cmd = ZERO

    def action_done(self, command, value, now):
        if self.action_token is None:
            try:
                self.action_token = self.mcu.request(command, value, now)
            except RuntimeError as exc:
                self.end(str(exc))
            return False
        status = self.mcu.status(self.action_token)
        if status.startswith('FAILED'):
            self.end(self.mcu.error or status)
        if status != 'DONE':
            return False
        self.action_token = None
        return True


    def command_grip(self, value):
        if self.last_grip != value:
            self.grip.publish(UInt8(data=value))
            self.last_grip = value

    def enter_docking(self, now):
        """Publish real navigation arrival once; visual docking still has to finish."""
        side = 'right' if self.cargo == 'C' else 'left'
        task_id = self.cargo_task['id']
        self.docking.start(side, task_id)
        self.entry_forward_origin = None
        self.release_requested_at = None
        if self.entry_arrived_task_id != task_id:
            self.entry_arrived_pub.publish(String(data=json.dumps({
                'task_id': task_id, 'side': side, 'mode': self.cargo, 'slot': self.slot,
                'team': 'red' if self.team == 1 else 'blue', 'arrived': True})))
            self.entry_arrived_task_id = task_id
        self.change('DOCK_ALIGN', now)

    def dock(self, now, stopped, feedback_fresh):
        """Use only measured vision/feedback, with a separate forward-travel guard."""
        if self.entry_forward_origin is not None:
            x, y, yaw = self.entry_forward_origin
            travel = ((self.odom[0]-x)*math.cos(yaw) + (self.odom[1]-y)*math.sin(yaw))
            if abs(travel) > self.cfg['entry_max_travel'] + .01:
                self.end('visual docking exceeded measured forward travel limit')
                return ZERO
        cmd = self.docking.step(self.frame, now, stopped, feedback_fresh,
                                feedback_at=self.times.get('chassis'))
        phase = self.docking.phase
        if phase == 'FORWARD' and self.entry_forward_origin is None:
            # Sideways alignment must not consume the forward travel budget.
            self.entry_forward_origin = self.odom
        state = {'ALIGN': 'DOCK_ALIGN', 'ALIGN_STOP': 'DOCK_STOP',
                 'FORWARD': 'DOCK_FORWARD', 'REAR_STOP': 'DOCK_STOP',
                 'DONE': 'DROP_STOP', 'HOLD': 'DOCK_HOLD'}[phase]
        if phase == 'HOLD':
            self.reason = self.docking.reason
        if state != self.state:
            self.change(state, now)
        return ZERO if phase in ('DONE', 'HOLD') else cmd

    def advance(self, now, dt):
        cfg = self.cfg
        age = now - self.changed
        feedback_fresh = 0 <= now - self.times.get('chassis', -math.inf) <= .3
        stopped = (feedback_fresh and bool(self.feedback & 1)
                   and age >= 0.16 and self.output == ZERO)
        err = wrap(self.reference - self.yaw)
        wz = heading(self.reference, self.yaw, cfg)
        aligned = abs(err) <= cfg['yaw_tolerance']
        if self.state == 'START_CLOSE':
            if age > 2:
                self.end('servo feedback timeout')
            elif stopped and self.feedback & 4:
                self.last_grip = 1
                self.target = observation(self.zone, cfg['observation_radius'])
                self.change('OBSERVE', now)
                self.send_goal(now)
            elif stopped:
                self.command_grip(1)
        elif self.state == 'RELEASE':
            if age > 2:
                self.end('servo feedback timeout')
            elif stopped and self.release_requested_at is None:
                self.command_grip(0)
                self.release_requested_at = now
            elif (stopped and self.feedback & 2 and self.release_requested_at is not None
                  and self.times['chassis'] > self.release_requested_at):
                # The MCU reports the open PWM target after the stop/open request.
                # Per the current process, no external placement result is required.
                if self.cargo == 'A':
                    self.delivery_check_frames = 0
                    self.delivery_check_last_frame = -1
                    self.delivery_tracker.clear()
                    self.change('FIRST_GREEN_CHECK', now)
                else:
                    self.start_reverse(now, True)
        elif self.state == 'OBSERVE':
            if not self.goal_done:
                if now - self.times.get('nav', -math.inf) <= 0.18:
                    return self.nav_cmd
            elif stopped:
                self.start_pickup(now)
        elif self.state == 'PICKUP':
            p = self.pickup
            cmd = p.step(self.frame, now, self.odom, self.yaw, self.feedback)
            if p.error:
                self.end(p.error)
            elif p.cargo:
                self.cargo = p.cargo
                self.cargo_task = dict(p.cargo_task)
                self.placement_confirmed = False
                self.release_requested_at = None
                self.slot, self.target = destination(self.team, p.cargo, cfg)
                self.cargo_pub.publish(String(data=json.dumps({
                    'task_id': self.cargo_task['id'], 'mode': self.cargo,
                    'destination': 'casualty' if self.cargo == 'C' else 'materials',
                    'side': 'right' if self.cargo == 'C' else 'left',
                    'slot': self.slot, 'team': 'red' if self.team == 1 else 'blue',
                    'start_zone': self.zone})))
                self.change('PICKUP_STOP', now)
            else:
                if p.grip is not None:
                    self.command_grip(p.grip)
                return cmd
        elif self.state == 'PICKUP_STOP':
            if stopped:
                self.change('RESTORE', now)
        elif self.state == 'RESTORE':
            if self.action_token is not None or (stopped and not aligned):
                if self.action_done(ROTATE_MDEG, round(math.degrees(err)*1000), now):
                    self.changed = now
            elif stopped:
                self.path = []
                self.change('CARRY', now)
                self.send_goal(now)
        elif self.state == 'CARRY':
            distance = math.dist(self.pose[:2], self.target[:2])
            if distance <= cfg['point_tolerance']:
                if not aligned:
                    return 0.0, 0.0, wz
                if stopped and self.goal_done:
                    self.enter_docking(now)
            else:
                if self.goal_done and now - self.last_plan >= 0.5:
                    self.send_goal(now)
                if self.path and now - self.last_plan < 1.0:
                    return follow(self.path, self.pose, self.target, err, self.output, dt, cfg)
        elif self.state.startswith('DOCK_'):
            return self.dock(now, stopped, feedback_fresh)
        elif self.state == 'DROP_STOP':
            if stopped:
                self.change('RELEASE', now)
        elif self.state == 'FIRST_GREEN_CHECK':
            frame = self.frame
            if (frame is not None and frame.quality == 'OK'
                    and 0 <= now-frame.at <= self.gc['frame_timeout_s']
                    and frame.frame_id > self.delivery_check_last_frame):
                self.delivery_check_last_frame = frame.frame_id
                self.delivery_tracker.update(frame)
                inside = any(
                    det.label == 'ordinary' and det.confirmed
                    and any(contains(zone, det.point) for zone in frame.purple_regions)
                    for det in frame.detections)
                self.delivery_check_frames = self.delivery_check_frames + 1 if inside else 0
                if self.delivery_check_frames >= self.gc['confirm_frames']:
                    self.start_reverse(now, True)
            if self.state == 'FIRST_GREEN_CHECK' and age >= cfg['first_green_check_timeout_s']:
                self.get_logger().info('First green not confirmed in purple; next pickup remains A')
                self.start_reverse(now, False)
        elif self.state == 'REVERSE':
            x, y, angle = self.reverse_start
            moved = (x-self.odom[0])*math.cos(angle) + (y-self.odom[1])*math.sin(angle)
            remaining = cfg['reverse_distance'] - moved
            if remaining <= 0.01:
                if stopped:
                    self.first_done = self.first_done or (self.cargo == 'A' and self.placement_confirmed)
                    self.trip += 1
                    self.slot = ''
                    self.cargo_task = None
                    self.start_pickup(now)
            elif age > 8:
                self.end('retreat timeout')
            else:
                speed = min(cfg['entry_speed'], remaining * 2) if aligned else 0.0
                return -speed, 0.0, wz
        return ZERO

    def tick(self):
        now = time.monotonic()
        dt, self.last_tick = min(now - self.last_tick, .1), now
        cmd = ZERO
        if self.state != 'END':
            reason = self.blocker(now)
            vision_reason = self.perception_blocker() if not reason else ''
            if self.state in ('WAIT', 'READY'):
                reason = reason or vision_reason
                state = 'WAIT' if reason else 'READY'
                if self.reason != reason or self.state != state:
                    self.reason = reason
                    self.change(state, now)
                    if reason:
                        self.get_logger().info(reason)
            elif reason:
                self.end(reason)
            elif now - self.started >= self.cfg['match_seconds']:
                self.end('match time elapsed')
            elif vision_reason:
                # 模式交接只停车等待，不把上一材料帧送进停靠控制器而触发永久 HOLD。
                # 图像过期、硬件异常及总比赛时限仍由上方原有守卫立即处理。
                self.reason = vision_reason
                self.vision_waiting = True
                if now - self.perception_mode_since > PERCEPTION_SWITCH_TIMEOUT_S:
                    self.end('vision mode switch timeout: ' + vision_reason)
            else:
                if self.vision_waiting:
                    self.reason = ''
                    self.vision_waiting = False
                cmd = self.advance(now, dt)
                if not all(math.isfinite(v) for v in cmd):
                    self.end('invalid velocity')
                    cmd = ZERO
                elif cmd != ZERO:
                    cmd = (*limit_xy(cmd[0], cmd[1], self.cfg['max_speed']),
                           clip(cmd[2], self.cfg['max_wz']))
            # 视觉切换等待期间，MCU 已接收的离散转角仍可能正在执行；照常检查
            # 扫掠轮廓，不能因本次 host 速度为零而绕开原有边界/障碍保护。
            if self.state != 'END':
                action = self.mcu.active_request
                turning = (action and action[0] == ROTATE_MDEG and
                           self.mcu.status(self.mcu.active_token) in
                           ('WAITING_FOR_ACK', 'ACKNOWLEDGED', 'SENT', 'STARTED'))
                if cmd != ZERO or turning:
                    motion = (0., 0., math.copysign(.60, action[1])) if turning else cmd
                    bounds = (self.body if self.state.startswith('DOCK_')
                              or self.state in ('REVERSE', 'OBSERVE') else self.loaded)
                    blocked = ''
                    if enters_bay(self.pose, motion, bounds, self.cfg['acceleration'], self.cfg['bay_margin']):
                        blocked = 'Bay clearance reached'
                    elif self.state != 'OBSERVE' and obstructed(
                            self.grid, self.cells, self.odom, motion, bounds, self.cfg['acceleration']):
                        blocked = 'Projected path blocked'
                    if blocked:
                        cmd = ZERO
                        if turning:
                            self.end(blocked)
                        else:
                            self.get_logger().warning(blocked, throttle_duration_sec=2.0)
        phase = {'WAIT': 0, 'READY': 1, 'END': 3}.get(self.state, 2)
        self.phase.publish(UInt8(data=phase))
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = map(float, cmd)
        self.velocity.publish(msg)
        self.output = cmd
        if now - self.last_report >= 0.2:
            self.last_report = now
            self.context_pub.publish(String(data=json.dumps({
                'phase': self.state, 'reason': self.reason, 'trip': self.trip, 'zone': self.zone,
                'team': self.team, 'slot': self.slot,
                'task_id': self.cargo_task['id'] if self.cargo_task else self.trip,
                'first_green_verified': self.first_done,
                'placement_confirmed': self.placement_confirmed,
                'docking_phase': self.docking.phase,
                'docking_reason': self.docking.reason,
                'pickup': self.pickup.controller.phase if self.state == 'PICKUP' else '',
            })))


def main():
    rclpy.init()
    node = Match()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if rclpy.ok():
            node.end('shutdown')
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
