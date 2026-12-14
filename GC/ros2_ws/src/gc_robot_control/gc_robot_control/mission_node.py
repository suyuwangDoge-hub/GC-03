"""ROS boundary adapters for the event-driven MissionController."""
import json
import math
import time
import uuid
from pathlib import Path

import rclpy
from rclpy.action import ActionClient
from rclpy.node import Node
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import Twist
from std_msgs.msg import Bool, String, UInt8
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
import yaml

from gc_interfaces.action import DeliverCargo, ExecuteMcuAction
from gc_interfaces.msg import MatchContext, McuStatus
from gc_interfaces.srv import ConfirmPlacement, SetChassisMode, SetMatchContext
from gc_rescue.chassis import NAVIGATION, STOP, VISION
from gc_rescue.core import Frame, Tracker
from gc_rescue.journal import JsonlEventLog, MissionJournal
from gc_rescue.mission import MissionController
from gc_rescue.perception import perception_mode_for_phase
from gc_rescue.protocol import DRIVE_MM, GRIP, ROTATE_MDEG


class McuActionPort:
    def __init__(self, node):
        self.node = node
        self.client = ActionClient(node, ExecuteMcuAction, "/gc/mcu/execute_action")
        self.token = 0
        self.active_token = None
        self.active_request = None
        self._status = ""
        self.error = ""

    def request(self, command, value, now):
        if self.active_token is not None and self._status not in (
                "DONE", "FAILED", "FAILED_GOAL_REJECTED"):
            raise RuntimeError("MCU_ACTION_ALREADY_ACTIVE")
        if not self.client.server_is_ready():
            raise RuntimeError("MCU_ACTION_SERVER_UNAVAILABLE")
        self.token += 1
        self.active_token = self.token
        self.active_request = (command, value)
        self._status, self.error = "WAITING_FOR_ACK", ""
        goal = ExecuteMcuAction.Goal()
        goal.command, goal.value = command, value
        goal.task_id = max(1, int(getattr(self.node.controller, "task_id", 1)))
        token = self.active_token
        future = self.client.send_goal_async(
            goal, feedback_callback=lambda msg: self._feedback(token, msg))
        future.add_done_callback(lambda done: self._goal_response(token, done))
        return token

    def _goal_response(self, token, future):
        if token != self.active_token:
            return
        try:
            handle = future.result()
        except Exception as exc:
            self._fail("MCU_GOAL_RESPONSE:" + str(exc))
            return
        if not handle.accepted:
            self._fail("MCU_GOAL_REJECTED")
            return
        self._status = "ACKNOWLEDGED"
        handle.get_result_async().add_done_callback(
            lambda result: self._result(token, result))

    def _feedback(self, token, feedback):
        if token != self.active_token:
            return
        phase = feedback.feedback.phase
        self._status = "STARTED" if phase >= 3 else "ACKNOWLEDGED" if phase >= 2 else "SENT"

    def _result(self, token, future):
        if token != self.active_token:
            return
        try:
            response = future.result().result
        except Exception as exc:
            self._fail("MCU_ACTION_RESULT:" + str(exc))
            return
        if response.success:
            self._status = "DONE"
        else:
            self._fail(response.reason or "MCU_ACTION_FAILED_%d" % response.error_code)

    def _fail(self, reason):
        self._status = "FAILED"
        self.error = reason
        self.node.get_logger().error(reason)

    def status(self, token):
        return self._status if token == self.active_token else "FAILED_STALE_TOKEN"


class MotionPort:
    def __init__(self, actions):
        self.actions = actions

    @property
    def status(self):
        return self.actions._status

    @status.setter
    def status(self, _):
        pass

    def request(self, kind, value, task_id):
        if kind == "DRIVE_DISTANCE_M":
            command, scaled = DRIVE_MM, int(round(value * 1000.0))
        elif kind == "ROTATE_DEG":
            command, scaled = ROTATE_MDEG, int(round(value * 1000.0))
        else:
            raise ValueError("UNSUPPORTED_MOTION_KIND")
        return self.actions.request(command, scaled, time.monotonic())


class ChassisPort:
    def __init__(self, node):
        self.node = node
        self.mode = STOP
        self.stopped = False
        self.last_feedback_at = None
        self.feedback_healthy = False
        self.pending_mode = None
        self.pending_accepted = False
        self.pending_at = None
        self.controller = None
        self.service = node.create_client(SetChassisMode, "/chassis/set_mode")
        self.vision_pub = node.create_publisher(Twist, "/cmd_vel_vision", 10)
        self.nav_pub = node.create_publisher(Twist, "/cmd_vel_nav", 10)
        self.last_vision = Twist()
        self.navigation_active = False
        node.create_subscription(UInt8, "/gc/chassis/active_mode", self._active_mode, 10)
        node.create_subscription(McuStatus, "/gc/mcu/status", self._status, 10)
        node.create_subscription(Bool, "/gc/navigation/active", self._navigation_active, 10)

    def _active_mode(self, msg):
        self.mode = {0: STOP, 1: VISION, 2: NAVIGATION}.get(msg.data, STOP)
        if self.pending_mode == self.mode and self.pending_accepted:
            mode = self.pending_mode
            self.pending_mode = None
            self.pending_accepted = False
            if self.controller:
                self.controller.on_mode_result(mode, True, self.stopped, "MODE_GRANTED")

    def _status(self, msg):
        self.last_feedback_at = time.monotonic()
        self.stopped = bool(msg.stopped)
        self.feedback_healthy = (not msg.rc_active and not msg.encoder_fault
                                 and not msg.host_timeout and msg.control_source == msg.CONTROL_HOST)

    def feedback_fresh(self, now, timeout=0.3):
        return (self.feedback_healthy and self.last_feedback_at is not None
                and 0 <= now-self.last_feedback_at <= timeout)

    def _navigation_active(self, msg):
        self.navigation_active = bool(msg.data)

    def command(self, source, twist, now):
        msg = Twist()
        msg.linear.x, msg.linear.y, msg.angular.z = twist.linear_x, twist.linear_y, twist.angular_z
        if source == VISION:
            self.last_vision = msg
            self.vision_pub.publish(msg)
        else:
            self.nav_pub.publish(msg)

    def heartbeat(self):
        if self.mode == VISION:
            if not self.feedback_fresh(time.monotonic()):
                self.last_vision = Twist()
            self.vision_pub.publish(self.last_vision)

    def request_mode(self, mode, now, *, old_goal_cancelled=False):
        if mode == self.mode and self.pending_mode is None:
            return True, "ALREADY_ACTIVE"
        if self.pending_mode is not None:
            return (True, "WAITING_FOR_MODE") if self.pending_mode == mode else (
                False, "MODE_CHANGE_ALREADY_PENDING")
        if not self.service.service_is_ready():
            return False, "CHASSIS_MODE_SERVICE_UNAVAILABLE"
        self.last_vision = Twist()
        request = SetChassisMode.Request()
        request.mode = {STOP: 0, VISION: 1, NAVIGATION: 2}[mode]
        self.pending_mode = mode
        self.pending_at = now
        future = self.service.call_async(request)
        future.add_done_callback(lambda done: self._mode_response(mode, done))
        return True, "WAITING_FOR_MODE"

    def _mode_response(self, mode, future):
        try:
            response = future.result()
        except Exception as exc:
            self._mode_failed(mode, str(exc))
            return
        if not response.accepted:
            self._mode_failed(mode, response.reason)
            return
        if response.reason == "ALREADY_ACTIVE" and self.mode == mode:
            self.pending_mode = None
            if self.controller:
                self.controller.on_mode_result(mode, True, self.stopped, response.reason)
        else:
            self.pending_accepted = True

    def _mode_failed(self, mode, reason):
        if self.pending_mode == mode:
            self.pending_mode = None
            self.pending_accepted = False
        if self.controller:
            self.controller.on_mode_result(mode, False, self.stopped, reason)

    def tick(self, now):
        if self.pending_mode is not None and self.pending_at is not None and now - self.pending_at > 2.0:
            self._mode_failed(self.pending_mode, "MODE_SWITCH_TIMEOUT")


class NavigationPort:
    def __init__(self, node, match_id):
        self.node, self.match_id = node, match_id
        self.client = ActionClient(node, DeliverCargo, "/gc/navigation/deliver_cargo")
        self.context_client = node.create_client(SetMatchContext, "/gc/navigation/set_match_context")
        self.confirm_client = node.create_client(
            ConfirmPlacement, "/gc/navigation/confirm_placement")
        self.status, self.reason, self.idle = "", "", True
        self.context = None
        self.context_future = None
        self.context_result = None
        self.goal_handle = None
        self.goal_task_id = None
        self.goal_destination = None
        self.confirm_future = None
        self.confirm_key = None
        self.confirm_result = None
        self.placed = False

    def set_match_context(self, team, start_zone):
        context_key = (team, start_zone)
        if self.context == context_key:
            return True
        if self.context_future is not None:
            if not self.context_future.done():
                return None
            try:
                response = self.context_future.result()
                self.context_result = bool(response.accepted)
                if not response.accepted:
                    self.reason = response.reason
            except Exception as exc:
                self.context_result = False
                self.reason = str(exc)
            self.context_future = None
            if self.context_result:
                self.context = context_key
                return True
            return False
        if not self.context_client.service_is_ready():
            return None
        request = SetMatchContext.Request()
        request.context.team = MatchContext.TEAM_RED if team == "red" else MatchContext.TEAM_BLUE
        request.context.start_zone = start_zone
        request.context.started = True
        request.context.match_id = self.match_id
        self.context_result = None
        self.context_future = self.context_client.call_async(request)
        return None

    def send_goal(self, destination, task_id):
        if destination not in ("materials", "casualty"):
            raise ValueError("UNSUPPORTED_DELIVERY_DESTINATION")
        if not self.client.server_is_ready() or not self.idle or self.context is None:
            return False
        action = DeliverCargo.Goal()
        action.destination = (DeliverCargo.Goal.MATERIALS if destination == "materials"
                              else DeliverCargo.Goal.CASUALTY)
        action.task_id = int(task_id)
        self.idle, self.status = False, "ACTIVE"
        self.goal_task_id = int(task_id)
        self.goal_destination = action.destination
        self.placed = False
        self.goal_handle = None
        self.confirm_future = None
        self.confirm_key, self.confirm_result = None, None
        future = self.client.send_goal_async(
            action, feedback_callback=self._feedback)
        future.add_done_callback(lambda done: self._goal_response(task_id, done))
        return True

    def _goal_response(self, task_id, future):
        if task_id != self.goal_task_id:
            try:
                stale = future.result()
                if stale.accepted:
                    stale.cancel_goal_async()
            except Exception:
                pass
            return
        try:
            handle = future.result()
        except Exception as exc:
            self._finish("FAILED", str(exc))
            return
        if not handle.accepted:
            self._finish("REJECTED", "DELIVERY_GOAL_REJECTED")
            return
        if task_id != self.goal_task_id:
            handle.cancel_goal_async()
            return
        self.goal_handle = handle
        handle.get_result_async().add_done_callback(lambda done: self._result(task_id, done))

    def _feedback(self, feedback):
        expected_side = "right" if self.goal_destination == DeliverCargo.Goal.CASUALTY else "left"
        if (feedback.feedback.task_id != self.goal_task_id
                or feedback.feedback.destination != self.goal_destination
                or feedback.feedback.side != expected_side):
            return
        phase = feedback.feedback.phase
        if phase == DeliverCargo.Feedback.PHASE_ARRIVED_ENTRY:
            self.status, self.idle = "ARRIVED_ENTRY", True
        elif phase == DeliverCargo.Feedback.PHASE_RETURN:
            self.status, self.idle = "RETURNING", False
        elif phase in (DeliverCargo.Feedback.PHASE_SAFE_ZONE,
                       DeliverCargo.Feedback.PHASE_DROPOFF):
            self.status, self.idle = "ACTIVE", False

    def _result(self, task_id, future):
        if task_id != self.goal_task_id:
            return
        try:
            wrapped = future.result()
            status, result = wrapped.status, wrapped.result
        except Exception as exc:
            self._finish("FAILED", str(exc))
            return
        if status == GoalStatus.STATUS_SUCCEEDED and result.success:
            self.placed = bool(result.placed)
            self._finish("SUCCEEDED", result.reason)
        else:
            self._finish("FAILED", result.reason or "DELIVERY_ACTION_STATUS_%d" % status)

    def _finish(self, status, reason):
        self.status, self.reason, self.idle = status, reason, True
        self.goal_handle = None

    def cancel(self):
        if self.idle:
            return
        if self.goal_handle is not None:
            self.goal_handle.cancel_goal_async()

    def _confirm_placement(self, task_id, *, placement_confirmed, resume_navigation):
        key = (task_id, bool(placement_confirmed), bool(resume_navigation))
        if self.confirm_key != key:
            self.confirm_key, self.confirm_result = key, None
            self.confirm_future = None
        if self.confirm_result is not None:
            return self.confirm_result
        if self.confirm_future is not None:
            if not self.confirm_future.done():
                return None
            try:
                response = self.confirm_future.result()
                self.confirm_result = bool(response.accepted)
                self.reason = "" if response.accepted else response.reason
                if response.accepted and resume_navigation:
                    self.status, self.idle = "RETURNING", False
            except Exception as exc:
                self.confirm_result, self.reason = False, str(exc)
            self.confirm_future = None
            return self.confirm_result
        if not self.confirm_client.service_is_ready():
            return None
        request = ConfirmPlacement.Request()
        request.task_id = int(task_id)
        request.placement_confirmed = bool(placement_confirmed)
        request.resume_navigation = bool(resume_navigation)
        self.confirm_future = self.confirm_client.call_async(request)
        return None

    def confirm_placement(self, task_id, *, placement_confirmed):
        return self._confirm_placement(
            task_id, placement_confirmed=placement_confirmed, resume_navigation=False)

    def resume_after_placement(self, task_id, *, placement_confirmed):
        return self._confirm_placement(
            task_id, placement_confirmed=placement_confirmed, resume_navigation=True)


class MissionNode(Node):
    def __init__(self):
        super().__init__("rescue_mission")
        # 以下用于独立 GC 总控；G 仅复用本模块的适配类，不另开 MissionNode。
        self.declare_parameter("mission_config", "")  # mission.yaml 路径：纠偏、速度和启用条件。
        self.declare_parameter("navigation_config", "")  # navigation.yaml 路径：独立导航上下文。
        self.declare_parameter("vision_config", "")  # vision.yaml 路径：原图 ROI/HSV/停靠几何。
        self.declare_parameter("match_id", "")  # 比赛持久化标识；须与独立导航上下文一致。
        mission_path = self.get_parameter("mission_config").value
        navigation_path = self.get_parameter("navigation_config").value
        vision_path = self.get_parameter("vision_config").value
        if not mission_path or not navigation_path or not vision_path:
            raise RuntimeError("MISSION_NAVIGATION_AND_VISION_CONFIG_PATHS_REQUIRED")
        mission_doc = yaml.safe_load(Path(mission_path).read_text(encoding="utf-8"))
        navigation_doc = yaml.safe_load(Path(navigation_path).read_text(encoding="utf-8"))
        vision_doc = yaml.safe_load(Path(vision_path).read_text(encoding="utf-8")) or {}
        self.cfg = dict(mission_doc["mission"])
        # 独立 GC 发布任务阶段，并且只消费该阶段切换后采集的新观测。
        self.cfg["stage_perception"] = True
        self.cfg["navigation"] = navigation_doc["navigation"]
        self.cfg["grasp_roi_px"] = vision_doc.get("grasp_roi_px")
        self.cfg["vision"] = vision_doc
        match_id = self.get_parameter("match_id").value or self.cfg.get("match_id", "UNCONFIGURED")
        if not match_id or match_id == "UNCONFIGURED":
            self.cfg.setdefault("arming", {})["journal_ready"] = False
            match_id = "UNCONFIGURED"
        journal = None
        journal_path = self.cfg.get("journal_path", "/root/GC/logs/match_journal.json")
        try:
            journal = MissionJournal(journal_path, match_id)
        except Exception as exc:
            self.get_logger().error("Mission journal unavailable: %s" % exc)
            self.cfg.setdefault("arming", {})["journal_ready"] = False
        log = JsonlEventLog(self.cfg.get("event_log_path", "/root/GC/logs/events.jsonl"))
        self.actions = McuActionPort(self)
        self.motion = MotionPort(self.actions)
        self.chassis = ChassisPort(self)
        self.navigation = NavigationPort(self, match_id)
        self.tracker = Tracker(
            confirm_frames=int(self.cfg["confirm_frames"]),
            gate_px=int(vision_doc.get("tracking", {}).get("gate_px", 55)),
            smoothing_alpha=float(vision_doc.get("tracking", {}).get("smoothing_alpha", 0.45)))
        self.controller = MissionController(self.cfg, self.actions, self.chassis,
                                            self.motion, self.navigation,
                                            journal=journal, log=log)
        self.controller.tracker = self.tracker
        self.chassis.controller = self.controller
        self.navigation.controller = self.controller
        self.frame = None
        self.tracking_mode = None
        self.last_tracked_frame_id = -1
        self.last_context_phase = None
        self.last_context_at = float("-inf")
        self.last_observation_error = ""
        self.context_pub = self.create_publisher(String, "/mission/context", 1)
        self.create_subscription(String, "/gc/vision/observations", self._observations, 1)
        context_qos = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        self.create_subscription(MatchContext, "/gc/mcu/match_context",
                                 self._match, context_qos)
        self.timer = self.create_timer(0.05, self._tick)

    def _observations(self, msg):
        try:
            raw = json.loads(msg.data)
            size = raw.pop("camera_size")
            frame = Frame.from_dict(raw, tuple(size))
            expected = perception_mode_for_phase(self.controller.phase)
            if expected != self.tracking_mode:
                self.tracker.clear()
                self.tracking_mode = expected
                self.last_tracked_frame_id = -1
            # 上一阶段的迟到观测不参与跟踪，避免首件核查继承取料时的确认次数。
            if (frame.quality == "OK" and frame.perception_mode == expected
                    and frame.at >= self.controller.perception_mode_since
                    and frame.frame_id > self.last_tracked_frame_id):
                self.tracker.update(frame)
                self.last_tracked_frame_id = frame.frame_id
            self.frame = frame
            self.last_observation_error = ""
        except Exception as exc:
            reason = str(exc)
            if reason != self.last_observation_error:
                self.get_logger().error("Rejected vision observation: %s" % reason)
                self.last_observation_error = reason
            self.frame = None

    def _match(self, msg):
        if msg.team not in (MatchContext.TEAM_RED, MatchContext.TEAM_BLUE):
            return
        team = "red" if msg.team == MatchContext.TEAM_RED else "blue"
        zone = msg.start_zone if 1 <= msg.start_zone <= 4 else None
        try:
            self.controller.on_match_data(team, zone, start=msg.started)
        except Exception as exc:
            self.get_logger().error("Invalid MCU match context: %s" % exc)

    def _tick(self):
        now = time.monotonic()
        self.chassis.tick(now)
        self.controller.tick(self.frame, now)
        self.chassis.heartbeat()
        phase = self.controller.phase
        if phase != self.last_context_phase or now-self.last_context_at >= 0.2:
            self.context_pub.publish(String(data=json.dumps({
                "phase": phase, "perception_mode": perception_mode_for_phase(phase)})))
            self.last_context_phase, self.last_context_at = phase, now


def main(args=None):
    rclpy.init(args=args)
    node = MissionNode()
    try:
        from rclpy.executors import MultiThreadedExecutor
        executor = MultiThreadedExecutor(num_threads=4)
        executor.add_node(node)
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
