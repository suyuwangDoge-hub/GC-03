"""Nav2 delivery route: safe zone, semantic drop-off, confirmation, return point."""
import asyncio
import math
import uuid
import json

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseStamped
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient, ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from std_msgs.msg import Bool, String
import yaml

from gc_interfaces.action import DeliverCargo
from gc_interfaces.msg import MatchContext
from gc_interfaces.srv import ConfirmPlacement, SetMatchContext


class NavigationContext(Node):
    def __init__(self):
        super().__init__("navigation_context")
        self.declare_parameter("match_id", "")  # 独立 GC 上下文标识，空值生成 UUID；G 流程不用此节点。
        self.declare_parameter("config_path", "")  # navigation.yaml 路径；实际点位不可用示例值替代。
        self.match_id = self.get_parameter("match_id").value or str(uuid.uuid4())
        path = self.get_parameter("config_path").value
        if not path:
            raise RuntimeError("NAVIGATION_CONFIG_PATH_REQUIRED")
        with open(path, "r", encoding="utf-8") as stream:
            self.navigation = yaml.safe_load(stream)["navigation"]

        self.group = ReentrantCallbackGroup()
        context_qos = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        self.publisher = self.create_publisher(
            MatchContext, "/gc/navigation/match_context", context_qos)
        self.active_pub = self.create_publisher(Bool, "/gc/navigation/active", 10)
        self.arrival_pub = self.create_publisher(String, "/gc/navigation/entry_arrived", 10)
        self.server = self.create_service(
            SetMatchContext, "/gc/navigation/set_match_context", self._set_context,
            callback_group=self.group)
        self.confirm_server = self.create_service(
            ConfirmPlacement, "/gc/navigation/confirm_placement", self._confirm_placement,
            callback_group=self.group)
        self.nav_client = ActionClient(
            self, NavigateToPose, "/navigate_to_pose", callback_group=self.group)
        self.delivery_server = ActionServer(
            self, DeliverCargo, "/gc/navigation/deliver_cargo",
            execute_callback=self._deliver,
            goal_callback=self._goal,
            cancel_callback=self._cancel,
            callback_group=self.group)
        self.current = None
        self.waiting_task_id = None
        self.placement_reviewed = False
        self.placed = False
        self.resume_requested = False

    def _set_context(self, request, response):
        context = request.context
        if (not context.started or context.team not in (MatchContext.TEAM_RED, MatchContext.TEAM_BLUE)
                or context.start_zone not in (1, 2, 3, 4)):
            response.accepted = False
            response.reason = "START_CONTEXT_REQUIRES_TEAM_ZONE_AND_START_EVENT"
            return response
        if self.current is not None and self.current.started:
            same = (self.current.team == context.team
                    and self.current.start_zone == context.start_zone
                    and context.match_id in ("", self.current.match_id))
            response.accepted = same
            response.reason = "ALREADY_SET" if same else "MATCH_CONTEXT_LOCKED"
            return response
        context.match_id = context.match_id or self.match_id
        context.header.stamp = self.get_clock().now().to_msg()
        self.current = context
        self.publisher.publish(context)
        self.get_logger().info("Navigation received match context: team=%d start_zone=%d" % (
            context.team, context.start_zone))
        response.accepted = True
        response.reason = "CONTEXT_STORED"
        return response

    def _goal(self, request):
        if (self.current is None or not self.current.started or request.task_id == 0
                or request.destination not in (DeliverCargo.Goal.MATERIALS,
                                               DeliverCargo.Goal.CASUALTY)):
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cancel(self, _goal_handle):
        return CancelResponse.ACCEPT

    def _confirm_placement(self, request, response):
        if self.waiting_task_id != request.task_id:
            response.accepted = False
            response.reason = "NO_MATCHING_DELIVERY_WAITING"
        elif self.placement_reviewed and self.placed != bool(request.placement_confirmed):
            response.accepted = False
            response.reason = "PLACEMENT_RESULT_MISMATCH"
        else:
            self.placed = bool(request.placement_confirmed)
            self.placement_reviewed = True
            self.resume_requested = self.resume_requested or bool(request.resume_navigation)
            response.accepted = True
            response.reason = ("RETURN_RESUMED" if request.resume_navigation else
                               "PLACEMENT_CONFIRMED" if self.placed else
                               "PLACEMENT_NOT_CONFIRMED_RETURN_ALLOWED")
        return response

    @staticmethod
    def _valid_pose(pose):
        return (isinstance(pose, dict) and all(key in pose for key in ("x", "y", "yaw"))
                and all(type(pose[key]) in (int, float) and math.isfinite(pose[key])
                        for key in ("x", "y", "yaw")))

    def _route(self, destination):
        team = "red" if self.current.team == MatchContext.TEAM_RED else "blue"
        goals = self.navigation.get("team_goals", {}).get(team, {})
        dropoffs = goals.get("dropoff", {})
        destination_name = ("materials" if destination == DeliverCargo.Goal.MATERIALS
                            else "casualty")
        route = (goals.get("safe_zone"), dropoffs.get(destination_name),
                 self.navigation.get("return_goal"))
        if not all(self._valid_pose(goal) for goal in route):
            raise ValueError("NAVIGATION_ROUTE_NOT_CONFIGURED_FOR_" + team.upper() + "_"
                             + destination_name.upper())
        return route

    def _publish_active(self, active):
        msg = Bool()
        msg.data = active
        self.active_pub.publish(msg)

    def _feedback(self, handle, phase):
        feedback = DeliverCargo.Feedback()
        feedback.phase = phase
        feedback.task_id = handle.request.task_id
        feedback.destination = handle.request.destination
        feedback.side = ("right" if handle.request.destination == DeliverCargo.Goal.CASUALTY else "left")
        handle.publish_feedback(feedback)

    async def _navigate(self, handle, pose_data):
        if not self.nav_client.server_is_ready():
            raise RuntimeError("NAV2_ACTION_SERVER_UNAVAILABLE")
        goal = NavigateToPose.Goal()
        pose = PoseStamped()
        pose.header.stamp = self.get_clock().now().to_msg()
        pose.header.frame_id = self.navigation.get("frame_id", "map")
        pose.pose.position.x = float(pose_data["x"])
        pose.pose.position.y = float(pose_data["y"])
        pose.pose.orientation.z = math.sin(float(pose_data["yaw"]) / 2.0)
        pose.pose.orientation.w = math.cos(float(pose_data["yaw"]) / 2.0)
        goal.pose = pose
        response_future = self.nav_client.send_goal_async(goal)
        while rclpy.ok() and not response_future.done():
            if handle.is_cancel_requested:
                raise asyncio.CancelledError()
            await asyncio.sleep(0.02)
        nav_handle = response_future.result()
        if not nav_handle.accepted:
            raise RuntimeError("NAV2_GOAL_REJECTED")
        result_future = nav_handle.get_result_async()
        while rclpy.ok() and not result_future.done():
            if handle.is_cancel_requested:
                nav_handle.cancel_goal_async()
                raise asyncio.CancelledError()
            await asyncio.sleep(0.02)
        status = result_future.result().status
        if status != GoalStatus.STATUS_SUCCEEDED:
            raise RuntimeError("NAV2_STATUS_%d" % status)

    async def _deliver(self, goal_handle):
        result = DeliverCargo.Result()
        task_id = goal_handle.request.task_id
        try:
            safe_zone, dropoff, return_goal = self._route(goal_handle.request.destination)
            self.waiting_task_id = None
            self.placement_reviewed = False
            self.placed = False
            self.resume_requested = False
            self._publish_active(True)
            self._feedback(goal_handle, DeliverCargo.Feedback.PHASE_SAFE_ZONE)
            await self._navigate(goal_handle, safe_zone)
            self._feedback(goal_handle, DeliverCargo.Feedback.PHASE_DROPOFF)
            await self._navigate(goal_handle, dropoff)

            self._publish_active(False)
            self.waiting_task_id = task_id
            self._feedback(goal_handle, DeliverCargo.Feedback.PHASE_ARRIVED_ENTRY)
            self.arrival_pub.publish(String(data=json.dumps({
                "task_id": task_id, "arrived": True,
                "side": "right" if goal_handle.request.destination == DeliverCargo.Goal.CASUALTY else "left",
                "destination": "casualty" if goal_handle.request.destination == DeliverCargo.Goal.CASUALTY else "materials",
                "team": "red" if self.current.team == MatchContext.TEAM_RED else "blue",
                "start_zone": self.current.start_zone,
            })))
            deadline = asyncio.get_running_loop().time() + float(self.navigation.get("placement_timeout_s", 60.0))
            while rclpy.ok() and not self.placement_reviewed:
                if goal_handle.is_cancel_requested:
                    raise asyncio.CancelledError()
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError("PLACEMENT_CONFIRMATION_TIMEOUT")
                await asyncio.sleep(0.02)

            deadline = asyncio.get_running_loop().time() + 30.0
            while rclpy.ok() and not self.resume_requested:
                if goal_handle.is_cancel_requested:
                    raise asyncio.CancelledError()
                if asyncio.get_running_loop().time() >= deadline:
                    raise TimeoutError("RETURN_RESUME_TIMEOUT")
                await asyncio.sleep(0.02)

            self.waiting_task_id = None
            self._publish_active(True)
            self._feedback(goal_handle, DeliverCargo.Feedback.PHASE_RETURN)
            await self._navigate(goal_handle, return_goal)
            self._publish_active(False)
            result.success = True
            result.placed = self.placed
            result.reason = ("RETURNED_AFTER_VISUAL_RELEASE" if self.placed else
                             "RETURNED_PLACEMENT_NOT_CONFIRMED")
            goal_handle.succeed()
        except asyncio.CancelledError:
            self._publish_active(False)
            self.waiting_task_id = None
            result.reason = "DELIVERY_CANCELLED"
            goal_handle.canceled()
        except Exception as exc:
            self._publish_active(False)
            self.waiting_task_id = None
            result.reason = str(exc)
            self.get_logger().error("Cargo delivery failed: %s" % result.reason)
            goal_handle.abort()
        return result


def main(args=None):
    rclpy.init(args=args)
    node = NavigationContext()
    try:
        from rclpy.executors import MultiThreadedExecutor
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
