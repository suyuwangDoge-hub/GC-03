"""Single owner of the AX650-to-STM32 AA55 UART."""
import asyncio
import threading
import time

from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
import rclpy

from gc_interfaces.action import ExecuteMcuAction
from gc_interfaces.msg import MatchContext, McuStatus
from std_msgs.msg import Bool, UInt8
from gc_rescue.protocol import (
    DRIVE_MM, GRIP, ROTATE_MDEG, Link, STATUS_ENCODER_FAULT, STATUS_HOST_TIMEOUT,
    STATUS_RC_ACTIVE, STATUS_STOPPED, SUPPORTED_ACTIONS, TEAM_UNKNOWN, ZONE_UNKNOWN,
)


class McuBridge(Node):
    def __init__(self):
        super().__init__("mcu_bridge")
        # 留存扩展协议桥：当前实车由 G 独占串口，纯视觉流程不启动本节点。
        self.declare_parameter("device", "")  # 必填稳定串口路径，优先 /dev/serial/by-id 或 by-path。
        self.declare_parameter("baud", 115200)  # bit/s；必须与对应扩展协议固件一致，8N1。
        self.declare_parameter("protocol", "aa55_extended")  # 协议变体，不兼容当前 G 的状态位布局。
        self.device = self.get_parameter("device").value
        self.baud = int(self.get_parameter("baud").value)
        self.protocol = self.get_parameter("protocol").value
        self.serial = None
        self.link = None
        self.lock = threading.RLock()
        self.last_open_attempt = 0.0
        self.last_status = None
        self.last_status_at = None
        self.match_context = None
        self.chassis_mode = 0
        self.chassis_mode_seen = False
        self.chassis_mode_at = None
        self.status_pub = self.create_publisher(McuStatus, "/gc/mcu/status", 10)
        context_qos = QoSProfile(
            depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
            reliability=ReliabilityPolicy.RELIABLE)
        self.match_pub = self.create_publisher(
            MatchContext, "/gc/mcu/match_context", context_qos)
        from geometry_msgs.msg import Twist
        self.create_subscription(Twist, "/cmd_vel_safe", self._velocity, 10)
        self.create_subscription(UInt8, "/gc/chassis/active_mode", self._mode, 10)
        self.create_subscription(Bool, "/gc/chassis/emergency_stop",
                                 self._emergency_stop, 10)
        self.action_server = ActionServer(
            self, ExecuteMcuAction, "/gc/mcu/execute_action",
            execute_callback=self._execute,
            goal_callback=self._goal,
            cancel_callback=self._cancel,
        )
        self.timer = self.create_timer(0.01, self._poll)
        if self.protocol != "aa55_extended":
            self.get_logger().error("Only the adapted AA55 extended protocol is supported")
        if not self.device:
            self.get_logger().error("MCU serial device is empty; UART remains closed")

    def _connect(self, now):
        if (self.serial or self.protocol != "aa55_extended" or not self.device
                or now - self.last_open_attempt < 1.0):
            return
        self.last_open_attempt = now
        try:
            import serial
            self.serial = serial.Serial(self.device, self.baud, timeout=0, write_timeout=0.02)
            self.link = Link(self._write, log=lambda event: None)
            self.link.send_stop(now)
            self.get_logger().info("Opened AA55 MCU UART on %s at %d baud" % (self.device, self.baud))
        except Exception as exc:
            self.serial = None
            self.link = None
            self.get_logger().error("MCU UART unavailable: %s" % exc)

    def _write(self, raw):
        if self.serial is None or not self.serial.is_open:
            return 0
        try:
            return self.serial.write(raw)
        except Exception as exc:
            self.get_logger().error("MCU UART write failed: %s" % exc)
            return 0

    def _poll(self):
        now = time.monotonic()
        self._connect(now)
        if self.serial is None or self.link is None:
            return
        try:
            with self.lock:
                self.link.poll(self.serial.read(4096), now)
                while self.link.events:
                    kind, value = self.link.events.popleft()
                    if kind == "STATUS":
                        self.last_status = value
                        self._publish_status(value)
                        if value["match_started"]:
                            self._publish_match(value)
        except Exception as exc:
            self.get_logger().error("MCU protocol error: %s" % exc)

    def _publish_status(self, data):
        self.last_status_at = time.monotonic()
        msg = McuStatus()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.flags = data["flags"]
        msg.team = data["team"]
        msg.start_zone = data["start_zone"]
        msg.match_started = data["match_started"]
        msg.active_action_id = data["active_action_id"]
        msg.control_source = data["control"]
        msg.stopped = bool(data["flags"] & STATUS_STOPPED)
        msg.host_timeout = bool(data["flags"] & STATUS_HOST_TIMEOUT)
        msg.rc_active = bool(data["flags"] & STATUS_RC_ACTIVE)
        msg.encoder_fault = bool(data["flags"] & STATUS_ENCODER_FAULT)
        self.status_pub.publish(msg)

    def _publish_match(self, data):
        team, zone = data["team"], data["start_zone"]
        if team not in (0, 1) or zone not in (1, 2, 3, 4):
            return
        key = (team, zone)
        if self.match_context == key:
            return
        if self.match_context is not None:
            self.get_logger().error("Ignoring changed MCU match context after start")
            return
        msg = MatchContext()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.team = team
        msg.start_zone = zone
        msg.started = True
        if self.link and self.link.last_rx:
            msg.mcu_sequence = self.link.last_rx.sequence_id
        self.match_pub.publish(msg)
        self.match_context = key
        self.get_logger().info("MCU match started: team=%s zone=%d" % (
            "red" if team == 0 else "blue", zone))

    def _mode(self, msg):
        self.chassis_mode = msg.data
        self.chassis_mode_seen = True
        self.chassis_mode_at = time.monotonic()

    def _emergency_stop(self, msg):
        if not msg.data or self.link is None:
            return
        try:
            with self.lock:
                now = time.monotonic()
                self.link.send_stop(now)
                self.link.cancel_pending(now)
        except Exception as exc:
            self.get_logger().error("MCU emergency stop failed: %s" % exc)

    def _velocity(self, msg):
        if self.link is None:
            return
        values = (int(round(msg.linear.x * 1000)),
                  int(round(msg.linear.y * 1000)),
                  int(round(msg.angular.z * 1000)))
        try:
            with self.lock:
                self.link.send_chassis(*values, time.monotonic())
        except Exception as exc:
            self.get_logger().error("Safe chassis command rejected: %s" % exc)

    def _goal(self, request):
        if self.link is None or self.protocol != "aa55_extended" or self.link.error:
            return GoalResponse.REJECT
        if request.command not in SUPPORTED_ACTIONS or request.task_id == 0 or self.link.pending is not None:
            return GoalResponse.REJECT
        if ((request.command == GRIP and request.value not in (0, 1))
                or (request.command == DRIVE_MM
                    and (request.value == 0 or abs(request.value) > 2000))
                or (request.command == ROTATE_MDEG
                    and (request.value == 0 or abs(request.value) > 360000))):
            return GoalResponse.REJECT
        now = time.monotonic()
        if (self.last_status is None or self.last_status_at is None
                or now - self.last_status_at > 0.5 or not self.chassis_mode_seen
                or self.chassis_mode_at is None or now - self.chassis_mode_at > 0.5):
            return GoalResponse.REJECT
        data = self.last_status
        if (not data["flags"] & STATUS_STOPPED or data["control"] != 1
                or data["flags"] & (STATUS_RC_ACTIVE | STATUS_HOST_TIMEOUT | STATUS_ENCODER_FAULT)):
            return GoalResponse.REJECT
        if request.command in (DRIVE_MM, ROTATE_MDEG) and self.chassis_mode != 0:
            return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _cancel(self, _goal_handle):
        if self.link is None:
            return CancelResponse.REJECT
        with self.lock:
            return (CancelResponse.ACCEPT if self.link.cancel_pending(time.monotonic())
                    else CancelResponse.REJECT)

    async def _execute(self, goal_handle):
        request = goal_handle.request
        result = ExecuteMcuAction.Result()
        if self.link is None:
            result.reason = "MCU_AA55_LINK_UNAVAILABLE"
            goal_handle.abort()
            return result
        try:
            with self.lock:
                pending = self.link.request(request.command, request.value, time.monotonic())
        except Exception as exc:
            result.reason = str(exc)
            goal_handle.abort()
            return result
        feedback = ExecuteMcuAction.Feedback()
        while rclpy.ok() and not pending.done and not pending.failed and not self.link.error:
            feedback.phase = 3 if pending.started else (2 if pending.acked else 1)
            feedback.sequence_id = pending.message.sequence_id
            feedback.action_id = pending.message.action_id
            goal_handle.publish_feedback(feedback)
            await asyncio.sleep(0.02)
        result.error_code = pending.error_code
        if goal_handle.is_cancel_requested:
            result.reason = "ACTION_CANCELLED"
            goal_handle.canceled()
        elif pending.done:
            with self.lock:
                self.link.consume()
            result.success = True
            goal_handle.succeed()
        else:
            result.reason = self.link.error or "MCU_ACTION_FAILED"
            goal_handle.abort()
        return result

    def destroy_node(self):
        if self.serial is not None:
            try:
                self.serial.close()
            except Exception:
                pass
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = McuBridge()
    try:
        from rclpy.executors import MultiThreadedExecutor
        executor = MultiThreadedExecutor(num_threads=3)
        executor.add_node(node)
        executor.spin()
    finally:
        node.destroy_node()
        rclpy.shutdown()
