"""Only node allowed to publish /cmd_vel_safe."""
import time

from geometry_msgs.msg import Twist
from nav2_msgs.action import NavigateToPose
from nav_msgs.msg import Odometry
from rclpy.action import ActionClient
from rclpy.node import Node
import rclpy
from sensor_msgs.msg import Image, LaserScan
from std_msgs.msg import Bool, UInt8
from tf2_ros import Buffer, TransformException, TransformListener

from gc_interfaces.srv import SetChassisMode
from gc_rescue.chassis import ChassisManager, NAVIGATION, STOP, VISION


MODE_TO_BYTE = {STOP: 0, VISION: 1, NAVIGATION: 2}
BYTE_TO_MODE = {value: key for key, value in MODE_TO_BYTE.items()}


class ChassisManagerNode(Node):
    def __init__(self):
        super().__init__("chassis_manager")
        # 独立 GC 总控兼容节点；G 接管底盘时不并行启动。
        self.declare_parameter("map_frame", "map")  # TF 全局坐标系名，须与定位节点一致。
        self.declare_parameter("base_frame", "base_link")  # TF 底盘坐标系，X前/Y左/Z上。
        self.declare_parameter("input_timeout_s", 0.5)  # s；输入陈旧后停车，调大允许更旧的指令。
        self.map_frame = self.get_parameter("map_frame").value
        self.base_frame = self.get_parameter("base_frame").value
        self.input_timeout = float(self.get_parameter("input_timeout_s").value)
        self.manager = ChassisManager()
        self.last = {"vision": None, "scan": None, "odom": None}
        self.vision_ready = False
        self.navigation_active = False
        self.last_status = None
        self.last_error = ""
        self.output = self.create_publisher(Twist, "/cmd_vel_safe", 10)
        self.mode_pub = self.create_publisher(UInt8, "/gc/chassis/active_mode", 10)
        self.emergency_pub = self.create_publisher(Bool, "/gc/chassis/emergency_stop", 10)
        self.nav_client = ActionClient(self, NavigateToPose, "/navigate_to_pose")
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=True)
        self.create_subscription(Twist, "/cmd_vel_vision", self._vision_cmd, 10)
        self.create_subscription(Twist, "/cmd_vel_nav", self._nav_cmd, 10)
        self.create_subscription(Image, "/hik/image_raw", self._camera, 2)
        self.create_subscription(LaserScan, "/scan", self._scan, 10)
        self.create_subscription(Odometry, "/odom", self._odom, 10)
        self.create_subscription(Bool, "/gc/vision/ready", self._vision_health, 10)
        self.create_subscription(Bool, "/gc/navigation/active", self._navigation_active, 10)
        from gc_interfaces.msg import McuStatus
        self.create_subscription(McuStatus, "/gc/mcu/status", self._mcu_status, 10)
        self.create_service(SetChassisMode, "/chassis/set_mode", self._set_mode)
        self.timer = self.create_timer(0.02, self._tick)

    def _vision_cmd(self, msg):
        self.manager.command(VISION, self._twist(msg), time.monotonic())

    def _nav_cmd(self, msg):
        self.manager.command(NAVIGATION, self._twist(msg), time.monotonic())

    @staticmethod
    def _twist(msg):
        from gc_rescue.chassis import Twist as CoreTwist
        return CoreTwist(msg.linear.x, msg.linear.y, msg.angular.z)

    def _camera(self, _):
        self.last["vision"] = time.monotonic()

    def _scan(self, msg):
        if msg.ranges and msg.angle_increment > 0:
            self.last["scan"] = time.monotonic()

    def _odom(self, _):
        self.last["odom"] = time.monotonic()

    def _vision_health(self, msg):
        self.vision_ready = bool(msg.data)

    def _navigation_active(self, msg):
        self.navigation_active = bool(msg.data)

    def _mcu_status(self, msg):
        now = time.monotonic()
        stopped = bool(msg.stopped)
        fault = msg.encoder_fault or msg.host_timeout
        host = msg.control_source == msg.CONTROL_HOST
        self.manager.mcu_feedback(stopped, now, rc_active=msg.rc_active,
                                  fault=fault, host_control=host)
        self.last_status = now

    def _set_mode(self, request, response):
        mode = BYTE_TO_MODE.get(request.mode)
        if mode is None:
            response.accepted = False
            response.reason = "INVALID_MODE"
        else:
            accepted, reason = self.manager.request_mode(
                mode, time.monotonic(), old_goal_cancelled=not self.navigation_active)
            response.accepted, response.reason = accepted, reason
        response.active_mode = MODE_TO_BYTE[self.manager.mode]
        return response

    def _tf_ready(self):
        try:
            self.tf_buffer.lookup_transform(self.map_frame, self.base_frame, rclpy.time.Time())
            return True
        except TransformException:
            return False

    def _tick(self):
        now = time.monotonic()
        self.manager.set_health(
            camera=(self.vision_ready and self.last["vision"] is not None
                    and now - self.last["vision"] <= self.input_timeout),
            nav=self.nav_client.server_is_ready(),
            scan=self.last["scan"] is not None and now - self.last["scan"] <= self.input_timeout,
            odom=self.last["odom"] is not None and now - self.last["odom"] <= self.input_timeout,
            tf=self._tf_ready(),
        )
        core = self.manager.tick(now)
        out = Twist()
        out.linear.x, out.linear.y, out.angular.z = core.linear_x, core.linear_y, core.angular_z
        self.output.publish(out)
        mode = UInt8()
        mode.data = MODE_TO_BYTE[self.manager.mode]
        self.mode_pub.publish(mode)
        emergency = Bool()
        emergency.data = bool(self.manager.error)
        self.emergency_pub.publish(emergency)
        if self.manager.error and self.manager.error != self.last_error:
            self.get_logger().error("Chassis safety stop: %s" % self.manager.error)
            self.last_error = self.manager.error


def main(args=None):
    rclpy.init(args=args)
    node = ChassisManagerNode()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
