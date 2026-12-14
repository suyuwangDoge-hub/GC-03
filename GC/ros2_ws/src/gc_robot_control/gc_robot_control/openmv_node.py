"""OpenMV serial transport and result validation on AX650."""
import time

import rclpy
from rclpy.node import Node
from std_msgs.msg import Bool
from gc_interfaces.msg import OpenMVResult, OpenMVVerifyRequest
from gc_rescue.openmv import Verifier


STATUS = {"UNKNOWN": 0, "EMPTY": 1, "OK": 2, "WRONG_CLASS": 3,
          "OVER_COUNT": 4, "DANGER": 5, "PLACEMENT_FAILED": 6}
LABELS = ("ordinary", "core", "injured", "danger")


class OpenMVBridge(Node):
    def __init__(self):
        super().__init__("openmv_bridge")
        # 旧双摄像头接口仅供兼容；当前单海康流程不实例化本节点。
        self.declare_parameter("device", "")  # OpenMV 的稳定串口路径，不能复用电控串口。
        self.declare_parameter("baud", 115200)  # bit/s；须与 OpenMV 应用一致，8N1。
        self.declare_parameter("result_timeout_s", 0.5)  # s；超过此时间的核查结果失效。
        self.device = self.get_parameter("device").value
        self.baud = int(self.get_parameter("baud").value)
        self.timeout = float(self.get_parameter("result_timeout_s").value)
        self.serial = None
        self.last_open_attempt = 0.0
        self.last_published = None
        self.verifier = Verifier(self._write, stable_frames=3, max_age=self.timeout)
        self.result_pub = self.create_publisher(OpenMVResult, "/gc/openmv/result", 10)
        self.ready_pub = self.create_publisher(Bool, "/gc/openmv/ready", 10)
        self.create_subscription(OpenMVVerifyRequest, "/gc/openmv/verify",
                                 self._request, 10)
        self.timer = self.create_timer(0.01, self._poll)
        if not self.device:
            self.get_logger().error("OpenMV serial device is empty; content verification is unavailable")

    def _connect(self, now):
        if self.serial or not self.device or now - self.last_open_attempt < 1.0:
            return
        self.last_open_attempt = now
        try:
            import serial
            self.serial = serial.Serial(self.device, self.baud, timeout=0, write_timeout=0.02)
            self.get_logger().info("Opened OpenMV UART on %s" % self.device)
        except Exception as exc:
            self.serial = None
            self.get_logger().error("OpenMV UART unavailable: %s" % exc)

    def _write(self, data):
        if self.serial is None or not self.serial.is_open:
            return 0
        try:
            return self.serial.write(data)
        except Exception as exc:
            self.get_logger().error("OpenMV UART write failed: %s" % exc)
            return 0

    def _request(self, msg):
        try:
            if msg.purpose not in (OpenMVVerifyRequest.PURPOSE_PICK,
                                   OpenMVVerifyRequest.PURPOSE_PLACEMENT):
                raise ValueError("INVALID_PURPOSE")
            purpose = ("PLACEMENT" if msg.purpose == OpenMVVerifyRequest.PURPOSE_PLACEMENT
                       else "PICK")
            destination = {
                OpenMVVerifyRequest.DESTINATION_MATERIALS: "MATERIALS",
                OpenMVVerifyRequest.DESTINATION_CASUALTY: "CASUALTY",
                OpenMVVerifyRequest.DESTINATION_NONE: "NONE",
            }.get(msg.destination, "INVALID")
            self.verifier.request(msg.task_id, msg.mode, list(msg.allowed_classes),
                                  msg.min_count, msg.max_count, time.monotonic(),
                                  purpose=purpose, destination=destination,
                                  target_id=msg.target_id,
                                  expected_class=msg.expected_class)
            self.last_published = None
        except Exception as exc:
            self.get_logger().error("OpenMV verification request rejected: %s" % exc)
            self._publish_unknown(msg, "REQUEST_FAILED:" + str(exc))

    def _poll(self):
        now = time.monotonic()
        self._connect(now)
        ready = Bool()
        ready.data = self.serial is not None and self.serial.is_open
        self.ready_pub.publish(ready)
        if self.serial is not None:
            try:
                data = self.serial.read(4096)
                if data:
                    self.verifier.feed(data, now)
            except Exception as exc:
                self.get_logger().error("OpenMV UART read failed: %s" % exc)
                try:
                    self.serial.close()
                except Exception:
                    pass
                self.serial = None
        result = self.verifier.snapshot(now)
        marker = (result.task_id, result.frame_seq, result.status,
                  result.stable_frames, result.received_at)
        if result.frame_seq >= 0 and marker != self.last_published:
            self.last_published = marker
            self._publish(result)

    def _publish(self, result):
        msg = OpenMVResult()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.task_id = result.task_id
        msg.frame_seq = result.frame_seq & 0xFFFF if result.frame_seq >= 0 else 0
        msg.status = STATUS.get(result.status, STATUS["UNKNOWN"])
        msg.purpose = (OpenMVResult.PURPOSE_PLACEMENT if result.purpose == "PLACEMENT"
                       else OpenMVResult.PURPOSE_PICK)
        msg.destination = {
            "MATERIALS": OpenMVResult.DESTINATION_MATERIALS,
            "CASUALTY": OpenMVResult.DESTINATION_CASUALTY,
        }.get(result.destination, OpenMVResult.DESTINATION_NONE)
        msg.target_id = result.target_id
        msg.placement_confirmed = result.placement_confirmed
        msg.inside_own_zone = result.inside_own_zone
        msg.on_barrier = result.on_barrier
        for name in LABELS:
            count = min(255, result.counts.get(name, 0))
            setattr(msg, name + "_count", count)
        msg.confidence = result.confidence
        msg.stable_frames = min(255, result.stable_frames)
        msg.reason = result.reason
        self.result_pub.publish(msg)

    def _publish_unknown(self, request, reason):
        msg = OpenMVResult()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.task_id = request.task_id
        msg.status = STATUS["UNKNOWN"]
        msg.purpose = request.purpose
        msg.destination = request.destination
        msg.target_id = request.target_id
        msg.reason = reason
        self.result_pub.publish(msg)

    def destroy_node(self):
        if self.serial is not None:
            self.serial.close()
        return super().destroy_node()


def main(args=None):
    rclpy.init(args=args)
    node = OpenMVBridge()
    try:
        rclpy.spin(node)
    finally:
        node.destroy_node()
        rclpy.shutdown()
