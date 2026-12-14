#!/usr/bin/env python3

import fcntl
import math
import os
import struct
import termios
import time

import rclpy
from geometry_msgs.msg import PoseWithCovarianceStamped, Twist
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.task import Future
from std_msgs.msg import UInt8, UInt16


HEADER = b'\xaa\x55'
CMD_VELOCITY = 0x01
CMD_STOP = 0x02
CMD_GRIP = 0x03
CMD_PHASE = 0x04
CMD_TURN = 0x05
STATUS = 0x81
START_ZONE = 0x82
START_SELECTION = 0x83
START_EVENT = 0x84
FRAME_LENGTHS = {STATUS: 6, START_ZONE: 5, START_SELECTION: 6, START_EVENT: 6}
# The map is centered on the 3 m field. +X points down the drawing, +Y right.
ARENA_STARTS = ((-1.35, -1.35), (-1.35, 1.35), (1.35, -1.35), (1.35, 1.35))
SAFETY_YAW = {1: math.pi, 2: 0.0}
TX_PERIOD = 0.04
CMD_TIMEOUT = 0.20
STATUS_TIMEOUT = 0.30


def crc8(data):
    crc = 0
    for byte in data:
        crc ^= byte
        for _ in range(8):
            crc = ((crc << 1) ^ (0x31 if crc & 0x80 else 0)) & 0xff
    return crc


def encode_frame(command, payload=b''):
    body = bytes([command]) + payload
    return HEADER + body + bytes([crc8(body)])


class MatchActions:
    """GC action endpoint. Only the serial timer writes to the STM32."""
    IMU_READY, TURNING, DONE, ERROR = 0x08, 0x10, 0x20, 0x40

    def __init__(self, node):
        # Manual navigation and the standalone UART utilities do not need GC.
        from gc_interfaces.action import ExecuteMcuAction
        self.action = ExecuteMcuAction
        self.node = node
        self.busy = False
        self.flags = self.feedback = 0
        self.server = ActionServer(node, ExecuteMcuAction, '/gc/mcu/execute_action',
                                   self.execute, goal_callback=self.accept,
                                   cancel_callback=lambda _: CancelResponse.ACCEPT)

    def accept(self, req):
        if self.busy or self.node.phase != 2 or not self.node.selection:
            return GoalResponse.REJECT
        if req.command == self.action.Goal.ROTATE_MDEG and 100 <= abs(req.value) <= 360000:
            # GC uses millidegrees, STM32 uses signed tenths (minimum 0.1 degree).
            self.angle = round(req.value / 100)
            self.frame = encode_frame(CMD_TURN, struct.pack('<h', self.angle))
        elif req.command == self.action.Goal.GRIP and req.value in (0, 1):
            self.angle = 0
            self.grip_bit = 2 << req.value
            self.frame = encode_frame(CMD_GRIP, bytes([req.value]))
        else:
            return GoalResponse.REJECT
        self.busy = True
        self.goal = self.sent = None
        self.started = False
        self.reason = None
        return GoalResponse.ACCEPT

    async def execute(self, goal):
        self.completion = Future()
        self.goal = goal
        reason = await self.completion
        result = self.action.Result()
        result.reason = reason
        if goal.is_cancel_requested:
            goal.canceled()
        elif reason:
            goal.abort()
        else:
            result.success = True
            goal.succeed()
        self.busy = False
        return result

    def status(self, flags, feedback, now):
        self.flags, self.feedback = flags, feedback
        if not self.busy or self.sent is None or self.reason is not None:
            return
        if not self.angle:
            if feedback & self.grip_bit and now - self.sent >= .10:
                self.reason = ''
        elif flags & self.ERROR:
            self.reason = 'STM32_TURN_ERROR'
        elif flags & self.TURNING:
            if not self.started:
                self.started = True
                self.goal.publish_feedback(self.action.Feedback(phase=3))
        elif self.started:
            # DONE is latched. Only consume it after THIS command entered TURNING.
            if not flags & self.DONE:
                self.reason = 'STM32_TURN_INTERRUPTED'
            elif feedback & 1:
                self.reason = ''

    def exchange(self, now, running):
        if self.goal is None or self.completion.done():
            return
        if not running or self.goal.is_cancel_requested or self.flags & 5:
            self.reason = 'ACTION_CANCELLED_OR_CHASSIS_UNAVAILABLE'
        elif self.sent is None:
            if not self.feedback & 1 or self.flags & self.TURNING:
                self.reason = 'CHASSIS_MOVING'
            elif self.angle and not self.flags & self.IMU_READY:
                self.reason = 'STM32_IMU_NOT_READY'
            else:
                self.sent = now
                self.deadline = now + (4 + .0075 * abs(self.angle) if self.angle else 2)
                self.goal.publish_feedback(self.action.Feedback(phase=1))
                return self.frame
        elif self.reason is None and now > self.deadline:
            self.reason = 'STM32_ACTION_TIMEOUT'
        if self.reason is not None:
            self.completion.set_result(self.reason)
            if self.reason:
                return encode_frame(CMD_STOP)


class ChassisSerial(Node):
    def __init__(self):
        super().__init__('chassis_serial')
        self.port = self.declare_parameter('port', '').value
        self.receive_buffer = bytearray()
        self.last_status_time = float('-inf')
        self.last_command_time = float('-inf')
        self.velocity_frame = None
        self.sending_velocity = False
        self.status_flags = self.create_publisher(UInt8, 'chassis/status_flags', 10)
        self.start_zone = self.create_publisher(UInt8, 'chassis/start_zone', 10)
        self.safety_zone = self.create_publisher(UInt8, 'chassis/safety_zone', 10)
        self.start_request = self.create_publisher(UInt8, 'chassis/start_request', 10)
        self.match = self.declare_parameter('match', False).value
        self.selection = None
        if self.match:
            self.actions = MatchActions(self)
            self.feedback = self.create_publisher(UInt16, 'chassis/feedback', 1)
            self.start = self.create_publisher(UInt8, 'chassis/start_event', 1)
            self.sent_phase = None
            self.phase = 0
            self.phase_at = self.phase_sent = float('-inf')
            self.grip = None
            self.create_subscription(UInt8, 'mission/phase', self.update_phase, 1)
            self.create_subscription(UInt8, 'mission/grip', self.update_grip, 1)
        self.initial_pose = None
        self.pending_initial_pose = None
        if self.declare_parameter('arena_start_pose', False).value:
            self.initial_pose = self.create_publisher(PoseWithCovarianceStamped, 'initialpose', 10)
            self.pose_sent = float('-inf')
            if self.match:
                self.create_subscription(PoseWithCovarianceStamped, 'amcl_pose', self.localized, 1)
        self.create_subscription(Twist, 'cmd_vel', self.receive_velocity, 1)

    def localized(self, message):
        if self.pose_sent > float('-inf') and message.header.frame_id == 'map':
            self.pending_initial_pose = None

    def update_phase(self, message):
        if message.data <= 3:
            self.phase = message.data
            self.phase_at = time.monotonic()
            if self.phase >= 1:
                self.pending_initial_pose = None

    def update_grip(self, message):
        if message.data in (0, 1):
            self.grip = message.data

    def receive_velocity(self, message):
        now = time.monotonic()
        speeds = (message.linear.x, message.linear.y, message.angular.z)
        if now - self.last_status_time > STATUS_TIMEOUT:
            return
        if not all(-32.768 <= speed <= 32.767 for speed in speeds):
            self.velocity_frame = None
            return

        # Twist uses m/s and rad/s. The STM32 expects signed mm/s and mrad/s.
        vx, vy, wz = (round(speed * 1000) for speed in speeds)
        self.velocity_frame = encode_frame(CMD_VELOCITY, struct.pack('<hhh', vx, vy, wz))
        self.last_command_time = now

    def read_frames(self, fd, now):
        try:
            self.receive_buffer.extend(os.read(fd, 4096))
        except BlockingIOError:
            pass

        while True:
            start = self.receive_buffer.find(HEADER)
            if start < 0:
                # A read can end just after the first header byte.
                if self.receive_buffer.endswith(b'\xaa'):
                    del self.receive_buffer[:-1]
                else:
                    self.receive_buffer.clear()
                return
            del self.receive_buffer[:start]
            if len(self.receive_buffer) < 3:
                return

            command = self.receive_buffer[2]
            length = FRAME_LENGTHS.get(command)
            if length is None:
                del self.receive_buffer[:1]
                continue
            if len(self.receive_buffer) < length:
                return

            frame = self.receive_buffer[:length]
            if crc8(frame[2:-1]) != frame[-1]:
                del self.receive_buffer[:1]
                continue
            del self.receive_buffer[:length]
            if command == STATUS:
                if now - self.last_status_time > STATUS_TIMEOUT:
                    self.get_logger().info('STM32 status received')
                self.last_status_time = now
                self.status_flags.publish(UInt8(data=frame[3]))
                if self.match:
                    self.actions.status(frame[3], frame[4], now)
                    self.feedback.publish(UInt16(data=(frame[3] << 8) | frame[4]))
                    if frame[4] & 0x80:
                        self.confirm((frame[4] >> 3) & 7, 1 + ((frame[4] >> 6) & 1))
                    else:
                        self.selection = None
                        self.pending_initial_pose = None
            elif command == START_ZONE and 1 <= frame[3] <= 4:
                self.start_zone.publish(UInt8(data=frame[3]))
                self.get_logger().info(f'STM32 start zone {frame[3]} confirmed, waiting for safety zone')
            elif command == START_SELECTION:
                self.confirm(frame[3], frame[4])
            elif (command == START_EVENT and self.match and self.phase == 1
                  and now - self.phase_at < STATUS_TIMEOUT and self.selection == tuple(frame[3:5])):
                self.start.publish(UInt8(data=frame[3] * 16 + frame[4]))

    def confirm(self, zone, safety):
        if not 1 <= zone <= 4 or safety not in SAFETY_YAW:
            return
        if self.match and self.selection == (zone, safety):
            return
        self.selection = (zone, safety)
        self.safety_zone.publish(UInt8(data=safety))
        if not self.match:
            self.start_request.publish(UInt8(data=zone))
        self.get_logger().info(f'STM32 selection confirmed: start zone {zone}, safety zone {safety}')
        if self.initial_pose is None:
            return
        x, y = ARENA_STARTS[zone - 1]
        yaw = SAFETY_YAW[safety]
        pose = PoseWithCovarianceStamped()
        pose.header.frame_id = 'map'
        pose.pose.pose.position.x = x
        pose.pose.pose.position.y = y
        pose.pose.pose.orientation.z = math.sin(yaw / 2)
        pose.pose.pose.orientation.w = math.cos(yaw / 2)
        pose.pose.covariance[0] = pose.pose.covariance[7] = 0.10 ** 2
        pose.pose.covariance[35] = math.radians(10) ** 2
        self.pose_sent = float('-inf')
        self.pending_initial_pose = pose

    @staticmethod
    def write_frame(fd, frame):
        if os.write(fd, frame) != len(frame):
            raise OSError('Incomplete STM32 serial write')

    def stop(self, fd):
        if self.sending_velocity or (self.match and self.actions.busy):
            self.sending_velocity = False
            self.write_frame(fd, encode_frame(CMD_STOP))

    def exchange(self, fd):
        now = time.monotonic()
        self.read_frames(fd, now)
        # The operator can finish selecting while AMCL is still starting.
        if (self.pending_initial_pose is not None and self.initial_pose.get_subscription_count()
                and now - self.pose_sent > 1.0):
            pose = self.pending_initial_pose
            pose.header.stamp = self.get_clock().now().to_msg()
            self.initial_pose.publish(pose)
            self.pose_sent = now
            if not self.match:
                self.pending_initial_pose = None
            self.get_logger().info('Published the confirmed arena start pose to AMCL')
        if self.match:
            phase = self.phase if now - self.phase_at < STATUS_TIMEOUT else 0
            if now - self.phase_sent >= 0.10 or phase != self.sent_phase:
                self.write_frame(fd, encode_frame(CMD_PHASE, bytes([phase])))
                self.phase_sent, self.sent_phase = now, phase
            if phase != 2 or not self.selection:
                self.velocity_frame = None
            if self.actions.busy:
                # Even an all-zero 0x01 cancels an autonomous 0x05 on STM32.
                self.velocity_frame = self.grip = None
                self.sending_velocity = False
                running = phase == 2 and self.selection and now - self.last_status_time <= STATUS_TIMEOUT
                frame = self.actions.exchange(now, running)
                if frame:
                    self.write_frame(fd, frame)
                return
            if self.grip is not None:
                if phase == 2 and self.selection and now - self.last_status_time <= STATUS_TIMEOUT:
                    self.write_frame(fd, encode_frame(CMD_GRIP, bytes([self.grip])))
                self.grip = None
        if now - self.last_status_time > STATUS_TIMEOUT or now - self.last_command_time > CMD_TIMEOUT:
            self.velocity_frame = None
        if self.velocity_frame is None:
            self.stop(fd)
            return

        # RC/timeout flags report the current source. The next valid velocity
        # frame takes precedence over RC in Chassis_task.
        self.write_frame(fd, self.velocity_frame)
        self.sending_velocity = True


def main():
    rclpy.init()
    node = ChassisSerial()
    try:
        if not node.port:
            node.get_logger().error('Set the STM32 serial device with -p port:=/dev/serial/by-path/...')
            return 1

        fd = os.open(node.port, os.O_RDWR | os.O_NOCTTY | os.O_NONBLOCK)
        with os.fdopen(fd, 'r+b', buffering=0):
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            original = termios.tcgetattr(fd)
            settings = [
                0, 0, termios.CS8 | termios.CREAD | termios.CLOCAL, 0,
                termios.B115200, termios.B115200, original[6][:],
            ]
            settings[6][termios.VMIN] = 1
            settings[6][termios.VTIME] = 0
            termios.tcsetattr(fd, termios.TCSAFLUSH, settings)
            try:
                clock = Clock(clock_type=ClockType.STEADY_TIME)
                node.create_timer(TX_PERIOD, lambda: node.exchange(fd), clock=clock)
                node.get_logger().info(f'Opened {node.port} at 115200 8N1, waiting for STM32 status')
                rclpy.spin(node)
            finally:
                try:
                    node.stop(fd)
                finally:
                    termios.tcsetattr(fd, termios.TCSADRAIN, original)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except (OSError, termios.error) as error:
        node.get_logger().error(f'{node.port}: {error}')
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
