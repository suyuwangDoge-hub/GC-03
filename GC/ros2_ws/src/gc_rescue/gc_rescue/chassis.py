"""Pure chassis ownership arbiter; only its output may reach the MCU bridge."""
from dataclasses import dataclass
import math

STOP, VISION, NAVIGATION = "STOP", "VISION", "NAVIGATION"
MODES = {STOP, VISION, NAVIGATION}


@dataclass(frozen=True)
class Twist:
    linear_x: float = 0.0
    linear_y: float = 0.0
    angular_z: float = 0.0

    def zero(self):
        return self.linear_x == 0 and self.linear_y == 0 and self.angular_z == 0


ZERO = Twist()


class ChassisManager:
    def __init__(self, *, command_timeout=0.25, heartbeat_timeout=0.5,
                 max_linear=0.25, max_angular=0.7, log=lambda event: None):
        self.command_timeout, self.heartbeat_timeout = command_timeout, heartbeat_timeout
        self.max_linear, self.max_angular, self.log = max_linear, max_angular, log
        self.mode, self.pending_mode = STOP, None
        self.pending_since = None
        self.vision = self.navigation = None
        self.mcu_status_at = None
        self.mcu_stopped = self.stopped = False
        self.mcu_fault = self.rc_active = False
        self.host_control = False
        self.health = {"camera": False, "nav": False, "scan": False, "odom": False, "tf": False}
        self.error = ""
        self.rejected = {VISION: 0, NAVIGATION: 0}

    def set_health(self, **values):
        unknown = set(values) - set(self.health)
        if unknown:
            raise ValueError("UNKNOWN_HEALTH_FIELD:" + ",".join(sorted(unknown)))
        if any(type(v) is not bool for v in values.values()):
            raise ValueError("HEALTH_MUST_BE_BOOLEAN")
        self.health.update(values)

    def mcu_feedback(self, stopped, now, *, rc_active=False, fault=False, host_control=True):
        if (type(stopped) is not bool or type(rc_active) is not bool or type(fault) is not bool
                or type(host_control) is not bool
                or type(now) not in (int, float) or not math.isfinite(now)):
            raise ValueError("INVALID_MCU_FEEDBACK")
        if self.mcu_status_at is not None and now < self.mcu_status_at:
            self.error = "MCU_STATUS_TIME_REVERSED"
            return
        self.mcu_stopped = self.stopped = stopped
        self.rc_active, self.mcu_fault = rc_active, fault
        self.host_control = host_control
        self.mcu_status_at = now
        if host_control and not fault and not rc_active and self.error in (
                "HOST_CONTROL_NOT_GRANTED", "MCU_STATUS_STALE"):
            self.error = ""
        if rc_active or fault:
            self.mode, self.pending_mode, self.pending_since = STOP, None, None
            self.vision = self.navigation = None
            self.error = "RC_CONTROL_ACTIVE" if rc_active else "MCU_FAULT"

    def _ready(self, mode):
        if mode == NAVIGATION:
            return all(self.health[k] for k in ("nav", "scan", "odom", "tf"))
        if mode == VISION:
            return self.health["camera"]
        return True

    def request_mode(self, mode, now, *, old_goal_cancelled=False):
        if mode not in MODES:
            return False, "INVALID_MODE"
        if mode == self.mode and self.pending_mode is None:
            return True, "ALREADY_ACTIVE"
        if self.pending_mode is not None:
            if mode == self.pending_mode:
                return True, "WAITING_FOR_ZERO_CONFIRMATION"
            return False, "MODE_CHANGE_ALREADY_PENDING"
        if self.mode == NAVIGATION and mode != NAVIGATION and not old_goal_cancelled:
            return False, "NAVIGATION_GOAL_NOT_CANCELLED"
        if mode != STOP and not self._ready(mode):
            return False, "REQUIRED_INPUTS_NOT_READY"
        if mode != STOP and (self.rc_active or self.mcu_fault):
            return False, "MCU_NOT_IN_HOST_CONTROL"
        if mode != STOP and not self.host_control:
            return False, "HOST_CONTROL_NOT_GRANTED"
        if self.mcu_status_at is None or now - self.mcu_status_at > self.heartbeat_timeout:
            return False, "MCU_STATUS_STALE"
        self.vision = self.navigation = None
        self.pending_mode = mode
        self.pending_since = now
        self.error = ""
        self.log({"event": "mode_request", "t": now, "from": self.mode, "to": mode})
        return True, "WAITING_FOR_ZERO_CONFIRMATION"

    def command(self, source, twist, now):
        if source not in (VISION, NAVIGATION):
            raise ValueError("INVALID_CHASSIS_SOURCE")
        if (not isinstance(twist, Twist)
                or any(type(v) not in (int, float) or not math.isfinite(v)
                       for v in (twist.linear_x, twist.linear_y, twist.angular_z))):
            raise TypeError("TWIST_REQUIRED")
        if self.pending_mode is not None or source != self.mode:
            self.rejected[source] += 1
            self.log({"event": "velocity_rejected", "t": now, "mode": self.mode,
                      "source": source, "reason": "SOURCE_NOT_GRANTED"})
            return False
        setattr(self, "vision" if source == VISION else "navigation", (twist, now))
        return True

    def _limited(self, twist):
        return Twist(max(-self.max_linear, min(self.max_linear, twist.linear_x)),
                     max(-self.max_linear, min(self.max_linear, twist.linear_y)),
                     max(-self.max_angular, min(self.max_angular, twist.angular_z)))

    def tick(self, now):
        if self.mcu_status_at is None or now - self.mcu_status_at > self.heartbeat_timeout:
            self.mode, self.pending_mode, self.pending_since, self.error = STOP, None, None, "MCU_STATUS_STALE"
            return ZERO
        if self.rc_active or self.mcu_fault or not self.host_control:
            self.mode, self.pending_mode, self.pending_since, self.error = STOP, None, None, (
                "RC_CONTROL_ACTIVE" if self.rc_active else
                "MCU_FAULT" if self.mcu_fault else "HOST_CONTROL_NOT_GRANTED")
            return ZERO
        if self.pending_mode is not None:
            fresh_zero = (self.mcu_status_at is not None and self.pending_since is not None
                          and self.mcu_status_at > self.pending_since and self.mcu_stopped)
            if fresh_zero and self._ready(self.pending_mode):
                old, self.mode = self.mode, self.pending_mode
                self.pending_mode = None
                self.pending_since = None
                self.log({"event": "mode_granted", "t": now, "from": old, "to": self.mode})
            return ZERO
        if self.mode == STOP:
            return ZERO
        if not self._ready(self.mode):
            self.error = "CONTROL_HEALTH_LOST"
            self.log({"event": "safety_stop", "t": now, "mode": self.mode, "reason": self.error})
            self.mode = STOP
            return ZERO
        item = self.vision if self.mode == VISION else self.navigation
        if item is None or now - item[1] > self.command_timeout:
            self.error = "VELOCITY_SOURCE_TIMEOUT"
            self.log({"event": "safety_stop", "t": now, "mode": self.mode, "reason": self.error})
            self.mode = STOP
            return ZERO
        return self._limited(item[0])
