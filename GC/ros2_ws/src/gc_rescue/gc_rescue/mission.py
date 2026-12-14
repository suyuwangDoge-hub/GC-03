"""Event-driven rescue mission state machine; hardware is supplied through ports."""
import math

from .chassis import NAVIGATION, STOP, VISION, Twist, ZERO
from .core import choose_target, contains, usable
from .protocol import GRIP
from .docking import DockingController
from .perception import PERCEPTION_SWITCH_TIMEOUT_S, perception_mode_for_phase


class MissionController:
    """No sleep-based action completion and no camera-based safety-zone navigation."""
    def __init__(self, cfg, actions, chassis, motion, navigation, verifier=None,
                 journal=None, log=lambda event: None):
        self.cfg, self.actions, self.chassis = cfg, actions, chassis
        self.motion, self.navigation = motion, navigation
        self.journal, self.log = journal, log
        self.state, self.phase, self.reason = "00", "BOOT_STOP", ""
        if journal and journal.recovery_required():
            self.phase, self.reason = "FAULT_HOLD", "POWER_CYCLE_DURING_ACTIVE_MISSION"
        self.team, self.start_zone, self.start_seen = None, None, False
        self.context_sent = False
        self.first_done = bool(journal and journal.first_trip_done())
        self.task_id = journal.next_task_id() if journal else 1
        self.task = None
        self.target_id = None
        self.reserved_mode = None
        self.frame, self.last_frame_id = None, -1
        self.no_target_frames, self.search_rounds = 0, 0
        self.scan_at, self.scan_active = None, False
        self.align_tries = 0
        self.action_token, self.action_request = None, None
        self.mode_request = None
        self.motion_token = None
        self.nav_task_id, self.nav_purpose = None, ""
        self.nav_goal_key, self.nav_goal_id = None, 0
        self.dropoff_confirmed = False
        self.placement_confirmed = False
        self.docking = DockingController(cfg.get("vision", {}))
        self.raw_frame = None
        self.delivery_check_last_frame = -1
        self.delivery_check_frames = 0
        self._last_transition_at = 0.0
        self.now = 0.0
        self.motion_kind = None
        self.motion_returning = False
        self.motion_signature = None
        self.search_started_at = None
        self.perception_mode_since = 0.0
        self.perception_waiting = False
        self._event("startup", phase=self.phase)

    def _event(self, name, **fields):
        entry = {"event": name, "state": self.state, "phase": self.phase,
                 "mode": getattr(self.chassis, "mode", STOP), **fields}
        self.log(entry)
        return entry

    def _transition(self, state, phase, now, reason=""):
        old = {"state": self.state, "phase": self.phase}
        if perception_mode_for_phase(phase) != perception_mode_for_phase(self.phase):
            self.perception_mode_since = now
        self.state, self.phase, self.reason = state, phase, reason
        self._last_transition_at = now
        if phase == "SEARCH" and old["phase"] != "SEARCH":
            self.search_started_at = now
        if phase not in ("ALIGN", "ALIGN_RECHECK"):
            self.stable_frames = {}
        self._event("state", t=now, previous=old, reason=reason,
                    task_id=self.task["id"] if self.task else None,
                    task_mode=self.task["mode"] if self.task else self.reserved_mode)
        if self.journal:
            self.journal.checkpoint(self.state, self.phase, self.team, self.start_zone,
                                    self.task, self.first_done)

    def on_match_data(self, team, start_zone=None, start=False):
        if team not in ("red", "blue"):
            raise ValueError("TEAM_MUST_BE_RED_OR_BLUE")
        if start_zone is not None and (type(start_zone) is not int or start_zone not in (1, 2, 3, 4)):
            raise ValueError("START_ZONE_MUST_BE_1_TO_4")
        if self.start_seen and (team != self.team or
                                (start_zone is not None and start_zone != self.start_zone)):
            self._event("match_context_change_rejected", received_team=team,
                        received_zone=start_zone)
            return False
        if start and (start_zone is None and self.start_zone is None):
            self._event("start_rejected", reason="START_ZONE_MISSING")
            return False
        self.team = team
        if start_zone is not None:
            self.start_zone = start_zone
        self.start_seen = self.start_seen or bool(start)
        self._event("match_data", team=self.team, start_zone=self.start_zone, start=self.start_seen)
        return True

    def _stop(self, now, reason):
        mode = getattr(self.chassis, "mode", STOP)
        if mode == VISION:
            self.chassis.command(VISION, ZERO, now)
        elif mode == NAVIGATION:
            if not getattr(self.navigation, "idle", True):
                self.navigation.cancel()
                self._event("navigation_cancel_requested", t=now, reason=reason)
                return
            if getattr(self.chassis, "navigation_active", False):
                return
        if mode != STOP and self.mode_request != STOP:
            accepted, why = self.chassis.request_mode(
                STOP, now, old_goal_cancelled=getattr(self.navigation, "idle", True))
            if accepted:
                self.mode_request = STOP
            else:
                self._event("mode_request_rejected", t=now, requested=STOP, reason=why)
        self._event("stop_requested", t=now, reason=reason)

    def _hold(self, now, reason):
        if self.phase not in ("SAFE_HOLD", "FAULT_HOLD"):
            self._stop(now, reason)
            self._transition(self.state, "SAFE_HOLD", now, reason)
        else:
            self._stop(now, reason)

    def _ensure_mode(self, mode, now):
        if getattr(self.chassis, "mode", STOP) == mode and self.mode_request is None:
            return True
        if self.mode_request != mode:
            accepted, why = self.chassis.request_mode(
                mode, now, old_goal_cancelled=getattr(self.navigation, "idle", True))
            if not accepted:
                self._event("mode_request_rejected", t=now, requested=mode, reason=why)
                self._hold(now, "MODE_REJECTED:" + str(why))
                return False
            self.mode_request = mode
            self._event("mode_request", t=now, requested=mode)
        return getattr(self.chassis, "mode", STOP) == mode

    def on_mode_result(self, mode, accepted, stopped, reason=""):
        if mode != self.mode_request:
            self._event("stale_mode_result", requested=mode)
            return
        if not accepted:
            self.mode_request = None
            self._hold(self.now, "MODE_FAILED:" + (reason or mode))
            return
        self.chassis.mode = mode
        self.chassis.stopped = bool(stopped)
        self.mode_request = None
        self._event("mode_changed", mode=mode, stopped=bool(stopped), reason=reason)

    def _action_done(self, command, value, now):
        request = (command, value)
        if self.action_token is None:
            try:
                self.action_token = self.actions.request(command, value, now)
            except Exception as exc:
                self._hold(now, "ACTION_REQUEST_FAILED:" + str(exc))
                return False
            self.action_request = request
            self._event("action_command", t=now, token=self.action_token,
                        command=command, value=value)
            return False
        if self.action_request != request:
            self._hold(now, "ACTION_TRANSACTION_MISMATCH")
            return False
        status = self.actions.status(self.action_token)
        if status == "DONE":
            self._event("action_done", t=now, token=self.action_token,
                        command=command, value=value)
            self.action_token, self.action_request = None, None
            return True
        if status and status.startswith("FAILED"):
            self._hold(now, "ACTION_" + status)
        return False

    def on_nav_result(self, task_id, goal_id, status, reason=""):
        if task_id != self.nav_task_id or goal_id != self.nav_goal_id:
            self._event("stale_navigation_result", task_id=task_id, goal_id=goal_id, status=status)
            return
        self.navigation.status = status
        self.navigation.reason = reason
        if status in ("SUCCEEDED", "ABORTED", "CANCELED", "FAILED", "REJECTED"):
            self.navigation.idle = True
        elif status == "ACTIVE":
            self.navigation.idle = False
        self._event("navigation_feedback", task_id=task_id, status=status, reason=reason)

    def on_motion_result(self, token, status, reason=""):
        if token != self.motion_token:
            self._event("stale_motion_result", token=token)
            return
        self.motion.status = status
        self.motion.reason = reason
        self._event("motion_feedback", token=token, status=status, reason=reason)

    def _request_motion(self, kind, value, now):
        signature = (kind, value)
        if self.motion_signature is not None and self.motion_signature != signature:
            self._hold(now, "MOTION_TRANSACTION_MISMATCH")
            return False
        if self.motion_signature is None:
            self.motion_signature = signature
        if self.motion_token is None and not self.motion_returning:
            mode = getattr(self.chassis, "mode", STOP)
            if mode == VISION:
                self.chassis.command(VISION, ZERO, now)
            elif mode == NAVIGATION:
                if not getattr(self.navigation, "idle", False):
                    self.navigation.cancel()
                    return False
                if getattr(self.chassis, "navigation_active", False):
                    return False
            if mode != STOP:
                if self.mode_request != STOP:
                    accepted, why = self.chassis.request_mode(
                        STOP, now, old_goal_cancelled=getattr(self.navigation, "idle", True))
                    if not accepted:
                        self._hold(now, "MOTION_STOP_REJECTED:" + str(why))
                    else:
                        self.mode_request = STOP
                return False
            if self.mode_request is not None or not getattr(self.chassis, "stopped", False):
                return False
            try:
                self.motion_token = self.motion.request(kind, value, self.task_id)
            except Exception as exc:
                self._hold(now, "MOTION_REQUEST_FAILED:" + str(exc))
                return False
            self.motion_kind = signature
            self._event("motion_command", t=now, kind=kind, value=value, token=self.motion_token)
            return False
        if self.motion_token is not None:
            status = getattr(self.motion, "status", "")
            if status == "DONE":
                self.motion_token, self.motion_kind = None, None
                self.motion.status = ""
                self.motion_returning = True
            elif status and status.startswith("FAILED"):
                self._hold(now, "MOTION_" + status)
                return False
        if self.motion_returning:
            if getattr(self.chassis, "mode", STOP) != VISION:
                if self.mode_request != VISION:
                    accepted, why = self.chassis.request_mode(VISION, now)
                    if not accepted:
                        self._hold(now, "MOTION_VISION_RESTORE_REJECTED:" + str(why))
                    else:
                        self.mode_request = VISION
                return False
            self.motion_returning = False
            self.motion_signature = None
            return True
        return False

    def _fresh_frame(self, frame, now):
        if (frame is None or not hasattr(frame, "frame_id") or not hasattr(frame, "at")
                or now - frame.at > self.cfg["frame_timeout_s"] or now < frame.at):
            return False
        if frame.quality != "OK":
            return False
        if frame.frame_id <= self.last_frame_id:
            return False
        self.last_frame_id, self.frame = frame.frame_id, frame
        return True

    def _team_goals(self):
        nav_cfg = self.cfg["navigation"]
        goals = nav_cfg.get("team_goals", {}).get(self.team, {})
        return goals.get("safe_zone"), goals.get("dropoff"), nav_cfg.get("return_goal")

    def _goal_configured(self, goal):
        return (isinstance(goal, dict) and all(k in goal for k in ("x", "y", "yaw"))
                and all(type(goal[k]) in (int, float) and math.isfinite(goal[k]) for k in ("x", "y", "yaw")))

    def _arm_failures(self):
        arming = self.cfg.get("arming", {})
        failures = [name.upper() for name, ready in arming.items() if ready is not True]
        if arming.get("journal_ready") is True and self.journal is None:
            failures.append("JOURNAL_NOT_CONNECTED")
        scale = self.cfg.get("pixel_to_deg")
        if type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0:
            failures.append("PIXEL_TO_DEG_UNCALIBRATED")
        if not self.docking.configured:
            failures.append("DOCKING_ROI2_ROI3_NOT_CONFIGURED")
        roi = self.cfg.get("grasp_roi_px")
        if not isinstance(roi, (tuple, list)) or len(roi) != 4 or not all(
                type(v) in (int, float) and math.isfinite(v) for v in roi):
            failures.append("GRASP_ROI_PX_NOT_CONFIGURED")
        elif self.frame and self.frame.width and not all(
                (roi[0] >= 0, roi[1] >= 0, roi[0] + roi[2] <= self.frame.width,
                 roi[1] + roi[3] <= self.frame.height, roi[2] > 0, roi[3] > 0)):
            failures.append("GRASP_ROI_PX_OUT_OF_FRAME")
        safe, dropoff, back = self._team_goals()
        if not self._goal_configured(safe):
            failures.append("SAFE_ZONE_GOAL_NOT_CONFIGURED")
        if not isinstance(dropoff, dict) or any(
                not self._goal_configured(dropoff.get(destination))
                for destination in ("materials", "casualty")):
            failures.append("DESTINATION_DROPOFF_GOALS_NOT_CONFIGURED")
        if not self._goal_configured(back):
            failures.append("RETURN_GOAL_NOT_CONFIGURED")
        return sorted(set(failures))

    def _begin_navigation(self, now):
        self.dropoff_confirmed = False
        self.placement_confirmed = False
        self._transition("03", "TO_NAV_STOP", now)

    def _current_target(self, frame):
        return next((d for d in frame.detections if d.tid == self.target_id
                     and usable(d, self.cfg["confidence"])), None)

    def _obstacle(self, frame):
        return bool(frame.obstacles)

    def _begin_obstacle_recovery(self, now):
        self.chassis.command(VISION, ZERO, now)
        self._transition(self.state, "OBSTACLE_STOP", now, "VISIBLE_OBSTACLE")

    def _perception_ready(self, frame, now):
        """Wait stopped for a new stage result without consuming the old one.

        Standalone MissionNode enables stage_perception. Legacy callers and G's
        pickup adapter retain their existing contract; G gates the full pickup
        at its outer mission handover instead.
        """
        expected = perception_mode_for_phase(self.phase)
        if not self.cfg.get("stage_perception", False) or expected == "idle":
            self.perception_waiting = False
            return True
        if (frame is None or frame.quality != "OK"
                or not 0 <= now-frame.at <= self.cfg["frame_timeout_s"]):
            self._hold(now, "PERCEPTION_LOST_OR_INVALID")
            return False
        if frame.perception_mode == expected and frame.at >= self.perception_mode_since:
            self.perception_waiting = False
            return True
        if getattr(self.chassis, "mode", STOP) == VISION:
            self.chassis.command(VISION, ZERO, now)
        if not self.perception_waiting:
            self._event("perception_wait", t=now, expected=expected,
                        observed=frame.perception_mode)
            self.perception_waiting = True
        if now-self.perception_mode_since >= PERCEPTION_SWITCH_TIMEOUT_S:
            self._hold(now, "PERCEPTION_MODE_SWITCH_TIMEOUT:" + expected)
        return False

    def tick(self, frame, now):
        self.now = now
        self.raw_frame = frame
        if self.phase in ("SAFE_HOLD", "FAULT_HOLD"):
            self._stop(now, self.reason or "SAFE_HOLD")
            return
        if getattr(self.actions, "error", ""):
            self._hold(now, "MCU_ACTION_LINK:" + self.actions.error)
            return
        if not self._perception_ready(frame, now):
            return
        previous_frame_id = self.last_frame_id
        fresh = self._fresh_frame(frame, now)
        frame_phases = ("SEARCH", "ALIGN", "ALIGN_RECHECK", "OPEN_FOR_APPROACH",
                        "APPROACH_GRIP", "GRIP_STOP", "GRIP_RECHECK", "CLOSE")
        needs_frame = self.phase in frame_phases
        if needs_frame:
            repeated_frame = (frame is not None and hasattr(frame, "frame_id")
                              and frame.frame_id <= previous_frame_id)
            if (repeated_frame and getattr(frame, "quality", None) == "OK"
                    and hasattr(frame, "at")
                    and 0 <= now - frame.at <= self.cfg["frame_timeout_s"]):
                return
            if not fresh:
                self._hold(now, "PERCEPTION_LOST_OR_INVALID")
                return

        if self.phase == "BOOT_STOP":
            if getattr(self.chassis, "mode", STOP) != STOP:
                self._stop(now, "BOOT")
            elif getattr(self.chassis, "stopped", False):
                self._transition("00", "WAIT_MATCH", now)
            return

        if self.phase == "WAIT_MATCH":
            if self.team and self.start_zone and self.start_seen:
                if not self.context_sent:
                    ok = self.navigation.set_match_context(self.team, self.start_zone)
                    if ok is None:
                        return
                    if not ok:
                        self._hold(now, "NAV_MATCH_CONTEXT_REJECTED")
                        return
                    self.context_sent = True
                    self._event("nav_match_context", t=now, team=self.team, start_zone=self.start_zone)
                    failures = self._arm_failures()
                    if failures:
                        self._hold(now, "NOT_ARMED:" + ",".join(failures))
                        return
                self._transition("00", "START_CLOSE", now)
            return

        if self.phase == "START_CLOSE":
            if not getattr(self.chassis, "stopped", False):
                self._stop(now, "START_GRIPPER")
                return
            if self._action_done(GRIP, 1, now):
                self._transition("00", "SET_VISION", now)
            return

        if self.phase == "SET_VISION":
            if self._ensure_mode(VISION, now):
                self._transition("00", "SEARCH", now)
            return

        if self.phase.startswith("OBSTACLE_"):
            self._obstacle_recovery(now)
            return

        if self.phase in ("SEARCH", "ALIGN", "OPEN_FOR_APPROACH", "APPROACH_GRIP",
                          "GRIP_STOP", "GRIP_RECHECK", "CLOSE", "ALIGN_RECHECK"):
            if getattr(self.chassis, "mode", STOP) != VISION:
                self._hold(now, "VISION_MODE_LOST")
                return
            if frame is None:
                return
            if self._obstacle(frame) and self.phase != "CLOSE":
                self._begin_obstacle_recovery(now)
                return
            self._vision_step(frame, now)
            return

        if self.phase.startswith("TO_NAV_") or self.phase.startswith("NAV_") or self.phase in (
                "PLACE_OPEN", "FIRST_GREEN_CHECK", "RETURN_MODE", "RETURN_COMPLETE_STOP") or self.phase.startswith("DOCK_"):
            self._navigation_step(now)

    def _vision_step(self, frame, now):
        if self.phase == "ALIGN_RECHECK":
            self._transition("01", "ALIGN", now, "ALIGN_TURN_COMPLETE")
            return
        if self.phase == "SEARCH":
            if not frame.roi_visible:
                self._hold(now, "MATERIAL_ROI_NOT_VISIBLE")
                return
            mode, det = choose_target(frame, first_trip_done=self.first_done,
                                      confidence=self.cfg["confidence"])
            self.reserved_mode = mode
            if det is None:
                self.no_target_frames += 1
                self._scan(now)
                return
            self.no_target_frames = 0
            self.target_id, self.reserved_mode = det.tid, mode
            self.align_tries = 0
            self.scan_active, self.scan_at = False, None
            self.chassis.command(VISION, ZERO, now)
            self._transition("01", "ALIGN", now, "TARGET_SELECTED")
            return

        det = self._current_target(frame)
        if self.phase == "ALIGN":
            if self.motion_signature is not None:
                kind, value = self.motion_signature
                if self._request_motion(kind, value, now):
                    self._transition("01", "ALIGN_RECHECK", now, "ALIGN_TURN_COMPLETE")
                return
            if det is None:
                self.chassis.command(VISION, ZERO, now)
                self._transition("00", "SEARCH", now, "TARGET_LOST")
                return
            center_x = frame.width / 2 if frame.width else self.cfg.get("camera_center_x")
            if type(center_x) not in (int, float) or not math.isfinite(center_x):
                self._hold(now, "CAMERA_CENTER_NOT_CONFIGURED")
                return
            dx = det.point[0] - center_x
            if abs(dx) <= self.cfg["fine_center_px"]:
                if self._stable("aligned", frame):
                    self.task = {"id": self.task_id, "mode": self.reserved_mode,
                                 "target": self.target_id, "target_class": det.label,
                                 "started_at": now}
                    self._transition("01", "OPEN_FOR_APPROACH", now, "ALIGNED")
                return
            if self.align_tries >= self.cfg["fine_turn_max_tries"]:
                self._hold(now, "ALIGNMENT_LIMIT")
                return
            scale = self.cfg["pixel_to_deg"]
            if scale is None:
                self._hold(now, "PIXEL_TO_DEG_UNCALIBRATED")
                return
            desired = self.cfg["turn_sign"] * dx * scale
            sign = 1 if desired > 0 else -1
            degrees = sign * max(self.cfg["fine_turn_min_deg"],
                                 min(self.cfg["fine_turn_max_deg"], abs(desired)))
            self.align_tries += 1
            if self._request_motion("ROTATE_DEG", degrees, now):
                self._transition("01", "ALIGN_RECHECK", now, "ALIGN_TURN_COMPLETE")
            return

        if self.phase == "OPEN_FOR_APPROACH":
            if not getattr(self.chassis, "stopped", False):
                self.chassis.command(VISION, ZERO, now)
                return
            if self._action_done(GRIP, 0, now):
                self._transition("01", "APPROACH_GRIP", now, "CLAW_OPEN")
            return

        if self.phase == "APPROACH_GRIP":
            if det is None:
                self.chassis.command(VISION, ZERO, now)
                self._hold(now, "TARGET_LOST_BEFORE_GRASP_ROI")
            elif self._approach_realign(frame, det, now):
                return
            elif contains(self.cfg["grasp_roi_px"], det.point):
                self.chassis.command(VISION, ZERO, now)
                self._transition("01", "GRIP_STOP", now, "GRASP_ROI_REACHED")
            else:
                self.chassis.command(VISION, Twist(self.cfg["approach_mps"], 0, 0), now)
            return

        if self.phase == "GRIP_STOP":
            self.chassis.command(VISION, ZERO, now)
            if getattr(self.chassis, "stopped", False):
                self._transition("01", "GRIP_RECHECK", now)
            return

        if self.phase == "GRIP_RECHECK":
            if det is not None and self._approach_realign(frame, det, now):
                return
            if det is None or not contains(self.cfg["grasp_roi_px"], det.point):
                self._transition("01", "APPROACH_GRIP", now, "CAPTURE_TARGET_MOVED")
            else:
                self._transition("02", "CLOSE", now, "GRASP_FRAME_CONFIRMED")
            return

        if self.phase == "CLOSE":
            if self._action_done(GRIP, 1, now):
                self.task["cargo_count"] = 1
                self.task["cargo_counts"] = {self.task["target_class"]: 1}
                self._begin_navigation(now)
            return

    def _approach_realign(self, frame, det, now):
        """Keep the approach straight unless the calibrated heading error is large."""
        scale = self.cfg.get("pixel_to_deg")
        limit = self.cfg.get("approach_realign_deg", 3.0)
        center_x = frame.width / 2 if frame.width else self.cfg.get("camera_center_x")
        if (type(scale) not in (int, float) or not math.isfinite(scale) or scale <= 0
                or type(limit) not in (int, float) or not math.isfinite(limit) or limit <= 0
                or type(center_x) not in (int, float) or not math.isfinite(center_x)):
            self.chassis.command(VISION, ZERO, now)
            self._hold(now, "APPROACH_ALIGNMENT_CONFIG_INVALID")
            return True
        if abs(det.point[0] - center_x) * scale <= limit:
            return False
        self.chassis.command(VISION, ZERO, now)
        self.stable_frames = {}
        self._transition("01", "ALIGN", now, "APPROACH_ANGLE_CHANGED")
        return True

    def _stable(self, key, frame):
        if not hasattr(self, "stable_frames"):
            self.stable_frames = {}
        key = (key, self.target_id)
        previous = self.stable_frames.get(key, (0, -1))
        count = previous[0] + 1 if frame.frame_id != previous[1] else previous[0]
        self.stable_frames[key] = (count, frame.frame_id)
        return count >= self.cfg["confirm_frames"]

    def _scan(self, now):
        spin = 1 if self.cfg["search_direction"] == "left" else -1
        self.chassis.command(VISION, Twist(0, 0, spin * self.cfg["search_angular_rps"]), now)

    def _obstacle_recovery(self, now):
        if self.phase == "OBSTACLE_STOP":
            self.chassis.command(VISION, ZERO, now)
            if getattr(self.chassis, "stopped", False):
                self._transition(self.state, "OBSTACLE_BACK", now)
        elif self.phase == "OBSTACLE_BACK":
            if self._request_motion("DRIVE_DISTANCE_M", -self.cfg["obstacle_back_m"], now):
                self._transition(self.state, "OBSTACLE_TURN", now)
        elif self.phase == "OBSTACLE_TURN":
            if self._request_motion("ROTATE_DEG", self.cfg["obstacle_turn_deg"], now):
                self._transition("00", "SEARCH", now, "OBSTACLE_CLEARED")

    def _navigation_step(self, now):
        if self.phase == "TO_NAV_STOP":
            self.chassis.command(VISION, ZERO, now)
            if not getattr(self.chassis, "stopped", False):
                return
            if self._ensure_mode(STOP, now):
                self._transition("03", "TO_NAV_MODE", now)
            return
        if self.phase == "TO_NAV_MODE":
            if not self._ensure_mode(NAVIGATION, now):
                return
            destination = "casualty" if self.task["mode"] == "C" else "materials"
            try:
                accepted = self.navigation.send_goal(destination, self.task["id"])
            except Exception as exc:
                self._hold(now, "NAV_DELIVERY_REQUEST_FAILED:" + str(exc))
                return
            if not accepted:
                self._hold(now, "NAV_DELIVERY_GOAL_REJECTED")
                return
            self._event("navigation_delivery", t=now, task_id=self.task["id"],
                        destination=destination)
            self._transition("03", "NAV_DELIVERY", now)
            return
        if self.phase == "NAV_DELIVERY":
            status = getattr(self.navigation, "status", "")
            if status == "ARRIVED_ENTRY":
                self._transition("03", "NAV_STOP", now, "SAFE_ZONE_ENTRANCE_REACHED")
            elif status in ("ABORTED", "CANCELED", "FAILED", "REJECTED"):
                self._hold(now, "NAVIGATION_" + status + ":" + getattr(self.navigation, "reason", ""))
            return
        if self.phase == "NAV_STOP":
            if (not getattr(self.navigation, "idle", False)
                    or getattr(self.chassis, "navigation_active", False)):
                return
            if self._ensure_mode(STOP, now):
                self._transition("03", "DOCK_MODE", now)
            return
        if self.phase == "DOCK_MODE":
            if not self.docking.configured:
                self._hold(now, "DOCKING_ROI2_ROI3_NOT_CONFIGURED")
                return
            if self._ensure_mode(VISION, now):
                side = "right" if self.task["mode"] == "C" else "left"
                self.docking.start(side, self.task["id"])
                self._transition("03", "DOCK_ALIGN", now, "VISUAL_ENTRANCE_HANDOVER")
            return
        if self.phase == "DOCK_EXIT_STOP":
            self.chassis.command(VISION, ZERO, now)
            if not getattr(self.chassis, "stopped", False):
                return
            if self._ensure_mode(STOP, now):
                self._transition("03", "PLACE_OPEN", now, "REAR_PURPLE_IN_ROI3_AND_STOPPED")
            return
        if self.phase.startswith("DOCK_"):
            if getattr(self.chassis, "mode", STOP) != VISION:
                self._hold(now, "DOCKING_VISION_MODE_LOST")
                return
            feedback = getattr(self.chassis, "feedback_fresh", None)
            timeout = self.cfg.get("vision", {}).get("docking", {}).get("feedback_timeout_s", 0.3)
            fresh_feedback = callable(feedback) and feedback(now, timeout)
            command = self.docking.step(self.raw_frame, now,
                                        bool(getattr(self.chassis, "stopped", False)),
                                        bool(fresh_feedback),
                                        getattr(self.chassis, "last_feedback_at", None))
            self.chassis.command(VISION, Twist(*command), now)
            if self.docking.phase == "HOLD":
                self._hold(now, "DOCKING:" + self.docking.reason)
            elif self.docking.phase == "DONE":
                self._transition("03", "DOCK_EXIT_STOP", now)
            elif self.phase != "DOCK_" + self.docking.phase:
                self._transition("03", "DOCK_" + self.docking.phase, now)
            return
        if self.phase == "PLACE_OPEN":
            if getattr(self.chassis, "mode", STOP) != STOP or not getattr(self.chassis, "stopped", False):
                return
            feedback = getattr(self.chassis, "feedback_fresh", None)
            if not callable(feedback) or not feedback(now, 0.3):
                self._hold(now, "MCU_FEEDBACK_LOST_BEFORE_RELEASE")
                return
            if self._action_done(GRIP, 0, now):
                if self.task["mode"] == "A":
                    self.delivery_check_frames = 0
                    self.delivery_check_last_frame = -1
                    self._transition("03", "FIRST_GREEN_CHECK", now,
                                     "ROI3_STOPPED_AND_OPEN_CHECK_FIRST_GREEN")
                else:
                    self.placement_confirmed = True
                    self._transition("03", "RETURN_MODE", now, "ROI3_STOPPED_AND_RELEASED")
            return
        if self.phase == "FIRST_GREEN_CHECK":
            frame = self.frame
            frame_fresh = (frame is not None and frame.quality == "OK"
                           and 0 <= now - frame.at <= self.cfg["frame_timeout_s"])
            if frame_fresh and frame.frame_id != self.delivery_check_last_frame:
                self.delivery_check_last_frame = frame.frame_id
                inside = any(
                    det.label == "ordinary" and det.confirmed
                    and any(contains(zone, det.point) for zone in frame.purple_regions)
                    for det in frame.detections)
                self.delivery_check_frames = self.delivery_check_frames + 1 if inside else 0
                if self.delivery_check_frames >= self.cfg["confirm_frames"]:
                    self.placement_confirmed = True
                    self._transition("03", "RETURN_MODE", now,
                                     "HIK_CONFIRMED_FIRST_GREEN_IN_PURPLE_ZONE")
                    return
            if now - self._last_transition_at >= self.cfg.get(
                    "first_green_check_timeout_s", 1.5):
                self.placement_confirmed = False
                self._transition("03", "RETURN_MODE", now,
                                 "FIRST_GREEN_NOT_CONFIRMED_KEEP_A")
            return
        if self.phase == "RETURN_MODE":
            if not self._ensure_mode(NAVIGATION, now):
                return
            resumed = self.navigation.resume_after_placement(
                self.task["id"], placement_confirmed=self.placement_confirmed)
            if resumed is None:
                return
            if not resumed:
                self._hold(now, "NAV_RETURN_RESUME_REJECTED:" +
                           getattr(self.navigation, "reason", ""))
                return
            self._transition("03", "NAV_RETURN", now)
            return
        if self.phase == "NAV_RETURN":
            status = getattr(self.navigation, "status", "")
            if status == "SUCCEEDED":
                placed = bool(getattr(self.navigation, "placed", self.placement_confirmed))
                if placed:
                    if self.journal:
                        self.journal.commit(self.task, self.team, self.start_zone)
                    self.first_done = self.first_done or self.task["mode"] == "A"
                    reason = "RETURNED_PLACEMENT_CONFIRMED"
                else:
                    self._event("placement_not_confirmed", t=now,
                                task_id=self.task["id"], task_mode=self.task["mode"])
                    reason = ("RETURNED_PLACEMENT_FAILED_KEEP_A" if self.task["mode"] == "A"
                              else "RETURNED_PLACEMENT_FAILED")
                self.task_id += 1
                self._transition("00", "RETURN_COMPLETE_STOP", now, reason)
            elif status in ("ABORTED", "CANCELED", "FAILED", "REJECTED"):
                self._hold(now, "NAVIGATION_" + status + ":" + getattr(self.navigation, "reason", ""))
            return
        if self.phase == "RETURN_COMPLETE_STOP":
            if (not getattr(self.navigation, "idle", False)
                    or getattr(self.chassis, "navigation_active", False)):
                return
            if getattr(self.chassis, "mode", STOP) != STOP:
                if getattr(self.chassis, "mode", STOP) == NAVIGATION:
                    self._stop(now, "RETURN_COMPLETE")
                return
            if self._ensure_mode(VISION, now):
                self.task, self.target_id, self.reserved_mode = None, None, None
                self.no_target_frames = 0
                self._transition("00", "SEARCH", now, "RETURN_COMPLETE")
            return
