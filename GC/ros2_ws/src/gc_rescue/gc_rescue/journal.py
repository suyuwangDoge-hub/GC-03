"""Atomic per-match progress journal; interrupted tasks require operator recovery."""
import json
import os
from pathlib import Path
import tempfile


class MissionJournal:
    VERSION = 1

    def __init__(self, path, match_id):
        if not isinstance(match_id, str) or not match_id or match_id == "UNCONFIGURED":
            raise ValueError("MATCH_ID_REQUIRED")
        self.path = Path(path)
        self.match_id = match_id
        if self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))
            if self.data.get("version") != self.VERSION or self.data.get("match_id") != match_id:
                raise ValueError("JOURNAL_MATCH_ID_OR_VERSION_MISMATCH")
            if not isinstance(self.data.get("completed_tasks"), list):
                raise ValueError("JOURNAL_SCHEMA_INVALID")
        else:
            self.data = {"version": self.VERSION, "match_id": match_id,
                         "completed_tasks": [], "last_task_id": 0,
                         "checkpoint": None}
            self._save()

    def first_trip_done(self):
        return any(item.get("mode") == "A" for item in self.data["completed_tasks"])

    def next_task_id(self):
        return max(1, int(self.data.get("last_task_id", 0)) + 1)

    def recovery_required(self):
        checkpoint = self.data.get("checkpoint") or {}
        phase = checkpoint.get("phase")
        if phase in ("SAFE_HOLD", "FAULT_HOLD"):
            return True
        return checkpoint.get("task") is not None or phase not in (
            None, "BOOT_STOP", "WAIT_MATCH", "SEARCH")

    def checkpoint(self, state, phase, team, start_zone, task, first_done):
        self.data["checkpoint"] = {
            "state": state, "phase": phase, "team": team, "start_zone": start_zone,
            "task": task, "first_trip_done": bool(first_done),
        }
        if task and type(task.get("id")) is int:
            self.data["last_task_id"] = max(self.data.get("last_task_id", 0), task["id"])
        self._save()

    def commit(self, task, team, start_zone):
        if not isinstance(task, dict) or type(task.get("id")) is not int or task.get("mode") not in ("A", "B", "C"):
            raise ValueError("INVALID_COMPLETED_TASK")
        record = {"task_id": task["id"], "mode": task["mode"],
                  "cargo_count": task.get("cargo_count"),
                  "cargo_counts": task.get("cargo_counts", {}),
                  "team": team, "start_zone": start_zone}
        old = next((item for item in self.data["completed_tasks"]
                    if item.get("task_id") == task["id"]), None)
        if old is not None and old != record:
            raise ValueError("TASK_ID_ALREADY_COMMITTED_WITH_DIFFERENT_RESULT")
        if old is None:
            self.data["completed_tasks"].append(record)
        self.data["last_task_id"] = max(self.data.get("last_task_id", 0), task["id"])
        self._save()

    def _save(self):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=self.path.name + ".", suffix=".tmp",
                                         dir=str(self.path.parent))
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as stream:
                json.dump(self.data, stream, ensure_ascii=False, separators=(",", ":"),
                          allow_nan=False)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, self.path)
        except Exception:
            try:
                os.unlink(temporary)
            except OSError:
                pass
            raise


class JsonlEventLog:
    def __init__(self, path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)

    def __call__(self, event):
        line = json.dumps(event, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
        with self.path.open("a", encoding="utf-8") as stream:
            stream.write(line + "\n")
