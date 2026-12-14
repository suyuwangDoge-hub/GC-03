"""Shared image-processing stages for the G and standalone GC controllers."""

PERCEPTION_MODES = ("materials", "docking", "verify_first_green", "idle")
PERCEPTION_SWITCH_TIMEOUT_S = 1.0

_MATERIAL_PHASES = frozenset({
    "PICKUP", "SET_VISION", "SEARCH", "ALIGN", "ALIGN_RECHECK",
    "OPEN_FOR_APPROACH", "APPROACH_GRIP", "GRIP_STOP", "GRIP_RECHECK", "CLOSE",
})


def perception_mode_for_phase(phase):
    """Run only the measurements consumed by the current mission phase."""
    if phase in _MATERIAL_PHASES or phase.startswith("OBSTACLE_"):
        return "materials"
    if phase.startswith("DOCK_") or phase == "DROP_STOP":
        return "docking"
    if phase == "FIRST_GREEN_CHECK":
        return "verify_first_green"
    return "idle"
