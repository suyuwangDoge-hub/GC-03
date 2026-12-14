"""Match motion in the arena frame, +X toward blue and +Y to the right on the drawing."""
from math import atan2, ceil, cos, hypot, pi, sin, sqrt

ZERO = (0.0, 0.0, 0.0)
# Both 660 x 360 mm bays include their ramps. Map +X points to blue.
WALL = 1.50
LIP = WALL - 0.36
BAY_HALF = 0.33


def fill_bays(grid):
    """Mark every cell touching a bay, for either arena resolution."""
    info = grid.info
    origin = info.origin.position
    half_cell = info.resolution / 2
    for row in range(info.height):
        y = origin.y + (row + .5) * info.resolution
        if abs(y) > BAY_HALF + half_cell + 1e-6:
            continue
        for col in range(info.width):
            x = origin.x + (col + .5) * info.resolution
            if LIP - half_cell - 1e-6 <= abs(x) <= WALL + half_cell + 1e-6:
                grid.data[row * info.width + col] = 100


def bay_clearance(pose, bounds):
    """Signed clearance along the map X axis for the rotated chassis envelope."""
    x, y, yaw = pose
    ahead, rear, half = bounds
    c, s = cos(yaw), sin(yaw)
    # Both rectangles extend to the field wall. Include side approaches and reversing.
    if (y + max(s*ahead, -s*rear) + abs(c)*half < -BAY_HALF or
            y + min(s*ahead, -s*rear) - abs(c)*half > BAY_HALF):
        return float('inf')
    return LIP - max(abs(x + c*ahead), abs(x - c*rear)) - abs(s)*half


def enters_bay(pose, cmd, body, decel, margin):
    """Check translation and rotation until stopped, in the map frame (not odom)."""
    x, y, yaw = pose
    vx, vy, wz = cmd
    duration = .25 + max(hypot(vx, vy)/decel, abs(wz)/.9)
    steps = max(1, ceil(duration / .02))
    dt = duration / steps
    clearance = bay_clearance(pose, body)
    for _ in range(steps):
        x += (cos(yaw)*vx - sin(yaw)*vy) * dt
        y += (sin(yaw)*vx + cos(yaw)*vy) * dt
        yaw += wz * dt
        gap = bay_clearance((x, y, yaw), body)
        if gap < margin and gap <= clearance:
            return True
        clearance = gap
    return False


def wrap(a):
    return atan2(sin(a), cos(a))


def clip(v, limit):
    return max(-limit, min(limit, v))


def limit_xy(x, y, limit):
    scale = limit / max(hypot(x, y), limit)
    return x * scale, y * scale


def observation(zone, radius):
    # Left and right starts approach the nearer side of the stack.
    side = -1 if zone in (1, 3) else 1
    return (0.0, side * radius, -side * pi / 2)


def destination(team, mode, cfg):
    # Facing the entrance, supplies are always on the vehicle's left.
    slot = {1: {'A': 'A', 'B': 'A', 'C': 'B'},
            2: {'A': 'D', 'B': 'D', 'C': 'C'}}[team][mode]
    return slot, (*cfg['point_' + slot], pi if team == 1 else 0.0)


def heading(reference, yaw, cfg):
    error = wrap(reference - yaw)
    return clip(cfg['yaw_kp'] * error, cfg['max_wz'])


def follow(path, pose, target, yaw_error, previous, dt, cfg):
    """Track Nav2's map path holonomically. Never ask DWB to turn to the tangent."""
    x, y, theta = pose
    distance = hypot(target[0] - x, target[1] - y)
    wz = clip(cfg['yaw_kp'] * yaw_error, cfg['max_wz'])
    if abs(yaw_error) > cfg['yaw_gate'] or distance <= cfg['point_tolerance']:
        return (0.0, 0.0, wz)
    start = min(range(len(path)), key=lambda i: hypot(path[i][0]-x, path[i][1]-y))
    tx, ty = target[:2]
    for px, py in path[start:]:
        if hypot(px - x, py - y) >= cfg['lookahead']:
            tx, ty = px, py
            break
    direction = atan2(ty - y, tx - x) - theta
    a = cfg['acceleration']
    speed = min(cfg['max_speed'], 1.8 * distance,
                sqrt(2 * a * max(0, distance - cfg['point_tolerance'] / 2)))
    dx, dy = limit_xy(speed * cos(direction) - previous[0],
                      speed * sin(direction) - previous[1], a * dt)
    return previous[0] + dx, previous[1] + dy, wz


def obstacle_cells(grid):
    """Cache lethal / unknown cells at map rate, not for each predicted pose."""
    info = grid.info
    o = info.origin.position
    return [(o.x + (i % info.width + .5)*info.resolution,
             o.y + (i // info.width + .5)*info.resolution)
            for i, cost in enumerate(grid.data) if cost < 0 or cost == 100]


def obstructed(grid, cells, pose, velocity, bounds, decel):
    """Sweep the loaded vehicle rectangle in the rolling odom costmap up to braking."""
    vx, vy, wz = velocity
    x, y, yaw = pose
    ahead, behind, half = bounds
    info = grid.info
    step = info.resolution
    origin = info.origin.position
    speed = hypot(vx, vy)
    duration = 0.25 + max(speed / decel, abs(wz) / 0.9)
    radius = hypot(max(ahead, behind), half)
    steps = max(1, ceil((speed + abs(wz) * radius) * duration / (step * 0.5)))
    pad = step * 0.71
    near = [(px, py) for px, py in cells
            if hypot(px-x, py-y) <= radius + speed*duration + pad]
    for _ in range(steps + 1):
        c, s = cos(yaw), sin(yaw)
        for px, py in near:
            dx, dy = px-x, py-y
            if (-behind-pad <= dx*c + dy*s <= ahead+pad
                    and abs(dy*c - dx*s) <= half+pad):
                return True
        gx, gy = (x - origin.x) / step, (y - origin.y) / step
        if min(gx, gy, info.width-gx, info.height-gy) <= radius / step:
            return True
        x += (c * vx - s * vy) * duration / steps
        y += (s * vx + c * vy) * duration / steps
        yaw += wz * duration / steps
    return False
