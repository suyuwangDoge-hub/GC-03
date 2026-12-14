"""Measured-stop docking from raw HIK half-entrance and purple-edge observations."""
import math


ZERO = (0.0, 0.0, 0.0)


def _finite(value):
    return type(value) in (int, float) and math.isfinite(value)


def _roi(value, width=None, height=None):
    return (isinstance(value, (list, tuple)) and len(value) == 4
            and all(_finite(v) for v in value) and value[0] >= 0 and value[1] >= 0
            and value[2] > 0 and value[3] > 0
            and (width is None or value[0]+value[2] <= width)
            and (height is None or value[1]+value[3] <= height))


def _inside(roi, point):
    return (point is not None and roi[0] <= point[0] <= roi[0]+roi[2]
            and roi[1] <= point[1] <= roi[1]+roi[3])


def _mid(edge):
    return (edge[0]+edge[2])/2, (edge[1]+edge[3])/2


def _length(edge):
    return math.hypot(edge[2]-edge[0], edge[3]-edge[1])


def _overlap(a, b):
    return max(0.0, min(max(a[0], a[2]), max(b[0], b[2]))
               - max(min(a[0], a[2]), min(b[0], b[2])))


def segment_in_roi(edge, roi):
    """Length of the line segment clipped to a rectangle, excluding point touches."""
    x, y, w, h = roi
    dx, dy = edge[2]-edge[0], edge[3]-edge[1]
    lo, hi = 0.0, 1.0
    for p, q in ((-dx, edge[0]-x), (dx, x+w-edge[0]),
                 (-dy, edge[1]-y), (dy, y+h-edge[1])):
        if abs(p) < 1e-12:
            if q < 0:
                return 0.0
        elif p < 0:
            lo = max(lo, q/p)
        else:
            hi = min(hi, q/p)
        if lo > hi:
            return 0.0
    return max(0.0, hi-lo) * _length(edge)


class DockingController:
    """Lateral-only ALIGN, forward-only travel and real stopped-feedback handover.

    Missing calibration prevents start. Caller supplies fresh MCU feedback status;
    no elapsed delay, command echo, visual result or navigation arrival replaces it.
    """

    def __init__(self, vision_cfg):
        vision_cfg = vision_cfg if isinstance(vision_cfg, dict) else {}
        cfg = vision_cfg.get('docking', {})
        cfg = cfg if isinstance(cfg, dict) else {}
        self.roi2 = vision_cfg.get('roi2_px')
        self.roi3 = vision_cfg.get('roi3_px')
        self.phase, self.reason = 'HOLD', 'DOCKING_NOT_STARTED'
        self.configured = False
        # 以下是 vision.yaml:docking 缺项时的默认值，均为待实车验证的调试起点；不据此自动置核验项为 true。
        self.settings = {
            # 横移速度幅值（米/秒）：调大更快且更易过冲；ALIGN 始终不前进、不转向。
            'lateral_mps': .03,
            # 对接直行速度（米/秒）：调大推进更快且停车余量更小；FORWARD 始终不横移、不转向。
            'forward_mps': .04,
            # 独立图像确认数（帧）：调大更抗闪烁且耗时更长；重复帧不计数，后紫边首次进 ROI3 就先停车。
            'confirm_frames': 4,
            # 图像最大年龄（秒）：调大更容忍延迟但更晚停；调小易因采图/处理卡顿进入 HOLD。
            'frame_timeout_s': .3,
            # 真实 MCU 状态最大年龄（秒）：调大更晚发现失联；仍须有零速命令之后的新停稳反馈。
            'feedback_timeout_s': .3,
            # 横移对准和第一次停车确认的合计时限（秒）：调大等待更久，调小更早超时停车。
            'align_timeout_s': 20.,
            # 直行与后紫边停车确认的合计时限（秒）：调大允许更久前进，不能代替独立距离/边界保护。
            'forward_timeout_s': 15.,
            # 前/后紫边相邻帧匹配门限（原图像素，分别限制 x/y）：调大更易跟上，也更易串边。
            'rear_gate_px': 60.,
            # 可用横向紫线的最短总长度（像素）：调大滤掉小噪声，也更容易漏掉远处/遮挡紫边。
            'min_edge_length_px': 30.,
            # 后紫边与 ROI3 所需交叠长度（像素）：调大更严格；实际门限还取 ROI3 宽度一半的较小值。
            'min_edge_overlap_px': 20.,
            # 初始化时前后紫边最小纵向中点间距（像素）：调大更能排除同一粗边的双轮廓，但易漏近邻边。
            'rear_pair_separation_px': 12.,
        }
        self.settings.update({k: cfg[k] for k in self.settings if k in cfg})
        if not _roi(self.roi2):
            self.reason = 'ROI2_NOT_CONFIGURED'
        elif not _roi(self.roi3):
            self.reason = 'ROI3_NOT_CONFIGURED'
        elif (not all(_finite(v) and v > 0 for v in self.settings.values())
              or type(self.settings['confirm_frames']) is not int
              or self.settings['lateral_mps'] > .15
              or self.settings['forward_mps'] > .15):
            self.reason = 'INVALID_DOCKING_PARAMETERS'
        else:
            self.configured = True
        self._configuration_reason = self.reason if not self.configured else ''
        self.task_id = None
        self.side = None
        self._rear = self._front = None
        self._last_id = -1
        self._aligned = self._rear_hits = 0
        self._command = ZERO
        self._started_at = self._forward_at = None
        self._stop_requested_at = None

    def start(self, side, task_id):
        self._command = ZERO
        self._rear = self._front = None
        self._last_id = -1
        self._aligned = self._rear_hits = 0
        self._started_at = self._forward_at = None
        self._stop_requested_at = None
        self.task_id, self.side = task_id, side
        if not self.configured:
            self.phase, self.reason = 'HOLD', self._configuration_reason
        elif side not in ('left', 'right') or type(task_id) is not int or task_id <= 0:
            self.phase, self.reason = 'HOLD', 'INVALID_DOCKING_TASK'
        else:
            self.phase, self.reason = 'ALIGN', ''
        return self.phase != 'HOLD'

    def _hold(self, reason):
        self.phase, self.reason, self._command = 'HOLD', reason, ZERO
        return ZERO

    def _edges(self, frame):
        result = []
        for edge in frame.docking.get('purple_edges', []):
            if (isinstance(edge, (list, tuple)) and len(edge) == 4
                    and all(_finite(v) for v in edge)
                    and 0 <= edge[0] < frame.width and 0 <= edge[2] < frame.width
                    and 0 <= edge[1] < frame.height and 0 <= edge[3] < frame.height
                    and _length(edge) >= self.settings['min_edge_length_px']
                    and abs(edge[3]-edge[1]) <= .25*abs(edge[2]-edge[0])):
                result.append(tuple(edge) if edge[0] <= edge[2]
                              else (edge[2], edge[3], edge[0], edge[1]))
        return sorted(result, key=lambda e: _mid(e)[1])

    def _seed_edges(self, edges):
        if len(edges) < 2:
            return False
        front = max(edges, key=lambda e: _mid(e)[1])
        candidates = [e for e in edges
                      if _mid(front)[1]-_mid(e)[1] >= self.settings['rear_pair_separation_px']
                      and _overlap(front, e) >= .3*min(_length(front), _length(e))]
        if not candidates:
            return False
        self._rear = min(candidates, key=lambda e: _mid(e)[1])
        self._front = front
        return True

    def _edge_cost(self, previous, edge):
        if previous is None:
            return math.inf
        px, py = _mid(previous)
        x, y = _mid(edge)
        gate = self.settings['rear_gate_px']
        if (abs(y-py) > gate or abs(x-px) > gate
                or _overlap(previous, edge) < .15*min(_length(previous), _length(edge))):
            return math.inf
        return abs(y-py)+.15*abs(x-px)+.05*abs(_length(edge)-_length(previous))

    def _track_rear(self, edges):
        # Pair both seeded borders. A single surviving front edge must never
        # become the rear because it is now the topmost detected purple edge.
        matches = sorted((self._edge_cost(previous, edge), label, index)
                         for label, previous in (('rear', self._rear), ('front', self._front))
                         for index, edge in enumerate(edges))
        assigned, used = {}, set()
        for cost, label, index in matches:
            if not math.isfinite(cost) or label in assigned or index in used:
                continue
            other = self._front if label == 'rear' else self._rear
            other_cost = self._edge_cost(other, edges[index])
            if abs(other_cost-cost) < 3.0:
                continue  # Ambiguous ownership: stop rather than change borders.
            assigned[label] = edges[index]
            used.add(index)
        rear = assigned.get('rear')
        front = assigned.get('front')
        if rear is None or (front is not None and _mid(rear)[1] >= _mid(front)[1]):
            return False
        self._rear = rear
        if front is not None:
            self._front = front
        return True

    def step(self, frame, now, stopped, feedback_fresh, feedback_at=None):
        if self.phase in ('DONE', 'HOLD'):
            return ZERO
        if not _finite(now):
            return self._hold('INVALID_DOCKING_TIME')
        if feedback_fresh is not True or type(stopped) is not bool:
            return self._hold('DOCKING_FEEDBACK_STALE')
        if feedback_at is not None and (not _finite(feedback_at)
                or not 0 <= now-feedback_at <= self.settings['feedback_timeout_s']):
            return self._hold('DOCKING_FEEDBACK_STALE')
        if (frame is None or getattr(frame, 'quality', None) != 'OK'
                or not _finite(getattr(frame, 'at', None))
                or not 0 <= now-frame.at <= self.settings['frame_timeout_s']):
            return self._hold('DOCKING_IMAGE_STALE')
        if (not _roi(self.roi2, frame.width, frame.height)
                or not _roi(self.roi3, frame.width, frame.height)):
            return self._hold('DOCKING_ROI_OUTSIDE_IMAGE')
        if type(frame.docking) is not dict:
            return self._hold('INVALID_DOCKING_OBSERVATION')
        if type(frame.frame_id) is not int or frame.frame_id < self._last_id:
            return self._hold('DOCKING_FRAME_REORDERED')
        if self._started_at is None:
            self._started_at = now
        if self.phase in ('ALIGN', 'ALIGN_STOP'):
            if now-self._started_at > self.settings['align_timeout_s']:
                return self._hold('DOCKING_ALIGNMENT_TIMEOUT')
        elif now-self._forward_at > self.settings['forward_timeout_s']:
            return self._hold('DOCKING_FORWARD_TIMEOUT')

        new_frame = frame.frame_id > self._last_id
        if new_frame:
            self._last_id = frame.frame_id
        point = frame.docking.get(self.side+'_midpoint')
        if not (isinstance(point, (list, tuple)) and len(point) == 2
                and all(_finite(v) for v in point)
                and 0 <= point[0] < frame.width and 0 <= point[1] < frame.height):
            point = None

        if self.phase == 'ALIGN':
            self._command = ZERO
            if point is None:
                self._aligned = 0
                self.reason = 'ENTRANCE_MIDPOINT_MISSING'
            elif _inside(self.roi2, point):
                self.reason = ''
                if new_frame:
                    self._aligned += 1
                if self._aligned >= self.settings['confirm_frames']:
                    self.phase = 'ALIGN_STOP'
                    self._stop_requested_at = now
            else:
                self._aligned = 0
                # Lateral motion cannot correct a vertical placement error.
                if not self.roi2[1] <= point[1] <= self.roi2[1]+self.roi2[3]:
                    self.reason = 'ENTRANCE_OUTSIDE_ROI2_HEIGHT'
                else:
                    sign = 1 if point[0] < self.roi2[0] else -1
                    self._command = (0.0, sign*self.settings['lateral_mps'], 0.0)
                    self.reason = ''
            return self._command

        if self.phase == 'ALIGN_STOP':
            self._command = ZERO
            if not stopped:
                return ZERO
            if feedback_at is None or feedback_at <= self._stop_requested_at:
                self.reason = 'WAIT_POST_STOP_FEEDBACK'
                return ZERO
            if frame.at <= self._stop_requested_at:
                self.reason = 'WAIT_POST_STOP_IMAGE'
                return ZERO
            if not _inside(self.roi2, point):
                self.phase, self._aligned = 'ALIGN', 0
                self.reason = 'ENTRANCE_MOVED_DURING_STOP'
                return ZERO
            if not self._seed_edges(self._edges(frame)):
                self.reason = 'REAR_FRONT_PAIR_NOT_VISIBLE'
                return ZERO
            self.phase, self.reason = 'FORWARD', ''
            self._forward_at = now
            return ZERO

        if new_frame and not self._track_rear(self._edges(frame)):
            return self._hold('REAR_PURPLE_EDGE_LOST')
        if self._rear is None:
            return self._hold('REAR_PURPLE_EDGE_NOT_SEEDED')
        meaningful = segment_in_roi(self._rear, self.roi3) >= min(
            self.settings['min_edge_overlap_px'], self.roi3[2]*.5)
        if self.phase == 'FORWARD':
            if meaningful:
                self.phase, self._rear_hits, self._command = 'REAR_STOP', 1, ZERO
                self._stop_requested_at = now
            else:
                self._command = (self.settings['forward_mps'], 0.0, 0.0)
            return self._command
        if self.phase == 'REAR_STOP':
            self._command = ZERO
            if not meaningful:
                return self._hold('REAR_PURPLE_EDGE_LEFT_ROI3')
            if new_frame:
                self._rear_hits += 1
            if self._rear_hits >= self.settings['confirm_frames'] and stopped:
                if feedback_at is not None and feedback_at > self._stop_requested_at:
                    self.phase, self.reason = 'DONE', ''
                else:
                    self.reason = 'WAIT_POST_STOP_FEEDBACK'
            return ZERO
        return self._hold('INVALID_DOCKING_PHASE')
