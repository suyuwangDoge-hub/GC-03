"""Geometric HIK observations for a purple frame split by a thin black divider."""
import math

import cv2
import numpy as np


def _mid(line):
    return (line[0]+line[2])/2, (line[1]+line[3])/2


def _horizontal_edges(mask, cfg):
    height, width = mask.shape
    # 空紫色 mask 不可能产生入口边；避免取料视角也对整张空图执行 Canny/Hough。
    if not cv2.countNonZero(mask):
        return []
    # 最短横向紫边（原图像素）：调大减少小噪声但会漏掉较远边；与控制器的同名门限保持一致，待实拍验证。
    minimum = max(20, int(cfg.get('min_edge_length_px', 30)))
    # Canny 的 50/150 是二值 mask 的边缘梯度门限，不是颜色 HSV 阈值；不改变已标注的紫色范围。
    edges = cv2.Canny(mask, 50, 150)
    # Hough 位置步长 1px、角步长 1°；maxLineGap=12px 连接断线。连接距离调大更容忍断裂，也更易连错边。
    raw = cv2.HoughLinesP(edges, 1, np.pi/180, threshold=max(15, minimum//2),
                          minLineLength=minimum, maxLineGap=12)
    if raw is None:
        return []
    candidates = []
    for item in raw[:512]:
        x1, y1, x2, y2 = map(float, item[0])
        if x1 > x2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        if x2-x1 < minimum or abs(y2-y1) > .20*(x2-x1):
            continue
        candidates.append((x1, y1, x2, y2))
    # A thick painted border produces two Canny lines. Merge their adjacent
    # parallel edges before choosing front/rear so thickness is not a bay.
    clusters = []
    # 同一粗紫边双轮廓的合并距离（像素）：调大更易合并厚边，但可能误并真正前后边；默认 10 待实拍验证。
    merge = float(cfg.get('purple_edge_merge_px', 10))
    for line in sorted(candidates, key=lambda e: _mid(e)[1]):
        middle_y = _mid(line)[1]
        chosen = None
        for cluster in clusters:
            old = cluster['line']
            overlap = max(0., min(old[2], line[2])-max(old[0], line[0]))
            if (abs(middle_y-cluster['y']) <= merge
                    and overlap >= .25*min(old[2]-old[0], line[2]-line[0])):
                chosen = cluster
                break
        if chosen is None:
            clusters.append({'line': line, 'y': middle_y, 'count': 1})
        else:
            chosen['count'] += 1
            chosen['y'] += (middle_y-chosen['y'])/chosen['count']
            # Keep the longest actual measured segment as the slope reference.
            if line[2]-line[0] > chosen['line'][2]-chosen['line'][0]:
                chosen['line'] = line
    result = []
    for cluster in clusters:
        x1, y1, x2, y2 = cluster['line']
        offset = cluster['y']-(y1+y2)/2
        result.append([x1, min(height-1., max(0., y1+offset)),
                       x2, min(height-1., max(0., y2+offset))])
    return sorted(result, key=lambda e: _mid(e)[1])


def _black_widths(mask, samples, radius):
    """Batch perpendicular run widths, retaining half-even pixel rounding.

    Each sample is (x, y, normal_x, normal_y). The negative run includes the
    center, and the positive run starts one pixel away, matching the original
    scalar test even when a Hough edge lands just outside the black paint.
    """
    samples = np.asarray(samples, dtype=np.float64).reshape(-1, 4)
    if not len(samples):
        return np.empty(0, dtype=np.int64)
    height, width = mask.shape
    count = np.zeros(len(samples), dtype=np.int64)
    for direction in (-1, 1):
        steps = np.arange(0 if direction == -1 else 1, radius+1, dtype=np.float64)
        px = np.rint(samples[:, 0, None] + direction*steps*samples[:, 2, None]).astype(np.int64)
        py = np.rint(samples[:, 1, None] + direction*steps*samples[:, 3, None]).astype(np.int64)
        inside = (px >= 0) & (px < width) & (py >= 0) & (py < height)
        black = mask[np.clip(py, 0, height-1), np.clip(px, 0, width-1)] != 0
        # 累积 AND 在第一个非黑像素/越界处截断，不能简单统计整条截线的所有黑点。
        count += np.logical_and.accumulate(inside & black, axis=1).sum(axis=1)
    return count


def detect_docking(hsv, purple_mask, black_mask, vision_cfg):
    """Return raw half-entrance midpoints, horizontal purple lines and divider.

    No thresholds/ROI values are changed. The black mask is used independently
    of the triangle-material classifier; wide dark objects cannot serve as the
    thin divider. With no reliable divider both half midpoints remain absent.
    """
    result = {'left_midpoint': None, 'right_midpoint': None,
              'purple_edges': [], 'divider': None}
    if (hsv.ndim != 3 or hsv.shape[2] != 3 or purple_mask.shape != hsv.shape[:2]
            or black_mask.shape != hsv.shape[:2]):
        raise ValueError('DOCKING_IMAGE_SHAPES')
    height, width = purple_mask.shape
    cfg = vision_cfg.get('docking', {})
    horizontal = _horizontal_edges(purple_mask, cfg)
    if not horizontal:
        return result
    front = max(horizontal, key=lambda e: _mid(e)[1])
    associated = [edge for edge in horizontal
                  if min(edge[2], front[2])-max(edge[0], front[0])
                  >= .3*min(edge[2]-edge[0], front[2]-front[0])]
    result['purple_edges'] = associated[:64]
    front_y = _mid(front)[1]
    # 前后紫边最小纵向间距（像素）：与控制器同名项一致；调大更难把同一粗边认成前/后两条。
    separation = float(cfg.get('rear_pair_separation_px', 12))
    rear_candidates = [edge for edge in associated if front_y-_mid(edge)[1] >= separation]
    rear_y = min((_mid(edge)[1] for edge in rear_candidates),
                 default=max(0., front_y-max(60., height*.3)))
    depth = front_y-rear_y
    if depth < separation:
        return result

    xlo, xhi = max(0, int(front[0])), min(width, int(math.ceil(front[2]))+1)
    ylo, yhi = max(0, int(rear_y)), min(height, int(math.ceil(front_y))+1)
    if xhi-xlo < 30 or yhi-ylo < 12:
        return result
    # Purple itself may fall below the black V threshold. Remove painted purple
    # pixels before measuring black geometry to avoid using the outside frame.
    black = cv2.bitwise_and(black_mask, cv2.bitwise_not(purple_mask))
    crop = black[ylo:yhi, xlo:xhi]
    # 黑线至少覆盖估计纵深的 55%；提高比例更排斥短黑物，也更易漏掉被遮挡的真正分隔线。
    minimum = max(10, int(depth*.55))
    # 黑像素占多数时，填充区域的 Hough 投票会拖慢整帧；只对其边缘生成候选。
    # 稀疏细线保留原有填充候选，避免额外 Canny 代价及线中心漂移。此比例只选
    # 择候选计算方式，不改 HSV、原图范围、尺寸或完整 black mask 的宽度复核。
    support = cv2.Canny(crop, 50, 150) if cv2.countNonZero(crop) > crop.size//2 else crop
    raw = cv2.HoughLinesP(support, 1, np.pi/180, threshold=max(10, minimum//2),
                          minLineLength=minimum, maxLineGap=max(5, int(depth*.10)))
    if raw is None:
        return result
    # 黑色分隔线最大横截宽（像素）：调大更容忍粗线但易混入黑物料，调小更严格；当前默认 20 待实拍验证。
    max_width = float(cfg.get('divider_max_width_px', 20))
    # 距前沿左右外端至少留 8px 或 12% 宽度，排除把外边框当分隔线；比例调大将压缩可接受分隔线位置。
    margin = max(8., (front[2]-front[0])*.12)
    geometry, samples = [], []
    for item in raw[:512]:
        x1, y1, x2, y2 = map(float, item[0])
        x1, x2, y1, y2 = x1+xlo, x2+xlo, y1+ylo, y2+ylo
        if y1 > y2:
            x1, y1, x2, y2 = x2, y2, x1, y1
        span = y2-y1
        if span < depth*.55 or abs(x2-x1) > span*1.5:
            continue
        slope = (x2-x1)/span
        xf = x1+slope*(front_y-y1)
        xr = x1+slope*(rear_y-y1)
        if not (front[0]+margin < xf < front[2]-margin and 0 <= xr < width):
            continue
        length = math.hypot(x2-x1, span)
        nx, ny = span/length, -(x2-x1)/length
        score = span-.05*abs(xf-(front[0]+front[2])/2)
        geometry.append((score, xr, xf))
        samples.extend((x1+(x2-x1)*fraction, y1+span*fraction, nx, ny)
                       for fraction in (.15, .35, .5, .65, .85))
    if not geometry:
        return result
    widths = _black_widths(black, samples, int(max_width)+1).reshape(-1, 5)
    valid = np.count_nonzero((widths > 0) & (widths <= max_width), axis=1) >= 4
    candidates = [candidate for candidate, keep in zip(geometry, valid) if keep]
    if not candidates:
        return result
    _, xr, xf = max(candidates)
    front_slope = (front[3]-front[1])/(front[2]-front[0])
    left, right = (front[0]+xf)/2, (xf+front[2])/2
    y_left = front[1]+front_slope*(left-front[0])
    y_right = front[1]+front_slope*(right-front[0])
    result['left_midpoint'] = [left, min(height-1., max(0., y_left))]
    result['right_midpoint'] = [right, min(height-1., max(0., y_right))]
    result['divider'] = [xr, rear_y, xf, front_y]
    return result
