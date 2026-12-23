import cv2
import numpy as np
from vision import base, F
from stereo_pair_silhouette import triangulate, ROT, ORIGIN, effective_translation
from stereo_surface import F as SF

def cool_disks(rgb):
    r, g, b = [v.astype(float) for v in cv2.split(rgb)]
    mask = np.uint8((b > r - 37) & (b > 70)) * 255
    out = []
    for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        area = cv2.contourArea(c)
        if min(w, h) < 6 or max(w, h) > 29 or min(w, h) < 0.6 * max(w, h) or (area < 0.56 * w * h):
            continue
        m = cv2.moments(c)
        out.append([m['m10'] / area, m['m01'] / area, np.sqrt(area / np.pi)])
    return out

def upper_disks(rgb):
    r, g, b = [v.astype(float) for v in cv2.split(rgb)]
    mask = np.uint8((b > r - 37) & (b > 70)) * 255
    out = []
    for c in cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, w, h = cv2.boundingRect(c)
        if not (8 <= w <= 15 and 6 <= h <= 15 and (h >= 0.48 * w) and (cv2.contourArea(c) >= 0.35 * w * h)):
            continue
        if min(x, y) < 2 or x + w >= 638 or y + h + 6 >= 480:
            continue
        region = mask[y:y + h, x:x + w] > 0
        cols = np.flatnonzero(np.any(region, axis=0))
        if len(cols) < 0.85 * w:
            continue
        top = np.argmax(region[:, cols], axis=0)
        radius = (w - 1) / 2
        predicted = radius - np.sqrt(np.maximum(0.0, radius ** 2 - (cols - radius) ** 2))
        if np.median(abs(top - predicted)) > 1.5 or np.quantile(abs(top - predicted), 0.8) > 2.5:
            continue
        Y = slice(y + int(radius), y + h + 6)
        X = slice(x, x + w)
        warm = (r[Y, X] > 150) & (g[Y, X] > 65) & (r[Y, X] > b[Y, X] + 110) & (r[Y, X] > g[Y, X] + 30)
        if warm.sum() < 0.15 * w * w:
            continue
        out.append([x + radius, y + radius, radius])
    return out

def occluded_golf(rgb, box, cal, report=None):
    left, right, top = (rgb['cam_stereo_left'], rgb['cam_stereo_right'], rgb['cam_overhead'])
    reg = cal['pooled']
    R = np.asarray(reg['rotation'])
    T = effective_translation(reg, ORIGIN)
    found = []
    for a in upper_disks(left):
        for b in upper_disks(right):
            if abs(a[2] - b[2]) > 1.0:
                continue
            fit = triangulate(a, b, epipolar_px=1.0)
            if fit is None:
                continue
            v, radius = fit
            if abs(radius - 0.021) > 0.004:
                continue
            W = R @ (ROT @ v + ORIGIN) + T
            C = base(W)
            if np.linalg.norm(C[:2] - box[:2]) >= 0.07 or not -0.165 < C[2] - box[2] < -0.05:
                continue
            depth = 1.8 - W[2]
            uv = np.r_[320 + F * W[0] / depth, 240 - F * W[1] / depth]
            for u, v, r in cool_disks(top):
                if abs(r * depth / F - 0.021) < 0.004 and np.linalg.norm(uv - [u, v]) * depth / F < 0.025:
                    found.append(C)
    if len(found) > 1 and report is not None:
        report['source'] = 'ambiguous'
    return found[0] if len(found) == 1 else None

def inside_rim(delta, shape):
    if shape is None:
        return False
    axes = np.asarray(shape['axes_xy'])
    half = np.asarray(shape['dimensions_m']) / 2
    return bool(np.all(abs(axes.T @ delta[:2]) + 0.021 + 0.02 < half))

def retained_golf(rgb, box, cal, confirmed_relative=None, *, report=None, shape=None):
    if cal is None or box is None:
        return None
    left, right, top = [cool_disks(rgb['cam_' + v]) for v in ('stereo_left', 'stereo_right', 'overhead')]
    reg = cal['pooled']
    R = np.asarray(reg['rotation'])
    T = effective_translation(reg, ORIGIN)
    matches = []
    peripheral = False
    for a in left:
        for b in right:
            fit = triangulate(a, b)
            if fit is None:
                continue
            v, r = fit
            W = R @ (ROT @ v + ORIGIN) + T
            C = base(W)
            delta = C - box
            if not -0.165 < delta[2] < -0.05:
                continue
            off_center = np.linalg.norm(delta[:2]) >= 0.07
            if off_center and (not inside_rim(delta, shape)):
                continue
            depth = 1.8 - W[2]
            uv = np.r_[320 + F * W[0] / depth, 240 - F * W[1] / depth]
            overhead = any((np.linalg.norm(w[:2] - uv) * depth / F < 0.035 and abs(w[2] * depth / F - 0.021) < 0.006 for w in top))
            if off_center:
                if abs(r - 0.021) > 0.003 or abs(a[2] - b[2]) > 1.0 or abs(a[1] - b[1]) > 1.0:
                    continue
                disks = [w for w in top if np.linalg.norm(w[:2] - uv) * depth / F < 0.028 and abs(w[2] * depth / F - 0.021) < 0.003]
                if len(disks) != 1:
                    continue
                u, y, _ = disks[0]
                back = base([(u - 320) * depth / F, (240 - y) * depth / F, W[2]])
                if not inside_rim(back - box, shape):
                    continue
                peripheral = True
            if not overhead:
                if confirmed_relative is None or abs(r - 0.021) > 0.005 or abs(a[2] - b[2]) > 1.8:
                    continue
                if np.linalg.norm(delta - confirmed_relative) > 0.022:
                    continue
            matches.append(C)
    if not matches:
        value = occluded_golf(rgb, box, cal, report)
        if report is not None:
            report.setdefault('source', 'missing')
        if value is not None and report is not None:
            report['source'] = 'paired_upper_arc'
        return value
    if report is not None:
        report['source'] = ('rim_interior' if peripheral else 'disk') if len(matches) == 1 else 'ambiguous'
    return matches[0] if len(matches) == 1 else None

class Retention:

    def __init__(self):
        self.history = []

    def update(self, tick, center, box, opened):
        if not opened or center is None or box is None:
            self.history = []
            return False
        if self.history and self.history[-1][0] + 1 != tick:
            self.history = []
        self.history = (self.history + [(tick, center - box)])[-15:]
        tail = np.asarray([v for _, v in self.history[-6:]])
        return len(self.history) == 15 and bool(np.max(np.linalg.norm(tail - np.median(tail, axis=0), axis=1)) < 0.008)
