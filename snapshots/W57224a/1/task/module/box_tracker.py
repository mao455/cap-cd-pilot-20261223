import cv2, numpy as np
from vision import box, base, F
from line_box import detect as line_box

class BoxTracker:

    def __init__(self):
        self.gray = None
        self.points = None
        self.corners = None
        self.last = None
        self.misses = 0
        self.current_direct = None

    def update(self, image, ball=None):
        gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
        hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
        line, _ = line_box(image)
        direct = dict(corners=line['corners'], source='paired_rim_lines_with_interior_texture_test') if line is not None else box(image, ball)
        flow = None
        if self.gray is not None and self.points is not None and (len(self.points) >= 6):
            new, st, _ = cv2.calcOpticalFlowPyrLK(self.gray, gray, self.points, None, winSize=(21, 21), maxLevel=3)
            if new is not None:
                back, bs, _ = cv2.calcOpticalFlowPyrLK(gray, self.gray, new, None, winSize=(21, 21), maxLevel=3)
                if back is not None:
                    good = (st.ravel() > 0) & (bs.ravel() > 0) & (np.linalg.norm(back - self.points, axis=2).ravel() < 1.5)
                    if good.sum() >= 6:
                        M, inlier = cv2.estimateAffinePartial2D(self.points[good], new[good], method=cv2.RANSAC, ransacReprojThreshold=2.0)
                        if M is not None and inlier.sum() >= 6 and (np.linalg.norm(M[:, 2]) < 35) and (0.85 < np.linalg.det(M[:, :2]) < 1.18):
                            flow = np.c_[self.corners, np.ones(4)] @ M.T
        if direct is None:
            candidates = []
            for ks in (7, 15):
                edge = cv2.Canny(cv2.GaussianBlur(gray, (ks, ks), 0), 20, 50)
                edge = cv2.morphologyEx(edge, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
                cs, _ = cv2.findContours(edge, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
                for c in cs:
                    area = cv2.contourArea(c)
                    rect = cv2.minAreaRect(c)
                    (u, v), (w, h), _ = rect
                    long, short = (max(w, h), min(w, h))
                    fill = area / max(1, w * h)
                    if not (4000 < area < 50000 and 120 < long < 260 and (70 < short < 200) and (1.05 < long / short < 2.2) and (fill > 0.65)):
                        continue
                    patch = hsv[max(0, int(v) - 12):min(480, int(v) + 12), max(0, int(u) - 15):min(640, int(u) + 15)]
                    if patch.size < 60:
                        continue
                    hue, sat, value = np.median(patch.reshape(-1, 3), axis=0)
                    if not (hue < 43 and 22 < sat < 190 and (value > 90)):
                        continue
                    corners = cv2.boxPoints(rect)
                    near = 0 if flow is None else np.linalg.norm(corners.mean(axis=0) - flow.mean(axis=0))
                    candidates.append((fill - 0.002 * near, corners))
            if candidates:
                _, corners = max(candidates, key=lambda x: x[0])
                direct = dict(corners=corners, source='smoothed_box_interior')
        chosen = None
        source = None
        edge = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 80)
        distance = cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3)

        def boundary(corners):
            border = []
            for start, end in zip(corners, np.roll(corners, -1, axis=0)):
                pixels = start[None, :] + np.linspace(0, 1, 30)[:, None] * (end - start)
                columns = np.clip(np.rint(pixels[:, 0]).astype(int), 0, gray.shape[1] - 1)
                rows = np.clip(np.rint(pixels[:, 1]).astype(int), 0, gray.shape[0] - 1)
                border.append(float(np.mean(distance[rows, columns] < 3.5)))
            return border
        self.current_direct = None if direct is None else dict(corners=np.asarray(direct['corners'], float).tolist(), border_support=boundary(np.asarray(direct['corners'], float)), source=direct.get('source', 'current_direct_box_detection'))
        if flow is not None:
            chosen = flow
            source = 'current_rgb_box_flow'
        if direct is not None:
            cs = np.asarray(direct['corners'], float)
            if chosen is None:
                chosen = cs
                source = direct.get('source', 'box_detection')
            else:
                sides = np.sort(np.linalg.norm(cs - np.roll(cs, 1, axis=0), axis=1))
                tracked = np.sort(np.linalg.norm(chosen - np.roll(chosen, 1, axis=0), axis=1))
                complete = line is not None and line.get('support', 0) > 0.95 and np.all(sides >= tracked * 0.9) and (np.max(sides / tracked) < 1.5)
                if min(boundary(cs)) >= 0.6 and np.linalg.norm(cs.mean(axis=0) - chosen.mean(axis=0)) < 35 and (np.max(abs(sides / tracked - 1)) < 0.15 or complete):
                    chosen = cs
                    source = direct.get('source', 'box_detection')
        self.gray = gray
        if chosen is None:
            self.points = None
            self.misses += 1
            return None
        self.corners = chosen
        self.misses = 0
        mask = np.zeros(gray.shape, np.uint8)
        cv2.fillConvexPoly(mask, chosen.astype(np.int32), 255)
        mask = cv2.erode(mask, np.ones((7, 7), np.uint8))
        appearance = cv2.inRange(hsv, np.array([0, 22, 70]), np.array([43, 190, 255]))
        mask = cv2.bitwise_and(mask, appearance)
        self.points = cv2.goodFeaturesToTrack(gray, 100, 0.01, 5, mask=mask)
        u, v = chosen.mean(axis=0)
        C = base([(u - 320) * 0.9 / F, -(v - 240) * 0.9 / F, 0.9])
        self.last = dict(center=C, corners=chosen.tolist(), source=source, uncertainty=0.04, border_support=boundary(chosen))
        return self.last

def current_rim(image, reference, template):
    if reference is None or template is None:
        return None
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 80)
    corners = np.asarray(reference, float)
    if corners.shape != (4, 2) or not np.isfinite(corners).all():
        return None
    pts = np.array([a + np.linspace(0.0, 1.0, 30)[:, None] * (b - a) for a, b in zip(corners, np.roll(corners, -1, axis=0))], np.float32)
    if np.any(pts < 12) or np.any(pts >= np.array(gray.shape[::-1]) - 12):
        return None
    p = pts.reshape(-1, 1, 2)
    q, ok, err = cv2.calcOpticalFlowPyrLK(template, gray, p, None, winSize=(17, 17), maxLevel=2)
    back, again, _ = cv2.calcOpticalFlowPyrLK(gray, template, q, None, winSize=(17, 17), maxLevel=2)
    good = (ok * again).ravel().astype(bool) & (err.ravel() < 12) & (np.linalg.norm(back - p, axis=2).ravel() < 1.0)
    if good.sum() < 60:
        return None
    diff = (q - p).reshape(-1, 2)
    shift = np.median(diff[good], axis=0)
    agree = good & (np.linalg.norm(diff - shift, axis=1) < 1.5)
    sides = agree.reshape(4, -1).sum(axis=1)
    if np.linalg.norm(shift) > 18 or min(sides) < 6 or np.sum(sides >= 15) < 3:
        return None
    distance = cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)
    xy = np.rint(pts + shift).astype(int)
    if np.any(xy < 0) or np.any(xy >= np.array(gray.shape[::-1])):
        return None
    scores = np.mean(distance[xy[:, :, 1], xy[:, :, 0]] < 3.5, axis=1)
    return dict(corners=(corners + shift).tolist(), border_support=scores.tolist(), source='current_rigid_rim_flow', translation_px=shift.tolist())
