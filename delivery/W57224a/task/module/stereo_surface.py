import itertools, cv2, numpy as np
from vision import base, BASE_R, F as OVERHEAD_F
F = 640 * 7.34 / 20.955
ORIGIN = np.array([-0.06, -0.3, 1.5])
Z = np.array([0.0, 0.3, -0.68])
Z /= np.linalg.norm(Z)
ROT = np.column_stack(([1.0, 0.0, 0.0], np.cross(Z, [1.0, 0.0, 0.0]), Z))

class StereoSurface:

    def __init__(self):
        self.matcher = cv2.StereoSGBM_create(minDisparity=0, numDisparities=96, blockSize=5, P1=8 * 25, P2=32 * 25, disp12MaxDiff=1, uniquenessRatio=8, speckleWindowSize=50, speckleRange=2, preFilterCap=31, mode=cv2.STEREO_SGBM_MODE_SGBM_3WAY)

    def detect(self, left, right, radius=0.05):
        self.last_surface = None
        gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
        disparity = self.matcher.compute(gl, gr).astype(float) / 16.0
        yy, xx = np.indices(gl.shape)
        valid = (disparity > 10) & (disparity < 90)
        depth = F * 0.12 / np.maximum(disparity, 1)
        camera = np.stack(((xx - 320) * depth / F, (yy - 240) * depth / F, depth), axis=-1)
        world = camera @ ROT.T + ORIGIN
        table = valid & (world[:, :, 2] > 0.55) & (world[:, :, 2] < 0.95) & (abs(world[:, :, 0]) < 1.3) & (abs(world[:, :, 1]) < 0.7)
        points = world[table][::8]
        if len(points) < 100:
            return (None, dict(reason='insufficient_stereo_table_points'))
        rng = np.random.default_rng(0)
        best = None
        bestcount = 0
        for _ in range(60):
            s = points[rng.choice(len(points), 3, replace=False)]
            n = np.cross(s[1] - s[0], s[2] - s[0])
            norm = np.linalg.norm(n)
            if norm < 1e-08:
                continue
            n /= norm
            if abs(n[2]) < 0.95:
                continue
            err = abs((points - s[0]) @ n)
            inside = err < 0.012
            if inside.sum() > bestcount:
                bestcount = int(inside.sum())
                best = inside
        if best is None or bestcount < len(points) * 0.25:
            return (None, dict(reason='support_plane_ambiguous'))
        a = np.linalg.lstsq(np.c_[points[best, :2], np.ones(bestcount)], points[best, 2], rcond=None)[0]
        height = world[:, :, 2] - (world[:, :, 0] * a[0] + world[:, :, 1] * a[1] + a[2])
        hsv = cv2.cvtColor(left, cv2.COLOR_RGB2HSV)
        color = (hsv[:, :, 0] >= 4) & (hsv[:, :, 0] <= 40) & (hsv[:, :, 1] >= 120) & (hsv[:, :, 2] >= 70)
        self.last_surface = (world, valid, height, hsv, a)
        raised = valid & color & (height > 0.025) & (height < 0.15)
        mask = np.uint8(raised) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            area = cv2.contourArea(c)
            if not 30 < area < 5000:
                continue
            (u, v), rp = cv2.minEnclosingCircle(c)
            fill = area / (np.pi * rp * rp)
            if not 4 < rp < 45 or fill < 0.45:
                continue
            cm = np.zeros(gl.shape, np.uint8)
            cv2.drawContours(cm, [c], -1, 255, -1)
            chosen = (cm > 0) & raised
            if chosen.sum() < 25:
                continue
            rho = np.median(np.linalg.norm(camera[chosen], axis=1)) + radius * 0.7
            ray = np.array([(u - 320) / F, (v - 240) / F, 1.0])
            ray /= np.linalg.norm(ray)
            W = ORIGIN + ROT @ (ray * rho)
            above = W[2] - (W[0] * a[0] + W[1] * a[1] + a[2])
            size = rp * rho / F
            if not 0.025 < size < 0.075 or not 0.015 < above < 0.11:
                continue
            score = fill - 5 * abs(above - radius) - 4 * abs(size - radius)
            out.append(dict(center=base(W), radius=radius, pixel=[u, v, rp], fill=fill, uncertainty=0.035, source='RGB_stereo_surface_above_estimated_support', score=score, above_support_m=float(above), surface_pixels=int(chosen.sum())))
        return (max(out, key=lambda x: x['score']) if out else None, dict(candidates=[{k: v.tolist() if hasattr(v, 'tolist') else v for k, v in o.items()} for o in out], support_plane=a.tolist(), support_fraction=bestcount / len(points)))

    def complete_footprint(self, current, reference, shape):
        if reference is None or shape is None:
            return current
        dimensions = np.asarray(current['dimensions_m'])
        expected = np.asarray(shape['dimensions_m'])
        axes = np.asarray(current['axes_xy'])
        previous = np.asarray(shape['axes_xy'])
        if np.any(dimensions > expected + 0.04) or np.any(dimensions < expected * 0.6):
            return None
        missing = expected - dimensions
        if np.max(missing) <= 0.04:
            return current
        if np.min(abs(np.sum(axes * previous, axis=0))) < 0.98:
            return None
        choices = [(-extent / 2, extent / 2) if extent > 0.04 else (0.0,) for extent in missing]
        centers = []
        for offset in itertools.product(*choices):
            center = np.asarray(current['center']).copy()
            center[:2] += axes @ np.asarray(offset)
            if np.linalg.norm(center[:2] - np.asarray(reference)[:2]) <= 0.04:
                centers.append(center)
        if len(centers) != 1:
            return None
        return dict(current, center=centers[0], dimensions_m=expected.tolist(), raw_center_m=np.asarray(current['center']).tolist(), raw_dimensions_m=dimensions.tolist(), source='current_stereo_edges_with_observed_rigid_shape', completed_edges=True)

    def box(self, left, right, reference=None, shape=None):
        self.detect(left, right)
        if self.last_surface is None:
            return (None, dict(reason='no_support'))
        world, valid, height, hsv, plane = self.last_surface
        color = (hsv[:, :, 0] >= 0) & (hsv[:, :, 0] <= 43) & (hsv[:, :, 1] >= 22) & (hsv[:, :, 1] <= 190) & (hsv[:, :, 2] > 70)
        raised = valid & color & (height > 0.055) & (height < 0.22)
        mask = np.uint8(raised) * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((7, 7), np.uint8))
        cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        out = []
        for c in cs:
            if cv2.contourArea(c) < 300:
                continue
            cm = np.zeros(mask.shape, np.uint8)
            cv2.drawContours(cm, [c], -1, 255, -1)
            valid_component = (cm > 0) & raised
            pts = world[valid_component]
            if len(pts) < 150:
                continue
            lo, hi = np.quantile(pts[:, :2], [0.02, 0.98], axis=0)
            keep = np.all((pts[:, :2] >= lo) & (pts[:, :2] <= hi), axis=1)
            pts = pts[keep]
            rect = cv2.minAreaRect(pts[:, :2].astype(np.float32))
            (x, y), (a, b), angle = rect
            long, short = (max(a, b), min(a, b))
            if not 0.2 < long < 0.55 or not 0.12 < short < 0.4 or (not 1.05 < long / short < 2.2):
                continue
            rim = float(np.quantile(height[valid_component], 0.9))
            W = np.array([x, y, x * plane[0] + y * plane[1] + plane[2] + rim])
            C = base(W)
            score = float(len(pts) / (long * short))
            corners = cv2.boxPoints(rect)
            edges = np.roll(corners, -1, axis=0) - corners
            direction = edges[np.argmax(np.linalg.norm(edges, axis=1))]
            direction /= np.linalg.norm(direction)
            long_axis = BASE_R[:2, :2].T @ direction
            axes = np.column_stack((long_axis, [-long_axis[1], long_axis[0]]))
            current = dict(center=C, source='RGB_stereo_elevated_container_footprint', uncertainty=0.04, dimensions_m=[long, short], axes_xy=axes.tolist(), rim_above_support_m=rim, surface_pixels=len(pts), score=score)
            completed = self.complete_footprint(current, reference, shape)
            if completed is not None:
                out.append(completed)
        matched = [] if reference is None else [o for o in out if np.linalg.norm(o['center'][:2] - np.asarray(reference)[:2]) <= 0.08]
        return (matched[0] if len(matched) == 1 else None, dict(candidates=[{k: v.tolist() if hasattr(v, 'tolist') else v for k, v in o.items()} for o in out], matched=len(matched), reason='unique_cross_view_container' if len(matched) == 1 else 'unknown_cross_view_container'))

    def project_box(self, overhead, rim_height):
        if overhead is None or self.last_surface is None or (not 0.055 < rim_height < 0.22):
            return None
        corners = np.asarray(overhead.get('corners', []), float)
        support = np.asarray(overhead.get('border_support', []), float)
        if corners.shape != (4, 2) or support.shape != (4,) or np.count_nonzero(support >= 0.6) < 3 or (np.min(support) < 0.25):
            return None
        plane = self.last_surface[-1]
        rays = np.c_[(corners[:, 0] - 320) / OVERHEAD_F, -(corners[:, 1] - 240) / OVERHEAD_F, -np.ones(4)]
        depth = (1.8 - plane[2] - rim_height) / (plane[0] * rays[:, 0] + plane[1] * rays[:, 1] - rays[:, 2])
        points = np.array([0, 0, 1.8]) + rays * depth[:, None]
        if not np.isfinite(points).all() or np.any(depth <= 0.2):
            return None
        sides = np.sort(np.linalg.norm(points - np.roll(points, 1, axis=0), axis=1))
        dimensions = np.array([np.mean(sides[2:]), np.mean(sides[:2])])
        return dict(center=base(points.mean(0)), dimensions_m=dimensions, source='current_overhead_rim_on_current_support', rim_above_support_m=rim_height)

def retained_orange(left, right, box, previous, radius):
    if box is None or previous is None or radius is None:
        return None

    def caps(rgb):
        mask = cv2.inRange(cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV), np.array([4, 175, 85]), np.array([28, 255, 255]))
        contours = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
        for c in contours:
            area = cv2.contourArea(c)
            (u, v), r = cv2.minEnclosingCircle(c)
            if not 8 < r < 28 or area < 115:
                continue
            x, y, w, h = cv2.boundingRect(c)
            if not 0.3 < h / w < 0.86 or not 0.5 < area / (w * h) < 0.91:
                continue
            if abs(u - (x + (w - 1) / 2)) > 2 or v - y < 0.4 * r:
                continue
            roi = mask[y:y + h, x:x + w] > 0
            if np.any(~roi.any(axis=0)):
                continue
            crown = roi.argmax(axis=0)
            if min(crown[:w // 5].mean(), crown[-(w // 5):].mean()) - crown[w // 3:2 * w // 3].mean() < 0.18 * h:
                continue
            if min(x, y) < 2 or x + w >= rgb.shape[1] - 2 or y + h >= rgb.shape[0] - 2:
                continue
            yield (u, v, r)
    pairs = []
    for u, v, r in caps(left):
        for x, y, s in caps(right):
            disparity = u - x
            if not 20 < disparity < 55 or abs(v - y) > 2 or abs(r - s) > 3:
                continue
            z = F * 0.12 / disparity
            if max(abs(r * z / F - radius), abs(s * z / F - radius)) > 0.012:
                continue
            xyz = np.array([u - 320.0, (v + y) / 2 - 240.0, F]) * 0.12 / disparity
            center = base(ORIGIN + ROT @ xyz)
            if np.linalg.norm(center[:2] - previous[:2]) < 0.075 and np.linalg.norm(center[:2] - box[:2]) < 0.11 and (max(0.5 * radius, box[2] - 0.17) < center[2] < box[2] - 0.02):
                pairs.append(dict(center=center, source='current_stereo_orange_cap'))
    return pairs[0] if len(pairs) == 1 else None
