import cv2, numpy as np
from calibrated_sphere import Observer as SurfaceObserver
from stereo_surface import F, ORIGIN, ROT
from vision import BASE_R, BASE_T, base
from support_registration import register_consensus

def circles(image):
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    hsv = cv2.cvtColor(image, cv2.COLOR_RGB2HSV)
    out = []
    found = cv2.HoughCircles(cv2.GaussianBlur(gray, (3, 3), 0.7), cv2.HOUGH_GRADIENT, 1.0, 7, param1=70, param2=9, minRadius=3, maxRadius=17)
    if found is None:
        return out
    for u, v, r in found[0]:
        x0 = max(0, int(u - 1.7 * r - 2))
        x1 = min(640, int(u + 1.7 * r + 3))
        y0 = max(0, int(v - 1.7 * r - 2))
        y1 = min(480, int(v + 1.7 * r + 3))
        yy, xx = np.ogrid[y0:y1, x0:x1]
        rho = np.hypot(xx - u, yy - v)
        inside = rho < 0.65 * r
        ring = (rho > 1.2 * r) & (rho < 1.7 * r)
        g = gray[y0:y1, x0:x1]
        h = hsv[y0:y1, x0:x1]
        if inside.sum() < 6 or ring.sum() < 10:
            continue
        contrast = float(np.median(g[ring]) - np.median(g[inside]))
        sat = float(np.median(h[:, :, 1][inside]))
        texture = float(np.std(g[inside]))
        if abs(contrast) < 12 or sat > 110 or texture > 55:
            continue
        out.append(dict(pixel=[float(u), float(v), float(r)], contrast=contrast, texture=texture))
    return out

def correlation(left, right, a, b):
    size = 21
    ra = a[2] * 1.6
    rb = b[2] * 1.6
    A = cv2.getRectSubPix(left, (max(5, int(2 * ra + 1)),) * 2, tuple(a[:2]))
    B = cv2.getRectSubPix(right, (max(5, int(2 * rb + 1)),) * 2, tuple(b[:2]))
    A = cv2.resize(A, (size, size)).astype(float).ravel()
    B = cv2.resize(B, (size, size)).astype(float).ravel()
    A -= A.mean()
    B -= B.mean()
    return float(A @ B / max(1e-08, np.linalg.norm(A) * np.linalg.norm(B)))

class Observer(SurfaceObserver):

    def observe(self, obs, geometry, names, tick, radius=0.021):
        left = obs.rgb['cam_stereo_left']
        right = obs.rgb['cam_stereo_right']
        self.surface.detect(left, right)
        surf = self.surface.last_surface
        if surf is None:
            return ([], dict(domain='unknown', reason='stereo_support_unavailable'))
        cal = register_consensus(geometry, names, obs.q, surf, BASE_R, BASE_T, ORIGIN)
        if not cal.get('available'):
            return ([], dict(domain='unknown', reason='registration_not_admitted', calibration=cal))
        R = np.array(cal['pooled']['rotation'])
        T = np.array(cal['pooled']['translation_m'])
        plane = np.array(cal['plane_corrected'])
        a = circles(left)
        b = circles(right)
        gl = cv2.cvtColor(left, cv2.COLOR_RGB2GRAY)
        gr = cv2.cvtColor(right, cv2.COLOR_RGB2GRAY)
        poses = geometry.poses(dict(zip(names, map(float, obs.q))))
        out = []
        for A in a:
            u, v, r = A['pixel']
            for B in b:
                ur, vr, rr = B['pixel']
                disparity = u - ur
                if not 10 < disparity < 90 or abs(v - vr) > 2 or (not 0.8 < r / rr < 1.25):
                    continue
                z = F * 0.12 / disparity
                size = 0.5 * (r + rr) * z / F
                if not 0.013 < size < 0.03:
                    continue
                W = R @ (ORIGIN + ROT @ np.array([(u - 320) * z / F, ((v + vr) / 2 - 240) * z / F, z])) + T
                C = base(W)
                above = float(W[2] - plane[0] * W[0] - plane[1] * W[1] - plane[2])
                if not 0.003 < above < 0.065 or np.linalg.norm(C) > 1.1:
                    continue
                robot_gap = float('inf')
                for i, name in enumerate(geometry.names):
                    tf = poses[name]
                    local = tf[:3, :3].T @ (C - tf[:3, 3])
                    lo, hi = geometry.bounds[i]
                    robot_gap = min(robot_gap, float(np.linalg.norm(np.maximum(np.maximum(lo - local, local - hi), 0))) - radius)
                if robot_gap < 0.012:
                    continue
                corr = correlation(gl, gr, A['pixel'], B['pixel'])
                if corr < 0.8:
                    continue
                residual = abs(above - radius)
                score = residual + abs(size - radius) + 0.01 * (1 - corr)
                candidate = dict(center=C, radius=radius, pixel=A['pixel'], right_pixel=B['pixel'], height_above_support_m=above, support_residual_m=residual, visual_radius_m=size, patch_correlation=corr, robot_gap_m=robot_gap, uncertainty_m=0.008 + float(cal['pooled']['median_robot_fit_mm']) / 1000 + z / disparity * 0.5, score_m=score, source='registered_circle_center_stereo', tick=tick, model_admitted=residual < 0.015)
                out.append(candidate)
        out.sort(key=lambda x: x['score_m'])
        unique = []
        for x in out:
            if not any((np.linalg.norm(x['center'] - v['center']) < 0.012 for v in unique)):
                unique.append(x)
        return (unique, dict(domain='hypotheses_only', calibration=cal, left_proposals=len(a), right_proposals=len(b), candidates=len(unique), limitations='center disparity near small spheres remains uncertain; model_admitted does not establish identity'))
