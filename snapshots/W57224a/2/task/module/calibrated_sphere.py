import cv2, numpy as np
from scipy.optimize import least_squares
from stereo_surface import StereoSurface, F, ORIGIN, ROT
from vision import BASE_R, BASE_T, base
from support_registration import register_consensus

class Observer:

    def __init__(self):
        self.surface = StereoSurface()
        self.tracks = []

    def observe(self, obs, geometry, names, tick, radius=0.021):
        self.surface.detect(obs.rgb['cam_stereo_left'], obs.rgb['cam_stereo_right'])
        surf = self.surface.last_surface
        if surf is None:
            return ([], dict(domain='unknown', reason='stereo_support_unavailable'))
        cal = register_consensus(geometry, names, obs.q, surf, BASE_R, BASE_T, ORIGIN)
        if not cal.get('available'):
            return ([], dict(domain='unknown', reason='registration_not_admitted', calibration=cal))
        world, valid, height, hsv, plane = surf
        reg = cal['pooled']
        R = np.array(reg['rotation'])
        T = np.array(reg['translation_m'])
        corrected = world @ R.T + T
        support = np.array(cal['plane_corrected'])
        h = corrected[:, :, 2] - (corrected[:, :, 0] * support[0] + corrected[:, :, 1] * support[1] + support[2])
        points = (corrected - BASE_T) @ BASE_R
        plausible = valid & (h > 0.008) & (h < 0.065) & (hsv[:, :, 1] < 110) & (hsv[:, :, 2] > 50)
        ys, xs = np.where(plausible)
        P = points[ys, xs]
        keep = np.ones(len(P), bool)
        poses = geometry.poses(dict(zip(names, map(float, obs.q))))
        for i, name in enumerate(geometry.names):
            tf = poses[name]
            local = (P - tf[:3, 3]) @ tf[:3, :3]
            lo, hi = geometry.bounds[i]
            inside = np.all((local >= lo - 0.012) & (local <= hi + 0.012), axis=1)
            keep &= ~inside
        mask = np.zeros(valid.shape, np.uint8)
        mask[ys[keep], xs[keep]] = 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        num, labels, stats, centroids = cv2.connectedComponentsWithStats(mask)
        out = []
        for label in range(1, num):
            area = stats[label, cv2.CC_STAT_AREA]
            w = stats[label, cv2.CC_STAT_WIDTH]
            hh = stats[label, cv2.CC_STAT_HEIGHT]
            if not 6 <= area <= 700 or min(w, hh) < 3 or max(w, hh) / min(w, hh) > 2.3:
                continue
            selected = (labels == label) & plausible
            ys1, xs1 = np.where(selected)
            pp = corrected[ys1, xs1]
            if len(pp) < 6:
                continue
            lo, hi = np.quantile(pp[:, :2], [0.05, 0.95], axis=0)
            extent = hi - lo
            if np.max(extent) > 0.065 or np.max(extent) < 0.012:
                continue
            center = pp[:, :2].mean(0)

            def make(x):
                return np.r_[x, support[0] * x[0] + support[1] * x[1] + support[2] + radius]

            def residual(x):
                return np.linalg.norm(pp - make(x), axis=1) - radius
            fit = least_squares(residual, center, bounds=(lo - 0.02, hi + 0.02), loss='soft_l1', f_scale=0.004, max_nfev=30)
            C = make(fit.x)
            radial = np.abs(residual(fit.x))
            med = float(np.median(radial))
            p90 = float(np.quantile(radial, 0.9))
            u, v = centroids[label]
            camera = ROT.T @ (R.T @ (C - T) - ORIGIN)
            rp = np.sqrt(area / np.pi)
            visual_radius = float(rp * camera[2] / F)
            if med > 0.008 or p90 > 0.018 or (not 0.01 < visual_radius < 0.032):
                continue
            uncertainty = 0.008 + float(reg['median_robot_fit_mm']) / 1000 + med
            out.append(dict(center=base(C), radius=radius, pixel=[float(u), float(v), float(rp)], surface_pixels=len(pp), radial_median_m=med, radial_p90_m=p90, visual_radius_m=visual_radius, uncertainty_m=uncertainty, score_m=med + abs(visual_radius - radius), source='registered_stereo_raised_nonrobot_sphere', tick=tick))
        out.sort(key=lambda x: x['score_m'])
        return (out, dict(domain='hypotheses_only', calibration=cal, components=num - 1, nonrobot_raised_pixels=int(keep.sum()), candidates=len(out), support_plane=support.tolist(), limitations='precontact support and sphere model; no identity or capture certification'))
