import numpy as np
from chromatic_circles import circles, edge_circles, texture_circles
from stereo_surface import F, ORIGIN, ROT
from vision import base, F as OVERHEAD_F
from registration_transform import effective_translation

def triangulate(left, right, focal=F, baseline=0.12, epipolar_px=2.0):
    u, v, r = left
    ur, vr, rr = right
    d = u - ur
    if abs(v - vr) > epipolar_px or not 10 < d < 90 or (not 0.6 < r / rr < 1.67):
        return None
    z = focal * baseline / d
    radius = 0.5 * (r + rr) * z / focal
    if not 0.013 < radius < 0.03:
        return None
    return (np.array([(u - 320) * z / focal, (0.5 * (v + vr) - 240) * z / focal, z]), float(radius))

def same_image_identity(a, b):
    if any((np.linalg.norm(np.asarray(a[side]['pixel'][:2]) - b[side]['pixel'][:2]) > 3.0 for side in ('left', 'right'))):
        return False
    return any((np.linalg.norm(np.asarray(x['pixel'][:2]) - y['pixel'][:2]) <= 3.0 for x in a['overhead'] for y in b['overhead']))

def retain_stereo_horizontal(proposals):
    result = []
    for item in proposals:
        center = np.asarray(item['center'], float).copy()
        triangulated = np.asarray(item['triangulated_center'], float)
        if center.shape != (3,) or triangulated.shape != (3,) or (not np.isfinite(triangulated).all()):
            continue
        center[:2] = triangulated[:2]
        result.append(dict(item, center=center.tolist(), bearing_supported_center=item['center'], source='current_stereo_horizontal_with_registered_support_height'))
    return result

def refined_circles(image):
    return [dict(edge, source='current_closed_edge_refinement') for edge in edge_circles(image)]

class Observer:

    def observe(self, obs, geometry, names, tick, calibration, anchor, radius=0.021):
        if calibration is None or anchor is None:
            return ([], dict(domain='unknown', reason='missing_calibration_or_current_search_prior'))
        reg = calibration['pooled']
        R = np.array(reg['rotation'])
        T = effective_translation(reg, ORIGIN)
        support = float(calibration['plane_corrected'][2])
        poses = geometry.poses(dict(zip(names, map(float, obs.q))))
        left = refined_circles(obs.rgb['cam_stereo_left'])
        right = refined_circles(obs.rgb['cam_stereo_right'])
        checks = []
        out = []
        for a in left:
            for b in right:
                fit = triangulate(a['pixel'], b['pixel'])
                if fit is None:
                    continue
                camera, size = fit
                world = R @ (ROT @ camera + ORIGIN) + T
                C = base(world)
                height = float(world[2] - support)
                support_error = abs(height - radius)
                if np.linalg.norm(C) > 1.1 or np.linalg.norm(C[:2] - np.asarray(anchor)[:2]) > 0.15:
                    continue
                check = dict(left_pixel=a['pixel'], right_pixel=b['pixel'], left_source=a['source'], right_source=b['source'], center_height_m=height, support_error_m=support_error, visual_radius_m=size, accepted=support_error <= 0.012)
                checks.append(check)
                if not check['accepted']:
                    continue
                gap = float('inf')
                for i, name in enumerate(geometry.names):
                    P = poses[name]
                    local = P[:3, :3].T @ (C - P[:3, 3])
                    lo, hi = geometry.bounds[i]
                    gap = min(gap, float(np.linalg.norm(np.maximum(np.maximum(lo - local, local - hi), 0))) - radius)
                if gap < 0.012:
                    check.update(accepted=False, reason='near_robot_volume')
                    continue
                origin = R @ ORIGIN + T
                ray = world - origin
                scale = (support + radius - origin[2]) / ray[2]
                supported = base(origin + scale * ray)
                out.append(dict(center=supported.tolist(), triangulated_center=C.tolist(), radius=radius, pixel=a['pixel'], right_pixel=b['pixel'], visual_radius_m=size, robot_gap_m=gap, uncertainty_m=float(calibration['uncertainty_m']) + float(reg['median_robot_fit_mm']) / 1000 + support_error, score_m=support_error + abs(size - radius), tick=tick, source='paired_current_sphere_silhouettes', pair_check=check))
        out.sort(key=lambda r: r['score_m'])
        unique = []
        for item in out:
            if not any((np.linalg.norm(np.array(item['center']) - other['center']) < 0.015 for other in unique)):
                unique.append(item)
        return (unique, dict(domain='unique_supported_hypothesis' if len(unique) == 1 else 'ambiguous_supported_hypotheses' if unique else 'no_supported_sphere', calibration=calibration, pair_checks=checks, proposals=[len(left), len(right)], scope='current two-image silhouette geometry plus nominal support and calibration; requires separate current wrist identity screen; no measured holding certificate'))

    def coarse(self, obs, geometry, names, tick, calibration, radius=0.021):
        if calibration is None:
            return ([], dict(reason='missing_legal_camera_registration'))
        reg = calibration['pooled']
        R = np.array(reg['rotation'])
        T = effective_translation(reg, ORIGIN)
        left = edge_circles(obs.rgb['cam_stereo_left'])
        right = edge_circles(obs.rgb['cam_stereo_right']) + circles(obs.rgb['cam_stereo_right'])
        top = edge_circles(obs.rgb['cam_overhead'])
        poses = geometry.poses(dict(zip(names, map(float, obs.q))))
        out = []
        for a in left:
            for b in right:
                fit = triangulate(a['pixel'], b['pixel'], epipolar_px=4.0)
                if fit is None:
                    continue
                camera, size = fit
                world = R @ (ROT @ camera + ORIGIN) + T
                C = base(world)
                if np.linalg.norm(C) > 1.1 or abs(world[2] - calibration['plane_corrected'][2] - radius) > 0.065:
                    continue
                depth = 1.8 - world[2]
                if depth <= 0.2:
                    continue
                pixel = np.array([320 + OVERHEAD_F * world[0] / depth, 240 - OVERHEAD_F * world[1] / depth])
                matches = [o for o in top if np.linalg.norm(np.array(o['pixel'][:2]) - pixel) * depth / OVERHEAD_F <= 0.035 and abs(o['pixel'][2] * depth / OVERHEAD_F - radius) < 0.007]
                if not matches:
                    continue
                gap = float('inf')
                for i, name in enumerate(geometry.names):
                    P = poses[name]
                    local = P[:3, :3].T @ (C - P[:3, 3])
                    lo, hi = geometry.bounds[i]
                    gap = min(gap, float(np.linalg.norm(np.maximum(np.maximum(lo - local, local - hi), 0))) - radius)
                if gap < 0.012:
                    continue
                score = abs(size - radius) + min((np.linalg.norm(np.array(o['pixel'][:2]) - pixel) * depth / OVERHEAD_F for o in matches))
                out.append(dict(center=C.tolist(), radius=radius, tick=tick, source='current_stereo_and_overhead_coarse_identity', coarse_only=True, uncertainty_m=0.04, score_m=score, robot_gap_m=gap, left=a, right=b, overhead=matches))
        if not out:
            height = float(calibration['plane_corrected'][2]) + radius
            depth = 1.8 - height
            if depth > 0.2:
                for o in texture_circles(obs.rgb['cam_overhead']):
                    u, v, r = o['pixel']
                    size = r * depth / OVERHEAD_F
                    if abs(size - radius) > 0.004:
                        continue
                    C = base([(u - 320) * depth / OVERHEAD_F, -(v - 240) * depth / OVERHEAD_F, height])
                    if np.linalg.norm(C) > 1.1:
                        continue
                    gap = float('inf')
                    for i, name in enumerate(geometry.names):
                        P = poses[name]
                        local = P[:3, :3].T @ (C - P[:3, 3])
                        lo, hi = geometry.bounds[i]
                        gap = min(gap, float(np.linalg.norm(np.maximum(np.maximum(lo - local, local - hi), 0))) - radius)
                    if gap < 0.012:
                        continue
                    out.append(dict(center=C.tolist(), radius=radius, tick=tick, source='current_overhead_texture_supported_coarse', coarse_only=True, uncertainty_m=0.04, score_m=abs(size - radius), robot_gap_m=gap, overhead=[o]))
        out.sort(key=lambda x: x['score_m'])
        unique = []
        for item in out:
            if not any(('left' in item and 'left' in x and same_image_identity(item, x) or np.linalg.norm(np.array(item['center']) - x['center']) < 0.02 for x in unique)):
                unique.append(item)
        return (unique, dict(reason='unique_coarse_identity' if len(unique) == 1 else 'ambiguous_or_missing_coarse_identity', candidates=len(unique), contour_hypotheses=len(out), centers=[x['center'] for x in unique], scope='coarse high approach only; raw current image triangulation, no ACT prior or truth'))
