import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation

def model_vertices(G, index, dense=False):
    vertices, faces = G.meshes[index]
    coarse = vertices[::max(1, len(vertices) // 700)]
    if not dense:
        return coarse
    cache = getattr(G, 'registration_surface_points', None)
    if cache is None:
        G.registration_surface_points = {}
        cache = G.registration_surface_points
    if index not in cache:
        triangles = vertices[faces]
        areas = np.linalg.norm(np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0]), axis=1)
        if not np.isfinite(areas).all() or areas.sum() <= 0:
            return coarse
        rng = np.random.default_rng(0)
        count = 4096
        ids = rng.choice(len(faces), size=count, p=areas / areas.sum())
        u = rng.random((count, 2))
        r = np.sqrt(u[:, 0])
        weights = np.c_[1 - r, r * (1 - u[:, 1]), r * u[:, 1]]
        cache[index] = np.concatenate((coarse, np.einsum('ni,nij->nj', weights, triangles[ids])))
    return cache[index]

def register_surface(G, names, q, surface, base_R, base_T, camera_origin, dense=False):
    world, valid, height, hsv, plane = surface
    poses = G.poses(dict(zip(names, map(float, q))))
    cloud = []
    for index, name in enumerate(G.names):
        if name.startswith(('right_finger', 'left_finger', 'right_palm', 'left_palm')):
            continue
        T = poses[name]
        v = model_vertices(G, index, dense)
        w = (v @ T[:3, :3].T + T[:3, 3]) @ base_R.T + base_T
        z = w[:, 2] - w[:, :2] @ plane[:2] - plane[2]
        cloud.append(w[z > 0.07])
    model = np.concatenate(cloud)
    tree = cKDTree(model)
    mask = valid & (height > 0.07) & (hsv[:, :, 1] < 150)
    pts = world[mask][::3]
    if len(pts) < 100:
        return dict(available=False, reason='insufficient_rigid_robot_depth')
    distance, _ = tree.query(pts)
    pts = pts[distance < 0.065]
    if len(pts) < 100:
        return dict(available=False, reason='insufficient_geometric_correspondence')
    normal = np.r_[-plane[:2], 1.0]
    normal /= np.linalg.norm(normal)
    axis = np.cross(normal, [0, 0, 1])
    angle = np.arctan2(np.linalg.norm(axis), normal[2])
    R = Rotation.from_rotvec(axis / max(np.linalg.norm(axis), 1e-12) * angle).as_matrix()
    origin = np.asarray(camera_origin, float)
    aligned = (pts - origin) @ R.T + origin
    translation = np.zeros(3)
    counts = []
    for iteration in range(20):
        transformed = aligned + translation
        distance, idx = tree.query(transformed)
        threshold = min(0.04, float(np.quantile(distance, 0.7)))
        keep = distance <= threshold
        if keep.sum() < 80:
            break
        residual = model[idx[keep]] - transformed[keep]
        delta = np.median(residual, axis=0)
        translation += np.clip(delta, -0.01, 0.01)
        counts.append(int(keep.sum()))
        if np.linalg.norm(delta) < 0.0001:
            break
    table_samples = world[valid & (np.abs(height) < 0.008)][::20]
    corrected = (table_samples - origin) @ R.T + origin + translation
    z = float(np.median(corrected[:, 2]))
    d, _ = tree.query(aligned + translation)
    return dict(available=bool(len(counts) and np.max(np.abs(translation)) < 0.06), plane_corrected=[0.0, 0.0, z], plane_original=plane.tolist(), rotation=R.tolist(), translation_m=translation.tolist(), points=len(pts), inliers=counts[-1] if counts else 0, median_robot_fit_mm=float(np.median(d) * 1000), table_scatter_mm=float(np.median(np.abs(corrected[:, 2] - z)) * 1000), limitation='nearest-arm-surface registration can be ambiguous; fit residual is not calibration accuracy')

def usable_registration(report):
    reasons = []
    if not report.get('available'):
        reasons.append(report.get('reason', 'registration_unavailable'))
    if report.get('median_robot_fit_mm', float('inf')) > 13.0:
        reasons.append('robot_fit_residual_above_screen')
    if report.get('table_scatter_mm', float('inf')) > 4.0:
        reasons.append('support_scatter_above_screen')
    return dict(usable=not reasons, reasons=reasons, uncertainty_m=0.008, clearance_m=0.002, scope='engineering screen frozen after 20 development layouts; not a worst-case accuracy bound')

def register_consensus(G, names, q, surface, base_R, base_T, camera_origin, dense=False):
    pooled = register_surface(G, names, q, surface, base_R, base_T, camera_origin, dense=dense)
    if not pooled.get('available'):
        return dict(available=False, reason='pooled_registration_unavailable', pooled=pooled)
    world, valid, height, hsv, plane = surface
    poses = G.poses(dict(zip(names, map(float, q))))
    clouds = {s: [] for s in ['R_arm', 'L_arm']}
    for index, name in enumerate(G.names):
        side = 'L_arm' if name.startswith('L_arm') else 'R_arm' if name in {'base_link_inertia', 'shoulder_link', 'upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link', 'r_arm_flange'} else None
        if side is None:
            continue
        T = poses[name]
        v = model_vertices(G, index, dense)
        v = (v @ T[:3, :3].T + T[:3, 3]) @ base_R.T + base_T
        z = v[:, 2] - v[:, :2] @ plane[:2] - plane[2]
        clouds[side].append(v[z > 0.1])
    R = np.asarray(pooled['rotation'])
    origin = np.asarray(camera_origin)
    pts = world[valid & (height > 0.1) & (hsv[:, :, 1] < 150)][::3]
    aligned = (pts - origin) @ R.T + origin
    table = world[valid & (abs(height) < 0.008)][::20]
    leveled = (table - origin) @ R.T + origin
    fits = []
    for side, pieces in clouds.items():
        model = np.concatenate(pieces) if pieces else np.zeros((0, 3))
        if len(model) < 100:
            continue
        tree = cKDTree(model)
        distance, _ = tree.query(pts)
        observed = aligned[distance < 0.065]
        if len(observed) < 200:
            continue
        translation = np.zeros(3)
        inliers = 0
        for _ in range(25):
            transformed = observed + translation
            distance, index = tree.query(transformed)
            keep = distance <= min(0.04, float(np.quantile(distance, 0.65)))
            if keep.sum() < 100:
                break
            delta = np.median(model[index[keep]] - transformed[keep], axis=0)
            translation += np.clip(delta, -0.01, 0.01)
            inliers = int(keep.sum())
            if np.linalg.norm(delta) < 0.0001:
                break
        dist, _ = tree.query(observed + translation)
        z = float(np.median(leveled[:, 2]) + translation[2])
        fits.append(dict(side=side, height_m=z, translation_m=translation.tolist(), inliers=inliers, median_fit_mm=float(np.median(dist) * 1000)))
    heights = [f['height_m'] for f in fits] + [pooled['plane_corrected'][2]]
    spread = float(np.ptp(heights))
    reasons = []
    if len(fits) < 2:
        reasons.append('both_rigid_arms_not_observed')
    if any((f['median_fit_mm'] > 13 or f['inliers'] < 100 for f in fits)):
        reasons.append('independent_robot_fit_insufficient')
    if pooled['median_robot_fit_mm'] > 13 or pooled['table_scatter_mm'] > 4:
        reasons.append('pooled_fit_or_plane_scatter_insufficient')
    if spread > 0.008:
        reasons.append('independent_calibration_disagreement')
    return dict(available=not reasons, reason='independent_arms_agree' if not reasons else 'calibration_abstain', reasons=reasons, plane_corrected=[0.0, 0.0, float(np.median(heights))], spread_m=spread, arm_fits=fits, pooled=pooled, uncertainty_m=0.008, clearance_m=0.002, scope='multiple fits test model consistency; still an empirical error screen, not a certified bound')

def choose_supported(primary, alternatives, plane, plane_age, radius, base_R, base_T, uncertainty=0.018):
    report = dict(changed=False, decision='retain_original_source', physical_feasibility='unknown', method_domain='unchanged', plane_age_ticks=plane_age, lower_height_tolerance_m=uncertainty, observations=[])
    if primary is None or plane is None or plane_age is None or (not 0 <= plane_age <= 10):
        report['reason'] = 'no_primary_or_current_registered_support'
        return (primary, report)

    def residual(d):
        c = base_R @ np.asarray(d['center']) + base_T
        return float(c[2] - np.dot(c[:2], plane[:2]) - plane[2] - radius)
    candidates = [primary] + [d for d in alternatives if d is not primary]
    for d in candidates:
        report['observations'].append(dict(source=d.get('source', 'unknown'), center_m=np.asarray(d['center']).tolist(), height_above_lower_bound_m=residual(d) + uncertainty))
    if residual(primary) >= -uncertainty:
        report.update(reason='current_source_not_below_registered_support', physical_feasibility='lower_support_bound_only')
        return (primary, report)
    good = [d for d in alternatives if residual(d) >= -uncertainty]
    chosen = max(good, key=lambda d: d.get('fill', 0)) if good else None
    report.update(changed=True, decision='replace_source' if chosen is not None else 'bounded_reobserve', reason='primary_sphere_center_below_registered_support_domain', physical_feasibility='primary_inconsistent_with_supported_sphere', method_domain='reject_primary_goal', selected_source=None if chosen is None else chosen.get('source'), selected_center_m=None if chosen is None else np.asarray(chosen['center']).tolist(), scope='18mm consists of8mm empirically checked registration,5mm radius/shape allowance,5mm contour allowance; engineering screen, not a certified bound; does not prove identity, grasp or support for airborne objects')
    return (chosen, report)
