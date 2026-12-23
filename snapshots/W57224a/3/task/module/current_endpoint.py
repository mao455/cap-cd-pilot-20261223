import copy
import time
import numpy as np
import trimesh
from scipy.optimize import least_squares
from mesh_arm_route import extent_vertices, drop_clear, phase_ticks, segment, synchronized_closure

def fit_endpoint(p, closed, grasp, center, deadline, opening, table_z):
    original = np.asarray(closed, float)
    fitted = original.copy()
    center = np.asarray(center, float)
    depth = grasp['grasp_quality']['depth_m']
    target_gap = 0.0002 - grasp.get('support_preload_m', 0.0)
    reports = []
    directions = []
    for finger in grasp['fingers']:
        if time.monotonic() >= deadline:
            return (None, dict(reason='current_endpoint_timeout'))
        link = f'right_finger{finger}_tip_link'
        index = p.routes.geometry.names.index(link)
        mesh = trimesh.Trimesh(*p.routes.geometry.meshes[index], process=False)
        ids = [p.layout.names.index(f'right_finger{finger}_joint{joint}') for joint in range(1, 5)]
        initial = original[ids]

        def surface(values):
            q = fitted.copy()
            q[ids] = values
            pose = p.robot.pose(dict(zip(p.layout.names, q)), link)
            near, distance, face = trimesh.proximity.closest_point(mesh, (pose[:3, :3].T @ (center - pose[:3, 3]))[None, :])
            point = pose[:3, :3] @ near[0] + pose[:3, 3]
            direction = (point - center) / np.linalg.norm(point - center)
            normal = pose[:3, :3] @ mesh.face_normals[face[0]]
            return (np.array([distance[0] - grasp['radius_m'], point[2] - center[2]]), float(normal @ -direction), direction)

        def residual(values):
            observed, _, _ = surface(values)
            return np.r_[observed - [target_gap, -depth], 0.0002 * (values - initial)]
        fit = least_squares(residual, initial, bounds=(np.maximum(p.layout.lower[ids] + 0.08, initial - 0.2), np.minimum(p.layout.upper[ids] - 0.08, initial + 0.2)), max_nfev=35, diff_step=0.001)
        vertices = extent_vertices(p.routes.geometry, index)
        start = np.asarray(opening)[ids]

        def swept_gap(values):
            heights = []
            for u in np.linspace(0.1, 1.0, 10):
                q = original.copy()
                q[ids] = start + u * (values - start)
                pose = p.robot.pose(dict(zip(p.layout.names, q)), link)
                heights.append((vertices @ pose[2, :3]).min() + pose[2, 3] - table_z)
            return np.asarray(heights)
        margin = 0.0043 if finger == 1 else 0.0035
        raw_gap = float(swept_gap(fit.x).min())
        if raw_gap < margin:

            def guarded(values):
                return np.r_[residual(values), 5.0 * np.minimum(0.0, swept_gap(values) - margin)]
            fit = least_squares(guarded, fit.x, bounds=(np.maximum(p.layout.lower[ids] + 0.08, initial - 0.2), np.minimum(p.layout.upper[ids] - 0.08, initial + 0.2)), max_nfev=30, diff_step=0.001)
        original_lateral = None
        for retry in (False, True):
            if finger in (1, 2):
                palm = p.robot.pose(dict(zip(p.layout.names, original)))

                def support_residual(values):
                    observed, _, direction = surface(values)
                    lateral = float(palm[:3, 1] @ direction) * (grasp['radius_m'] + observed[0])
                    edge = min(0.0, lateral - 0.008) if finger == 1 else min(0.0, lateral - 0.005) if retry else 0.0
                    return np.r_[2.0 * (observed[0] - target_gap), observed[1] + depth, 1.4 * edge, 5.0 * np.minimum(0.0, swept_gap(values) - margin), 0.001 * (values - initial)]
                limits = (np.maximum(p.layout.lower[ids] + 0.08, initial - 0.35), np.minimum(p.layout.upper[ids] - 0.08, initial + 0.35))
                offsets = ([0.06, 0.0, -0.05, -0.05], [0.0, 0.03, -0.09, 0.09], [0.12, 0.08, 0.06, -0.08], [-0.08, 0.08, 0.12, 0.08])
                if finger == 2:
                    offsets = ([0.0, -0.12, 0.15, -0.13], [0.05, 0.1, -0.2, 0.16], [0.0, -0.1, -0.18, 0.3])
                for offset in offsets:
                    test = least_squares(support_residual, np.clip(initial + offset, *limits), bounds=limits, max_nfev=32, diff_step=0.001, gtol=1e-09)
                    if np.linalg.norm(support_residual(test.x)) < np.linalg.norm(support_residual(fit.x)) and surface(test.x)[1] >= 0.5:
                        fit = test
            others = {}
            for suffix in ('link3', 'link4'):
                name = f'right_finger{finger}_{suffix}'
                j = p.routes.geometry.names.index(name)
                others[name] = trimesh.Trimesh(*p.routes.geometry.meshes[j], process=False)

            def chain_gaps(values):
                q = fitted.copy()
                q[ids] = values
                named = dict(zip(p.layout.names, q))
                result = []
                for name, shape in others.items():
                    pose = p.robot.pose(named, name)
                    local = pose[:3, :3].T @ (center - pose[:3, 3])
                    _, distances, _ = trimesh.proximity.closest_point(shape, local[None, :])
                    result.append(distances[0] - grasp['radius_m'])
                return np.asarray(result)
            prior_gaps = chain_gaps(fit.x)
            if min(prior_gaps) < target_gap - 0.001:
                seed = fit.x.copy()

                def combined(values):
                    obs, _, direction = surface(values)
                    extra = []
                    if retry:
                        side = float(palm[:3, 1] @ direction) * (grasp['radius_m'] + obs[0])
                        extra = [1.4 * min(0.0, side - 0.005)]
                    return np.r_[2.0 * (obs[0] - target_gap), obs[1] + depth, extra, 1.5 * np.minimum(0.0, chain_gaps(values) - target_gap), 5.0 * np.minimum(0.0, swept_gap(values) - margin), 0.001 * (values - seed)]
                fit = least_squares(combined, seed, bounds=(np.maximum(p.layout.lower[ids] + 0.08, initial - 0.35), np.minimum(p.layout.upper[ids] - 0.08, initial + 0.35)), max_nfev=40, diff_step=0.0001, gtol=1e-09)
                if finger == 2 or (finger == 3 and surface(fit.x)[1] < 0.5):
                    low = np.maximum(p.layout.lower[ids] + 0.08, initial - 0.35)
                    high = np.minimum(p.layout.upper[ids] - 0.08, initial + 0.35)
                    starts = offsets if finger == 2 else ([0.1, -0.1, -0.17, 0.1], [-0.14, 0.12, 0.2, 0.1], [0.0, 0.05, 0.1, -0.2])
                    for shift in starts:
                        alt = least_squares(combined, np.clip(initial + shift, low, high), bounds=(low, high), max_nfev=40, diff_step=0.0001, gtol=1e-09)
                        if surface(alt.x)[1] >= 0.5 and (surface(fit.x)[1] < 0.5 or np.linalg.norm(combined(alt.x)) < np.linalg.norm(combined(fit.x))):
                            fit = alt
            if finger != 2 or retry:
                break
            observed, _, direction = surface(fit.x)
            original_lateral = float(palm[:3, 1] @ direction) * (grasp['radius_m'] + observed[0])
            if original_lateral >= 0.0035 or grasp.get('fingers') != [1, 2, 3]:
                break
        if not np.isfinite(fit.x).all():
            return (None, dict(reason='current_endpoint_nonfinite'))
        before, _, _ = surface(initial)
        after, alignment, direction = surface(fit.x)
        reports.append(dict(finger=finger, lateral_retry=retry, initial_lateral_m=original_lateral, original_gap_height_m=before.tolist(), chain_before_m=prior_gaps.tolist(), chain_after_m=chain_gaps(fit.x).tolist(), initial_sweep_m=raw_gap, fitted_sweep_m=float(swept_gap(fit.x).min()), fitted_gap_height_m=after.tolist(), normal_alignment=alignment, palm_lateral_m=float(p.robot.pose(dict(zip(p.layout.names, original)))[:3, 1] @ direction) * (grasp['radius_m'] + after[0]), joint_change_rad=(fit.x - initial).tolist(), nfev=fit.nfev))
        if abs(after[0] - target_gap) > 0.002 or after[1] >= 0.0 or alignment < 0.5:
            return (None, dict(reason='current_endpoint_surface_fit_rejected', fingers=reports))
        directions.append(direction[:2] / max(1e-09, np.linalg.norm(direction[:2])))
        fitted[ids] = fit.x
    opposition = max((min((float(a @ b) for j, b in enumerate(directions) if i != j)) for i, a in enumerate(directions)))
    if opposition >= -0.5:
        return (None, dict(reason='current_endpoint_opposition_rejected', opposition=opposition, fingers=reports))
    return (fitted, dict(fingers=reports, maximum_joint_change_rad=float(np.max(abs(fitted - original))), opposition=opposition, target_gap_m=target_gap, target_depth_m=depth, scope='Current visual center and public nominal surfaces; no force or physical-support certificate'))

def check_remaining(p, route, index, opening, deadline):
    from loaded_visibility import BoxViews
    from path_progress import loaded_profile
    box = np.asarray(p.B, float)
    planning_box = box + [0.0, 0.0, route.get('planning_box_height_reserve_m', 0.01)]
    loaded_box = box + [0.0, 0.0, route.get('loaded_box_height_reserve_m', planning_box[2] - box[2])]
    grasp = route['grasp']
    local = np.asarray(grasp['center_local_m'])
    gravity = np.asarray(route['orientation']).T @ [0.0, 0.0, 1.0]
    views = BoxViews(p.routes.geometry, p.layout, box)
    previous = np.asarray(opening, float)
    reports = []
    for stage in route['waypoints'][index:]:
        name = stage['name']
        if name in ('transport_raise', 'transport', 'release', 'withdraw'):
            planning_box = loaded_box
        weak_age = longest = 0
        minimum_visible = 5
        minimum_load_gap = float('inf')
        maximum_tilt = 0.0
        paths = []
        for node in stage.get('cartesian_nodes') or [stage['q']]:
            if time.monotonic() >= deadline:
                return (False, dict(reason='current_endpoint_timeout'))
            target = np.asarray(node, float)
            valid, path = segment(p.routes.geometry, p.layout, previous, target, route['table_z_m'], planning_box)
            paths.append(path)
            if not valid:
                return (False, dict(reason='current_endpoint_remaining_path_rejected', stage=name, paths=paths))
            if name in ('transport_raise', 'transport'):
                ticks = phase_ticks(previous, target, p.layout, 'transport', route.get('loaded_phase_arm_step', route.get('transport_arm_step', 0.04)))
                fractions = loaded_profile(ticks, transport=True) if 'loaded_phase_arm_step' in route else np.linspace(0.0, 1.0, ticks + 1)
                for fraction in fractions:
                    if time.monotonic() >= deadline:
                        return (False, dict(reason='current_endpoint_timeout'))
                    q = previous + fraction * (target - previous)
                    visible = views(q)[1]
                    minimum_visible = min(minimum_visible, visible)
                    weak_age = weak_age + 1 if visible < 4 else 0
                    longest = max(longest, weak_age)
                    pose = p.robot.pose(dict(zip(p.layout.names, q)))
                    carried = pose[:3, :3] @ local + pose[:3, 3]
                    tilt = float(np.arccos(np.clip(pose[:3, :3].T @ [0.0, 0.0, 1.0] @ gravity, -1.0, 1.0)))
                    maximum_tilt = max(maximum_tilt, tilt)
                    radius = grasp['radius_m'] + 0.003
                    gap = carried[2] - radius - route['table_z_m']
                    if np.all(abs(carried[:2] - box[:2]) <= np.array([0.2, 0.16]) + radius):
                        gap = min(gap, carried[2] - radius - planning_box[2] - 0.02)
                    minimum_load_gap = min(minimum_load_gap, float(gap))
                    if longest > 5 or tilt > 0.175 or carried[2] < route['center'][2] + 0.04 or (gap < 0.0):
                        return (False, dict(reason='current_endpoint_loaded_path_rejected', stage=name, visible=visible, weak_ticks=longest, tilt_rad=tilt, load_gap_m=float(gap)))
            if name == 'release':
                pose = p.robot.pose(dict(zip(p.layout.names, target)))
                center = pose[:3, :3] @ local + pose[:3, 3]
                if np.linalg.norm(center[:2] - box[:2]) >= 0.07 or center[2] <= box[2] + grasp['radius_m']:
                    return (False, dict(reason='current_endpoint_release_outside_box'))
                valid, drop = drop_clear(p.routes.geometry, p.layout, target, center, box, grasp['radius_m'])
                if not valid:
                    return (False, dict(reason='current_endpoint_drop_rejected', path=drop))
                paths.append(dict(drop=drop))
            previous = target
        reports.append(dict(stage=name, paths=paths, minimum_visible_samples=minimum_visible, longest_weak_ticks=longest, maximum_gravity_tilt_rad=maximum_tilt, minimum_load_gap_m=None if not np.isfinite(minimum_load_gap) else minimum_load_gap))
    if time.monotonic() >= deadline:
        return (False, dict(reason='current_endpoint_timeout'))
    return (True, dict(stages=reports))

def prepare_endpoint_route(p, route, index, opening, center):
    began = time.monotonic()
    deadline = began + 8.0
    revised = copy.deepcopy(route)
    grasp = revised['grasp']
    original = np.asarray(revised['waypoints'][index]['q'])
    closed, fit = fit_endpoint(p, original, grasp, center, deadline, opening, revised['table_z_m'])
    if closed is None:
        return (None, fit)
    if grasp.get('pad_support') == 'joint':
        from balanced_support import balance
        closed, summary = balance(p, closed, grasp, np.asarray(center), opening, revised['table_z_m'], deadline)
        fit['support_solver'] = summary
    hand = [p.layout.names.index(name) for name in p.layout.groups['right_hand']]
    palm = p.robot.pose(dict(zip(p.layout.names, closed)))
    grasp['center_local_m'] = (palm[:3, :3].T @ (np.asarray(center) - palm[:3, 3])).tolist()
    grasp['closed_hand'] = {name: float(closed[p.layout.names.index(name)]) for name in grasp['closed_hand']}
    for stage in revised['waypoints'][index:]:
        if stage['name'] not in ('close', 'trial_lift', 'transport_raise', 'transport'):
            continue
        for key in ('q', 'cartesian_nodes'):
            if key not in stage:
                continue
            values = np.asarray(stage[key], float)
            values[..., hand] = closed[hand]
            stage[key] = values.tolist()
    nodes, timing = synchronized_closure(p.robot, p.routes.geometry, p.layout, opening, closed, grasp, center=center, absolute_gaps=True)
    revised['waypoints'][index]['cartesian_nodes'] = [node.tolist() for node in nodes]
    if grasp.get('closure_mode') == 'current_chain_endpoint':
        revised['waypoints'][index]['chain_timing'] = True
    valid, checks = check_remaining(p, revised, index, opening, deadline)
    if not valid:
        return (None, dict(checks, endpoint_fit=fit))
    return (revised, dict(endpoint_fit=fit, timing=timing, remaining_checks=checks, original_closed_endpoint_identical=bool(np.array_equal(closed, original)), elapsed_s=time.monotonic() - began, scope='One fit before finger motion; original clocks, convergence and load guards remain required'))
