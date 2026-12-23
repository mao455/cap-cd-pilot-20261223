import time
import copy, itertools
import numpy as np
import fcl
import trimesh
from scipy.optimize import least_squares
from scipy.spatial import ConvexHull, QhullError
from scipy.spatial.transform import Rotation
from table_domain import support_gap
from joint_equivalents import equivalent_targets, minimum_ticks
from path_progress import loaded_profile
APPROACH_ARM_STEP = 0.015
TRIAL_ARM_STEP = 0.014
ENDPOINT_MODES = ('current_surface_endpoint', 'current_chain_endpoint')
CURRENT_CLOSURES = ('current_surface_sync', *ENDPOINT_MODES)
SYNC_CLOSURES = ('surface_sync', *CURRENT_CLOSURES)

def close_step(stage, node):
    if stage.get('chain_timing') and node == len(stage['cartesian_nodes']) - 1:
        return 0.045
    return 0.08

def close_ticks(start, goal, layout, stage, node):
    ticks = minimum_ticks(start, goal, layout)
    step = close_step(stage, node)
    if step < 0.08:
        hand = [layout.names.index(name) for name in layout.groups['right_hand']]
        ticks = max(ticks, int(np.ceil(np.max(abs(np.subtract(goal, start)[hand])) / step)))
    return ticks

def phase_ticks(a, b, layout, name, transport_arm_step=0.04):
    if name in ('trial_lift', 'approach'):
        step = TRIAL_ARM_STEP if name == 'trial_lift' else APPROACH_ARM_STEP
        return len(loaded_profile(phase_ticks(a, b, layout, 'transport', step))) - 1
    ticks = minimum_ticks(a, b, layout)
    if name == 'transport':
        arms = [layout.names.index(joint) for group in ('right_arm', 'left_arm') for joint in layout.groups[group]]
        ticks = max(ticks, int(np.ceil(np.max(abs(np.asarray(b)[arms] - np.asarray(a)[arms])) / transport_arm_step)))
    return ticks

def solutions(robot, layout, q, xyz, R):
    arm = layout.groups['right_arm']
    indices = [layout.names.index(n) for n in arm]
    seed = q[indices].copy()
    lo = layout.lower[indices] + 0.08
    hi = layout.upper[indices] - 0.08
    seeds = [seed.copy()]
    for sign in [-1, 1]:
        candidate = seed.copy()
        candidate[3] += sign * np.pi
        candidate[4] *= -1
        candidate[5] += sign * np.pi
        seeds.append(candidate)
    for elbow in [-1, 1]:
        for wrist in [-1, 1]:
            candidate = seed.copy()
            candidate[1] += elbow * 0.9
            candidate[2] *= -1
            candidate[3] += wrist * 1.6
            candidate[4] *= -1
            seeds.append(candidate)
    for wrist in (-1, 1):
        candidate = seed.copy()
        candidate[0] -= np.pi
        candidate[1] -= np.pi / 2
        candidate[2] = -max(0.8, abs(candidate[2]))
        candidate[3] -= np.pi / 2
        candidate[4] += wrist * np.pi / 2
        seeds.append(candidate)

    def residual(x):
        named = dict(zip(layout.names, map(float, q)))
        named.update(zip(arm, x))
        P = robot.pose(named)
        return np.r_[P[:3, 3] - xyz, 0.12 * Rotation.from_matrix(R.T @ P[:3, :3]).as_rotvec(), 0.0001 * (x - seed)]
    found = []
    reports = []
    for index, initial in enumerate(seeds):
        fit = least_squares(residual, np.clip(initial, lo + 1e-07, hi - 1e-07), bounds=(lo, hi), max_nfev=80)
        error = residual(fit.x)
        report = dict(seed=index, nfev=int(fit.nfev), position_error_m=float(np.linalg.norm(error[:3])), orientation_error_rad=float(np.linalg.norm(error[3:6]) / 0.12), solver_status=int(fit.status))
        reports.append(report)
        if not np.isfinite(fit.x).all() or not np.isfinite(error).all() or report['position_error_m'] > 0.004 or (report['orientation_error_rad'] > 0.05):
            continue
        target = q.copy()
        target[indices] = fit.x
        for variant, offsets in equivalent_targets(target, q, layout):
            if not any((np.max(abs(variant - v[0])) < 0.001 for v in found)):
                found.append((variant, dict(report, equivalent_offsets_rad=offsets)))
    found.sort(key=lambda v: float(np.max(abs(v[0][indices] - seed))))
    return (found, reports)

def extent_vertices(geometry, index):
    if not hasattr(geometry, '_extent_vertices'):
        geometry._extent_vertices = {}
    if index not in geometry._extent_vertices:
        vertices = geometry.meshes[index][0]
        try:
            reduced = vertices[ConvexHull(vertices).vertices]
        except QhullError:
            reduced = vertices
        geometry._extent_vertices[index] = reduced
    return geometry._extent_vertices[index]

def clear(geometry, layout, q, table_z, box, table_margin=0.003, box_extent=None, both=False):
    named = dict(zip(layout.names, map(float, q)))
    bad = geometry.check(named)['intersections']
    if bad:
        return (False, dict(reason='self_intersection', pairs=bad))
    poses = geometry.poses(named)
    table = float('inf')
    box_gap = float('inf')
    for i, name in enumerate(geometry.names):
        moving = name.startswith(('right_finger', 'right_palm')) or name in ['upper_arm_link', 'forearm_link', 'wrist_1_link', 'wrist_2_link', 'wrist_3_link']
        if both:
            moving = moving or name.startswith(('left_finger', 'left_palm', 'L_arm_upper_arm', 'L_arm_forearm', 'L_arm_wrist', 'l_hand_flange', 'l_arm_flange', 'r_hand_flange', 'r_arm_flange'))
        if not moving:
            continue
        T = poses[name]
        v = extent_vertices(geometry, i) @ T[:3, :3].T + T[:3, 3]
        lower_bound = float(v[:, 2].min() - max(table_z, 0.0))
        minimum = lower_bound if lower_bound >= table_margin else support_gap(geometry.meshes[i][0] @ T[:3, :3].T + T[:3, 3], geometry.meshes[i][1], table_z)
        table = min(table, minimum)
        if minimum < table_margin:
            return (False, dict(reason='moving_body_support_plane' if both else 'moving_right_body_support_plane', link=name, table_gap_m=minimum))
        if box is not None:
            lo = v.min(0)
            hi = v.max(0)
            half = np.array([0.2, 0.16]) if box_extent is None else np.maximum(box_extent, [0.2, 0.16])
            overlap = np.all(hi[:2] > box[:2] - half) & np.all(lo[:2] < box[:2] + half)
            gap = float(lo[2] - box[2] - 0.02)
            if overlap:
                box_gap = min(box_gap, gap)
                if gap < 0:
                    return (False, dict(reason='conservative_box_envelope', link=name, vertical_gap_m=gap))
    return (True, dict(reason='sampled_nominal_clear', table_gap_m=table, box_vertical_gap_m=None if not np.isfinite(box_gap) else box_gap))

def box_visibility(geometry, layout, measured, box):
    from stereo_surface import ORIGIN
    from vision import base
    origins = np.array([base(origin) for origin in (np.array([0.0, 0.0, 1.8]), ORIGIN, ORIGIN + [0.12, 0, 0])])
    targets = np.asarray(box) + np.array([[0, 0, 0], [0.1, 0.1, 0], [0.1, -0.1, 0], [-0.1, 0.1, 0], [-0.1, -0.1, 0]])
    poses = geometry.poses(dict(zip(layout.names, map(float, measured))))
    if not geometry.names:
        return [5, 5]
    transforms = np.array([poses[name] for name in geometry.names])
    rotations = transforms[:, :3, :3]
    translations = transforms[:, :3, 3]
    starts = np.einsum('nji,knj->kni', rotations, origins[:, None, :] - translations)
    ends = np.einsum('nji,knj->kni', rotations, targets[:, None, :] - translations)
    directions = ends[None, :, :, :] - starts[:, None, :, :]
    parallel = abs(directions) < 1e-12
    divisor = np.where(parallel, 1.0, directions)
    lower = np.asarray(geometry.bounds)[:, 0] - 0.005
    upper = np.asarray(geometry.bounds)[:, 1] + 0.005
    first = (lower - starts[:, None, :, :]) / divisor
    last = (upper - starts[:, None, :, :]) / divisor
    near = np.where(parallel, -np.inf, np.minimum(first, last)).max(axis=-1)
    far = np.where(parallel, np.inf, np.maximum(first, last)).min(axis=-1)
    outside = (parallel & ((starts[:, None, :, :] < lower) | (starts[:, None, :, :] > upper))).any(axis=-1)
    blocked = ~outside & (near <= far) & (near < 0.98) & (far > 0.02)
    visible = ~blocked.any(axis=-1)
    return [int(visible[0].sum()), int((visible[1] & visible[2]).sum())]

def segment(geometry, layout, a, b, table_z, box, avoid_center=None, avoid_radius=0.0, box_extent=None, both=False):
    count = max(3, int(np.ceil(np.max(abs(b - a)) / 0.025)) + 1)
    minimum = float('inf')
    for u in np.linspace(0, 1, count):
        good, report = clear(geometry, layout, a + u * (b - a), table_z, box, box_extent=box_extent, **dict(both=True) if both else {})
        if not good:
            return (False, dict(report, fraction=float(u), samples=count))
        if avoid_center is not None:
            ball = fcl.CollisionObject(fcl.Sphere(avoid_radius), fcl.Transform(np.eye(3), np.asarray(avoid_center, float)))
            poses = geometry.poses(dict(zip(layout.names, map(float, a + u * (b - a)))))
            for i, name in enumerate(geometry.names):
                P = poses[name]
                obj = fcl.CollisionObject(geometry.models[i], fcl.Transform(P[:3, :3], P[:3, 3]))
                result = fcl.CollisionResult()
                fcl.collide(ball, obj, fcl.CollisionRequest(), result)
                if result.is_collision:
                    return (False, dict(reason='coarse_target_clearance', link=name, fraction=float(u), radius_m=avoid_radius, samples=count))
        minimum = min(minimum, report['table_gap_m'])
    return (True, dict(samples=count, minimum_table_gap_m=minimum))

def drop_clear(geometry, layout, q, center, box, radius):
    poses = geometry.poses(dict(zip(layout.names, map(float, q))))
    obstacles = []
    for i, name in enumerate(geometry.names):
        P = poses[name]
        obstacles.append((name, fcl.CollisionObject(geometry.models[i], fcl.Transform(P[:3, :3], P[:3, 3]))))
    end = np.r_[center[:2], box[2] - 0.02]
    count = max(3, int(np.ceil(np.linalg.norm(end - center) / 0.003)) + 1)
    for u in np.linspace(0, 1, count):
        ball = fcl.CollisionObject(fcl.Sphere(radius + 0.002), fcl.Transform(np.eye(3), center + u * (end - center)))
        for name, obj in obstacles:
            result = fcl.CollisionResult()
            fcl.collide(ball, obj, fcl.CollisionRequest(), result)
            if result.is_collision:
                return (False, dict(link=name, fraction=float(u), samples=count))
    return (True, dict(samples=count))

def fit_local(robot, layout, seed, template, position, orientation, side='right'):
    arm = [layout.names.index(n) for n in layout.groups[side + '_arm']]
    q = np.array(template, float)
    initial = np.asarray(seed)[arm]
    lo = layout.lower[arm] + 0.08
    hi = layout.upper[arm] - 0.08

    def residual(x):
        q[arm] = x
        named = dict(zip(layout.names, q))
        P = robot.pose(named) if side == 'right' else robot.pose(named, 'left_palm_link')
        return np.r_[P[:3, 3] - position, 0.12 * Rotation.from_matrix(orientation.T @ P[:3, :3]).as_rotvec(), 0.0001 * (x - initial)]
    result = least_squares(residual, np.clip(initial, lo + 1e-07, hi - 1e-07), bounds=(lo, hi), max_nfev=50)
    error = residual(result.x)
    q[arm] = result.x
    if not np.isfinite(result.x).all() or not np.isfinite(error).all() or np.linalg.norm(error[:3]) > 0.0015 or (np.linalg.norm(error[3:6]) / 0.12 > 0.015):
        return (None, dict(reason='finite_local_IK_missed', position_error_m=float(np.linalg.norm(error[:3])), orientation_error_rad=float(np.linalg.norm(error[3:6]) / 0.12)))
    return (q.copy(), dict(position_error_m=float(np.linalg.norm(error[:3])), orientation_error_rad=float(np.linalg.norm(error[3:6]) / 0.12), nfev=int(result.nfev)))

def observation_path(geometry, layout, start, nodes, box, final_stage=None):
    previous = np.asarray(start)
    occluded = 0.0
    longest = 0.0
    minimum_visible = 5
    for index, endpoint in enumerate(nodes):
        endpoint = np.asarray(endpoint)
        ticks = phase_ticks(previous, endpoint, layout, final_stage) if index == len(nodes) - 1 and final_stage else minimum_ticks(previous, endpoint, layout)
        samples = max(2, min(41, ticks + 1))
        interval = ticks / (samples - 1)
        fractions = np.linspace(0, 1, samples)
        if index == len(nodes) - 1 and final_stage == 'approach':
            profile = loaded_profile(phase_ticks(previous, endpoint, layout, 'transport', APPROACH_ARM_STEP))
            fractions = np.interp(fractions * ticks, np.arange(ticks + 1), profile)
        for fraction in fractions:
            visible = box_visibility(geometry, layout, previous + fraction * (endpoint - previous), box)[1]
            minimum_visible = min(minimum_visible, visible)
            occluded = occluded + interval if visible < 4 else 0.0
            longest = max(longest, occluded)
        previous = endpoint
    return dict(occluded_motion_ticks=longest, minimum_visible_samples=minimum_visible, scope='nominal simultaneous stereo rays at commanded phase rates; overhead alone cannot establish a stereo container observation; current RGB and safety guards remain required')

def open_arm_path(geometry, layout, start, end):
    start = np.asarray(start, float)
    delta = np.asarray(end, float) - start
    if not np.isfinite(delta).all():
        return (False, dict(reason='invalid_open_arm_motion'))
    if not np.any(delta):
        return (True, {})
    from collision import group
    changes = dict(zip(layout.names, abs(delta)))
    chain = {child: (parent, name, kind, np.linalg.norm(transform[:3, 3]), np.linalg.norm(axis)) for parent, child, name, kind, transform, axis in geometry.joints}
    speeds = np.zeros(len(geometry.names))
    for index, link in enumerate(geometry.names):
        reach = np.linalg.norm(np.max(abs(geometry.bounds[index]), axis=0))
        while link in chain:
            link, name, kind, length, scale = chain[link]
            if kind in ('revolute', 'continuous'):
                speeds[index] += changes[name] * scale * reach
            elif kind != 'fixed':
                return (False, dict(reason='unsupported_approach_joint', joint=name))
            reach += length
    left = np.array([group(name).startswith('left') for name in geometry.names])
    i, j = geometry.pairs.T
    cross = (left[i] != left[j]) & (speeds[i] + speeds[j] > 0.0)
    pending = [(0.0, 1.0, i[cross], j[cross], 0)]
    intervals = 0
    while pending:
        intervals += 1
        if intervals > 512:
            return (False, dict(reason='open_arm_interval_budget'))
        low, high, i, j, level = pending.pop()
        mid = (low + high) * 0.5
        poses = geometry.poses(dict(zip(layout.names, start + mid * delta)))
        transforms = np.array([poses[name] for name in geometry.names])
        R, t = (transforms[:, :3, :3], transforms[:, :3, 3])
        center = np.einsum('nij,nj->ni', R, geometry.centers) + t
        half = np.einsum('nij,nj->ni', abs(R), geometry.half)
        gap = np.linalg.norm(np.maximum(abs(center[i] - center[j]) - half[i] - half[j], 0.0), axis=1)
        bound = 0.5 * (high - low) * (speeds[i] + speeds[j]) + 1e-07
        near = np.flatnonzero(gap <= bound)
        if not len(near):
            continue
        if max(bound[near]) <= 0.035 or level >= 19:
            objects = {}
            unresolved = []
            for k in near:
                a, b = (i[k], j[k])
                for link in (a, b):
                    if link not in objects:
                        objects[link] = fcl.CollisionObject(geometry.models[link], fcl.Transform(R[link], t[link]))
                distance = fcl.distance(objects[a], objects[b], fcl.DistanceRequest(), fcl.DistanceResult())
                if np.isfinite(distance) and distance > bound[k]:
                    continue
                if not np.isfinite(distance) or distance <= 0.0 or level >= 19:
                    return (False, dict(reason='open_arm_separation_unconfirmed', fraction=mid, pair=[geometry.names[a], geometry.names[b]], gap_m=float(distance) if np.isfinite(distance) else None, motion_bound_m=float(bound[k])))
                unresolved.append(k)
            if not unresolved:
                continue
            near = unresolved
        pending.extend(((u, v, i[near], j[near], level + 1) for u, v in ((low, mid), (mid, high))))
    return (True, {})

def connect(geometry, layout, a, b, table, box, deadline, observe=False):
    arm = [layout.names.index(n) for n in layout.groups['right_arm']]

    def checked_edge(a, b):
        ok, report = segment(geometry, layout, a, b, table, box)
        if not ok:
            return (False, report)
        safe, witness = open_arm_path(geometry, layout, a, b)
        return (True, report) if safe else (False, witness)
    if observe:
        baseline = observation_path(geometry, layout, a, [b], box)
        best_score = (int(np.ceil(baseline['occluded_motion_ticks'])), -baseline['minimum_visible_samples'], minimum_ticks(a, b, layout))
        best = None
        tested = 0
        groups = [*itertools.combinations(arm, 2), *((index,) for index in arm)]
        for indices in groups:
            for fraction in (0.5, 0.25, 0.75):
                for offsets in itertools.product((-0.8, 0.8, -1.2, 1.2, -0.4, 0.4), repeat=len(indices)):
                    if time.monotonic() > deadline:
                        break
                    tested += 1
                    middle = a + fraction * (b - a)
                    middle[list(indices)] += offsets
                    if np.any(middle[arm] < layout.lower[arm] + 0.08) or np.any(middle[arm] > layout.upper[arm] - 0.08):
                        continue
                    ticks = minimum_ticks(a, middle, layout) + minimum_ticks(middle, b, layout) + 4
                    if ticks + 8 > 100:
                        continue
                    good, _ = clear(geometry, layout, middle, table, box)
                    if not good:
                        continue
                    prediction = observation_path(geometry, layout, a, [middle, b], box)
                    score = (int(np.ceil(prediction['occluded_motion_ticks'])), -prediction['minimum_visible_samples'], ticks)
                    if score >= best_score:
                        continue
                    first, first_report = checked_edge(a, middle)
                    if not first:
                        continue
                    second, second_report = checked_edge(middle, b)
                    if not second:
                        continue
                    best_score = score
                    best = ([middle.tolist(), b.tolist()], dict(reason='checked_observation_connection', minimum_policy_ticks=ticks, phase_limit_ticks=100, paths=[first_report, second_report], baseline=baseline, observation_prediction=prediction))
                if time.monotonic() > deadline or best_score[0] <= 5:
                    break
            if time.monotonic() > deadline or best_score[0] <= 5:
                break
        if best is not None:
            best[1]['tested_connections'] = tested
            return best
        return (None, dict(reason='finite_observation_connection_search_missed', baseline=baseline, tested_connections=tested))
    for fraction in (0.5, 0.25, 0.75):
        for magnitude in (0.2, 0.4, 0.6, 0.8):
            for index in arm:
                for sign in (-1, 1):
                    if time.monotonic() > deadline:
                        return (None, dict(reason='finite_connection_budget_exhausted'))
                    middle = a + fraction * (b - a)
                    middle[index] += sign * magnitude
                    if np.any(middle[arm] < layout.lower[arm] + 0.08) or np.any(middle[arm] > layout.upper[arm] - 0.08):
                        continue
                    ticks = minimum_ticks(a, middle, layout) + minimum_ticks(middle, b, layout) + 4
                    if ticks + 8 > 100:
                        continue
                    good, _ = clear(geometry, layout, middle, table, box)
                    if not good:
                        continue
                    first, fr = checked_edge(a, middle)
                    if not first:
                        continue
                    second, sr = checked_edge(middle, b)
                    if second:
                        return ([middle.tolist(), b.tolist()], dict(reason='checked_two_edge_connection', minimum_policy_ticks=ticks, phase_limit_ticks=100, paths=[fr, sr]))
    return (None, dict(reason='finite_connection_search_missed'))

def finger_clearance(geometry, layout, q, center, radius, finger):
    indices = [i for i, name in enumerate(geometry.names) if name.startswith(f'right_finger{finger}_')]
    if not indices:
        return False
    poses = geometry.poses(dict(zip(layout.names, map(float, q))))
    ball = fcl.CollisionObject(fcl.Sphere(radius), fcl.Transform(np.eye(3), np.asarray(center, float)))
    for index in indices:
        pose = poses[geometry.names[index]]
        body = fcl.CollisionObject(geometry.models[index], fcl.Transform(pose[:3, :3], pose[:3, 3]))
        result = fcl.CollisionResult()
        fcl.collide(ball, body, fcl.CollisionRequest(), result)
        if result.is_collision:
            return False
    return True

def support_shapes(robot, geometry, layout, grasp):
    seed = layout.initial_target.astype(float).copy()
    for name, value in grasp['closed_hand'].items():
        seed[layout.names.index(name)] = value
    palm = robot.pose(dict(zip(layout.names, seed)))
    R = np.asarray(grasp['orientation'])
    local = np.asarray(grasp['center_local_m'])
    radius = grasp['radius_m']
    preload = float(grasp.get('support_preload_m', 0.0))
    target_gap = 0.0002 - preload
    fingers = grasp.get('fingers', [1, 2])
    meshes = {}
    for finger in fingers:
        link = f'right_finger{finger}_tip_link'
        index = geometry.names.index(link)
        meshes[finger] = (link, trimesh.Trimesh(*geometry.meshes[index], process=False))

    def surfaces(q, center):
        rows = []
        named = dict(zip(layout.names, q))
        for finger, (link, mesh) in meshes.items():
            pose = robot.pose(named, link)
            point, distance, face = trimesh.proximity.closest_point(mesh, (pose[:3, :3].T @ (center - pose[:3, 3]))[None, :])
            point = pose[:3, :3] @ point[0] + pose[:3, 3]
            direction = R @ palm[:3, :3].T @ (point - center)
            normal = R @ palm[:3, :3].T @ pose[:3, :3] @ mesh.face_normals[face[0]]
            rows.append(dict(finger=finger, gap_m=float(distance[0] - radius), height_m=float(direction[2]), direction=direction / np.linalg.norm(direction), normal=normal))
        return rows
    candidates = []
    fractions = (grasp['support_depth_fraction'],) if 'support_depth_fraction' in grasp else (0.0, 0.2, 0.3, 0.4)
    for fraction in fractions:
        depth = radius * fraction
        target_local = local + R.T @ np.array([0.0, 0.0, depth])
        center = palm[:3, :3] @ target_local + palm[:3, 3]
        closed = seed.copy()
        for finger in fingers:
            ids = [layout.names.index(f'right_finger{finger}_joint{joint}') for joint in range(1, 5)]
            initial = seed[ids].copy()

            def residual(values):
                q = closed.copy()
                q[ids] = values
                item = next((row for row in surfaces(q, center) if row['finger'] == finger))
                return np.r_[item['gap_m'] - target_gap, item['height_m'] + depth, 0.0002 * (values - initial)]
            fit = least_squares(residual, initial, bounds=(np.maximum(layout.lower[ids] + 0.08, initial - 0.35), np.minimum(layout.upper[ids] - 0.08, initial + 0.35)), max_nfev=35, diff_step=0.001)
            if np.isfinite(fit.x).all():
                closed[ids] = fit.x
        nominal = surfaces(closed, center)
        if any((abs(row['gap_m'] - target_gap) > 0.002 or row['normal'] @ -row['direction'] < 0.5 for row in nominal)):
            continue
        worst_height = -float('inf')
        worst_gap = 0.0
        opposition = []
        simultaneous = 0
        samples = 0
        errors = list(itertools.product((-0.03, 0.0, 0.03), repeat=len(fingers)))
        if 1 in fingers:
            errors.append(tuple((-0.06 if finger == 1 else 0.0 for finger in fingers)))
        for offset in [np.zeros(3), *[np.array(value) * 0.005 for value in itertools.product((-1, 1), repeat=3)]]:
            for pattern in errors:
                trial = closed.copy()
                for finger, error in zip(fingers, pattern):
                    index = layout.names.index(f'right_finger{finger}_joint3')
                    direction = np.sign(grasp['closed_hand'][layout.names[index]] - grasp['open_hand'][layout.names[index]])
                    trial[index] += error * direction
                observed = surfaces(trial, center + palm[:3, :3] @ R.T @ offset)
                worst_height = max(worst_height, max((row['height_m'] for row in observed)))
                worst_gap = max(worst_gap, max((row['gap_m'] for row in observed)))
                directions = [row['direction'][:2] / max(1e-09, np.linalg.norm(row['direction'][:2])) for row in observed]
                opposed = max((min((float(direction @ other) for other_index, other in enumerate(directions) if other_index != index)) for index, direction in enumerate(directions)))
                opposition.append(opposed)
                samples += 1
                simultaneous += int(opposed < -0.5 and all((-preload - 0.002 <= row['gap_m'] <= 0.002 and row['normal'] @ -row['direction'] >= 0.5 for row in observed)))
        quality = dict(status='nominal_support_hypothesis', depth_m=depth, worst_support_height_m=worst_height, support_preload_m=preload, target_surface_gap_m=target_gap, surface_fraction_scope='nominal inward sweep coverage; target penetration is commanded travel, not observed deformation or force', worst_positive_gap_m=worst_gap, worst_horizontal_opposition=max(opposition), simultaneous_surface_fraction=simultaneous / samples, simultaneous_surface_samples=simultaneous, nominal_surfaces=[dict(finger=row['finger'], gap_m=row['gap_m'], height_m=row['height_m']) for row in nominal], uncertainty=dict(center_half_width_m=0.005, distal_following_rad=0.03, independent_finger_errors=True, thumb_lag_rad=0.06, samples=samples), prediction='simultaneously reachable opposed surfaces carry the sphere in the fixed trial lift', falsifier='measured lower-side approach and closure followed by observable empty lift', force_certificate=False)
        candidate = copy.deepcopy(grasp)
        candidate['center_local_m'] = target_local.tolist()
        candidate['closed_hand'] = {name: float(closed[layout.names.index(name)]) for name in grasp['closed_hand']}
        opening = closed.copy()
        for name, value in grasp['open_hand'].items():
            opening[layout.names.index(name)] = value
        gaps = {row['finger']: row['gap_m'] for row in surfaces(opening, center)}
        leading = min(gaps, key=gaps.get)
        preposition = {}
        entry_clearance = grasp.get('precontact_target_clearance_m', 0.005)
        for finger in fingers:
            ids = [layout.names.index(f'right_finger{finger}_joint{joint}') for joint in range(1, 5)]
            choices = []
            for fraction in np.linspace(0.0, 0.85, 18):
                trial = opening.copy()
                trial[ids] = opening[ids] + fraction * (closed[ids] - opening[ids])
                row = next((row for row in surfaces(trial, center) if row['finger'] == finger))
                if row['gap_m'] < max(0.008, entry_clearance + 0.002):
                    continue
                if entry_clearance > 0.005 and (not finger_clearance(geometry, layout, trial, center, radius + entry_clearance, finger)):
                    continue
                choices.append((row['gap_m'], fraction, trial[ids].copy()))
            if choices:
                gap, fraction, values = min(choices, key=lambda item: item[0])
                opening[ids] = values
                preposition[str(finger)] = dict(fraction=float(fraction), nominal_gap_m=float(gap))
        candidate['open_hand'] = {name: float(opening[layout.names.index(name)]) for name in grasp['open_hand']}
        quality['opposing_preposition'] = dict(original_nearest_finger=leading, fingers=preposition, complete_finger_clearance_m=entry_clearance if entry_clearance > 0.005 else None, scope='necessary fingers retain nominal open clearance; staged entry also checks every link in each finger chain; complete entry, measured closure and visual load guards unchanged')
        candidate['grasp_quality'] = quality
        candidates.append(candidate)
    candidates.sort(key=lambda candidate: (-candidate['grasp_quality']['simultaneous_surface_fraction'], candidate['grasp_quality']['worst_positive_gap_m'], candidate['grasp_quality']['worst_horizontal_opposition'], candidate['grasp_quality']['worst_support_height_m']))
    return candidates

def plan(robot, geometry, layout, measured, center, box, grasp, remaining_ticks, seconds=None):
    visible = grasp.get('transport_route', 'direct') == 'box_visible'
    if seconds is None:
        seconds = 27 if visible else 25
    deadline = time.monotonic() + seconds
    route, report = _base_plan(robot, geometry, layout, measured, center, box, grasp, remaining_ticks, min(25, seconds) if visible else seconds)
    if route is None or not visible:
        return (route, report)
    from loaded_visibility import plan_suffix
    route.setdefault('grasp', grasp)
    updated, suffix = plan_suffix(robot, geometry, layout, route, remaining_ticks, deadline)
    if updated is None:
        return (None, dict(reason='finite_box_visible_route_search_missed', base_route=report, loaded_suffix=suffix))
    return (updated, dict(report, loaded_suffix=suffix))

def _base_plan(robot, geometry, layout, measured, center, box, grasp, remaining_ticks, seconds=25):
    if grasp.get('objective', 'travel') == 'travel':
        return _plan_route(robot, geometry, layout, measured, center, box, grasp, remaining_ticks, seconds)
    begin = time.monotonic()
    candidates = support_shapes(robot, geometry, layout, grasp)
    attempts = []
    for candidate in candidates:
        remaining = seconds - (time.monotonic() - begin)
        if remaining < 1:
            break
        route, report = _plan_route(robot, geometry, layout, measured, center, box, candidate, remaining_ticks, remaining)
        attempts.append(dict(quality=candidate['grasp_quality'], reason=report['reason'], search=report if route is None else None))
        if route is not None:
            route['grasp'] = candidate
            route['grasp_quality'] = candidate['grasp_quality']
            report.update(grasp_quality=candidate['grasp_quality'], route_ranking=report.get('ranking'), ranking='simultaneous necessary-finger surface fraction, worst gap, necessary opposition, then height; route ranking reported separately', shape_candidates=[item['grasp_quality'] for item in candidates], shape_attempts=attempts)
            return (route, report)
    return (None, dict(reason='finite_support_route_search_missed', shape_attempts=attempts, shape_candidates=[item['grasp_quality'] for item in candidates], elapsed_s=time.monotonic() - begin))

def synchronized_closure(robot, geometry, layout, opening, closed, grasp, center=None, absolute_gaps=False):
    opening = np.asarray(opening, float)
    closed = np.asarray(closed, float)
    palm = robot.pose(dict(zip(layout.names, opening)))
    center = palm[:3, :3] @ np.asarray(grasp['center_local_m']) + palm[:3, 3] if center is None else np.asarray(center, float)
    progress = np.linspace(0.0, 1.0, 101)
    curves = {}
    indices = {}
    chain = absolute_gaps and grasp.get('closure_mode') == 'current_chain_endpoint'
    targets = (0.006, 0.003, 0.0016 if chain else 0.001)
    suffixes = ('link1', 'link2', 'link3', 'link4', 'tip_link') if chain else ('tip_link',)
    poses = [geometry.poses(dict(zip(layout.names, opening + u * (closed - opening)))) for u in progress]
    for finger in grasp['fingers']:
        indices[finger] = [layout.names.index(f'right_finger{finger}_joint{joint}') for joint in range(1, 5)]
        gaps = []
        for suffix in suffixes:
            link = f'right_finger{finger}_{suffix}'
            mesh = trimesh.Trimesh(*geometry.meshes[geometry.names.index(link)], process=False)
            local = np.stack([x[link][:3, :3].T @ (center - x[link][:3, 3]) for x in poses])
            _, distance, _ = trimesh.proximity.closest_point(mesh, local)
            gaps.append(distance - grasp['radius_m'])
        curves[finger] = np.min(gaps, axis=0)
    nodes = []
    reports = []
    previous = {finger: 0 for finger in grasp['fingers']}
    for node_index, fraction in enumerate((0.25, 0.5, 0.75, 1.0)):
        target = opening.copy()
        row = dict(fraction=fraction, finger_progress={}, nominal_gaps_m={})
        for finger, values in curves.items():
            desired = targets[node_index] if absolute_gaps and fraction < 1.0 else (1.0 - fraction) * values[0] + fraction * values[-1]
            index = 100 if fraction == 1.0 else previous[finger] + int(np.argmin(abs(values[previous[finger]:] - desired)))
            previous[finger] = index
            u = progress[index]
            ids = indices[finger]
            target[ids] = opening[ids] + u * (closed[ids] - opening[ids])
            row['finger_progress'][str(finger)] = float(u)
            row['nominal_gaps_m'][str(finger)] = float(values[index])
        if fraction == 1.0:
            target = closed.copy()
        nodes.append(target)
        reports.append(row)
    scope = 'absolute gaps at current visual center' if absolute_gaps else 'normalized nominal gap travel'
    return (nodes, dict(scope=scope + ', no contact or force measurement', surface='whole_finger' if chain else 'tip', current_center_m=center.tolist(), absolute_gap_targets_m=list(targets) if absolute_gaps else None, fractions=reports, endpoint_identical=bool(np.array_equal(nodes[-1], closed))))

def _plan_route(robot, geometry, layout, measured, center, box, grasp, remaining_ticks, seconds=25):
    begin = time.monotonic()
    start = np.asarray(measured, float)
    C = np.asarray(center, float)
    observation_deadline = begin + seconds
    observe = grasp.get('entry_route', 'direct') == 'observe'
    if observe:
        seconds *= 0.65
    if box is None or not np.isfinite(C).all():
        return (None, dict(reason='missing_current_target_or_box'))
    B = np.asarray(box, float)
    table = float(C[2] - grasp['radius_m'])
    local = np.array(grasp['center_local_m'])
    original = np.array(grasp['orientation'])
    records = []
    if not np.isfinite(B).all():
        return (None, dict(reason='missing_current_box'))
    planning_box = B + np.array([0.0, 0.0, 0.026 if grasp.get('entry_clearance') == 'reserved' else 0.01])

    def hand_target(q, state):
        q = q.copy()
        for joint, value in grasp[state].items():
            q[layout.names.index(joint)] = value
        return q

    def admitted(a, b, avoid_target=False):
        ticks = minimum_ticks(a, b, layout)
        if ticks + 8 > 100:
            return (False, dict(reason='phase_deadline_infeasible', minimum_policy_ticks=ticks, phase_limit_ticks=100))
        valid, report = segment(geometry, layout, a, b, table, planning_box, avoid_center=C if avoid_target else None, avoid_radius=grasp['radius_m'] + grasp.get('precontact_target_clearance_m', 0.005))
        return (valid, dict(report, minimum_policy_ticks=ticks))
    shaped = hand_target(start, 'open_hand')
    valid, check = admitted(start, shaped)
    if not valid:
        return (None, dict(reason='measured_pose_preshape_rejected', path=check))
    hand_nodes = None
    closure_report = None
    if grasp.get('closure_mode', 'linear') in SYNC_CLOSURES:
        hand_nodes, closure_report = synchronized_closure(robot, geometry, layout, shaped, hand_target(shaped, 'closed_hand'), grasp)
    away = C[:2] - B[:2]
    offset = (-original @ local)[:2]
    base_yaw = float(np.arctan2(away[1], away[0]) - np.arctan2(offset[1], offset[0]))
    angles = sorted(np.linspace(-np.pi, np.pi, 32, endpoint=False), key=lambda y: abs(np.arctan2(np.sin(y - base_yaw), np.cos(y - base_yaw))))
    endpoints = []
    for yaw in angles:
        if time.monotonic() - begin > seconds * 0.45:
            break
        R = Rotation.from_euler('z', yaw).as_matrix() @ original
        options, fits = solutions(robot, layout, shaped, C - R @ local, R)
        row = dict(yaw_rad=float(yaw), fit_count=len(fits), endpoint_options=len(options), rejections=[])
        records.append(row)
        for q, fit in options:
            if minimum_ticks(shaped, q, layout) + 8 > 100:
                continue
            good, why = clear(geometry, layout, q, table, planning_box)
            if not good:
                if len(row['rejections']) < 6:
                    row['rejections'].append(why)
                continue
            if observe and box_visibility(geometry, layout, q, B)[1] == 0:
                if len(row['rejections']) < 6:
                    row['rejections'].append(dict(reason='capture_blocks_all_nominal_stereo_box_rays'))
                continue
            closed = hand_target(q, 'closed_hand')
            good, why = admitted(q, closed)
            closure_nodes = None
            closure_ticks = None
            if good and hand_nodes is not None:
                hand = [layout.names.index(name) for name in grasp['closed_hand']]
                closure_nodes = []
                previous = q
                closure_ticks = 0
                for node in hand_nodes:
                    target = q.copy()
                    target[hand] = node[hand]
                    good, why = admitted(previous, target)
                    if not good:
                        break
                    closure_ticks += minimum_ticks(previous, target, layout) + 3
                    closure_nodes.append(target.tolist())
                    previous = target
                if good and closure_ticks + 8 > 100:
                    good = False
                    why = dict(reason='closure_nodes_phase_deadline_infeasible', minimum_policy_ticks=closure_ticks, phase_limit_ticks=100)
            if good:
                endpoints.append((minimum_ticks(shaped, q, layout), R, q, closed, row, closure_nodes, closure_ticks))
            elif len(row['rejections']) < 6:
                row['rejections'].append(why)
    endpoints.sort(key=lambda x: x[0])
    selected = None
    selected_score = None
    for endpoint_index, (cost, R, capture, closed, row, closure_nodes, closure_ticks) in enumerate(endpoints):
        if time.monotonic() - begin > seconds:
            break
        row['connections'] = []
        above = None
        inward = -C[:2] / max(np.linalg.norm(C[:2]), 1e-09)
        for approach_height, inset in itertools.product((0.16, 0.12, 0.1, 0.08), (0.0, 0.04, 0.08)):
            offset = np.r_[inward * inset, approach_height]
            candidate, fit = fit_local(robot, layout, capture, capture, C + offset - R @ local, R)
            if candidate is None:
                continue
            if observe and box_visibility(geometry, layout, candidate, B)[1] < 4:
                continue
            if not admitted(candidate, capture, avoid_target=True)[0]:
                continue
            above = candidate
            row['approach_height_m'] = approach_height
            row['approach_inset_m'] = inset
            break
        if above is None:
            row['reason'] = 'finite_visible_approach_IK_missed'
            continue
        checks = [admitted(shaped, above), admitted(above, capture, avoid_target=True)]
        entry_nodes = None
        if checks[0][0] and checks[1][0]:
            safe, witness = open_arm_path(geometry, layout, shaped, above)
            if not safe:
                checks[0] = (False, witness)
        if not checks[0][0] and checks[1][0] and (checks[0][1].get('reason') in ('conservative_box_envelope', 'open_arm_separation_unconfirmed')):
            connection_deadline = time.monotonic() + max(0.0, begin + seconds - time.monotonic()) / (len(endpoints) - endpoint_index)
            entry_nodes, connection = connect(geometry, layout, shaped, above, table, planning_box, connection_deadline)
            checks[0] = (entry_nodes is not None, connection)
        row['connections'].extend((report for _, report in checks))
        if not all((good for good, _ in checks)):
            continue
        lift, fit = fit_local(robot, layout, closed, closed, C + [0, 0, 0.06] - R @ local, R)
        if lift is None:
            row['reason'] = 'trial_lift_IK_missed'
            continue
        good, why = admitted(closed, lift)
        row['connections'].append(why)
        if not good:
            continue
        completed_endpoint = False
        for rise in (0.12, 0.16, 0.2, 0.08, 0.06):
            if time.monotonic() - begin > seconds:
                break
            raised, fit = fit_local(robot, layout, lift, lift, C + [0, 0, rise] - R @ local, R)
            if raised is None:
                continue
            good, why = admitted(lift, raised)
            if not good:
                continue
            for height in (0.12, 0.16, 0.2):
                if time.monotonic() - begin > seconds:
                    break
                transport, fit = fit_local(robot, layout, raised, raised, B + [0, 0, height] - R @ local, R)
                if transport is None:
                    continue
                released = hand_target(transport, 'open_hand')
                withdraw, fit = fit_local(robot, layout, released, released, B + [0, 0, height + 0.06] - R @ local, R)
                if withdraw is None:
                    row['suffix_failure'] = 'withdraw_IK'
                    continue
                checks = [admitted(raised, transport), admitted(transport, released), admitted(released, withdraw)]
                if not all((good for good, _ in checks)):
                    row['suffix_failure'] = [r for g, r in checks if not g]
                    continue
                drop, witness = drop_clear(geometry, layout, released, B + [0, 0, height], B, grasp['radius_m'])
                if not drop:
                    continue
                commands = [('preshape', shaped), ('open_over_target', above), ('approach', capture), ('close', closed), ('trial_lift', lift), ('transport_raise', raised), ('transport', transport), ('release', released), ('withdraw', withdraw)]
                previous = start
                total = 60
                for name, q in commands:
                    if name == 'open_over_target' and entry_nodes:
                        for node in entry_nodes:
                            total += minimum_ticks(previous, np.asarray(node), layout) + 2
                            previous = np.asarray(node)
                        total += 8
                    elif name == 'close' and closure_nodes:
                        total += closure_ticks + 8
                        previous = q
                    else:
                        ticks = phase_ticks(previous, q, layout, name, grasp.get('transport_arm_step', 0.04))
                        if ticks + 8 > 100:
                            total = remaining_ticks + 1
                            break
                        total += ticks + 8
                        previous = q
                if total > remaining_ticks:
                    row['reason'] = 'insufficient_remaining_ticks'
                    continue
                quality = dict(status='unknown', hypothesis='multi_side_surfaces_can_support_and_limit_escape', prediction='current_visual_lift_then_low_relative_slip_during_short_transport', falsifier='executed_closure_followed_by_observable_empty_lift_or_slip', force_certificate=False, required_observation='current_template_alignment_and_measured_following_then_load_witness')
                route = dict(travel_cost_policy_ticks=int(cost), grasp_quality=quality, entry_q=start.tolist(), waypoints=[dict(name=name, q=q.tolist()) for name, q in commands], orientation=R.tolist(), center=C.tolist(), box=B.tolist(), table_z_m=table, estimated_policy_ticks=total, planning_box_height_reserve_m=0.01, precontact_target_clearance_m=grasp.get('precontact_target_clearance_m', 0.005))
                if 'transport_arm_step' in grasp:
                    route['transport_arm_step'] = grasp['transport_arm_step']
                if entry_nodes:
                    route['waypoints'][1]['cartesian_nodes'] = entry_nodes
                if closure_nodes:
                    route['waypoints'][3]['cartesian_nodes'] = closure_nodes
                    route['closure_timing'] = dict(closure_report, minimum_policy_ticks_with_settling=closure_ticks)
                observation = observation_path(geometry, layout, start, [shaped, *(entry_nodes if entry_nodes else [above]), capture], B, final_stage='approach')
                route['observation_prediction'] = observation
                row['observation_prediction'] = observation
                report = dict(reason='nominal_complete_segment', records=records, elapsed_s=time.monotonic() - begin, ranking='shorter nominal container occlusion, then visibility margin and travel within hard-feasible endpoints', travel_cost_policy_ticks=int(cost), observation_prediction=observation, grasp_quality=route['grasp_quality'], endpoint_candidates=len(endpoints), drop=witness, transport_checks=[item for _, item in checks])
                score = (observation['occluded_motion_ticks'], -observation['minimum_visible_samples'], cost)
                if selected_score is None or score < selected_score:
                    selected = (route, report)
                    selected_score = score
                completed_endpoint = True
                break
            if completed_endpoint:
                break
    if selected is not None:
        if observe and selected[0]['observation_prediction']['occluded_motion_ticks'] > 5:
            route, report = selected
            stages = route['waypoints']
            entry_start = np.asarray(stages[0]['q'])
            entry_end = np.asarray(stages[1]['q'])
            nodes, connection = connect(geometry, layout, entry_start, entry_end, table, planning_box, observation_deadline, observe=True)
            report['observation_connection'] = connection
            if nodes is not None:
                prediction = observation_path(geometry, layout, start, [entry_start, *nodes, stages[2]['q']], B, final_stage='approach')
                old_nodes = stages[1].get('cartesian_nodes', [stages[1]['q']])
                previous = entry_start
                old_ticks = 0
                for node in old_nodes:
                    old_ticks += minimum_ticks(previous, np.asarray(node), layout) + 2
                    previous = np.asarray(node)
                if 'cartesian_nodes' not in stages[1]:
                    old_ticks -= 2
                total = route['estimated_policy_ticks'] + connection['minimum_policy_ticks'] - old_ticks
                if prediction['occluded_motion_ticks'] < route['observation_prediction']['occluded_motion_ticks'] and total <= remaining_ticks:
                    stages[1]['cartesian_nodes'] = nodes
                    route['estimated_policy_ticks'] = total
                    route['observation_prediction'] = prediction
                    report['observation_prediction'] = prediction
        selected[1]['elapsed_s'] = time.monotonic() - begin
        return selected
    return (None, dict(reason='finite_contact_first_search_no_admitted_route', records=records, endpoint_candidates=len(endpoints), elapsed_s=time.monotonic() - begin, search_timed_out=bool(time.monotonic() - begin > seconds)))
