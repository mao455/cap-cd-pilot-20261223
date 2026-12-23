import time
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from mesh_arm_route import plan, fit_local, segment, box_visibility
from joint_equivalents import minimum_ticks

def view_plan(robot, geometry, layout, measured, box, table_z, prior, remaining_ticks, seconds=5, center=None, lateral=False):
    from table_domain import BOUNDS
    if box is None:
        return (None, dict(reason='missing_current_box'))
    begin = time.monotonic()
    q = np.asarray(measured, float)
    named = dict(zip(layout.names, q))
    palm = robot.pose(named)
    camera = prior['camera']
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler('xyz', camera['offset_rpy']).as_matrix()
    mount[:3, 3] = camera['offset_xyz']
    target = np.r_[BOUNDS.mean(0), table_z + 0.03] if center is None else np.asarray(center, float)
    arm = [layout.names.index(n) for n in layout.groups['right_arm']]
    seed = q[arm]
    lo = layout.lower[arm] + 0.08
    hi = layout.upper[arm] - 0.08
    records = []
    view_height = max(table_z + 0.28, np.asarray(box)[2] + 0.12, palm[2, 3])
    positions = [palm[:3, 3] + [0, 0, rise] for rise in (0.0, 0.08)] if center is None else [np.r_[target[:2], view_height], np.r_[0.5 * (target[:2] + palm[:2, 3]), view_height]]
    selected = None
    selected_score = None
    if lateral:
        if center is None:
            return (None, dict(reason='lateral_view_requires_current_anchor'))
        direction = palm[:2, 3] - target[:2]
        length = np.linalg.norm(direction)
        if length < 0.001:
            return (None, dict(reason='lateral_view_requires_distinct_bearing'))
        direction /= length
        tangent = np.array([-direction[1], direction[0]])
        positions = []
        for rise in (0.2, 0.12, 0.06):
            for side in (0.0, -0.06, 0.06):
                positions.append(np.r_[target[:2] + 0.14 * direction + side * tangent, max(table_z + 0.28, np.asarray(box)[2] + 0.12) + rise])
    for desired in positions:

        def residual(x):
            values = named.copy()
            values.update(zip(layout.groups['right_arm'], x))
            P = robot.pose(values)
            T = robot.pose(values, camera['parent_link']) @ mount
            direction = target - T[:3, 3]
            direction /= np.linalg.norm(direction)
            return np.r_[P[:3, 3] - desired, 0.15 * (T[:3, 2] - direction), 0.0001 * (x - seed)]
        for delta in (0.0, 0.8, -0.8):
            if time.monotonic() - begin > seconds:
                if selected is not None:
                    return (selected, dict(reason='checked_camera_view_available', records=records, observation_prediction=selected['observation_prediction']))
                return (None, dict(reason='finite_view_search_timeout', records=records))
            initial = seed.copy()
            initial[4] += delta
            fit = least_squares(residual, np.clip(initial, lo + 1e-06, hi - 1e-06), bounds=(lo, hi), max_nfev=100)
            error = residual(fit.x)
            goal = q.copy()
            goal[arm] = fit.x
            row = dict(position_error_m=float(np.linalg.norm(error[:3])), look_vector_error=float(np.linalg.norm(error[3:6]) / 0.15))
            records.append(row)
            if row['position_error_m'] > 0.004 or row['look_vector_error'] > 0.05:
                continue
            ticks = minimum_ticks(q, goal, layout)
            if ticks + 10 > 100 or ticks + 20 > remaining_ticks:
                continue
            valid, check = segment(geometry, layout, q, goal, table_z, box, avoid_center=None if center is None else target, avoid_radius=0.021 + 0.04)
            row['path'] = check
            if valid:
                waypoints = [dict(name='view_scan' if center is None else 'open_over_target', q=goal.tolist())]
                if center is not None:
                    waypoints.append(dict(name='approach', q=goal.tolist()))
                route = dict(waypoints=waypoints, center=target.tolist(), box=np.asarray(box).tolist(), table_z_m=table_z, estimated_policy_ticks=ticks + 50)
                if not lateral:
                    return (route, dict(reason='checked_camera_view_available', records=records))
                samples = [box_visibility(geometry, layout, q + u * (goal - q), box) for u in np.linspace(0, 1, max(3, min(31, ticks + 1)))]
                endpoint = samples[-1]
                minimum = np.min(samples, axis=0).tolist()
                values = named.copy()
                values.update(zip(layout.groups['right_arm'], fit.x))
                T = robot.pose(values, camera['parent_link']) @ mount
                distance = float(np.linalg.norm(target - T[:3, 3]))
                prediction = dict(endpoint_visible=endpoint, minimum_visible=minimum, camera_range_m=distance, scope='nominal overhead and shared stereo box rays; current ball, box and support RGB remain required')
                row['observation_prediction'] = prediction
                if endpoint[0] < 2 or endpoint[1] < 4 or minimum[1] < 4:
                    continue
                score = (-min(endpoint), -sum(endpoint), distance, ticks)
                if selected_score is None or score < selected_score:
                    route['observation_prediction'] = prediction
                    selected = route
                    selected_score = score
    if selected is not None:
        return (selected, dict(reason='checked_camera_view_available', records=records, observation_prediction=selected['observation_prediction']))
    return (None, dict(reason='finite_view_search_missed', records=records))
