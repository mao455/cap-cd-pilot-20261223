import copy
import time
import numpy as np
from loaded_visibility import plan_suffix, route_ticks
from mesh_arm_route import _base_plan, segment
TARGET_XY_TOLERANCE_M = 0.003
TARGET_Z_TOLERANCE_M = 0.0015
CONFIRMATION_TARGET_CLEARANCE_M = 0.005
PLANNING_TARGET_CLEARANCE_M = CONFIRMATION_TARGET_CLEARANCE_M + 0.0035

def plan_stage(robot, geometry, layout, measured, center, box, grasp, remaining_ticks, tick, pending, deadline):
    began = time.monotonic()
    q = np.asarray(measured, float)
    target = np.asarray(center, float)
    current_box = np.asarray(box, float)
    if q.shape != (len(layout.names),) or target.shape != (3,) or current_box.shape != (3,) or (not all((np.isfinite(value).all() for value in (q, target, current_box)))):
        return (None, dict(reason='staged_route_current_input_unknown'), None)
    if deadline - began < 1.0:
        return (None, dict(reason='staged_route_request_budget_exhausted'), None)
    if pending is None:
        route, report = _base_plan(robot, geometry, layout, q, target, current_box, grasp, remaining_ticks - 1, min(25.0, deadline - began))
        if route is None:
            return (None, report, None)
        if time.monotonic() >= deadline:
            return (None, dict(reason='staged_route_base_deadline'), None)
        route.setdefault('grasp', copy.deepcopy(grasp))
        pending = dict(route=route, report=report, tick=tick)
        return (None, dict(reason='staged_route_waiting_for_current_confirmation', planning_pending=True, elapsed_s=time.monotonic() - began), pending)
    route = copy.deepcopy(pending['route'])
    if tick != pending['tick'] + 1:
        return (None, dict(reason='staged_route_confirmation_expired'), None)
    delta = target - np.asarray(route['center'])
    if np.linalg.norm(delta[:2]) > TARGET_XY_TOLERANCE_M or abs(delta[2]) > TARGET_Z_TOLERANCE_M or np.linalg.norm(current_box - route['box']) > 0.005 or (np.max(abs(q - route['entry_q'])) > 0.015):
        return (None, dict(reason='staged_route_current_input_changed'), None)
    route['entry_q'] = q.tolist()
    route['box'] = current_box.tolist()
    route['table_z_m'] = max(route['table_z_m'], float(target[2] - grasp['radius_m']))
    planning_box = current_box + [0.0, 0.0, route.get('planning_box_height_reserve_m', 0.01)]
    previous = q
    checks = []
    for stage in route['waypoints']:
        if stage['name'] == 'transport_raise':
            break
        avoid = stage['name'] in ('preshape', 'open_over_target', 'approach')
        for value in stage.get('cartesian_nodes', [stage['q']]):
            if time.monotonic() >= deadline:
                return (None, dict(reason='staged_route_prefix_deadline'), None)
            endpoint = np.asarray(value)
            valid, report = segment(geometry, layout, previous, endpoint, route['table_z_m'], planning_box, avoid_center=target if avoid else None, avoid_radius=grasp['radius_m'] + CONFIRMATION_TARGET_CLEARANCE_M)
            checks.append(dict(stage=stage['name'], path=report))
            if not valid:
                return (None, dict(reason='staged_route_current_prefix_rejected', checks=checks), None)
            previous = endpoint
    ticks = route_ticks(route, layout)
    if ticks is None or ticks > remaining_ticks:
        return (None, dict(reason='staged_route_current_budget_rejected', estimated_policy_ticks=ticks), None)
    updated, suffix = plan_suffix(robot, geometry, layout, route, remaining_ticks, deadline)
    if updated is None or time.monotonic() >= deadline:
        return (None, dict(reason='finite_box_visible_route_search_missed', loaded_suffix=suffix), None)
    updated['staged_planning'] = dict(base_tick=pending['tick'], confirmation_tick=tick, current_target=target.tolist(), prefix_checks=checks)
    return (updated, dict(pending['report'], loaded_suffix=suffix, current_prefix_checks=checks, confirmation_tick=tick, confirmation_elapsed_s=time.monotonic() - began), None)
