import copy
import heapq
import time
import fcl
import numpy as np
from scipy.spatial import cKDTree
from scipy.spatial.transform import Rotation
from scipy.stats import qmc
from mesh_arm_route import clear, close_ticks, drop_clear, fit_local, phase_ticks, segment
from stereo_surface import ORIGIN
from vision import base
from path_progress import loaded_profile

class BoxViews:

    def __init__(self, geometry, layout, box):
        self.geometry = geometry
        self.layout = layout
        origins = [base(value) for value in (np.array([0.0, 0.0, 1.8]), ORIGIN, ORIGIN + [0.12, 0.0, 0.0])]
        targets = np.asarray(box) + np.array([[0.0, 0.0, 0.0], [0.1, 0.1, 0.0], [0.1, -0.1, 0.0], [-0.1, 0.1, 0.0], [-0.1, -0.1, 0.0]])
        self.rays = []
        for origin in origins:
            camera = []
            for target in targets:
                delta = target - origin
                length = np.linalg.norm(delta)
                if not np.isfinite(length) or length < 0.02:
                    raise ValueError('Invalid nominal box ray')
                vector = np.cross([0.0, 0.0, 1.0], delta / length)
                cosine = delta[2] / length
                cross = np.array([[0.0, -vector[2], vector[1]], [vector[2], 0.0, -vector[0]], [-vector[1], vector[0], 0.0]])
                rotation = np.diag([1.0, -1.0, -1.0]) if cosine < -1.0 + 1e-12 else np.eye(3) + cross + cross @ cross / (1.0 + cosine)
                camera.append(fcl.CollisionObject(fcl.Capsule(0.005, 0.96 * length), fcl.Transform(rotation, (origin + target) / 2.0)))
            self.rays.append(camera)
        self.objects = [fcl.CollisionObject(model) for model in geometry.models]
        self.manager = fcl.DynamicAABBTreeCollisionManager()
        self.manager.registerObjects(self.objects)
        self.manager.setup()

    def __call__(self, q):
        geometry = self.geometry
        poses = geometry.poses(dict(zip(self.layout.names, map(float, q))))
        for obj, name in zip(self.objects, geometry.names):
            pose = poses[name]
            obj.setTransform(fcl.Transform(pose[:3, :3], pose[:3, 3]))
        self.manager.update()
        visible = []
        for camera in self.rays:
            observed = []
            for ray in camera:
                data = fcl.CollisionData()
                self.manager.collide(ray, data, fcl.defaultCollisionCallback)
                observed.append(not data.result.is_collision)
            visible.append(observed)
        return [sum(visible[0]), sum((left and right for left, right in zip(visible[1], visible[2])))]

def loaded_ticks(a, b, layout, step):
    ticks = max(1, phase_ticks(a, b, layout, 'transport', step))
    return len(loaded_profile(ticks, transport=True)) - 1

def phase_cost(start, nodes, layout, step):
    total = 0
    for node in nodes:
        total += loaded_ticks(start, node, layout, step) + 2
        start = node
    return total

def split_phases(points, layout, step, views):
    choices = []
    for index in range(1, len(points)):
        for fraction in (1.0, 0.5, 0.25, 0.75):
            split = points[index - 1] + fraction * (points[index] - points[index - 1])
            if views(split)[1] < 4:
                continue
            before = [*points[1:index], split]
            after = points[index + 1:] if fraction == 1.0 else points[index:]
            if not after:
                continue
            first = phase_cost(points[0], before, layout, step)
            second = phase_cost(split, after, layout, step)
            if max(first, second) + 8 <= 100:
                choices.append((max(first, second), first + second, before, after, first, second))
    if not choices:
        return None
    return min(choices, key=lambda row: row[:2])[2:]

def route_ticks(route, layout):
    previous = np.asarray(route['entry_q'])
    total = 60
    step = route.get('transport_arm_step', 0.04)
    for stage in route['waypoints']:
        name = stage['name']
        nodes = stage.get('cartesian_nodes')
        ticks = 0
        for node, value in enumerate(nodes if nodes is not None else [stage['q']]):
            target = np.asarray(value)
            effective = 'transport' if name in ('transport_raise', 'transport') and 'loaded_phase_arm_step' in route else name
            rate = route.get('loaded_phase_arm_step', step) if effective == 'transport' else step
            if effective == 'transport' and 'loaded_phase_arm_step' in route:
                ticks += loaded_ticks(previous, target, layout, rate)
            elif name == 'close':
                ticks += close_ticks(previous, target, layout, stage, node)
            else:
                ticks += phase_ticks(previous, target, layout, effective, rate)
            if nodes is not None:
                ticks += 3 if name == 'close' else 2
            previous = target
        if ticks + 8 > 100:
            return None
        total += ticks + 8
    return total

def plan_suffix(robot, geometry, layout, route, remaining_ticks, deadline):
    began = time.monotonic()
    grasp = route['grasp']
    waypoints = {row['name']: np.asarray(row['q']) for row in route['waypoints']}
    start = waypoints['trial_lift']
    center = np.asarray(route['center'])
    box = np.asarray(route['box'])
    reserve = max(0.035, route.get('planning_box_height_reserve_m', 0.01))
    planning_box = box + [0.0, 0.0, reserve]
    orientation = np.asarray(route['orientation'])
    local = np.asarray(grasp['center_local_m'])
    gravity = orientation.T @ [0.0, 0.0, 1.0]
    arm = [layout.names.index(name) for name in layout.groups['right_arm']]
    step = route.get('transport_arm_step', 0.04)
    views = BoxViews(geometry, layout, box)
    nodes = [dict(q=start, kind='start')]
    goals = []
    for yaw in (0.0, -0.26, 0.26, 0.52, -0.52, 0.78):
        rotated = Rotation.from_euler('z', yaw).as_matrix() @ orientation
        for height in (0.2, 0.24, 0.28):
            if time.monotonic() >= deadline:
                return (None, dict(reason='finite_loaded_visibility_timeout'))
            release_center = box + [0.0, 0.0, height]
            goal, _ = fit_local(robot, layout, start, start, release_center - rotated @ local, rotated)
            if goal is None or views(goal)[1] < 4:
                continue
            opened = goal.copy()
            for name, value in grasp['open_hand'].items():
                opened[layout.names.index(name)] = value
            withdraw, _ = fit_local(robot, layout, opened, opened, release_center + [0.0, 0.0, 0.06] - rotated @ local, rotated)
            if withdraw is None:
                continue
            checks = [segment(geometry, layout, goal, opened, route['table_z_m'], planning_box), segment(geometry, layout, opened, withdraw, route['table_z_m'], planning_box), drop_clear(geometry, layout, opened, release_center, box, grasp['radius_m'])]
            if not all((valid for valid, _ in checks)):
                continue
            goals.append(len(nodes))
            nodes.append(dict(q=goal, kind='goal', release=opened, withdraw=withdraw, yaw_rad=yaw, release_height_m=height, checks=[report for _, report in checks]))
    if not goals:
        return (None, dict(reason='finite_visible_release_search_missed'))
    lower = np.r_[np.minimum(center[:2], box[:2]) + [-0.25, -0.18], center[2] + 0.06, -0.78]
    upper = np.r_[np.maximum(center[:2], box[:2]) + [0.12, 0.08], box[2] + 0.38, 0.9]
    sampling_deadline = min(deadline, began + 0.4 * max(0.0, deadline - began))

    def add_node(sample):
        if time.monotonic() >= deadline:
            return None
        rotated = Rotation.from_euler('z', sample[3]).as_matrix() @ orientation
        q, _ = fit_local(robot, layout, start, start, sample[:3] - rotated @ local, rotated)
        if q is None or views(q)[1] < 4 or (not clear(geometry, layout, q, route['table_z_m'], planning_box)[0]):
            return None
        if any((np.max(abs(row['q'][arm] - q[arm])) < 0.025 for row in nodes)):
            return None
        nodes.append(dict(q=q, kind='sample'))
        return len(nodes) - 1
    corners = []
    for dx, dy, h, yaw in ((-0.23, 0.19, 0.08, 0.44), (-0.225, 0.212, 0.072, 0.52), (-0.23, 0.22, 0.08, 0.48), (-0.25, 0.235, 0.09, 0.38), (-0.27, 0.27, 0.14, 0.32)):
        corner = add_node(np.r_[box + [dx, dy, h], yaw])
        if corner is not None:
            corners.append(corner)
    flanks = []
    for dx, dy, h, yaw in ((-0.26, 0.04, 0.16, 0.44), (-0.21, 0.016, 0.192, 0.33), (-0.22, 0.01, 0.22, 0.34), (-0.235, 0.04, 0.2, 0.4), (-0.27, 0.05, 0.12, 0.57)):
        flank = add_node(np.r_[box + [dx, dy, h], yaw])
        if flank is not None:
            flanks.append(flank)
    for unit in qmc.Halton(4, scramble=False).random(768):
        if time.monotonic() >= sampling_deadline:
            break
        sample = lower + unit * (upper - lower)
        add_node(sample)
    values = np.array([row['q'] for row in nodes])
    tree = cKDTree(values[:, arm])
    goal_q = values[goals][:, arm]
    edges = {}

    def edge(first, second):
        key = tuple(sorted((first, second)))
        if key in edges:
            return edges[key]
        a, b = (values[first], values[second])
        ticks = phase_ticks(a, b, layout, 'transport', step)
        edges[key] = None
        if ticks > 72:
            return None
        weak_age = longest = 0
        minimum = 5
        maximum_tilt = 0.0
        minimum_load_clearance = float('inf')
        for fraction in loaded_profile(ticks, transport=True):
            if time.monotonic() >= deadline:
                return None
            q = a + fraction * (b - a)
            visible = views(q)[1]
            minimum = min(minimum, visible)
            weak_age = weak_age + 1 if visible < 4 else 0
            longest = max(longest, weak_age)
            if longest > 5:
                return None
            pose = robot.pose(dict(zip(layout.names, q)))
            tilt = float(np.arccos(np.clip(pose[:3, :3].T @ [0.0, 0.0, 1.0] @ gravity, -1.0, 1.0)))
            maximum_tilt = max(maximum_tilt, tilt)
            carried = pose[:3, :3] @ local + pose[:3, 3]
            if tilt > 0.175 or carried[2] < center[2] + 0.04:
                return None
            radius = grasp['radius_m'] + 0.003
            clearance = carried[2] - radius - route['table_z_m']
            if np.all(abs(carried[:2] - box[:2]) <= np.array([0.2, 0.16]) + radius):
                clearance = min(clearance, carried[2] - radius - planning_box[2] - 0.02)
            minimum_load_clearance = min(minimum_load_clearance, float(clearance))
            if clearance < 0.0:
                return None
        valid, report = segment(geometry, layout, a, b, route['table_z_m'], planning_box)
        if not valid:
            return None
        edges[key] = dict(ticks=loaded_ticks(a, b, layout, step) + 2, occluded_motion_ticks=longest, minimum_visible_samples=minimum, maximum_gravity_tilt_rad=maximum_tilt, minimum_nominal_load_clearance_m=minimum_load_clearance, path=report)
        return edges[key]
    neighbours = tree.query(values[:, arm], k=min(28, len(nodes)), p=np.inf)[1]
    adjacency = [[int(other) for other in row if int(other) != index] for index, row in enumerate(np.atleast_2d(neighbours))]
    edge_costs = {tuple(sorted((index, other))): loaded_ticks(values[index], values[other], layout, step) + 2 for index, row in enumerate(adjacency) for other in row}
    heuristic = np.min(np.max(abs(values[:, None, arm] - goal_q[None, :, :]), axis=2), axis=1) / step
    expanded = 0
    searches = 0
    selected = None
    rejected_goals = set()
    balanced = grasp.get('route_preference') == 'gravity'
    contenders = []
    stop_at = min(deadline - 0.35, time.monotonic() + 4.0)
    if balanced:
        for corner in corners:
            if time.monotonic() >= stop_at:
                break
            if not edge(0, corner):
                continue
            for flank in flanks:
                if time.monotonic() >= stop_at:
                    break
                if not edge(corner, flank) or edge(corner, flank)['occluded_motion_ticks'] > 3:
                    continue
                for goal in sorted(goals, key=lambda g: abs(nodes[g]['yaw_rad'] - 0.44)):
                    if time.monotonic() >= stop_at:
                        break
                    if not edge(flank, goal) or edge(flank, goal)['occluded_motion_ticks'] > 3:
                        continue
                    trial = [0, corner, flank, goal]
                    division = split_phases([values[u] for u in trial], layout, step, views)
                    if division is None:
                        continue
                    selected_edges = [edge(a, b) for a, b in zip(trial, trial[1:])]
                    up_change = max((e['maximum_gravity_tilt_rad'] for e in selected_edges))
                    weak = sum((e['occluded_motion_ticks'] for e in selected_edges))
                    duration = sum(division[-2:])
                    angular = sum((np.linalg.norm(Rotation.from_matrix(robot.pose(dict(zip(layout.names, values[a])))[:3, :3].T @ robot.pose(dict(zip(layout.names, values[b])))[:3, :3]).as_rotvec()) for a, b in zip(trial, trial[1:])))
                    slack = remaining_ticks - duration - 210 - 479
                    penalty = max(0.0, -slack)
                    cost = 400 * up_change + 25 * angular + 4 * weak + 0.1 * duration + 0.65 * penalty
                    contenders.append((cost, trial, division, dict(tilt=up_change, angle=angular, weak=weak, duration=duration, remaining=remaining_ticks, slack=slack)))
                    if len(contenders) >= 9:
                        break
                if len(contenders) >= 9:
                    break
            if len(contenders) >= 9:
                break
        if contenders:
            winner = min(contenders, key=lambda item: item[0])
            selected = (winner[1], winner[2])
    for corner in [] if selected else corners:
        if not edge(0, corner):
            continue
        for flank in flanks:
            if not edge(corner, flank) or edge(corner, flank)['occluded_motion_ticks'] > 3:
                continue
            for goal in goals:
                if not edge(flank, goal) or edge(flank, goal)['occluded_motion_ticks'] > 3:
                    continue
                path = [0, corner, flank, goal]
                division = split_phases([values[index] for index in path], layout, step, views)
                if division is not None:
                    selected = (path, division)
                    break
            if selected:
                break
        if selected:
            break
    while selected is None and time.monotonic() < deadline:
        searches += 1
        queue = [(float(heuristic[0]), 0)]
        distance = {0: 0}
        parents = {}
        visited = set()
        path = None
        while queue and time.monotonic() < deadline:
            _, current = heapq.heappop(queue)
            if current in visited:
                continue
            visited.add(current)
            if current in goals and current not in rejected_goals:
                path = [current]
                while path[-1] != 0:
                    path.append(parents[path[-1]])
                path.reverse()
                break
            for other in adjacency[current]:
                key = tuple(sorted((current, other)))
                cost = edge_costs[key]
                if other in visited or cost > 45 or (key in edges and edges[key] is None):
                    continue
                cost += distance[current]
                if cost >= distance.get(other, 181):
                    continue
                distance[other] = cost
                parents[other] = current
                heapq.heappush(queue, (cost + float(heuristic[other]), other))
        expanded += len(visited)
        if path is None:
            break
        if not all((edge(first, second) is not None for first, second in zip(path, path[1:]))):
            continue
        division = split_phases([values[index] for index in path], layout, step, views)
        if division is None:
            rejected_goals.add(path[-1])
            continue
        selected = (path, division)
        break
    summary = dict(nodes=len(nodes), expanded=expanded, graph_searches=searches, checked_edges=len(edges), elapsed_s=time.monotonic() - began, scope='finite public nominal mesh rays with 5 mm radius; current RGB, holding and original guards remain required')
    if selected is None:
        return (None, dict(summary, reason='finite_loaded_visibility_graph_missed'))
    path, (before, after, first_ticks, second_ticks) = selected
    goal = nodes[path[-1]]
    result = copy.deepcopy(route)
    stages = {stage['name']: stage for stage in result['waypoints']}
    for name, points in (('transport_raise', before), ('transport', after)):
        stages[name].update(q=points[-1].tolist(), cartesian_nodes=[point.tolist() for point in points])
    stages['release']['q'] = goal['release'].tolist()
    stages['withdraw']['q'] = goal['withdraw'].tolist()
    result['loaded_box_height_reserve_m'] = reserve
    result['loaded_phase_arm_step'] = step
    result['transport_route'] = 'box_visible'
    ticks = route_ticks(result, layout)
    if ticks is None or ticks > remaining_ticks:
        return (None, dict(summary, reason='loaded_visibility_timing_rejected', estimated_policy_ticks=ticks))
    result['estimated_policy_ticks'] = ticks
    reports = [edges[tuple(sorted((a, b)))] for a, b in zip(path, path[1:])]
    prediction = dict(summary, short_detour=searches == 0, reason='checked_box_visible_loaded_suffix', phase_ticks_with_reserve=[first_ticks + 8, second_ticks + 8], minimum_visible_samples=min((row['minimum_visible_samples'] for row in reports)), occluded_motion_ticks=max((row['occluded_motion_ticks'] for row in reports)), maximum_gravity_tilt_rad=max((row['maximum_gravity_tilt_rad'] for row in reports)), loaded_edges=reports, release_yaw_rad=goal['yaw_rad'], release_height_m=goal['release_height_m'], release_checks=goal['checks'])
    if balanced:
        prediction['compared_suffixes'] = [dict(item[3], cost=item[0], selected=item[1] == path) for item in contenders]
    result['transport_observation_prediction'] = prediction
    return (result, prediction)
