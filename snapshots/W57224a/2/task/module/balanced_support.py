import numpy as np
import trimesh
import time
from scipy.optimize import least_squares

def balance(p, prior, grasp, center, opening, table, deadline):
    if grasp.get('fingers') != [1, 2, 3]:
        return (prior, dict(status='other_hand'))
    opening = np.asarray(opening)
    robot = p.robot
    names = p.layout.names
    geo = p.routes.geometry
    radius = grasp['radius_m']
    depth = grasp['grasp_quality']['depth_m']
    gap = 0.0002 - grasp.get('support_preload_m', 0.0)
    links = [f'right_finger{i}_tip_link' for i in (1, 2, 3)]
    ids = [names.index(f'right_finger{i}_joint{j}') for i in (1, 2, 3) for j in (1, 2, 3, 4)]
    shape = {k: trimesh.Trimesh(*geo.meshes[geo.names.index(k)], process=False) for k in links}
    joints = dict(zip(names, prior))
    x0 = prior[ids]
    if np.any(x0 < p.layout.lower[ids] + 0.08) or np.any(x0 > p.layout.upper[ids] - 0.08):
        return (prior, dict(status='bounds'))

    def calculate(x):
        if time.monotonic() > deadline - 2.0:
            raise TimeoutError
        joints.update(zip((names[j] for j in ids), x))
        pts = []
        extra = []
        for link in links:
            mesh = shape[link]
            T = robot.pose(joints, link)
            near, dist, face = trimesh.proximity.closest_point(mesh, ((center - T[:3, 3]) @ T[:3, :3])[None, :])
            point = T[:3, :3] @ near[0] + T[:3, 3] - center
            normal = T[:3, :3] @ mesh.face_normals[face[0]]
            h = (mesh.vertices @ T[2, :3]).min() + T[2, 3] - table
            pts.append(point)
            extra.append([dist[0] - radius - gap, h, -normal @ point / max(1e-07, dist[0])])
        return (np.asarray(pts), np.asarray(extra))

    def margins(pts):
        xy = pts[:, :2]
        sides = np.roll(xy, -1, axis=0) - xy
        cross = xy[:, 0] * sides[:, 1] - xy[:, 1] * sides[:, 0]
        return np.sign(cross.sum()) * cross / np.maximum(np.linalg.norm(sides, axis=1), 1e-06)
    prox = 'right_finger3_link4'
    guard = trimesh.Trimesh(*geo.meshes[geo.names.index(prox)], process=False)

    def cost(x):
        pts, d = calculate(x)
        shape_limits = []
        for i, link in enumerate(links):
            T = robot.pose(joints, link)
            verts = shape[link].vertices
            min_z = (verts @ T[2, :3]).min() + T[2, 3] - table
            shape_limits.append(18 * min(0.0, min_z - (0.0047 if i == 0 else 0.0039)))
        T = robot.pose(joints, prox)
        _, near, _ = trimesh.proximity.closest_point(guard, ((center - T[:3, 3]) @ T[:3, :3])[None, :])
        shape_limits.append(9 * min(0.0, near[0] - radius - gap + 0.0005))
        thumb = links[0]
        for alpha in [0.25, 0.5, 0.75]:
            q = np.asarray(opening).copy()
            q[ids] = q[ids] + alpha * (x - q[ids])
            pose = robot.pose(dict(zip(names, q)), thumb)
            shape_limits.append(10 * min(0.0, (shape[thumb].vertices @ pose[2, :3]).min() + pose[2, 3] - table - 0.0046))
        return np.r_[shape_limits, 3 * d[:, 0], 0.8 * (pts[:, 2] + depth), 1.3 * np.minimum(margins(pts) - 0.004, 0.0), 6 * np.minimum(d[:, 1] - 0.0045, 0.0), 0.006 * np.minimum(d[:, 2] - 0.65, 0.0), 0.006 * (x - x0)]
    try:
        before, old = calculate(x0)
        fit = least_squares(cost, x0, bounds=(np.maximum(p.layout.lower[ids] + 0.08, x0 - 0.07), np.minimum(p.layout.upper[ids] - 0.08, x0 + 0.07)), diff_step=0.001, max_nfev=14, gtol=2e-08)
        after, new = calculate(fit.x)
        proposal = prior.copy()
        proposal[ids] = fit.x
        valid = bool(np.all(np.isfinite(proposal)) and min(margins(after)) > min(margins(before)) + 0.00015 and (min(new[:, 2]) >= 0.5) and (max(abs(new[:, 0])) <= 0.002) and (max(after[:, 2]) < 0) and (min(new[:, 1]) >= 0.0035))
        directions = after[:, :2] / np.linalg.norm(after[:, :2], axis=1, keepdims=True)
        if np.max(np.min(directions @ directions.T, axis=1)) >= -0.5:
            valid = False
        report = dict(basic=valid, floor=(new[:, 1] * 1000).tolist(), normals=new[:, 2].tolist())
        for i, link in enumerate(links):
            if not valid:
                break
            for t in np.linspace(0.1, 1, 10):
                q = opening + t * (proposal - opening)
                T = robot.pose(dict(zip(names, q)), link)
                if (shape[link].vertices @ T[2, :3]).min() + T[2, 3] - table < (0.0043 if i == 0 else 0.0035):
                    valid = False
                    report.update(sweep=i)
                    break
            for suffix in ['link3', 'link4']:
                n = f'right_finger{i + 1}_' + suffix
                obj = trimesh.Trimesh(*geo.meshes[geo.names.index(n)], process=False)
                T = robot.pose(dict(zip(names, proposal)), n)
                _, dist, _ = trimesh.proximity.closest_point(obj, ((center - T[:3, 3]) @ T[:3, :3])[None, :])
                oldT = robot.pose(dict(zip(names, prior)), n)
                _, base, _ = trimesh.proximity.closest_point(obj, ((center - oldT[:3, 3]) @ oldT[:3, :3])[None, :])
                if dist[0] - radius < min(gap - 0.001, base[0] - radius) - 1e-05:
                    valid = False
                    report.update(prox=n)
        return (proposal if valid else prior, dict(status='balanced' if valid else 'original', initial_mm=(margins(before) * 1000).tolist(), proposed_mm=(margins(after) * 1000).tolist(), maximum_change=float(np.max(abs(fit.x - x0))), evaluations=fit.nfev, **report))
    except (TimeoutError, ValueError, np.linalg.LinAlgError):
        return (prior, dict(status='no_valid_solution'))
