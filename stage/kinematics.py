import math, time, xml.etree.ElementTree as ET
import numpy as np

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def axis_rotation(axis, angle):
    a = np.asarray(axis, float)
    a = a / np.linalg.norm(a)
    x, y, z = a
    K = np.array([[0, -z, y], [z, 0, -x], [-y, x, 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * (K @ K)

def fk(urdf, q):
    start = time.monotonic()
    root = ET.parse(urdf).getroot()
    joints = root.findall('joint')
    children = {j.find('child').get('link') for j in joints}
    links = {l.get('name') for l in root.findall('link')}
    T = {n: np.eye(4) for n in links - children}
    pending = joints.copy()
    while pending:
        changed = False
        for j in pending[:]:
            parent = j.find('parent').get('link')
            child = j.find('child').get('link')
            if parent not in T:
                continue
            origin = j.find('origin')
            xyz = [0, 0, 0] if origin is None else list(map(float, origin.get('xyz', '0 0 0').split()))
            rpy = [0, 0, 0] if origin is None else list(map(float, origin.get('rpy', '0 0 0').split()))
            mat = np.eye(4)
            mat[:3, 3] = xyz
            mat[:3, :3] = axis_rotation([0, 0, 1], rpy[2]) @ axis_rotation([0, 1, 0], rpy[1]) @ axis_rotation([1, 0, 0], rpy[0])
            a = j.find('axis')
            axis = np.array([1, 0, 0] if a is None else list(map(float, a.get('xyz').split())))
            val = q.get(j.get('name'), 0.0)
            mimic = j.find('mimic')
            if mimic is not None:
                val = q.get(mimic.get('joint'), 0.0) * float(mimic.get('multiplier', '1')) + float(mimic.get('offset', '0'))
            motion = np.eye(4)
            if j.get('type') in ('continuous', 'revolute'):
                motion[:3, :3] = axis_rotation(axis, val)
            elif j.get('type') == 'prismatic':
                motion[:3, 3] = axis * val
            T[child] = T[parent] @ mat @ motion
            pending.remove(j)
            changed = True
        if not changed:
            raise ValueError('URDF disconnected or cyclic')
    return {'status': 'ok', 'transforms': {n: m.tolist() for n, m in T.items()}, 'source_sha256': sha(urdf), 'convention': 'T_root_link, SI, column vectors', 'elapsed_s': time.monotonic() - start, 'collision_margin': None, 'collision_backend': 'unavailable'}

def ik(urdf, q, names, target_link, target_xyz, limits, iterations=60):
    start = time.monotonic()
    q = dict(q)
    best = None
    for k in range(iterations):
        result = fk(urdf, q)
        pos = np.array(result['transforms'][target_link])[:3, 3]
        error = np.array(target_xyz) - pos
        norm = float(np.linalg.norm(error))
        if best is None or norm < best[0]:
            best = (norm, q.copy())
        if norm < 0.001:
            break
        J = []
        for n in names:
            qt = q.copy()
            qt[n] = qt.get(n, 0.0) + 0.0001
            p = np.array(fk(urdf, qt)['transforms'][target_link])[:3, 3]
            J.append((p - pos) / 0.0001)
        J = np.array(J).T
        delta = J.T @ np.linalg.solve(J @ J.T + np.eye(3) * 0.0001, error)
        for n, d in zip(names, delta):
            q[n] = float(np.clip(q.get(n, 0.0) + np.clip(d, -0.1, 0.1), *limits[n]))
    return {'status': 'geometric_candidate' if best[0] < 0.001 else 'not_found', 'reason': 'Collision backend unavailable; not execution authorization', 'candidate': best[1], 'residual_m': best[0], 'constraint_margin': min((min(best[1].get(n, 0) - limits[n][0], limits[n][1] - best[1].get(n, 0)) for n in names)), 'elapsed_s': time.monotonic() - start, 'source_sha256': sha(urdf)}

def time_parameterize(start, end, duration, hz=20):
    if duration <= 0:
        raise ValueError('Positive duration required')
    n = max(2, math.ceil(duration * hz) + 1)
    a = np.asarray(start)
    b = np.asarray(end)
    u = np.linspace(0, 1, n)
    s = 3 * u * u - 2 * u * u * u
    return {'targets': (a[None, :] + s[:, None] * (b - a)[None, :]).tolist(), 'dt_s': duration / (n - 1), 'collision_checked': False, 'max_velocity': (1.5 * np.abs(b - a) / duration).tolist()}
import hashlib, struct
from pathlib import Path
from scipy.spatial.transform import Rotation

class Robot:

    def __init__(self, path):
        expected = '14ba7ae6298a2e4fc0511345e0208050e53ec22c34c9aefa4f1bb8a5574ab47a'
        if hashlib.sha256(path.read_bytes()).hexdigest() != expected:
            raise ValueError('Robot model hash mismatch')
        root = ET.parse(path).getroot()
        self.joints = {}
        for j in root.findall('joint'):
            if j.find('parent') is None:
                continue
            o = j.find('origin')
            a = j.find('axis')
            T = np.eye(4)
            if o is not None:
                T[:3, 3] = np.fromstring(o.get('xyz', '0 0 0'), sep=' ')
                T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(o.get('rpy', '0 0 0'), sep=' ')).as_matrix()
            self.joints[j.find('child').get('link')] = (j.find('parent').get('link'), j.get('name'), j.get('type'), T, np.array([1.0, 0, 0]) if a is None else np.fromstring(a.get('xyz'), sep=' '))

    def pose(self, q, link='right_palm_link'):
        chain = []
        while link in self.joints:
            node = self.joints[link]
            chain.append(node)
            link = node[0]
        T = np.eye(4)
        for _, name, kind, origin, axis in reversed(chain):
            T = T @ origin
            if kind in ('revolute', 'continuous'):
                M = np.eye(4)
                M[:3, :3] = Rotation.from_rotvec(axis * q.get(name, 0.0)).as_matrix()
                T = T @ M
            elif kind == 'prismatic':
                T[:3, 3] += T[:3, :3] @ axis * q.get(name, 0.0)
        return T

def hand_bounds(urdf):
    root = ET.parse(urdf).getroot()
    result = []
    for link in root.findall('link'):
        name = link.get('name')
        if not (name.startswith(('right_finger', 'left_finger')) or name in ('right_palm_link', 'left_palm_link')):
            continue
        for collision in link.findall('collision'):
            mesh = collision.find('geometry/mesh')
            if mesh is None:
                raise ValueError('Unimplemented collision geometry')
            path = (Path(urdf).parent / mesh.get('filename')).resolve()
            data = path.read_bytes()
            n = struct.unpack('<I', data[80:84])[0]
            if len(data) != 84 + 50 * n:
                raise ValueError('Expected nominal binary STL')
            raw = np.frombuffer(data, dtype=np.dtype([('normal', '<f4', (3,)), ('vertices', '<f4', (3, 3)), ('attr', '<u2')]), offset=84, count=n)
            pts = raw['vertices'].reshape(-1, 3).astype(float)
            pts *= np.fromstring(mesh.get('scale', '1 1 1'), sep=' ')
            origin = collision.find('origin')
            if origin is not None:
                R = Rotation.from_euler('xyz', np.fromstring(origin.get('rpy', '0 0 0'), sep=' ')).as_matrix()
                xyz = np.fromstring(origin.get('xyz', '0 0 0'), sep=' ')
                pts = pts @ R.T + xyz
            result.append((name, pts.min(axis=0), pts.max(axis=0)))
    return result

def minimum_hand_z(robot, bounds, measured):
    height = float('inf')
    for name, lower, upper in bounds:
        pose = robot.pose(measured, name)
        axis = pose[2, :3]
        corner = np.where(axis >= 0, lower, upper)
        height = min(height, float(axis @ corner + pose[2, 3]))
    return height
