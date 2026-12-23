from pathlib import Path
import itertools, json, xml.etree.ElementTree as ET
import numpy as np
from scipy.spatial.transform import Rotation
import trimesh, fcl
import hashlib

def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def digest(v):
    return hashlib.sha256(json.dumps(v, sort_keys=True).encode()).hexdigest()

def origin(node):
    T = np.eye(4)
    if node is not None:
        T[:3, 3] = np.fromstring(node.get('xyz', '0 0 0'), sep=' ')
        T[:3, :3] = Rotation.from_euler('xyz', np.fromstring(node.get('rpy', '0 0 0'), sep=' ')).as_matrix()
    return T

def group(name):
    if name.startswith(('right_finger', 'right_palm')):
        return 'right_hand'
    if name.startswith(('left_finger', 'left_palm')):
        return 'left_hand'
    return 'left_arm' if name.startswith(('L_', 'l_')) else 'right_arm'

class Geometry:

    def __init__(self, path):
        self.path = Path(path)
        if sha(path) != '14ba7ae6298a2e4fc0511345e0208050e53ec22c34c9aefa4f1bb8a5574ab47a':
            raise ValueError('Robot model drift')
        root = ET.parse(path).getroot()
        self.joints = []
        self.required = []
        components = {l.get('name'): l.get('name') for l in root.findall('link')}

        def find(x):
            while components[x] != x:
                x = components[x]
            return x
        edges = []
        for j in root.findall('joint'):
            if j.find('parent') is None:
                continue
            a = j.find('parent').get('link')
            b = j.find('child').get('link')
            kind = j.get('type')
            name = j.get('name')
            axis = j.find('axis')
            v = np.array([1.0, 0, 0]) if axis is None else np.fromstring(axis.get('xyz'), sep=' ')
            self.joints.append((a, b, name, kind, origin(j.find('origin')), v))
            if kind == 'fixed':
                components[find(b)] = find(a)
            else:
                self.required.append(name)
                edges.append((a, b))
        self.components = {n: find(n) for n in components}
        self.adjacent = {frozenset((find(a), find(b))) for a, b in edges}
        children = {x[1] for x in self.joints}
        self.roots = [n for n in components if n not in children]
        ordered = []
        done = set(self.roots)
        pending = self.joints.copy()
        while pending:
            ready = [j for j in pending if j[0] in done]
            if not ready:
                raise ValueError('Cyclic/disconnected kinematic chain')
            for j in ready:
                ordered.append(j)
                done.add(j[1])
                pending.remove(j)
        self.joints = ordered
        self.meshes = []
        self.names = []
        self.models = []
        self.bounds = []
        self.hashes = {path.name: sha(path)}
        for l in root.findall('link'):
            for ci, c in enumerate(l.findall('collision')):
                m = c.find('geometry/mesh')
                if m is None:
                    raise ValueError('Unsupported nominal collision primitive')
                mp = (path.parent / m.get('filename')).resolve()
                mesh = trimesh.load(mp, force='mesh', process=False)
                vertices = np.asarray(mesh.vertices) * np.fromstring(m.get('scale', '1 1 1'), sep=' ')
                T = origin(c.find('origin'))
                vertices = vertices @ T[:3, :3].T + T[:3, 3]
                model = fcl.BVHModel()
                model.beginModel(len(vertices), len(mesh.faces))
                model.addSubModel(vertices, np.asarray(mesh.faces, dtype=np.int32))
                model.endModel()
                self.names.append(l.get('name'))
                self.meshes.append((vertices, np.asarray(mesh.faces)))
                self.models.append(model)
                self.bounds.append((vertices.min(0), vertices.max(0)))
                self.hashes[str(mp.relative_to(path.parent.parent))] = sha(mp)
        self.bounds = np.asarray(self.bounds)
        self.pairs = []
        self.excluded = []
        for i, j in itertools.combinations(range(len(self.names)), 2):
            a, b = (self.names[i], self.names[j])
            ga, gb = (group(a), group(b))
            ca, cb = (find(a), find(b))
            reason = None
            if ca == cb:
                reason = '同一固定刚体组件，装配网格可重叠'
            elif frozenset((ca, cb)) in self.adjacent:
                reason = '固定组件收缩后的直接相邻运动关节，设计连接'
            elif ga == gb and ga.endswith('_hand'):
                reason = '同一只手内部指间接触不在本轮M自碰撞覆盖，抓持接触另记'
            if reason:
                self.excluded.append(dict(pair=[a, b], reason=reason))
            else:
                self.pairs.append((i, j))
        self.pairs = np.array(self.pairs, dtype=int)
        self.centers = self.bounds.mean(1)
        self.half = (self.bounds[:, 1] - self.bounds[:, 0]) / 2
        self.definition = {'version': 'nominal', 'urdf_sha256': sha(path), 'mesh_hashes': self.hashes, 'pairs': [[self.names[i], self.names[j]] for i, j in self.pairs], 'excluded': self.excluded, 'sampling': 'all recorded pre-action q at20Hz; between-frame motion unknown, no interpolated pass', 'intersection': 'FCL BVH triangle surface intersection; nominal collision meshes, no force evidence', 'coverage': 'both hands versus both arms, cross hands, cross arms, same-arm nonadjacent rigid components', 'withdrawal': 'every participating hand gap>40mm and palm distance>150mm for10measured ticks beforeH; ball upper radius55mm+geometry15mm', 'table_box': 'not part of self-intersection M; separate diagnostics; object grasp contacts allowed'}
        self.definition_hash = digest(self.definition)

    def validate(self, names, qs):
        if len(names) != len(set(names)) or set(names) != set(self.required):
            raise ValueError('Joint mapping missing/extra/duplicate')
        if qs.ndim != 2 or qs.shape[1] != len(names) or (not np.isfinite(qs).all()):
            raise ValueError('Invalid measured q/frame dimensions')

    def poses(self, q):
        if set(q) != set(self.required):
            raise ValueError('Joint mapping mismatch')
        out = {n: np.eye(4) for n in self.roots}
        for a, b, n, kind, T, axis in self.joints:
            M = np.eye(4)
            if kind in ('revolute', 'continuous'):
                M[:3, :3] = Rotation.from_rotvec(axis * q[n]).as_matrix()
            elif kind == 'prismatic':
                M[:3, 3] = axis * q[n]
            out[b] = out[a] @ T @ M
        return out

    def check(self, q, minimum=False):
        poses = self.poses(q)
        Ts = np.array([poses[n] for n in self.names])
        R = Ts[:, :3, :3]
        t = Ts[:, :3, 3]
        centers = np.einsum('nij,nj->ni', R, self.centers) + t
        half = np.einsum('nij,nj->ni', np.abs(R), self.half)
        lo = centers - half
        hi = centers + half
        i, j = self.pairs.T
        gaps = np.maximum(np.maximum(lo[i] - hi[j], lo[j] - hi[i]), 0)
        lower = np.linalg.norm(gaps, axis=1)
        ids = np.argsort(lower) if minimum else np.flatnonzero(lower <= 1e-10)
        objects = {}
        collisions = []
        best = float('inf')
        closest = None

        def obj(k):
            if k not in objects:
                objects[k] = fcl.CollisionObject(self.models[k], fcl.Transform(R[k], t[k]))
            return objects[k]
        for k in ids:
            if minimum and lower[k] > best + 1e-10:
                break
            a, b = self.pairs[k]
            result = fcl.CollisionResult()
            fcl.collide(obj(a), obj(b), fcl.CollisionRequest(num_max_contacts=1, enable_contact=True), result)
            if result.is_collision:
                collisions.append([self.names[a], self.names[b]])
                best = 0.0
                closest = collisions[-1]
            elif minimum:
                d = float(fcl.distance(obj(a), obj(b), fcl.DistanceRequest(), fcl.DistanceResult()))
                if 0 <= d < best:
                    best = d
                    closest = [self.names[a], self.names[b]]
        return dict(intersections=collisions, minimum_surface_gap_m=None if not np.isfinite(best) else best, closest=closest, broadphase_count=int(np.sum(lower <= 1e-10)))
