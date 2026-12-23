import numpy as np, time
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from collision import Geometry

class Routes:

    def __init__(self, robot, urdf):
        self.robot = robot
        self.geometry = Geometry(urdf)

    def solve(self, q, arm, seed, xyz, R, lo, hi):

        def residual(x):
            d = q.copy()
            d.update(zip(arm, x))
            T = self.robot.pose(d)
            return np.r_[T[:3, 3] - xyz, 0.15 * Rotation.from_matrix(R.T @ T[:3, :3]).as_rotvec()]
        fit = least_squares(residual, np.clip(seed, lo + 1e-06, hi - 1e-06), bounds=(lo, hi), max_nfev=90, ftol=1e-07, xtol=1e-07, gtol=1e-07)
        e = residual(fit.x)
        return fit.x if np.linalg.norm(e[:3]) < 0.004 and np.linalg.norm(e[3:]) / 0.15 < 0.07 else None

    def segment(self, q, arm, a, b, step=0.07):
        count = max(2, int(np.ceil(np.max(np.abs(b - a)) / step)) + 1)
        for u in np.linspace(0, 1, count):
            d = q.copy()
            d.update(zip(arm, (1 - u) * a + u * b))
            if self.geometry.check(d)['intersections']:
                self.last_reject = dict(kind='self_intersection', u=float(u), pairs=self.geometry.check(d)['intersections'])
                return False
        return True

    def plan(self, q, arm, lo, hi, C, B, prior, allow_yaw=True, seconds=25):
        begin = time.monotonic()
        seed = np.array([q[n] for n in arm])
        original = np.array(prior['orientation'])
        local = np.array(prior['held_visual_center'])
        away = C[:2] - B[:2]
        old = -original @ local
        base = float(np.arctan2(away[1], away[0]) - np.arctan2(old[1], old[0]))
        yaw_offsets = [0.0] if not allow_yaw else [0.0, np.pi / 6, -np.pi / 6, np.pi / 3, -np.pi / 3, np.pi / 2, -np.pi / 2, 2 * np.pi / 3, -2 * np.pi / 3, 5 * np.pi / 6, -5 * np.pi / 6, np.pi]
        seeds = [seed.copy()]
        for flip in (-1, 1):
            s = seed.copy()
            s[3] += flip * np.pi
            s[4] *= -1
            s[5] += flip * np.pi
            seeds.append(s)
        for elbow in (-1, 1):
            for wrist in (-1, 1):
                s = seed.copy()
                s[1] += elbow * 0.9
                s[2] *= -1
                s[3] += wrist * 1.6
                s[4] = -s[4]
                seeds.append(s)
        checked = []
        valid = []
        for offset_yaw in yaw_offsets:
            R = Rotation.from_euler('z', base + offset_yaw).as_matrix() @ original
            offset = -R @ local + np.array([0, 0, -0.01])
            approach = C + offset + np.array([0, 0, 0.3])
            capture = C + offset
            for k, s in enumerate(seeds):
                if time.monotonic() - begin > seconds:
                    break
                x = self.solve(q, arm, s, approach, R, lo, hi)
                rec = dict(yaw_offset_rad=float(offset_yaw), seed=k, endpoint_found=x is not None, approach_path=False, downstream=False)
                if x is not None and self.segment(q, arm, seed, x):
                    rec['approach_path'] = True
                    chain = [x]
                    points = [capture, capture + np.array([0, 0, 0.07]), np.r_[capture[:2], max(capture[2] + 0.07, B[2] + 0.23)]]
                    transport = B - R @ local
                    transport[2] = max(B[2] + 0.25, transport[2] + 0.09)
                    points.append(transport)
                    qq = q.copy()
                    prev = x
                    ok = True
                    for i, point in enumerate(points):
                        if i >= 1:
                            qq.update(prior['closed_hand'])
                        nxt = self.solve(qq, arm, prev, point, R, lo, hi)
                        if nxt is None or not self.segment(qq, arm, prev, nxt):
                            rec['rejected_stage'] = i
                            rec['reason'] = 'no_endpoint' if nxt is None else self.last_reject
                            ok = False
                            break
                        chain.append(nxt)
                        prev = nxt
                    rec['downstream'] = ok
                    if ok:
                        cost = float(np.sum([np.max(np.abs(b - a)) for a, b in zip([seed] + chain, chain)]))
                        valid.append(dict(R=R, approach_q=x, chain=chain, yaw_offset_rad=float(offset_yaw), cost_rad=cost, seed=k))
                checked.append(rec)
            if valid:
                break
            if time.monotonic() - begin > seconds:
                break
        result = min(valid, key=lambda x: x['cost_rad']) if valid else None
        return (result, dict(candidates=checked, elapsed_s=time.monotonic() - begin, success=result is not None, scope='finite endpoint seeds and joint-linear segments, samples<=0.07rad; nominal pre-action feasibility only'))
