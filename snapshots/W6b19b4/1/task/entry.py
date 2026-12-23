"""Vision-guided golf-ball pick and place controller.

Only public RGB, measured joints, the previous command, and the supplied nominal
robot model are used.  All coordinates are recomputed for every episode.
"""
from pathlib import Path
import math
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation

from kinematics import Robot
from optics import F, SF, ORIGIN, ROT, base, project

ROOT = Path(__file__).resolve().parents[1]
URDF = (ROOT / "robot/urdf/Multi_UR5_wuji_with_flange.urdf").resolve()


class Controller:
    def __init__(self, layout):
        self.layout = layout
        self.robot = Robot(URDF)
        self.names = tuple(layout.names)
        self.ri = np.array([self.names.index(n) for n in layout.groups["right_arm"]])
        self.rh = {n: self.names.index(n) for n in layout.groups["right_hand"]}
        self.started = False
        self.ready = False
        self.waiting = 0
        self.state = "observe"
        self.age = 0
        self.handoff_age = 0
        self.retry = 0
        self.last_prefix_rgb = None
        self.source_uv = None
        self.source_patch = None
        self.ball = None
        self.goal = None
        self.box_rect = None
        self.way = {}
        self.sequence = []
        cv2.setNumThreads(1)

    def prefix(self, obs, tick, last):
        # Keeping the last public frame is useful if the takeover frame is blurred.
        self.last_prefix_rgb = obs.rgb
        return None

    @staticmethod
    def _gray(im):
        return cv2.cvtColor(im, cv2.COLOR_RGB2GRAY)

    @staticmethod
    def _hsv(im):
        return cv2.cvtColor(im, cv2.COLOR_RGB2HSV)

    @staticmethod
    def _circles(im, lo, hi, p2, dist=8):
        g = Controller._gray(im)
        g = cv2.GaussianBlur(g, (3, 3), 0.65)
        z = cv2.HoughCircles(g, cv2.HOUGH_GRADIENT, 1.0, dist,
                             param1=90, param2=p2,
                             minRadius=lo, maxRadius=hi)
        if z is None:
            return np.empty((0, 3), float)
        return np.asarray(z[0], float)

    @staticmethod
    def _disc_stats(im, u, v, r):
        h, w = im.shape[:2]
        x0, x1 = max(0, int(u-r-2)), min(w, int(u+r+3))
        y0, y1 = max(0, int(v-r-2)), min(h, int(v+r+3))
        if x1 <= x0 or y1 <= y0:
            return 255., 0., 0., 0.
        yy, xx = np.ogrid[y0:y1, x0:x1]
        d2 = (xx-u)**2 + (yy-v)**2
        inside = d2 <= (max(2., .72*r))**2
        ring = (d2 >= (1.02*r)**2) & (d2 <= (1.42*r)**2)
        hsv = Controller._hsv(im[y0:y1, x0:x1])
        gry = Controller._gray(im[y0:y1, x0:x1])
        if not inside.any():
            return 255., 0., 0., 0.
        sat = float(np.median(hsv[..., 1][inside]))
        val = float(np.median(hsv[..., 2][inside]))
        std = float(np.std(gry[inside]))
        contrast = abs(float(np.mean(gry[inside])) -
                       float(np.mean(gry[ring]))) if ring.any() else 0.
        return sat, val, std, contrast

    @staticmethod
    def _overhead_to_base(u, v, bz):
        wz = .75 + float(bz)
        den = 1.8 - wz
        wx = (float(u)-320.) * den / F
        wy = (240.-float(v)) * den / F
        return np.array([wy+.43, .5-wx, float(bz)], float)

    def _find_box(self, overhead, circles):
        hsv = self._hsv(overhead)
        # The supplied container is a large low-red/orange cardboard component.
        mask = cv2.inRange(hsv, np.array([3, 25, 35], np.uint8),
                          np.array([42, 255, 255], np.uint8))
        mask[350:, :] = 0
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE,
                                np.ones((9, 9), np.uint8))
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask)
        choices = []
        for k in range(1, n):
            x, y, w, h, area = map(int, st[k])
            if area < 1200 or w < 65 or h < 55:
                continue
            # Reject colored walls/background running out of the image.
            edge = (x <= 2) + (y <= 2) + (x+w >= 638) + (y+h >= 348)
            fill = area / float(w*h)
            score = area * min(fill, .55) - 5000*edge
            choices.append((score, (x, y, w, h)))
        if not choices:
            # Geometric contour fallback under unusual illumination.
            e = cv2.Canny(self._gray(overhead), 50, 130)
            e[360:, :] = 0
            contours, _ = cv2.findContours(e, cv2.RETR_LIST,
                                           cv2.CHAIN_APPROX_SIMPLE)
            for c in contours:
                x, y, w, h = cv2.boundingRect(c)
                if w >= 90 and h >= 60 and w*h >= 7000:
                    choices.append((cv2.contourArea(c), (x, y, w, h)))
        if not choices:
            return None, None
        rect = max(choices, key=lambda z: z[0])[1]
        x, y, w, h = rect
        # Four well-inset floor points; choose the one furthest from visible
        # small balls, in particular the already delivered first ball.
        candidates = np.array([[x+.28*w, y+.28*h], [x+.28*w, y+.68*h],
                               [x+.70*w, y+.28*h], [x+.70*w, y+.68*h]])
        inside = []
        for c in circles:
            u, v, r = c
            if x+.08*w < u < x+.92*w and y+.08*h < v < y+.92*h:
                s, val, sd, con = self._disc_stats(overhead, u, v, r)
                if 5.5 <= r <= 16 and (con > 5 or sd > 8):
                    inside.append(c[:2])
        if inside:
            pts = np.asarray(inside)
            clearance = np.min(np.linalg.norm(candidates[:, None, :] -
                                               pts[None, :, :], axis=2), axis=1)
            uv = candidates[int(np.argmax(clearance))]
        else:
            # Prefix normally places the first ball toward the lower/right
            # half; this is also the corner with the clearest arm approach.
            uv = candidates[0]
        return rect, uv

    def _detect(self, rgb):
        needed = ("cam_overhead", "cam_stereo_left", "cam_stereo_right")
        if any(k not in rgb for k in needed):
            return None
        oh, il, ir = (rgb[k] for k in needed)
        if any((not isinstance(x, np.ndarray) or x.shape != (480, 640, 3))
               for x in (oh, il, ir)):
            return None
        co = self._circles(oh, 6, 16, 12, 9)
        cl = self._circles(il, 3, 10, 8, 7)
        cr = self._circles(ir, 3, 10, 8, 7)
        proposals = []
        for c in co:
            u, v, r = c
            if not (18 < u < 622 and 18 < v < 345):
                continue
            sat, val, sd, con = self._disc_stats(oh, u, v, r)
            if sat > 85 or val < 65:
                continue
            p0 = self._overhead_to_base(u, v, .021)
            pl = np.asarray(project(p0, "cam_stereo_left"))
            pr = np.asarray(project(p0, "cam_stereo_right"))
            ls = [z for z in cl if np.linalg.norm(z[:2]-pl) < 32]
            rs = [z for z in cr if np.linalg.norm(z[:2]-pr) < 32]
            best = None
            for l in ls:
                sl, vl, sdl, col = self._disc_stats(il, *l)
                if sl > 90 or vl < 55:
                    continue
                for rr in rs:
                    sr, vr, sdr, cor = self._disc_stats(ir, *rr)
                    disp = float(l[0]-rr[0])
                    if sr > 90 or vr < 55 or not (18 < disp < 45):
                        continue
                    if abs(l[1]-rr[1]) > 4.5:
                        continue
                    zc = SF*.12/disp
                    xc = (l[0]-320.)*zc/SF
                    yc = ((l[1]+rr[1])*.5-240.)*zc/SF
                    ps = base(ORIGIN + ROT @ np.array([xc, yc, zc]))
                    if not (-.05 < ps[2] < .10):
                        continue
                    score = (.85*np.linalg.norm(l[:2]-pl) +
                             .85*np.linalg.norm(rr[:2]-pr) +
                             1.7*abs(l[1]-rr[1]) +
                             1.5*abs(l[2]-rr[2]) +
                             1.2*abs(l[2]-5.3) +
                             .035*(sl+sr) - .04*(sdl+sdr))
                    if best is None or score < best[0]:
                        best = (score, ps, l, rr)
            base_score = (2.4*abs(r-9.6) + .075*sat -
                          .12*con - .035*sd)
            if best is not None:
                proposals.append((base_score+best[0], c, best[1]))
            else:
                proposals.append((base_score+45., c, None))
        if not proposals:
            return None
        score, c, ps = min(proposals, key=lambda z: z[0])
        # Require stereo for normal operation.  A strong overhead-only
        # candidate can be used after repeated frames, but never a saturated
        # tennis/ping-pong candidate.
        bz = .021 if ps is None else float(np.clip(ps[2], -.020, .075))
        po = self._overhead_to_base(c[0], c[1], bz)
        if ps is not None:
            po[:2] = .80*po[:2] + .20*np.asarray(ps[:2])
        po[2] = bz
        # Broad physical workspace sanity check.
        if not (.30 < po[0] < 1.02 and -.10 < po[1] < 1.02):
            return None
        allc = self._circles(oh, 6, 44, 14, 14)
        rect, guv = self._find_box(oh, allc)
        if rect is None:
            return None
        goal = self._overhead_to_base(guv[0], guv[1], bz + .006)
        x, y, w, h = rect
        rad = 17
        uu, vv = int(round(c[0])), int(round(c[1]))
        gray = self._gray(oh)
        patch = gray[max(0, vv-rad):min(480, vv+rad+1),
                     max(0, uu-rad):min(640, uu+rad+1)].copy()
        return po, goal, c[:2].copy(), patch, rect

    def _solve(self, seed, xyz, Rtar, tries=1):
        seed = np.asarray(seed, float)
        qdict = dict(zip(self.names, seed))
        lo = np.asarray(self.layout.lower, float)[self.ri] + 1e-6
        hi = np.asarray(self.layout.upper, float)[self.ri] - 1e-6

        def residual(a):
            for n, v in zip(self.layout.groups["right_arm"], a):
                qdict[n] = float(v)
            T = self.robot.pose(qdict, "right_palm_link")
            er = Rotation.from_matrix(Rtar @ T[:3, :3].T).as_rotvec()
            return np.r_[12.*(T[:3, 3]-xyz), er]

        starts = [np.clip(seed[self.ri], lo, hi)]
        if tries > 1:
            canonical = np.array([1.7, -.9, 1.0, -.4, 2.2, 0.0])
            starts.append(np.clip(canonical, lo, hi))
            rng = np.random.default_rng(941)
            for _ in range(tries-2):
                starts.append(np.clip(starts[0]+rng.normal(0, .55, 6), lo, hi))
        best = None
        for s in starts:
            z = least_squares(residual, s, bounds=(lo, hi),
                              max_nfev=350, ftol=2e-9, xtol=2e-9,
                              gtol=2e-9)
            cost = float(np.linalg.norm(residual(z.x)))
            # Prefer the continuous branch unless another is much more exact.
            merit = cost + .002*np.linalg.norm(z.x-starts[0])
            if best is None or merit < best[0]:
                best = (merit, cost, z.x.copy())
        out = seed.copy()
        out[self.ri] = best[2]
        return out, best[1]

    def _plan(self, q):
        b = self.ball
        g = self.goal
        c = np.array([.070, 0., .100])
        # local x points down and local z points horizontally into the ball.
        Rs = np.array([[0., 0., 1.], [0., 1., 0.], [-1., 0., 0.]])
        down = np.array([0., 0., -1.])
        horiz = np.array([1., 0., 0.])
        xc = .857492925*horiz + .514495755*down
        zc = -.514495755*horiz + .857492925*down
        yc = np.cross(zc, xc)
        Rd = np.column_stack((xc, yc, zc))

        final = b - Rs @ c
        targets = [
            ("high", np.array([final[0], final[1], b[2]+.48]), Rs, 4),
            ("above", np.array([final[0], final[1], b[2]+.20]), Rs, 1),
            ("near", b - Rs @ np.array([.110, 0., .100]), Rs, 1),
            ("final", final, Rs, 1),
            ("lift", final + np.array([-.080, 0., .220]), Rs, 1),
        ]
        low = g - Rd @ c
        targets += [
            ("carry", low + np.array([0., 0., .245]), Rd, 4),
            ("drop_mid", low + np.array([0., 0., .105]), Rd, 1),
            ("drop_low", low, Rd, 1),
            ("retreat", low + np.array([0., 0., .255]), Rd, 1),
        ]
        cur = np.asarray(q, float).copy()
        costs = {}
        for name, p, R, tries in targets:
            cur, cost = self._solve(cur, p, R, tries)
            self.way[name] = cur.copy()
            costs[name] = cost
        # A gross IK failure is safer to reject than to make an unrelated move.
        critical = ("high", "above", "near", "final", "lift",
                    "drop_mid", "drop_low", "retreat")
        if any(costs[k] > .16 for k in critical):
            raise RuntimeError("no safe geometric instruction")
        park = cur.copy()
        if self.layout.initial_target is not None:
            park[self.ri] = np.asarray(self.layout.initial_target)[self.ri]
        else:
            park[self.ri] = np.asarray(q)[self.ri]
        self.way["park"] = park
        self.sequence = [
            ("high", .48, 12, 150),
            ("above", .52, 8, 100),
            ("near", .54, 8, 70),
            ("final", .56, 10, 70),
            ("close", .90, 34, 75),
            ("lift", .90, 12, 100),
            ("verify", .90, 12, 30),
            ("carry", .90, 10, 170),
            ("drop_mid", .90, 8, 90),
            ("drop_low", .90, 12, 90),
            ("release", .20, 32, 55),
            ("retreat", .20, 10, 110),
            ("park", .05, 12, 160),
            ("stable", .05, 15, 50),
        ]
        self.pos = 0
        self.state, self.hand_t, self.min_age, self.max_age = self.sequence[0]
        self.age = 0

    def _hand_values(self, t):
        t = float(np.clip(t, 0., 1.))
        d = {}
        d["right_finger1_joint1"] = .10 + .70*t
        for i in range(2, 6):
            d[f"right_finger{i}_joint1"] = .80*t
        for i in range(1, 6):
            d[f"right_finger{i}_joint2"] = 0.
            d[f"right_finger{i}_joint3"] = 1.10*t
            d[f"right_finger{i}_joint4"] = 1.10*t
        return d

    def _source_still_present(self, rgb):
        if self.source_uv is None or "cam_overhead" not in rgb:
            return False
        im = rgb["cam_overhead"]
        circles = self._circles(im, 6, 15, 10, 8)
        u0, v0 = self.source_uv
        near = []
        for c in circles:
            if np.linalg.norm(c[:2]-self.source_uv) <= 13:
                sat, val, sd, con = self._disc_stats(im, *c)
                if sat < 80 and val > 60:
                    near.append(c)
        if not near or self.source_patch is None:
            return False
        r = 17
        u, v = int(round(u0)), int(round(v0))
        now = self._gray(im)[max(0, v-r):min(480, v+r+1),
                             max(0, u-r):min(640, u+r+1)]
        if now.shape != self.source_patch.shape or now.size < 100:
            return False
        a = self.source_patch.astype(float).ravel()
        z = now.astype(float).ravel()
        a -= a.mean(); z -= z.mean()
        corr = float(a@z/(np.linalg.norm(a)*np.linalg.norm(z)+1e-9))
        return corr > .67

    def _advance(self):
        self.pos += 1
        if self.pos >= len(self.sequence):
            self.state = "done"
            self.age = 0
            return
        self.state, self.hand_t, self.min_age, self.max_age = self.sequence[self.pos]
        self.age = 0

    def _state_arm_key(self):
        if self.state in self.way:
            return self.state
        if self.state in ("close",):
            return "final"
        if self.state in ("verify",):
            return "lift"
        if self.state in ("release",):
            return "drop_low"
        if self.state in ("stable", "done"):
            return "park"
        return "high"

    def step(self, obs, tick, last):
        q = np.asarray(obs.q, float)
        last = np.asarray(last, float)
        D = len(self.names)
        if q.shape != (D,) or last.shape != (D,) or not np.isfinite(q).all() or not np.isfinite(last).all():
            raise RuntimeError("invalid public joint observation")

        if not self.ready:
            found = self._detect(obs.rgb)
            if found is None and self.last_prefix_rgb is not None:
                found = self._detect(self.last_prefix_rgb)
            if found is None:
                self.waiting += 1
                if self.waiting > 30:
                    raise RuntimeError("no safe visual target")
                return last.astype(np.float32)[None, :], False, False
            self.ball, self.goal, self.source_uv, self.source_patch, self.box_rect = found
            self._plan(q)
            self.ready = True

        self.age += 1
        key = self._state_arm_key()
        nominal = last.copy()
        nominal[self.ri] = self.way[key][self.ri]

        # Hand commands are deliberately rate limited.  Contact can make the
        # measured fingers lag; commands continue from the actual last command,
        # never from an assumed contact state.
        hv = self._hand_values(self.hand_t)
        for name, desired in hv.items():
            if name not in self.rh:
                continue
            i = self.rh[name]
            desired = float(np.clip(desired, self.layout.lower[i], self.layout.upper[i]))
            nominal[i] = last[i] + np.clip(desired-last[i], -.026, .026)

        arm_err = float(np.max(np.abs(q[self.ri]-self.way[key][self.ri])))
        hand_err = 0.
        for name, desired in hv.items():
            if name in self.rh:
                i = self.rh[name]
                desired = np.clip(desired, self.layout.lower[i], self.layout.upper[i])
                hand_err = max(hand_err, abs(last[i]-desired))

        # High-confidence visual evidence of a missed pickup permits one
        # autonomous retry.  Opening occurs only if the original golf ball is
        # both re-detected as a circle and correlated with its original patch.
        if self.state == "verify" and self.age >= self.min_age:
            if self.retry == 0 and self._source_still_present(obs.rgb):
                self.retry = 1
                # Reuse a safe reverse of the approach; first open while lifted.
                retry = [
                    ("retry_open", .20, 30, 55),
                    ("above", .52, 8, 100),
                    ("near", .54, 8, 70),
                    ("final", .56, 10, 70),
                    ("close", .92, 36, 80),
                    ("lift", .92, 12, 100),
                    ("verify", .92, 10, 25),
                ]
                tail = self.sequence[self.pos+1:]
                self.sequence = self.sequence[:self.pos+1] + retry + tail
                self._advance()
            else:
                self._advance()
        elif self.state == "retry_open":
            # retry_open holds the lifted pose
            if self.age >= self.min_age and hand_err < .06:
                self._advance()
            elif self.age >= self.max_age:
                self._advance()
        elif self.state not in ("done", "verify"):
            reached = arm_err < .055
            hand_ok = (hand_err < .055 or self.state in ("close", "release"))
            if self.age >= self.min_age and reached and hand_ok:
                self._advance()
            elif self.age >= self.max_age:
                # Do not leave a placement pose before the arm got there.
                if self.state in ("final", "drop_low") and arm_err >= .09:
                    raise RuntimeError("arm failed to reach safe pose")
                self._advance()

        intent = bool(self.state == "release")
        if self.state == "done":
            self.handoff_age += 1
        handoff = bool(self.state == "done" and self.handoff_age >= 1 and int(tick) <= 1169)
        nominal = np.asarray(nominal, np.float32)
        # Do not silently clip arm IK.  Hand values above were explicitly
        # limited; this final check converts model/config errors into refusal.
        if (np.any(nominal < self.layout.lower) or
                np.any(nominal > self.layout.upper) or
                not np.isfinite(nominal).all()):
            raise RuntimeError("no legal command")
        return nominal[None, :], intent, handoff
