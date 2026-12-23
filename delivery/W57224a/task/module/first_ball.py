from pathlib import Path
import json, numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
from hold import Policy as Hold
from kinematics import Robot, hand_bounds, minimum_hand_z
from routes import Routes
from box_tracker import BoxTracker, current_rim
import cv2
from vision import orange, box, wrist_ball, multiview
from stereo_surface import StereoSurface
from support_source import SupportSource
from safety import select as checked_reference
from mesh_arm_route import fit_local, segment

def current_border(image, proposal):
    from vision import world, F
    pos = np.array(proposal['center'])
    axes = np.asarray(proposal['axes_xy'])
    half = np.array(proposal['dimensions_m']) / 2
    if pos.shape != (3,) or axes.shape != (2, 2) or half.shape != (2,):
        return (None, [])
    corners = np.array([world(pos + np.r_[axes @ (half * sign), 0.0]) for sign in ([1, 1], [-1, 1], [-1, -1], [1, -1])])
    if not np.isfinite(corners).all() or np.any(corners[:, 2] >= 1.6):
        return (None, [])
    points = corners[:, :2] * [F, -F] / (1.8 - corners[:, 2:3]) + [320, 240]
    if np.any(points < 12) or np.any(points > [627, 467]):
        return (None, [])
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    edge = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 30, 80)
    dist = cv2.distanceTransform(255 - edge, cv2.DIST_L2, 3)
    fractions = []
    corrected = []
    for a, b in zip(points, np.roll(points, -1, axis=0)):
        v = b - a
        n = np.array([-v[1], v[0]]) / np.linalg.norm(v)
        px = a + np.linspace(0.06, 0.94, 48)[:, None] * v
        shift = np.arange(-10, 11)
        ix = np.rint(px[None] + shift[:, None, None] * n).astype(int)
        scores = (dist[ix[:, :, 1], ix[:, :, 0]] <= 2).mean(1)
        k = np.argmax(scores - 0.004 * abs(shift))
        fractions.append(float(scores[k]))
        corrected.append(n * shift[k])
    if min(fractions) < 0.6 or np.mean(fractions) < 0.76:
        return (None, fractions)
    cs = points + corrected + np.roll(corrected, 1, axis=0)
    return (dict(corners=cs.tolist(), border_support=fractions, source='stereo_guided_four_edges'), fractions)

def descent_choice(remaining, distance, lift_height, transfer):
    descent = int(np.ceil(distance / 0.005)) + 2
    first = descent + 24 + int(np.ceil(lift_height / 0.005)) + int(np.ceil(transfer / 0.005)) + 4 + 20 + 32 + 3
    second = 426
    soccer, tennis = (314, 125)
    settle = 2 * (10 + 10)
    slack = remaining - first - second - soccer - tennis - settle
    return dict(remaining=remaining, first_ticks=first, second_ticks=second, soccer_ticks=soccer, tennis_ticks=tennis, settle_ticks=settle, slack_ticks=slack, expedite=bool(slack < 0 and distance > 0.1))

def descent_limit(clearance):
    extra = max(0.0, clearance - 0.06)
    return min(0.01, max(0.005, float(np.sqrt(0.005 ** 2 + 2 * 0.001 * extra)) - 0.001))

class Policy(Hold):

    def __init__(self, layout=None):
        self.robot = Robot(Path('robot/urdf/Multi_UR5_wuji_with_flange.urdf').resolve())
        self.hand_bounds = hand_bounds(Path('robot/urdf/Multi_UR5_wuji_with_flange.urdf').resolve())
        self.routes = Routes(self.robot, Path('robot/urdf/Multi_UR5_wuji_with_flange.urdf').resolve())
        self.stereo_box = StereoSurface()
        self.settings = json.loads(Path(__file__).with_name('settings.json').read_text())
        self.prior = json.loads(Path(__file__).with_name('prior.json').read_text())
        self.calibration = json.loads(Path(__file__).with_name('calibration.json').read_text())
        super().__init__(layout)

    def reset(self):
        super().reset()
        self.support_source = SupportSource()
        self.mode = 'observe'
        self.age = 0
        self.radius = None
        self.C = None
        self.B = None
        self.confirm = 0
        self.goal = None
        self.attempts = 0
        self.drop_count = 0
        self.last_visible = None
        self.last_center = None
        self.velocity = np.zeros(3)
        self.initial_center = None
        self.lift_origin = None
        self.held_local = None
        self.start_R = None
        self.cart_ref = None
        self.cart_step = np.zeros(3)
        self.carry_local = None
        self.loss_count = 0
        self.recoveries = 0
        self.box_tracker = BoxTracker()
        self.box_seen = None
        self.capture_R = None
        self.box_history = []
        self.box_persistence_logged = False
        self.reclaim_C = None
        self.reclaim_count = 0
        self.box_anchor = None
        self.box_anchor_samples = []
        self.box_anchor_tick = None
        self.route_target = None
        self.route_blocked = 0
        self.route_attempts = 0
        self.route_center = None
        self.first_model = None
        self.previous_hand_q = None
        self.grip_caps = {}
        self.release_authorized = False
        self.box_observed_tick = None
        self.box_dimensions = None
        self.box_source = 'unknown'
        self.stereo_box_dimensions = None
        self.stereo_box_shape = None
        self.box_structure = None
        self.box_failure_images = 0
        self.box_view_target = None
        self.box_reobservations = 0
        self.expedite = False

    def event(self, event, **kw):
        pass

    def switch(self, mode):
        self.event('transition', next_mode=mode)
        self.mode = mode
        self.age = 0
        self.confirm = 0

    def finish_command(self, obs, proposal):
        target, guard = checked_reference(self.layout, self.routes.geometry, obs.q, self.last_target, proposal)
        if target is None:
            self.switch('first_failed')
            self.event('independent_control_stopped', reason='no_checked_motion_available', guard=guard)
            raise RuntimeError('First-ball control stopped: no verified safe command')
        self.control_report = dict(owner='independent_first_ball', object='table_tennis', stage=self.mode, proposal=np.asarray(proposal).tolist(), issued=target.tolist(), guard=guard, changed_indices=np.flatnonzero(abs(target - self.last_target) > 1e-07).tolist(), guard_modified_indices=np.flatnonzero(abs(target - proposal) > 1e-07).tolist())
        return self.layout.pack(self.layout.unpack(target.astype(np.float32)))[None, :]

    def guarded_grip(self, q, open_q):
        measured = np.asarray(q, float)
        previous = self.previous_hand_q
        self.previous_hand_q = measured.copy()
        goal = dict(self.prior['closed_hand'])
        if self.mode in ('observe', 'clearance', 'approach', 'descend', 'retry_open'):
            self.grip_caps = {}
        if self.mode in ('close', 'test_lift', 'raise', 'transport', 'await_box') and previous is not None:
            for finger in range(1, 6):
                distal = [self.layout.names.index(f'right_finger{finger}_joint{j}') for j in (3, 4)]
                delta = measured[distal] - previous[distal]
                forecast = measured[distal] + delta
                low = (delta < 0) & (forecast < self.layout.lower[distal] + 0.08)
                high = (delta > 0) & (forecast > self.layout.upper[distal] - 0.08)
                if not np.any(low | high):
                    continue
                name = f'right_finger{finger}_joint1'
                i = self.layout.names.index(name)
                direction = np.sign(goal[name] - open_q[name])
                cap = float(np.clip(self.last_target[i] - direction * 0.08, min(open_q[name], goal[name]), max(open_q[name], goal[name])))
                old = self.grip_caps.get(name, goal[name])
                cap = min(old, cap) if direction > 0 else max(old, cap)
                self.grip_caps[name] = cap
                if cap != old:
                    self.event('measured_finger_pressure_relief', finger=finger, measured=measured[distal].tolist(), forecast=forecast.tolist(), proximal_target=cap, reason='distal_limit_reserve', force_measured=False)
        goal.update(self.grip_caps)
        return goal

    def observe_box(self, obs):
        tick = self.t - 1
        overhead = self.box_tracker.update(obs.rgb['cam_overhead'], self.C)
        age = None if self.box_seen is None else tick - self.box_seen
        due = self.box_observed_tick is None or tick - self.box_observed_tick >= 5 or self.box_anchor is None
        if due:
            self.box_observed_tick = tick
            boundary = [] if overhead is None else overhead.get('border_support', [])
            reference = overhead['center'] if len(boundary) == 4 and sum((value >= 0.6 for value in boundary)) >= 3 else None
            historical = self.box_anchor is not None and age is not None and (age <= 40)
            if historical:
                reference = self.box_anchor
            found, report = self.stereo_box.box(obs.rgb['cam_stereo_left'], obs.rgb['cam_stereo_right'], reference=reference, shape=self.stereo_box_shape if historical else None)
            if found is None and getattr(self, 'parameters', {}).get('box_acquisition') == 'rim' and (not historical):
                options = report.get('candidates', [])
                if len(options) == 1 and len(boundary) == 4 and (min(boundary) >= 0.6):
                    item = options[0]
                    current = self.stereo_box.project_box(overhead, item.get('rim_above_support_m', 0.0))
                    if current is not None:
                        discrepancy = float(np.linalg.norm(current['center'] - item['center']))
                        shape_error = float(np.max(abs(current['dimensions_m'] - item['dimensions_m'])))
                        agreement = discrepancy <= 0.04 and shape_error <= 0.04
                        report.update(rim_center_error=discrepancy, rim_extent_error=shape_error, refit=bool(agreement))
                        if agreement:
                            found = dict(item, center=np.asarray(item['center']), dimensions_m=np.asarray(item['dimensions_m']))
                            report.update(reason='height_corrected_current_RGB', matched=1)
            if found is None and getattr(self, 'parameters', {}).get('box_acquisition') == 'edge' and (not historical):
                options = report.get('candidates', [])
                if len(options) == 1 and 'axes_xy' in options[0]:
                    item = options[0]
                    outline, coverage = current_border(obs.rgb['cam_overhead'], item)
                    report.update(current_support=coverage)
                    if outline is not None:
                        current = self.stereo_box.project_box(outline, item['rim_above_support_m'])
                        if current is not None and np.linalg.norm(current['center'] - item['center']) <= 0.04 and (np.max(abs(current['dimensions_m'] - item['dimensions_m'])) <= 0.04):
                            overhead = outline
                            found = dict(item, center=np.asarray(item['center']), dimensions_m=np.asarray(item['dimensions_m']))
                            report.update(reason='stereo_guided_current_edges', matched=1, refit=True)
            stereo_status = 'unique' if found is not None else 'conflicting' if report.get('matched', 0) > 1 or report.get('candidates') else 'missing'
            report = dict(report, stereo_status=stereo_status)
            stereo_found = found
            projected = None
            if found is not None and 'rim_above_support_m' in found:
                projected = self.stereo_box.project_box(overhead, found['rim_above_support_m'])
                complete = overhead is not None and len(overhead.get('border_support', [])) == 4 and (min(overhead['border_support']) >= 0.6)
                consistent = len(self.box_anchor_samples) >= 2 and max((np.linalg.norm(np.asarray(found['center']) - previous) for previous in self.box_anchor_samples[-2:])) < 0.035
            offsets = getattr(self, 'rim_offsets', None)
            open_pair = getattr(self, 'carry', None)
            projected_fallback = False
            if self.box_structure is not None and historical and (stereo_status == 'missing'):
                projections = []
                for outline in (overhead, self.box_tracker.current_direct):
                    if outline is None:
                        continue
                    projected = self.stereo_box.project_box(outline, self.box_structure['rim'])
                    if projected is None or np.max(abs(projected['dimensions_m'] - self.box_structure['dimensions'])) > 0.04:
                        continue
                    if np.linalg.norm(projected['center'][:2] - self.box_anchor[:2]) > 0.04:
                        continue
                    projected = dict(projected, outline_source=outline.get('source', 'unknown'))
                    if not any((np.linalg.norm(projected['center'] - item['center']) < 0.01 for item in projections)):
                        projections.append(projected)
                retry = getattr(self, 'parameters', {}).get('first_reobserve') == 'current_flow' and self.mode in ('test_lift', 'raise', 'await_box', 'transport', 'release')
                if not projections and (getattr(self, 'second_started', None) is not None or retry):
                    if retry:
                        report.update(first_flow_attempt=True)
                    outline = current_rim(obs.rgb['cam_overhead'], self.box_structure.get('corners'), self.box_structure.get('template'))
                    candidate = self.stereo_box.project_box(outline, self.box_structure['rim']) if outline else None
                    if candidate is not None and np.max(abs(candidate['dimensions_m'] - self.box_structure['dimensions'])) <= 0.04 and (np.linalg.norm(candidate['center'][:2] - self.box_anchor[:2]) <= 0.04):
                        projections.append(dict(candidate, outline_source=outline['source']))
                        if retry:
                            report.update(first_flow_supported=True)
                if len(projections) == 1:
                    found = projections[0]
                    projected_fallback = True
                    if open_pair is not None and len(offsets or []) >= 3 and (np.max(abs(found['dimensions_m'] - self.box_structure['dimensions'])) < 0.012):
                        correction = np.median(offsets, axis=0)
                        agree = np.linalg.norm(offsets - correction, axis=1) < 0.006
                        if np.count_nonzero(agree) >= 3:
                            adjusted = np.array(found['center'], float)
                            adjusted[:2] += correction
                            found = dict(found, center=adjusted)
                            report['rim_offset_xy_m'] = correction.tolist()
                    report = dict(report, projection='current_rim_and_support', outline_source=found['outline_source'], structure_tick=self.box_structure['tick'])
            if getattr(self, 'parameters', {}).get('first_reobserve') == 'rim_track' and getattr(self, 'second_started', None) is None:
                if stereo_found is not None and 'axes_xy' in stereo_found and ('rim_above_support_m' in stereo_found):
                    self.first_model = dict(stereo_found, center=np.asarray(stereo_found['center']).copy())
                model = getattr(self, 'first_model', None)
                if found is None and stereo_status == 'missing' and (model is not None) and historical:
                    outline, scores = current_border(obs.rgb['cam_overhead'], model)
                    report.update(first_flow_attempt=True, edge_check=scores)
                    if outline is not None:
                        fit = self.stereo_box.project_box(outline, model['rim_above_support_m'])
                        if fit is not None:
                            error = float(np.linalg.norm(fit['center'] - self.box_anchor))
                            delta = float(np.max(abs(fit['dimensions_m'] - model['dimensions_m'])))
                            report.update(reacquire_error_m=error, shape_error_m=delta)
                            if error <= 0.04 and delta <= 0.04:
                                found = fit
                                projected = fit
                                complete = False
                                consistent = False
                                overhead = outline
                                report.update(first_flow_supported=True)
            if found is not None:
                dimensions = np.asarray(found.get('dimensions_m', []))
                previous_dimensions = self.box_structure['dimensions'] if projected_fallback else self.stereo_box_dimensions if self.stereo_box_dimensions is not None else self.box_dimensions
                same_shape = previous_dimensions is not None and dimensions.shape == (2,) and (np.max(abs(dimensions - previous_dimensions)) <= 0.04)
                report = dict(report, identity_shape_consistent=bool(same_shape), identity_shape_source='overhead_history' if projected_fallback else 'stereo_history')
                if previous_dimensions is not None and (not same_shape) or (historical and np.linalg.norm(np.asarray(found['center'])[:2] - self.box_anchor[:2]) > 0.04):
                    found = None
            if found is not None:
                if not projected_fallback and self.box_structure is None and (projected is not None) and complete and consistent and (np.linalg.norm(projected['center'] - found['center']) <= 0.04):
                    self.box_structure = dict(corners=overhead.get('corners'), template=cv2.cvtColor(obs.rgb['cam_overhead'], cv2.COLOR_RGB2GRAY), rim=found['rim_above_support_m'], dimensions=np.asarray(projected['dimensions_m']).copy(), tick=tick)
                center = np.asarray(found['center'], float)
                direct = self.box_tracker.current_direct
                if offsets is not None and open_pair is not None and (not projected_fallback) and (self.box_structure is not None) and (self.mode in ('third_open', 'third_reach')) and (not found.get('completed_edges')) and (direct is not None) and (min(direct.get('border_support', []) or [0]) >= 0.6):
                    top = self.stereo_box.project_box(direct, self.box_structure['rim'])
                    if top is not None and np.max(abs(top['dimensions_m'] - self.box_structure['dimensions'])) < 0.012:
                        delta = center[:2] - top['center'][:2]
                        if np.linalg.norm(delta) < 0.035:
                            offsets.append(delta)
                            del offsets[:-4]
                if self.box_anchor is not None and np.linalg.norm(center - self.box_anchor) > 0.035:
                    self.box_anchor_samples = []
                self.box_anchor_samples.append(center)
                self.box_anchor_samples = self.box_anchor_samples[-3:]
                consistent = len(self.box_anchor_samples) == 3 and np.max(np.linalg.norm(np.array(self.box_anchor_samples) - center, axis=1)) < 0.035
                self.box_anchor = np.median(self.box_anchor_samples, axis=0) if consistent else center.copy()
                self.box_anchor_tick = tick
                self.B = self.box_anchor.copy()
                self.box_seen = tick
                self.box_dimensions = np.asarray(found.get('dimensions_m', []))
                if stereo_found is not None and np.linalg.norm(np.asarray(stereo_found['center']) - center) <= 0.08:
                    dimensions = np.asarray(stereo_found.get('dimensions_m', []))
                    if dimensions.shape == (2,) and self.stereo_box_dimensions is None:
                        self.stereo_box_dimensions = dimensions.copy()
                    if self.stereo_box_shape is None and stereo_found.get('axes_xy') is not None:
                        self.stereo_box_shape = dict(dimensions_m=self.stereo_box_dimensions.tolist(), axes_xy=stereo_found['axes_xy'])
                self.box_source = found.get('source', 'current_stereo_identity_tracking' if historical else 'current_cross_view_container')
            else:
                self.box_anchor_samples = []
            report.update(rigid_structure_available=self.box_structure is not None, overhead_border_support=[] if overhead is None else list(map(float, overhead.get('border_support', []))), direct_border_support=[] if self.box_tracker.current_direct is None else list(map(float, self.box_tracker.current_direct.get('border_support', []))))
            self.event('container_observation', accepted=found is not None, source=self.box_source, reference_is_history=historical, report=report, confirmed_tick=self.box_seen)
            if found is None and self.mode in ('second_transport_raise', 'second_transport') and (self.box_failure_images < 2):
                import base64, hashlib
                images = {}
                for name in ('cam_overhead', 'cam_stereo_left', 'cam_stereo_right'):
                    rgb = obs.rgb[name]
                    encoded, png = cv2.imencode('.png', cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
                    if encoded:
                        images[name] = dict(png_base64=base64.b64encode(png).decode('ascii'), rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest())
                self.box_failure_images += 1
                self.event('container_visibility_frame', images=images, scope='current legal RGB only; bounded diagnostic logging, never a policy input')
        if self.box_seen is None or tick - self.box_seen > 10:
            self.B = None
        return overhead

    def wrist_observations(self, obs, q, support_z=None):
        alternatives = []
        for side, link in [('right', 'wrist_3_link'), ('left', 'L_arm_wrist_3_link')]:
            cal = self.calibration[side]
            transform = self.robot.pose(q, link) @ np.array(cal['mount'])
            detection = wrist_ball(obs.rgb['cam_wrist_' + side], transform, np.array(cal['K']), np.array(cal['dist']), self.radius, self.C, support_z=support_z)
            if detection is not None:
                detection['geometry_source'] = detection['source']
                detection['source'] = 'fresh_' + side + '_wrist'
                alternatives.append(detection)
        return alternatives

    def act(self, obs):
        if self.t == 1 or self.mode == 'first_failed':
            return self.finish_command(obs, self.last_target)
        self.radius = float(self.prior['physical_radius_prior_m'])
        self.age += 1
        q = dict(zip(self.layout.names, map(float, obs.q)))
        P = self.robot.pose(q)
        if self.mode not in ('retain', 'close', 'test_lift', 'release') and self.age > 180:
            self.event('independent_first_failure', reason='bounded_stage_progress_exhausted', stage_age=self.age)
            self.switch('first_failed')
            return self.finish_command(obs, self.last_target)
        detection = orange(obs.rgb['cam_overhead'], self.C, None if self.mode == 'observe' else self.radius)
        if self.mode in ('clearance', 'approach', 'descend', 'retry_open'):
            self.support_source.choose(self, obs, None, [])
        if self.radius is not None:
            alternatives = []
            source = self.support_source
            support_z = float(source.plane[2] - 0.75) if self.mode in ('clearance', 'approach', 'descend', 'retry_open') and source.plane is not None and (source.observed is not None) and (self.t - 1 - source.observed <= 10) else None
            alternatives = self.wrist_observations(obs, q, support_z)
            if alternatives and self.mode != 'observe':
                detection = max(alternatives, key=lambda x: x['fill'])
        tri = multiview(obs, q, self.robot, self.calibration, self.C)
        if tri is not None and (not (self.mode in ('clearance', 'approach', 'descend', 'retry_open') and alternatives and any((d.get('geometry_source', '').startswith('supported_current') for d in alternatives)))):
            detection = tri
            self.event('physical_scale_prior', triangulated_radius_mm=float(tri['radius']) * 1000, control_radius_mm=float(self.radius) * 1000, source='registered historical legal RGB scale prior', prediction='a constant physical sphere size prevents nominal-calibration scale error from shifting monocular capture height')
        if self.mode in ('clearance', 'approach', 'descend', 'retry_open'):
            detection, source_report = self.support_source.choose(self, obs, detection, alternatives)
            self.event('attempt27_supported_source', **source_report)
        if detection is not None and self.C is not None and (self.mode in ('observe', 'clearance', 'approach', 'descend', 'retry_open')):
            tips = np.array([self.robot.pose(q, 'right_finger%d_tip_link' % i)[:3, 3] for i in range(1, 6)])
            separation = float(np.min(np.linalg.norm(tips - self.C, axis=1))) - float(self.radius or 0.05)
            jump = float(np.linalg.norm(detection['center'] - self.C))
            if separation > 0.04 and jump > 0.06:
                self.event('identity_innovation_rejected', jump_mm=jump * 1000, hand_surface_gap_mm=separation * 1000, source=detection.get('source', 'overhead_nominal'), prediction='remote hand cannot explain abrupt sphere relocation; retain base-frame estimate without treating it as fresh')
                proposed = np.asarray(detection['center'])
                self.reclaim_count = self.reclaim_count + 1 if self.reclaim_C is not None and np.linalg.norm(proposed - self.reclaim_C) < 0.025 else 1
                self.reclaim_C = proposed.copy()
                if self.reclaim_count >= 5:
                    self.event('persistent_visual_reacquisition', old_center=self.C.tolist(), new_center=proposed.tolist(), consistent_observations=self.reclaim_count, spread_boundary_mm=25.0, prediction='five independently rendered consistent observations contradict stale identity; recompute approach from current location')
                    self.reclaim_count = 0
                    self.velocity = np.zeros(3)
                else:
                    detection = None
            else:
                self.reclaim_count = 0
                self.reclaim_C = None
        if detection is not None:
            C = detection['center']
            if self.last_visible is not None:
                self.velocity = 0.6 * self.velocity + 0.4 * (C - self.last_center) / max(0.05, (self.t - self.last_visible) / 20)
            self.C = C
            self.last_center = C.copy()
            self.last_visible = self.t
            if self.radius is None:
                self.radius = detection['radius']
            if self.initial_center is None:
                self.initial_center = C.copy()
        target = self.last_target.copy()
        arm = list(self.layout.groups['right_arm'])
        hand = list(self.layout.groups['right_hand'])
        ai = [self.layout.names.index(n) for n in arm]
        hi = [self.layout.names.index(n) for n in hand]
        R = np.array(self.prior['orientation']) if self.capture_R is None else self.capture_R.copy()
        offset = np.array(self.prior['palm_minus_ball'])
        if self.radius is not None:
            offset = -R @ np.array(self.prior['held_visual_center']) + np.array([0.0, 0.0, -0.01])
        open_q = dict(self.prior['open_hand'])
        for n in hand:
            if n.startswith('right_finger1_'):
                open_q[n] = float(self.layout.initial_target[self.layout.names.index(n)])
        thumb = self.layout.names.index('right_finger1_joint1')
        open_q['right_finger1_joint1'] = max(open_q['right_finger1_joint1'], float(self.layout.lower[thumb] + 0.16))
        closed_q = self.guarded_grip(obs.q, open_q)
        hand_goal = open_q
        fresh = detection is not None
        arrived = False
        b = self.observe_box(obs)
        if self.mode in ('raise', 'transport', 'await_box') or (self.mode == 'release' and (not self.release_authorized)):
            if self.mode == 'release' and (self.B is None or self.box_seen is None or self.t - self.box_seen > 10):
                self.switch('await_box')
            residual = None
            if fresh and self.carry_local is not None:
                expected = P[:3, :3] @ self.carry_local + P[:3, 3]
                residual = float(np.linalg.norm(self.C - expected))
            if residual is None or not residual < 0.035:
                self.loss_count += 1
                dropped = residual is not None and residual > 0.08 and (expected[2] - self.C[2] > 0.05) and (self.lift_origin is not None) and (self.C[2] <= self.lift_origin[2] + 0.01)
                self.drop_count = self.drop_count + 1 if dropped else 0
                if self.settings['recover'] and self.drop_count >= 3 and (self.t < 240) and (self.attempts < 2):
                    self.recoveries += 1
                    self.goal = P[:3, 3] + np.array([0, 0, 0.05])
                    self.carry_local = None
                    self.switch('retry_open')
                self.cart_ref = None
                self.cart_step = np.zeros(3)
                self.event('first_load_unconfirmed', residual_m=residual, age=self.loss_count)
                if self.loss_count > 10 or (self.mode == 'await_box' and self.age >= 40):
                    self.switch('first_failed')
                target[ai] = np.asarray(obs.q)[ai]
                return self.finish_command(obs, target)
            self.loss_count = 0
            self.drop_count = 0

        def transport_goal():
            local = np.array(self.prior['held_visual_center']) if self.carry_local is None else self.carry_local
            down_extent = float(P[2, 3] - minimum_hand_z(self.robot, self.hand_bounds, q))
            goal = self.B - R @ local
            goal[2] = max(self.B[2] + down_extent + 0.06, self.B[2] - (R @ local)[2] + float(self.radius or 0.05) + 0.04)
            return goal
        if self.mode == 'observe':
            self.confirm = self.confirm + 1 if fresh else 0
            if self.confirm >= 3 and self.B is not None:
                self.start_R = P[:3, :3].copy()
                self.goal = P[:3, 3] + np.array([0, 0, 0.1])
                self.capture_branch = dict(tick=self.t - 1, x_m=float(self.radius), boundary_m=0.0, prediction='independent capture and delivery attempted', preaction=True)
                self.switch('clearance')
        if self.mode == 'clearance':
            R = self.start_R
            if np.linalg.norm(P[:3, 3] - self.goal) < 0.015:
                if self.B is not None:
                    original = np.array(self.prior['orientation'])
                    local = np.array(self.prior['held_visual_center'])
                    old = -original @ local
                    away = self.C[:2] - self.B[:2]
                    angle = float(np.arctan2(away[1], away[0]) - np.arctan2(old[1], old[0]))
                    self.capture_R = Rotation.from_euler('z', angle).as_matrix() @ original
                    R = self.capture_R.copy()
                    offset = -R @ local + np.array([0.0, 0.0, -0.01])
                    self.event('approach_away_from_container', yaw_delta_rad=angle, box=self.B.tolist(), sphere=self.C.tolist(), wrist_offset_mm=(offset * 1000).tolist(), prediction='approach from side away from container reduces box displacement')
                if self.B is not None:
                    route, report = self.routes.plan(q, arm, self.layout.lower[ai] + 1e-05, self.layout.upper[ai] - 1e-05, self.C, self.B, self.prior)
                    self.route_attempts += 1
                    self.route_center = self.C.copy()
                    self.event('prospective_route_condition', condition='conditions_met' if route is not None else 'current_method_conditions_not_met', source='current measured q and RGB estimates plus nominal URDF', prediction='nominal complete path predicts no measured self intersection; Q1 still requires real hold and release', report=report)
                    if route is None:
                        self.goal = P[:3, 3].copy()
                        self.switch('route_unavailable')
                    else:
                        self.capture_R = route['R']
                        R = self.capture_R.copy()
                        offset = -R @ local + np.array([0.0, 0.0, -0.01])
                        self.route_target = route['approach_q']
                        self.route_center = self.C.copy()
                        self.event('route_selected', yaw_offset_rad=route['yaw_offset_rad'], seed=route['seed'], cost_rad=route['cost_rad'], endpoint_q=self.route_target.tolist(), removed_restriction='single last-command-seeded local Cartesian approach')
                        self.goal = self.C + offset + np.array([0, 0, 0.3])
                        self.switch('approach')
                else:
                    self.goal = P[:3, 3].copy()
                    self.switch('route_unavailable')
        if self.mode == 'route_unavailable':
            self.goal = None
            self.cart_ref = None
            self.route_target = None
            if self.age >= 30:
                self.event('independent_first_failure', reason='finite_route_search_exhausted', physical_infeasibility_proven=False)
                self.switch('first_failed')
            elif fresh and self.B is not None and (self.route_attempts < 2) and (self.age >= 5):
                changed = self.route_center is None or np.linalg.norm(self.C - self.route_center) > 0.008
                if changed:
                    self.route_center = self.C.copy()
                    self.goal = P[:3, 3].copy()
                    self.switch('clearance')
        if self.mode == 'approach':
            if fresh:
                self.goal = self.C + offset + np.array([0, 0, 0.3])
            arrived = np.linalg.norm(P[:3, 3] - self.goal) < 0.012 and np.linalg.norm(Rotation.from_matrix(R.T @ P[:3, :3]).as_rotvec()) < 0.12
            if arrived and fresh:
                self.goal = self.C + offset
                self.switch('descend')
                self.expedite = False
                if self.B is not None and self.box_seen is not None and (self.t - 1 - self.box_seen <= 10):
                    lift = max(0.07, self.B[2] + 0.23 - self.goal[2])
                    choice = descent_choice(1190 - (self.t - 1), np.linalg.norm(P[:3, 3] - self.goal), lift, np.linalg.norm(self.C[:2] - self.B[:2]))
                    self.expedite = choice['expedite']
                    self.event('descent_choice', **choice)
        elif self.mode == 'descend':
            if fresh:
                self.goal = self.C + offset
            else:
                self.goal = P[:3, 3].copy()
                self.cart_ref = None
                self.cart_step = np.zeros(3)
            arrived = np.linalg.norm(P[:3, 3] - self.goal) < 0.01
            if arrived and fresh:
                self.lift_origin = self.C.copy()
                self.switch('close')
            elif self.age > 45 and (not fresh) and (self.attempts < 2):
                self.goal = P[:3, 3] + np.array([0, 0, 0.1])
                self.switch('retry_open')
        elif self.mode == 'close':
            hand_goal = closed_q
            reached = max((abs(obs.q[self.layout.names.index(n)] - closed_q[n]) for n in hand)) < 0.12
            self.confirm = self.confirm + 1 if reached else 0
            if self.confirm >= 3 or self.age >= 24:
                self.goal = P[:3, 3] + np.array([0, 0, 0.07])
                self.switch('test_lift')
        elif self.mode == 'test_lift':
            hand_goal = closed_q
            lift = fresh and self.lift_origin is not None and (self.C[2] - self.lift_origin[2] > 0.025)
            local = P[:3, :3].T @ (self.C - P[:3, 3]) if fresh else None
            drift = np.inf if local is None or self.held_local is None else np.linalg.norm(local - self.held_local)
            self.held_local = local
            self.confirm = self.confirm + 1 if lift and drift < 0.035 else 0
            if self.confirm >= 3 and self.B is not None:
                self.carry_local = self.held_local.copy()
                self.loss_count = 0
                self.goal = P[:3, 3].copy()
                self.goal[2] = max(self.goal[2], self.B[2] + 0.23)
                self.switch('raise')
            elif self.confirm >= 3 and self.B is None:
                self.carry_local = self.held_local.copy()
                self.goal = P[:3, 3].copy()
                self.switch('await_box')
            elif self.age >= 35:
                if self.attempts < 2 and fresh and (self.lift_origin is not None) and (self.C[2] <= self.lift_origin[2] + 0.01):
                    self.goal = P[:3, 3] + np.array([0, 0, 0.05])
                    self.switch('retry_open')
                else:
                    self.switch('first_failed')
                    return self.finish_command(obs, self.last_target)
        elif self.mode == 'await_box':
            hand_goal = closed_q
            if self.B is not None and self.box_seen is not None and (self.t - 1 - self.box_seen <= 10):
                self.box_view_target = None
                self.goal = P[:3, 3].copy()
                self.goal[2] = max(self.goal[2], self.B[2] + 0.23)
                self.switch('raise')
            elif self.age >= 40:
                self.event('independent_first_failure', reason='bounded_container_reobservation_exhausted')
                self.switch('first_failed')
                return self.finish_command(obs, self.last_target)
            elif self.age == 1 and self.box_reobservations < 2 and fresh and (self.carry_local is not None) and (b is not None) and (self.stereo_box.last_surface is not None):
                self.box_reobservations += 1
                table = float(self.stereo_box.last_surface[-1][2] - 0.75)
                coarse = np.asarray(b['center']) + np.array([0, 0, 0.04])
                proposed, report = fit_local(self.robot, self.layout, obs.q, obs.q, P[:3, 3] + [0, 0, 0.08], P[:3, :3])
                valid, path = (False, {}) if proposed is None else segment(self.routes.geometry, self.layout, np.asarray(obs.q), proposed, table, coarse)
                self.event('container_active_reobservation', accepted=valid, fit=report, path=path, coarse_only=True)
                if valid:
                    self.box_view_target = proposed
                    self.goal = None
            if self.mode == 'await_box' and self.box_view_target is not None:
                self.goal = None
                local = P[:3, :3].T @ (self.C - P[:3, 3]) if fresh else None
                observed_load = local is not None and self.carry_local is not None and (np.linalg.norm(local - self.carry_local) < 0.035)
                if observed_load and b is not None and (self.stereo_box.last_surface is not None):
                    delta = self.box_view_target[ai] - self.last_target[ai]
                    proposed = target.copy()
                    proposed[ai] += delta * min(1.0, 0.04 / max(1e-09, float(np.max(abs(delta)))))
                    valid, path = segment(self.routes.geometry, self.layout, np.asarray(obs.q), proposed, float(self.stereo_box.last_surface[-1][2] - 0.75), np.asarray(b['center']) + [0, 0, 0.04])
                    if valid:
                        target[ai] = proposed[ai]
                    else:
                        self.box_view_target = None
                        self.event('container_reobservation_blocked', path=path)
        elif self.mode == 'raise':
            hand_goal = closed_q
            if self.B is None:
                self.goal = P[:3, 3].copy()
                self.switch('await_box')
            elif np.linalg.norm(P[:3, 3] - self.goal) < 0.015:
                self.goal = transport_goal()
                self.switch('transport')
        elif self.mode == 'transport':
            hand_goal = closed_q
            if self.B is None:
                self.goal = P[:3, 3].copy()
                self.switch('await_box')
            else:
                self.goal = transport_goal()
                if np.linalg.norm(P[:3, 3] - self.goal) < 0.015:
                    self.switch('release')
        elif self.mode == 'release' and self.release_authorized:
            release_q = {n: float(self.layout.initial_target[self.layout.names.index(n)]) for n in hand}
            opened = max((abs(q[n] - release_q[n]) for n in hand)) < 0.08
            self.confirm = self.confirm + 1 if opened else 0
            if self.confirm >= 3 or self.age >= 45:
                motion = np.array([-0.1, 0, 0.12])
                if getattr(self, 'parameters', {}).get('handoff_goal') == 'radial' and self.B is not None and (self.initial_center is not None) and (self.box_seen is not None) and (self.t - 1 - self.box_seen <= 10):
                    radial = self.initial_center[:2] - self.B[:2]
                    remaining = 1190 - (self.t - 1)
                    reserve = 426 + 314 + 125 + 40
                    if np.linalg.norm(radial) > 0.06:
                        radial = radial / np.linalg.norm(radial)
                        length = 0.075 if remaining < reserve + 32 else 0.105
                        motion = np.r_[length * radial, 0.12]
                        self.event('radial_withdrawal', remaining=remaining, reserve=reserve, displacement=motion.tolist(), opened=bool(opened))
                self.goal = P[:3, 3] + motion
                self.switch('withdraw')
        elif self.mode == 'withdraw':
            if np.linalg.norm(P[:3, 3] - self.goal) < 0.015:
                self.switch('retain')
        elif self.mode == 'retry_open':
            if self.age >= 15 and fresh:
                self.attempts += 1
                self.goal = self.C + offset + np.array([0, 0, 0.09])
                self.lift_origin = None
                self.held_local = None
                self.start_R = None
                self.cart_ref = None
                self.cart_step = np.zeros(3)
                self.carry_local = None
                self.loss_count = 0
                self.switch('approach')
        if self.mode == 'release' and (not self.release_authorized):
            if self.B is not None and self.box_seen is not None and (self.t - self.box_seen <= 10) and fresh and (np.linalg.norm(self.C[:2] - self.B[:2]) < 0.04) and (self.C[2] > self.B[2] + self.radius):
                self.release_authorized = True
            else:
                hand_goal = closed_q
                self.goal = P[:3, 3].copy()
                self.switch('await_box')
        if self.mode in ('release', 'withdraw', 'retain'):
            hand_goal = {n: float(self.layout.initial_target[self.layout.names.index(n)]) for n in hand}
        if self.goal is not None and self.mode != 'retain':
            command_goal = self.goal
            if self.mode in ('descend', 'test_lift', 'raise', 'transport', 'withdraw'):
                if self.cart_ref is None:
                    self.cart_ref = P[:3, 3].copy()
                    self.cart_step = np.zeros(3)
                delta = self.goal - self.cart_ref
                limit = 0.005
                if self.mode == 'descend' and self.expedite and fresh:
                    clearance = min(-delta[2], P[2, 3] - self.goal[2])
                    limit = descent_limit(clearance)
                desired = delta * min(1.0, limit / max(1e-09, np.linalg.norm(delta)))
                accel = desired - self.cart_step
                self.cart_step += accel * min(1.0, 0.001 / max(1e-09, np.linalg.norm(accel)))
                if np.linalg.norm(self.cart_step) > np.linalg.norm(delta):
                    self.cart_step = delta
                self.cart_ref += self.cart_step
                command_goal = self.cart_ref.copy()
            else:
                self.cart_ref = None
                self.cart_step = np.zeros(3)
            seed = self.last_target[ai].astype(float)
            lo = np.maximum(self.layout.lower[ai] + 1e-05, seed - 0.04)
            up = np.minimum(self.layout.upper[ai] - 1e-05, seed + 0.04)

            def error(x):
                trial = q.copy()
                trial.update(zip(arm, x))
                T = self.robot.pose(trial)
                return np.r_[T[:3, 3] - command_goal, 0.1 * Rotation.from_matrix(R.T @ T[:3, :3]).as_rotvec(), 0.008 * (x - seed)]
            fit = least_squares(error, np.clip(seed, lo + 1e-07, up - 1e-07), bounds=(lo, up), max_nfev=12)
            finite = bool(np.isfinite(fit.x).all() and np.isfinite(fit.fun).all())
            previous_error = float(np.linalg.norm(error(seed)[:6]))
            task_error = float(np.linalg.norm(fit.fun[:6])) if finite else float('inf')
            increment = finite and bool(np.all(fit.x >= lo) and np.all(fit.x <= up) and (np.max(abs(fit.x - seed)) <= 0.040001))
            progress = increment and (task_error < previous_error - 1e-08 or task_error < 0.001)
            self.event('local_IK_admission', finite=finite, residual=task_error, previous_residual=previous_error, converged=bool(fit.success), executable_increment=bool(increment), progress=bool(progress), diagnosis='usable_progress' if progress else 'numerical_or_search_failure')
            if progress:
                target[ai] = fit.x
            else:
                self.cart_ref = P[:3, 3].copy()
                self.cart_step = np.zeros(3)
            if self.mode == 'approach' and self.route_target is not None:
                delta = self.route_target - self.last_target[ai]
                target[ai] = self.last_target[ai] + delta * min(1.0, 0.04 / max(1e-09, float(np.max(np.abs(delta)))))
                if np.max(np.abs(np.array([q[n] for n in arm]) - self.route_target)) < 0.008:
                    self.route_target = None
                    self.event('planned_approach_arrived', measured=True)
            self.event('solver_diagnostics', final_goal=self.goal.tolist(), limited_reference=np.asarray(command_goal).tolist(), solver_success=bool(fit.success), status=int(fit.status), nfev=int(fit.nfev), residual=float(np.linalg.norm(fit.fun)), measured_goal_error_mm=float(np.linalg.norm(P[:3, 3] - self.goal) * 1000), command_delta_rad=float(max(abs(target[ai] - self.last_target[ai]))))
        for n in hand:
            i = self.layout.names.index(n)
            target[i] += np.clip(hand_goal[n] - target[i], -0.08, 0.08)
        proposal_before_limits = target.copy()
        target = np.minimum(np.maximum(target, self.layout.lower + 1e-06), self.layout.upper - 1e-06).astype(np.float32)
        if self.mode == 'await_box' and self.box_view_target is not None:
            valid = False
            if b is not None and self.stereo_box.last_surface is not None:
                valid, path = segment(self.routes.geometry, self.layout, np.asarray(obs.q), target, float(self.stereo_box.last_surface[-1][2] - 0.75), np.asarray(b['center']) + [0, 0, 0.04])
            if not valid:
                target = np.asarray(obs.q).copy()
                self.box_view_target = None
                self.event('container_reobservation_blocked', reason='final_command_or_current_view_unavailable')
        self.event('decision', box_belief_source=self.box_source, box_observation_age_ticks=None if self.box_seen is None else self.t - 1 - self.box_seen, visible=fresh, recoveries=self.recoveries, loss_count=self.loss_count, vision_source=None if detection is None else detection.get('source', 'overhead_nominal'), capture_offset_mm=(offset * 1000).tolist(), center=None if self.C is None else self.C.tolist(), radius=self.radius, box=None if self.B is None else self.B.tolist(), palm=P[:3, 3].tolist(), goal=None if self.goal is None else self.goal.tolist(), tracking_rad=float(max(abs(obs.q - self.last_target))), actual_delta_rad=float(max(abs(target - self.last_target))), retry=self.attempts)
        action = self.finish_command(obs, target)
        self.control_report['proposal'] = proposal_before_limits.tolist()
        self.control_report['guard']['limit_modified_indices'] = np.flatnonzero(abs(target - proposal_before_limits) > 1e-07).tolist()
        self.control_report['guard_modified_indices'] = np.flatnonzero(abs(action[0] - proposal_before_limits) > 1e-07).tolist()
        return action
