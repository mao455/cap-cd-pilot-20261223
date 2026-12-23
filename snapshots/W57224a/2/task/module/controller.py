from pathlib import Path
import copy, json, time
import numpy as np
from first_ball import Policy as FirstBall
from calibration_memory import CalibrationMemory
from stereo_pair_silhouette import Observer as StereoObserver, retain_stereo_horizontal
from wrist_support import observe as wrist_entry
from held_sphere import observe as held_observe, continuation_prior
from multi_view_gate import select
from chromatic_circles import edge_circles
from vision import world, F as OVERHEAD_F
from cartesian_route import plan, view_plan
from cartesian_skill import Segment
from safety import select as checked_reference
from mesh_arm_route import segment as checked_segment, ENDPOINT_MODES, SYNC_CLOSURES
from staged_route import plan_stage, PLANNING_TARGET_CLEARANCE_M
from vision import orange
from stereo_surface import retained_orange
from table_domain import BOUNDS
from next_ball import retained_golf, Retention

TOTAL_TICKS = 1190
HANDOFF_RESERVE_TICKS = 20

class Policy(FirstBall):

    def __init__(self, layout=None):
        folder = Path(__file__).parent
        self.grasps = [None, json.loads((folder / 'mesh_nominal_grasps.json').read_text())['plans'][0]]
        self.mesh_wrist_prior = json.loads((folder / 'wrist_nominal_prior_v2.json').read_text())
        self.parameters = json.loads((folder.parent / 'config.json').read_text())
        super().__init__(layout)

    def configure(self, parameters):
        if set(parameters) - {'grasp_index', 'grasp_objective', 'refinement_mode', 'entry_route', 'support_preload_m', 'support_depth_fraction', 'closure_mode', 'transport_arm_step', 'transport_route', 'route_preference', 'trial_condition', 'pad_support', 'box_acquisition', 'entry_clearance', 'close_view', 'first_reobserve', 'handoff_goal'}:
            raise ValueError('Unsupported control parameter')
        index = parameters.get('grasp_index', 0)
        if type(index) is not int or index != 1:
            raise ValueError('Invalid grasp index')
        objective = parameters.get('grasp_objective', 'travel')
        if objective not in ('travel', 'support'):
            raise ValueError('Invalid grasp objective')
        if self.grasps[index].get('requires_support') and objective != 'support':
            raise ValueError('This hand seed requires support fitting before use')
        self.parameters = {'grasp_index': index, 'grasp_objective': objective}
        if 'refinement_mode' in parameters:
            if parameters['refinement_mode'] not in ('wrist', 'cross_view', 'stereo_anchor'):
                raise ValueError('Invalid refinement mode')
            self.parameters['refinement_mode'] = parameters['refinement_mode']
        self.mesh_grasp = copy.deepcopy(self.grasps[index])
        self.mesh_grasp['objective'] = objective
        if 'box_acquisition' in parameters:
            if parameters['box_acquisition'] not in ('rim', 'fixed', 'edge'):
                raise ValueError('Invalid rim model')
            self.parameters['box_acquisition'] = parameters['box_acquisition']
        if 'trial_condition' in parameters:
            if parameters['trial_condition'] not in ('settled', 'guarded'):
                raise ValueError('Invalid trial gate')
            self.parameters['trial_condition'] = self.mesh_grasp['trial_condition'] = parameters['trial_condition']
        if 'transport_route' in parameters:
            if parameters['transport_route'] not in ('direct', 'box_visible'):
                raise ValueError('Invalid transport route')
            self.parameters['transport_route'] = parameters['transport_route']
            self.mesh_grasp['transport_route'] = parameters['transport_route']
            if parameters['transport_route'] == 'box_visible':
                self.mesh_grasp['precontact_target_clearance_m'] = PLANNING_TARGET_CLEARANCE_M
        if 'transport_arm_step' in parameters:
            step = parameters['transport_arm_step']
            if type(step) not in (int, float) or not np.isfinite(step) or (not 0.01 <= step <= 0.04):
                raise ValueError('Invalid transport arm step')
            self.parameters['transport_arm_step'] = float(step)
            self.mesh_grasp['transport_arm_step'] = float(step)
        if 'closure_mode' in parameters:
            if parameters['closure_mode'] not in ('linear', *SYNC_CLOSURES):
                raise ValueError('Invalid closure mode')
            if parameters['closure_mode'] in ENDPOINT_MODES and objective != 'support':
                raise ValueError('Current endpoint fitting requires a support grasp')
            self.parameters['closure_mode'] = parameters['closure_mode']
            self.mesh_grasp['closure_mode'] = parameters['closure_mode']
        if 'support_preload_m' in parameters:
            preload = parameters['support_preload_m']
            if type(preload) not in (int, float) or not np.isfinite(preload) or (not 0 <= preload <= 0.006) or (objective != 'support'):
                raise ValueError('Invalid support preload')
            self.parameters['support_preload_m'] = float(preload)
            self.mesh_grasp['support_preload_m'] = float(preload)
        if 'support_depth_fraction' in parameters:
            depth = parameters['support_depth_fraction']
            if type(depth) not in (int, float) or depth not in (0.0, 0.2, 0.3, 0.35, 0.4) or objective != 'support':
                raise ValueError('Invalid support depth fraction')
            self.parameters['support_depth_fraction'] = float(depth)
            self.mesh_grasp['support_depth_fraction'] = float(depth)
        if 'entry_route' in parameters:
            if parameters['entry_route'] not in ('direct', 'observe'):
                raise ValueError('Invalid entry route')
            self.parameters['entry_route'] = parameters['entry_route']
            self.mesh_grasp['entry_route'] = parameters['entry_route']

    def reset(self):
        super().reset()
        self.configure(self.parameters)
        self.mesh_memory = CalibrationMemory()
        self.mesh_stereo = StereoObserver()
        self.mesh = None
        self.second_started = None
        self.second_failed = False
        self.second_finished = False
        self.first_retained_count = 0
        self.second_attempts = 0
        self.mesh_last_plan_tick = None
        self.search_center = None
        self.search_tick = None
        self.act_queries = 0
        self.coarse_route = False
        self.refinement_started = None
        self.refinement_history = []
        self.refinement_view_attempted = False
        self.view = None
        self.view_attempted = False
        self.view_done = False
        self.control_report = {'owner': 'independent_first_ball'}
        self.recovery_count = 0
        self.recovery_after = None
        self.failure_reason = None
        self.recovery_routes = []
        self.first_retention_tick = None
        self.environment_unknown_since = None
        self.safety_route = None
        self.delivery = Retention()
        self.golf_opening_started = False
        self.disk_reference = None
        self.rim_offsets = []
        self.third_started = None
        self.third_history = []
        self.carry = None
        self.pending_route = None

    def delivery_budget(self):
        # The successor owns at least twenty full control frames after handoff.
        return max(0, TOTAL_TICKS - (self.t - 1) - HANDOFF_RESERVE_TICKS)

    def refined_route(self, obs, center):
        remaining = self.delivery_budget()
        if self.parameters.get('transport_route', 'direct') != 'box_visible':
            return plan(self.robot, self.routes.geometry, self.layout, np.asarray(obs.q), center, self.B, self.mesh_grasp, remaining)
        route, report, self.pending_route = plan_stage(self.robot, self.routes.geometry, self.layout, np.asarray(obs.q), center, self.B, self.mesh_grasp, remaining, self.t - 1, self.pending_route, self.request_started + 26.0)
        if self.pending_route is not None:
            self.safety_route = self.pending_route['route']
        return (route, report)

    def entry_observation(self, obs, anchor=None):
        tick = self.t - 1
        cal = self.mesh_memory.calibration
        if anchor is None:
            proposals, report = self.mesh_stereo.coarse(obs, self.routes.geometry, self.layout.names, tick, cal)
            if self.view_done and cal is not None:
                candidates, wr = wrist_entry(obs, self.robot, self.routes.geometry, self.layout.names, self.mesh_wrist_prior, None, cal['plane_corrected'][2] - 0.75, coarse=True)
                overhead = edge_circles(obs.rgb['cam_overhead'])
                matched_wrist = []
                for candidate in candidates:
                    W = world(candidate['center'])
                    depth = 1.8 - W[2]
                    if depth <= 0.2:
                        continue
                    pixel = np.array([320 + OVERHEAD_F * W[0] / depth, 240 - OVERHEAD_F * W[1] / depth])
                    matched = any((np.linalg.norm(np.array(o['pixel'][:2]) - pixel) * depth / OVERHEAD_F <= 0.035 and abs(o['pixel'][2] * depth / OVERHEAD_F - 0.021) < 0.007 for o in overhead))
                    if matched:
                        candidate['tick'] = tick
                        matched_wrist.append(candidate)
                if proposals and matched_wrist:
                    proposals = [d for d in proposals if any((np.linalg.norm(np.asarray(d['center']) - w['center']) <= 0.04 for w in matched_wrist))]
                elif not proposals:
                    proposals = matched_wrist
                report = dict(report, wrist=wr, agreed_candidates=len(proposals))
            return (proposals[0] if len(proposals) == 1 else None, report)
        stereo, sr = self.mesh_stereo.observe(obs, self.routes.geometry, self.layout.names, tick, cal, anchor)
        support = None if cal is None else cal['plane_corrected'][2] - 0.75
        wrist, wr = wrist_entry(obs, self.robot, self.routes.geometry, self.layout.names, self.mesh_wrist_prior, anchor, support)
        detection, gate = select(stereo, wrist, tick, tick, tick)
        if detection:
            detection['tick'] = tick
        return (detection, dict(stereo=sr, wrist=wr, gate=gate, anchor_source='current_legal_RGB'))

    def issue(self, obs, proposal, owner, reason=None, hold_measured=False):
        last = np.asarray(self.last_target, float)
        proposal = np.asarray(proposal, float)
        measured = np.asarray(obs.q, float)
        checked_last = last.copy()
        if hold_measured:
            hand = [self.layout.names.index(name) for name in self.layout.groups['right_hand']]
            index = getattr(self.mesh, 'index', -1)
            stages = self.mesh.route.get('waypoints', ()) if self.mesh is not None else ()
            if self.carry is not None:
                proposal = proposal.copy()
                proposal[self.carry.hands] = last[self.carry.hands]
            elif 0 <= index < len(stages) and (stages[index]['name'] in ('trial_lift', 'transport_raise', 'transport') or (stages[index]['name'] == 'release' and (not self.golf_opening_started) and (not getattr(self.mesh, 'release_authorized', False)))):
                proposal = proposal.copy()
                proposal[hand] = last[hand]
            else:
                checked_last[hand] = measured[hand]
        target, guard = checked_reference(self.layout, self.routes.geometry, measured, checked_last, proposal)
        active_route = self.mesh if self.mesh is not None else self.view
        if active_route is not None:
            self.safety_route = active_route.route
        if target is not None and self.safety_route is not None:
            table_z = self.safety_route['table_z_m']
            if self.B is None or np.shape(self.B) != (3,) or (not np.isfinite(self.B).all()):
                valid, path = (False, dict(reason='current_box_unknown'))
                calibration = self.mesh_memory.calibration
                recent = self.box_seen is not None and 0 <= self.t - 1 - self.box_seen <= 40
                if hold_measured and calibration is not None and recent:
                    table_z = calibration['plane_corrected'][2] - 0.75
                    envelope = np.r_[BOUNDS.mean(0), table_z + 0.22]
                    extent = (BOUNDS[1] - BOUNDS[0]) / 2 + np.array([0.2, 0.16])
                    valid, path = checked_segment(self.routes.geometry, self.layout, measured, target, table_z, envelope, box_extent=extent)
                    path = dict(path, scope='bounded_hold_container_anywhere_on_support', box_position_is_unknown=True)
            else:
                valid, path = checked_segment(self.routes.geometry, self.layout, np.asarray(obs.q), target, table_z, self.B)
            guard['issued_path_check'] = path
            if not valid:
                target = None
                guard['issued_path_rejection'] = path
        if target is None:
            self.second_failed = True
            self.failure_reason = 'no_checked_motion_available'
            self.event('independent_control_stopped', reason=self.failure_reason, guard=guard)
            raise RuntimeError('Independent control stopped: no verified safe command')
        self.control_report = dict(owner=owner, stage=self.mode, reason=reason, guard=guard, proposal=proposal.tolist(), issued=target.tolist(), attempt=self.second_attempts, object='soccer' if self.third_started is not None else 'golf' if self.second_started is not None else 'table_tennis', changed_indices=np.flatnonzero(abs(target - last) > 1e-07).tolist(), guard_modified_indices=np.flatnonzero(abs(target - proposal) > 1e-07).tolist())
        return self.layout.pack(self.layout.unpack(target.astype(np.float32)))[None, :]

    def recover(self, obs, reason, stage=None):
        tick = self.t - 1
        self.pending_route = None
        self.failure_reason = reason
        before_contact = stage in (None, 'preshape', 'open_over_target', 'approach', 'second_observe', 'view')
        sufficient = TOTAL_TICKS - tick - HANDOFF_RESERVE_TICKS >= 120 and self.recovery_count < 2
        holding = getattr(getattr(self.mesh, 'witness', None), 'state', 'unknown')
        eligible = before_contact and sufficient and (holding != 'held')
        self.event('independent_recovery', reason=reason, stage=stage, eligible=bool(eligible), holding=holding, attempt=self.second_attempts, next_step='fresh_checked_view' if eligible else 'terminal')
        if not eligible:
            self.second_failed = True
            return
        self.recovery_count += 1
        active_route = self.mesh if self.mesh is not None else self.view
        if active_route is not None:
            self.safety_route = active_route.route
        self.configure(self.parameters)
        self.recovery_after = tick
        self.mesh = None
        self.view = None
        self.coarse_route = False
        self.refinement_history = []
        self.refinement_started = None
        self.mesh_last_plan_tick = None
        self.refinement_view_attempted = False
        self.view_attempted = False
        self.view_done = False
        self.mode = 'second_reobserve'

    def environment_current(self, obs):
        tick = self.t - 1
        self.observe_box(obs)
        if self.second_failed or self.mode == 'third_stopped':
            return False
        visible = orange(obs.rgb['cam_overhead'], self.C, self.radius)
        if visible is None and self.C is not None and (self.radius is not None):
            alternatives = self.wrist_observations(obs, dict(zip(self.layout.names, map(float, obs.q))))
            candidates = [item for item in alternatives if np.linalg.norm(np.asarray(item['center']) - self.C) <= 0.08]
            if len(candidates) == 1:
                visible = candidates[0]
            elif candidates and max((np.linalg.norm(np.asarray(item['center']) - candidates[0]['center']) for item in candidates)) < 0.035:
                visible = dict(candidates[0], center=np.median([item['center'] for item in candidates], axis=0))
        if visible is None and self.second_started is not None and (self.first_retention_tick is not None) and (self.box_seen is not None) and (0 <= tick - self.box_seen <= 10):
            visible = retained_orange(obs.rgb['cam_stereo_left'], obs.rgb['cam_stereo_right'], self.B, self.C, self.radius)
        if visible is not None and self.B is not None:
            center = np.asarray(visible['center'])
            if np.linalg.norm(center[:2] - self.B[:2]) < 0.16 and self.B[2] - 0.3 < center[2] < self.B[2] + 0.06:
                self.first_retention_tick = tick
        box_fresh = self.B is not None and self.box_seen is not None and (0 <= tick - self.box_seen <= 10)
        retention = self.first_retention_tick is not None and 0 <= tick - self.first_retention_tick <= 10
        support = self.mesh_memory.calibration is not None
        domain = dict(box_fresh=bool(box_fresh), first_retention=bool(retention), support_consistent=bool(support), retention_source=None if visible is None else visible.get('source', 'current_overhead'))
        if domain != getattr(self, 'environment_report', None):
            self.event('environment_domain', **domain)
        self.environment_report = domain
        return box_fresh and retention and support

    def act(self, obs):
        self.request_started = time.monotonic()
        source = self.support_source
        if self.second_started is not None and (not self.second_failed) and (self.mode != 'third_stopped') and (self.mesh_memory.acquired_tick is None or self.t - 1 - self.mesh_memory.acquired_tick >= 10):
            previous_support_attempt = source.attempted
            source.choose(self, obs, None, [])
            if source.attempted != previous_support_attempt:
                self.event('independent_support_observation', observed_tick=source.observed, calibration=source.calibration, previous_acquired_tick=self.mesh_memory.acquired_tick)
        self.mesh_memory.update(dict(observed=source.observed, calibration=source.calibration), self.t - 1)
        if self.second_started is None:
            action = FirstBall.act(self, obs)
            hand = [self.layout.names.index(n) for n in self.layout.groups['right_hand']]
            opened = np.max(abs(np.asarray(obs.q)[hand] - self.layout.initial_target[hand])) < 0.12
            fresh = self.last_visible is not None and self.t - self.last_visible <= 10
            inside = fresh and self.C is not None and (self.B is not None) and (np.linalg.norm(self.C[:2] - self.B[:2]) < 0.16) and (self.B[2] - 0.3 < self.C[2] < self.B[2] + 0.06)
            ready = self.mode == 'retain' and opened and inside
            self.first_retained_count = self.first_retained_count + 1 if ready else 0
            if self.first_retained_count >= 3:
                self.second_started = self.t - 1
                self.mode = 'second_observe'
                self.first_retention_tick = self.t - 1
                self.event('independent_handoff', to='independent_golf', visual_first_retention=True, measured_open=True)
            return action
        environment_valid = self.environment_current(obs)
        revoked_release = not self.second_failed and (not self.second_finished) and (self.mesh is not None) and self.mesh.active and (self.mode in ('second_release', 'second_withdraw')) and (not environment_valid)
        if revoked_release:
            self.golf_opening_started |= self.mesh.release_authorized
            self.mesh.release_authorized = False
            self.mesh.active = False
            self.mesh.failed = True
            self.mesh.failure_reason = 'release_environment_revalidation_failed'
            self.failure_reason = self.mesh.failure_reason
        if self.second_failed:
            self.pending_route = None
            self.mode = 'second_failed'
            return self.issue(obs, obs.q, 'independent_terminal', hold_measured=True, reason=self.failure_reason)
        if self.second_finished:
            raise StopIteration
        if self.t - 1 >= TOTAL_TICKS - HANDOFF_RESERVE_TICKS:
            self.second_failed = True
            self.failure_reason = 'handoff_reserve_exhausted'
            return self.issue(obs, obs.q, 'independent_terminal', hold_measured=True, reason=self.failure_reason)
        if not environment_valid:
            self.pending_route = None
            if self.environment_unknown_since is None:
                self.environment_unknown_since = self.t - 1
            if self.t - 1 - self.environment_unknown_since >= 30:
                self.second_failed = True
                self.failure_reason = 'box_support_or_first_retention_unknown'
            domain = getattr(self, 'environment_report', {})
            viewing = self.view is not None and self.view.active
            viewing = viewing or (self.coarse_route and self.mesh is not None and self.mesh.active and (self.mesh.route['waypoints'][self.mesh.index]['name'] in ('view_scan', 'open_over_target')))
            if self.second_failed or not (viewing and domain.get('box_fresh') and domain.get('support_consistent')):
                return self.issue(obs, obs.q, 'independent_reobserve', hold_measured=True, reason='fresh_box_support_and_first_retention_required')
        else:
            if self.environment_unknown_since is not None:
                active_route = self.mesh if self.mesh is not None else self.view
                if active_route is not None and active_route.active:
                    active_route.validated_box = np.full(3, np.nan)
                    valid, report = active_route.check_box(self, np.asarray(obs.q), self.B)
                    active_route.total_age += self.t - 1 - self.environment_unknown_since
                    active_route.line_index = None
                    if not valid or self.delivery_budget() < max(0, active_route.route['estimated_policy_ticks'] - active_route.total_age):
                        self.recover(obs, dict(reason='resumed_route_unavailable', path=report), active_route.route['waypoints'][active_route.index]['name'])
                    self.event('environment_route_revalidation', accepted=valid, path=report)
            self.environment_unknown_since = None
        if self.recovery_after is not None:
            detection, observation = self.entry_observation(obs)
            if detection is None or self.mesh_memory.calibration is None or self.t - 1 <= self.recovery_after:
                if self.t - 1 - self.recovery_after >= 30:
                    self.second_failed = True
                return self.issue(obs, self.last_target, 'independent_reobserve', reason='recovery_requires_new_visual_evidence')
            route, report = view_plan(self.robot, self.routes.geometry, self.layout, np.asarray(obs.q), self.B, self.mesh_memory.calibration['plane_corrected'][2] - 0.75, self.mesh_wrist_prior, self.delivery_budget(), center=detection['center'], lateral=True)
            if route is not None:
                endpoints = np.asarray([waypoint['q'] for waypoint in route['waypoints']])
                repeated = any((previous.shape == endpoints.shape and np.allclose(previous, endpoints, atol=0.0001, rtol=0) for previous in self.recovery_routes))
                if repeated:
                    route = None
                    report = dict(reason='no_untried_recovery_view')
                else:
                    self.recovery_routes.append(endpoints.copy())
            self.event('independent_recovery_route', accepted=route is not None, report=report)
            self.recovery_after = None
            if route is None:
                self.second_failed = True
                self.failure_reason = report.get('reason', 'no_safe_alternative_view')
            else:
                self.view = Segment(route, self.t - 1, self.mesh_grasp)
            return self.issue(obs, self.last_target, 'independent_reobserve', reason='recovery_view_checked')
        if self.view is not None:
            self.mode = 'second_view_scan'
            if not self.view.active:
                failed = self.view.failed
                self.view_done = self.view.finished
                self.view = None
                if failed:
                    self.recover(obs, 'view_path_failed', 'view')
                return self.issue(obs, self.last_target, 'independent_reobserve', reason='view_scan_completed')
            target, report = self.view.step(self, obs)
            self.event('independent_view_scan', **report, candidate_command=target.tolist())
            return self.issue(obs, target, 'independent_view', reason=report['status'])
        if self.mesh is not None:
            if not self.mesh.active:
                failed = self.mesh.failed
                self.second_finished = self.mesh.finished
                if failed:
                    self.recover(obs, self.mesh.failure_reason, self.mesh.route['waypoints'][self.mesh.index]['name'])
                return self.issue(obs, self.last_target, 'independent_terminal', reason='segment_complete_or_failed')
            if self.coarse_route and self.mesh.route['waypoints'][self.mesh.index]['name'] == 'approach':
                if self.refinement_started is None:
                    self.refinement_started = self.t - 1
                anchor = np.array(self.mesh.route['center'])
                calibration = self.mesh_memory.calibration
                table_z = anchor[2] - self.mesh_grasp['radius_m'] if calibration is None else float(calibration['plane_corrected'][2] - 0.75)
                refinement_mode = self.parameters.get('refinement_mode', 'wrist')
                cross_view = refinement_mode in ('cross_view', 'stereo_anchor')
                refinement_anchor = anchor
                if cross_view:
                    stereo, stereo_report = self.mesh_stereo.observe(obs, self.routes.geometry, self.layout.names, self.t - 1, calibration, anchor)
                    if refinement_mode == 'stereo_anchor':
                        stereo = retain_stereo_horizontal(stereo)
                    if len(stereo) == 1:
                        refinement_anchor = np.asarray(stereo[0]['center'])
                found, report = held_observe(obs, self.robot, self.routes.geometry, self.layout.names, self.mesh_wrist_prior, refinement_anchor, table_z, supported=True)
                if cross_view:
                    combined, agreement = select(stereo, found, self.t - 1, self.t - 1, self.t - 1, fuse=refinement_mode == 'cross_view')
                    report = dict(wrist=report, stereo=stereo_report, agreement=agreement, refinement_reference='current_unique_stereo' if len(stereo) == 1 else 'coarse_identity_history')
                    found = [] if combined is None else [combined]
                candidate = None
                if len(found) == 1:
                    candidate = np.array(found[0]['center'], float)
                self.refinement_history.append(candidate)
                self.refinement_history = self.refinement_history[-3:]
                ready = bool(len(self.refinement_history) == 3 and all((x is not None for x in self.refinement_history)) and (max((np.linalg.norm((x - self.refinement_history[-1])[:2]) for x in self.refinement_history)) < 0.008))
                pending_confirmation = bool(not ready and len(self.refinement_history) >= 2 and all((x is not None for x in self.refinement_history[-2:])) and (np.linalg.norm((self.refinement_history[-1] - self.refinement_history[-2])[:2]) < 0.008))
                self.event('independent_target_refinement', ready=ready, pending_confirmation=pending_confirmation, vision=report, current=found, refinement_center=None if candidate is None else candidate.tolist(), height_source='registered_static_support_memory' if self.mesh_memory.calibration is not None else 'current_raw_silhouette', coarse_center=anchor.tolist())
                if self.t - 1 - self.refinement_started >= 30:
                    self.recover(obs, 'refinement_observation_expired', 'approach')
                elif self.pending_route is not None and (not ready or candidate is None or np.linalg.norm(candidate - self.pending_route['route']['center']) > 0.003):
                    age = self.t - 1 - self.refinement_started
                    if self.recovery_count == 0 and age + 4 < 30 and (self.delivery_budget() >= 120):
                        self.failure_reason = 'staged_target_reobservation_failed'
                        self.recovery_count += 1
                        self.pending_route = None
                        self.refinement_history = []
                        self.event('refinement_reacquisition', reason=self.failure_reason, discarded_pending=True, refinement_age=age)
                        return self.issue(obs, self.last_target, 'independent_reobserve', reason='require_new_refinement_and_route')
                    self.recover(obs, 'staged_target_reobservation_failed', 'approach')
                elif ready:
                    center = np.median(np.stack(self.refinement_history), axis=0)
                    route, report = self.refined_route(obs, center)
                    self.event('mesh27_domain', status='refined_route_available' if route else 'refined_route_pending' if self.pending_route is not None else 'refined_route_unavailable', route_report=report, selected_center=center.tolist(), selected_route=route)
                    if route is not None:
                        self.mesh_grasp = route.get('grasp', self.mesh_grasp)
                        self.mesh = Segment(route, self.t - 1, self.mesh_grasp)
                        self.coarse_route = False
                    elif self.pending_route is None:
                        self.recover(obs, report, 'approach')
                elif self.t - 1 - self.refinement_started >= 10 and (not self.refinement_view_attempted) and (not pending_confirmation):
                    self.refinement_view_attempted = True
                    route, report = view_plan(self.robot, self.routes.geometry, self.layout, np.asarray(obs.q), self.B, table_z, self.mesh_wrist_prior, self.delivery_budget(), center=anchor, lateral=True)
                    self.event('independent_refinement_view', accepted=route is not None, report=report, route=route)
                    if route is not None:
                        self.mesh = Segment(route, self.t - 1, self.mesh_grasp)
                        self.refinement_started = None
                        self.refinement_history = []
                if self.pending_route is not None:
                    return self.issue(obs, obs.q, 'independent_reobserve', hold_measured=True, reason='complete_route_required_before_manipulation')
                return self.issue(obs, self.last_target, 'independent_reobserve', reason='mandatory_current_wrist_refinement_before_descent')
            self.mode = 'second_' + self.mesh.route['waypoints'][self.mesh.index]['name']
            P = self.robot.pose(dict(zip(self.layout.names, map(float, obs.q))))
            anchor = P[:3, :3] @ np.asarray(self.mesh_grasp['center_local_m']) + P[:3, 3]
            continuation = None
            at_drop = self.mode == 'second_release' and (not self.mesh.release_authorized) and self.mesh.held and (self.mesh.witness.last_observed_tick == self.t - 2)
            if self.mode in ('second_transport_raise', 'second_transport') or at_drop:
                continuation = continuation_prior(self.mesh.witness, self.t - 1, P, self.layout, self.mesh_grasp, obs.q, self.last_target)
            found, vision = held_observe(obs, self.robot, self.routes.geometry, self.layout.names, self.mesh_wrist_prior, anchor, anchor[2] - self.mesh_grasp['radius_m'], continuation=continuation)
            vision['release_transition_prior'] = bool(at_drop and continuation is not None)
            d = found[0] if len(found) == 1 else None
            if self.parameters.get('close_view') == 'cross' and self.mode == 'second_close' and (not self.mesh.current_closure_ready) and (self.mesh.age < 12) and (d is None or np.linalg.norm(np.asarray(d['center']) - anchor) > 0.005):
                candidate, views = self.entry_observation(obs, anchor)
                evidence = dict(used=False, gate=views.get('gate'))
                if candidate is not None and (not candidate.get('coarse_only')):
                    fit = np.asarray(candidate['center'])
                    agrees = d is None or np.linalg.norm(fit - d['center']) < 0.008
                    within = np.linalg.norm(fit - anchor) <= 0.005
                    if agrees and within and (candidate.get('view_disagreement_m', 1.0) <= 0.008):
                        d = candidate
                        evidence['used'] = True
                vision['preclosure'] = evidence
            if d:
                d['tick'] = self.t - 1
            released = False
            if self.mode == 'second_withdraw':
                observation = {}
                release = retained_golf(obs.rgb, self.B, self.mesh_memory.calibration, report=observation, shape=self.stereo_box_shape)
                hand = [self.layout.names.index(n) for n in self.layout.groups['right_hand']]
                opened = self.mesh.release_authorized and np.max(abs(np.asarray(obs.q)[hand] - np.asarray(self.mesh.route['waypoints'][self.mesh.index]['q'])[hand])) < 0.12
                released = self.delivery.update(self.t - 1, release, self.B, opened)
                self.event('golf_retention', source=observation.get('source'), current=None if release is None else release.tolist(), measured_open=bool(opened), frames=len(self.delivery.history), ready=released)
            target, report = self.mesh.step(self, obs, d, released)
            self.second_finished = bool(self.mesh.finished)
            self.golf_opening_started |= bool(report.get('release_authorized'))
            self.event('mesh27_control', **report, vision=vision, candidate_command=target.tolist(), observation_tick=self.t - 1)
            return self.issue(obs, target, 'independent_view' if self.coarse_route else 'independent_golf', reason=report['status'])
        if self.t - 1 - self.second_started > 160 or (self.second_attempts >= 3 and self.pending_route is None):
            self.second_failed = True
            self.pending_route = None
            self.failure_reason = 'bounded_observation_or_route_search_exhausted'
            return self.issue(obs, self.last_target, 'independent_terminal', reason=self.failure_reason)
        if self.pending_route is None and self.mesh_last_plan_tick is not None and (self.t - 1 - self.mesh_last_plan_tick < 20):
            return self.issue(obs, self.last_target, 'independent_reobserve', reason='bounded_reobservation_interval')
        detection, observation = self.entry_observation(obs, None if self.pending_route is None else self.pending_route['route']['center'])
        if detection is None or (self.pending_route is not None and detection.get('coarse_only')):
            if self.pending_route is not None:
                self.recover(obs, 'staged_target_reobservation_failed', 'second_observe')
                return self.issue(obs, obs.q, 'independent_reobserve', hold_measured=True, reason='staged_target_reobservation_failed')
            if not self.view_attempted and self.t - 1 - self.second_started >= 10 and (self.mesh_memory.calibration is not None):
                self.view_attempted = True
                route, report = view_plan(self.robot, self.routes.geometry, self.layout, np.asarray(obs.q), self.B, self.mesh_memory.calibration['plane_corrected'][2] - 0.75, self.mesh_wrist_prior, 1190 - (self.t - 1))
                self.event('independent_view_plan', accepted=route is not None, report=report, route=route)
                if route is not None:
                    self.view = Segment(route, self.t - 1, self.mesh_grasp)
            self.event('mesh27_domain', status='unknown_observation', observation=observation)
            return self.issue(obs, self.last_target, 'independent_reobserve', reason='current_visual_identity_unknown')
        if self.pending_route is None:
            self.mesh_last_plan_tick = self.t - 1
            self.second_attempts += 1
        if detection.get('coarse_only'):
            table_z = self.mesh_memory.calibration['plane_corrected'][2] - 0.75
            current, vision = held_observe(obs, self.robot, self.routes.geometry, self.layout.names, self.mesh_wrist_prior, detection['center'], table_z, supported=True)
            measured = np.asarray(obs.q)
            valid, path = checked_segment(self.routes.geometry, self.layout, measured, measured, table_z, self.B, avoid_center=detection['center'], avoid_radius=self.mesh_grasp['radius_m'] + 0.04) if len(current) == 1 else (False, {})
            route, report = view_plan(self.robot, self.routes.geometry, self.layout, measured, self.B, table_z, self.mesh_wrist_prior, self.delivery_budget(), center=detection['center'])
            if route is None and valid:
                route = dict(waypoints=[dict(name='approach', q=measured.tolist())], center=detection['center'], box=self.B.tolist(), table_z_m=table_z, estimated_policy_ticks=30)
                report = dict(reason='current_wrist_view_requires_three_frame_refinement', vision=vision, path=path)
        else:
            route, report = self.refined_route(obs, detection['center'])
        if self.pending_route is not None:
            self.event('mesh27_domain', status='refined_route_pending', route_report=report, selected_center=detection['center'], selected_observation_tick=self.t - 1, selected_route=None, remaining_ticks=self.delivery_budget())
            return self.issue(obs, obs.q, 'independent_reobserve', hold_measured=True, reason='complete_route_required_before_manipulation')
        self.event('mesh27_domain', status=('coarse_view_available' if detection.get('coarse_only') else 'refined_route_available') if route else 'finite_route_search_failed', route_report=report, selected_center=detection['center'], selected_observation_tick=self.t - 1, selected_route=route, remaining_ticks=self.delivery_budget())
        if route is None:
            self.recover(obs, report, 'second_observe')
            return self.issue(obs, self.last_target, 'independent_reobserve', reason='finite_IK_or_path_search_failed')
        self.coarse_route = bool(detection.get('coarse_only'))
        self.mesh_grasp = route.get('grasp', self.mesh_grasp)
        self.mesh = Segment(route, self.t - 1, self.mesh_grasp)
        target, report = self.mesh.step(self, obs)
        self.second_finished = bool(self.mesh.finished)
        self.event('mesh27_control', **report, candidate_command=target.tolist())
        return self.issue(obs, target, 'independent_view' if self.coarse_route else 'independent_golf', reason='coarse_view_only' if self.coarse_route else 'refined_route_available')
