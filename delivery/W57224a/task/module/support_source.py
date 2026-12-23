import numpy as np
from stereo_surface import StereoSurface, ORIGIN
from vision import BASE_R, BASE_T
from support_registration import register_consensus
from support_registration import choose_supported

class SupportSource:

    def __init__(self):
        self.surface = StereoSurface()
        self.attempted = None
        self.observed = None
        self.plane = None
        self.calibration = None

    def choose(self, p, obs, primary, alternatives):
        tick = p.t - 1
        if self.attempted is None or tick - self.attempted >= 5:
            self.attempted = tick
            self.surface.detect(obs.rgb['cam_stereo_left'], obs.rgb['cam_stereo_right'])
            self.calibration = dict(available=False, reason='stereo_support_unavailable') if self.surface.last_surface is None else register_consensus(p.routes.geometry, p.layout.names, obs.q, self.surface.last_surface, BASE_R, BASE_T, ORIGIN, dense=getattr(p, 'second_started', None) is not None)
            if self.calibration.get('available'):
                self.plane = np.asarray(self.calibration['plane_corrected'])
                self.observed = tick
        age = None if self.observed is None else tick - self.observed
        rejected = []
        if p.mode in ('clearance', 'approach', 'descend', 'retry_open') and self.plane is not None and (age is not None) and (0 <= age <= 10):

            def on_support(d):
                c = BASE_R @ np.asarray(d['center']) + BASE_T
                height = float(c[2] - np.dot(c[:2], self.plane[:2]) - self.plane[2] - p.radius)
                if height > 0.04:
                    rejected.append(dict(source=d.get('source'), center=np.asarray(d['center']).tolist(), height_above_support_m=height))
                    return False
                return True
            alternatives = [d for d in alternatives if on_support(d)]
            if primary is not None and (not on_support(primary)):
                primary = max(alternatives, key=lambda d: d.get('fill', 0), default=None)
        result, report = choose_supported(primary, alternatives, self.plane, age, p.radius, BASE_R, BASE_T)
        report['precontact_high_rejected'] = rejected
        report['upper_support_scope'] = '40mm precontact identity screen; never applied to closed-hand lift or transport'
        report['calibration'] = self.calibration
        report['goal_source_before'] = None if primary is None else primary.get('source', 'overhead')
        report['extra_ACT_calls'] = 0
        return (result, report)
