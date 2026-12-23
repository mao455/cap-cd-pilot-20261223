import copy, itertools, numpy as np
from scipy.spatial.transform import Rotation
from registration_transform import effective_translation
from stereo_surface import ORIGIN

def fuse_calibrations(calibrations):
    result = copy.deepcopy(calibrations[-1])
    registrations = [item['pooled'] for item in calibrations]
    rotation = Rotation.from_matrix(np.asarray([item['rotation'] for item in registrations])).mean().as_matrix()
    translation = np.mean([effective_translation(item, ORIGIN) for item in registrations], axis=0)
    result['pooled']['rotation'] = rotation.tolist()
    result['pooled']['translation_m'] = (translation - ORIGIN + rotation @ ORIGIN).tolist()
    for field in ('median_robot_fit_mm', 'table_scatter_mm'):
        if all((field in item for item in registrations)):
            result['pooled'][field] = max((item[field] for item in registrations))
    if all(('plane_corrected' in item for item in calibrations)):
        plane = [0.0, 0.0, float(np.mean([item['plane_corrected'][2] for item in calibrations]))]
        result['plane_corrected'] = plane
        result['pooled']['plane_corrected'] = plane.copy()
    result['pooled'].pop('plane_original', None)
    result['pooled']['estimation'] = 'mean of three distinct admitted camera/support observations'
    return result

class CalibrationMemory:

    def __init__(self):
        self.seen = set()
        self.history = []
        self.calibration = None
        self.acquired_tick = None

    def update(self, source, current_tick):
        observed = source.get('observed')
        cal = source.get('calibration') or {}
        if self.calibration is not None and self.acquired_tick is not None and (current_tick - self.acquired_tick > 40):
            self.calibration = None
        if self.calibration is not None and observed in self.seen:
            return self.calibration
        if observed is None or not 0 <= current_tick - observed <= 10 or observed in self.seen or (not cal.get('available')):
            return None
        self.seen.add(observed)
        self.history.append((observed, copy.deepcopy(cal)))
        self.history = [entry for entry in self.history if current_tick - entry[0] <= 40]
        if len(self.history) < 3:
            return None
        probes = np.array([ORIGIN, [0.0, 0.0, 0.75], [0.5, 0.5, 0.75], [-0.5, 0.5, 0.75]])
        mapped = []
        for _, entry in self.history:
            reg = entry['pooled']
            mapped.append(probes @ np.array(reg['rotation']).T + effective_translation(reg, ORIGIN))
        mapped = np.asarray(mapped)
        groups = []
        for ids in itertools.combinations(range(len(mapped)), 3):
            cluster = mapped[list(ids)]
            center = cluster.mean(axis=0)
            spread = float(np.max(np.linalg.norm(cluster - center, axis=2)))
            if spread <= 0.008:
                groups.append((ids, center, spread))
        if not groups:
            return self.calibration
        centers = np.array([item[1] for item in groups])
        if np.max(np.linalg.norm(centers - centers.mean(axis=0), axis=2)) > 0.008:
            self.calibration = None
            return None
        ids, _, spread = max(groups, key=lambda item: (self.history[item[0][-1]][0], -item[2]))
        newest = self.history[ids[-1]][0]
        self.calibration = fuse_calibrations([self.history[index][1] for index in ids])
        self.acquired_tick = newest
        self.calibration['memory'] = dict(calibration_acquired_tick=newest, source_observation_ticks=[self.history[i][0] for i in ids], transform_spread_m=spread, static_camera_and_support_prior=True, object_is_not_assumed_stationary=True, scope='recent consistent calibration under original fixed camera/table protocol; new objects still require current RGB')
        return self.calibration
