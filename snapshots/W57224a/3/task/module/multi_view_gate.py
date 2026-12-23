import numpy as np

def select(stereo, wrist, current_tick, stereo_tick, wrist_tick, max_separation_m=0.018, fuse=False):
    if stereo_tick != current_tick or wrist_tick != current_tick:
        return (None, dict(reason='mismatched_input_versions', status='unknown'))
    compatible = []
    for a in stereo:
        for b in wrist:
            delta = float(np.linalg.norm(np.array(a['center']) - b['center']))
            if delta <= max_separation_m:
                compatible.append((a, b, delta))
    groups = []
    for a, b, delta in compatible:
        if not any((np.linalg.norm(np.array(a['center']) - c[0]['center']) < 0.012 for c in groups)):
            groups.append((a, b, delta))
    if len(groups) != 1:
        return (None, dict(reason='ambiguous_cross_view_targets' if groups else 'no_cross_view_agreement', status='unknown', compatible_pairs=len(compatible), target_groups=len(groups)))
    a, b, delta = groups[0]
    selected = dict(a, source='stereo_target_cross_checked_by_current_wrist', wrist_center=b['center'], view_disagreement_m=delta)
    if fuse:
        selected.update(center=((np.asarray(a['center']) + np.asarray(b['center'])) / 2).tolist(), stereo_center=a['center'], source='current_stereo_wrist_center_mean')
    return (selected, dict(reason='unique_current_cross_view_target', status='available_hypothesis', view_disagreement_m=delta, compatible_pairs=len(compatible), shared_support_calibration=True, scope='identity consistency screen, not a certified error bound, possession or dynamic capture proof'))
