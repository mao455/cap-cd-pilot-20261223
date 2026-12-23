import itertools
import numpy as np

def equivalent_targets(target, reference, layout):
    indices = [layout.names.index(n) for n in layout.groups['right_arm']]
    choices = []
    for i in indices:
        choices.append([float(target[i] + 2 * np.pi * k) for k in range(-2, 3) if layout.lower[i] + 0.08 <= target[i] + 2 * np.pi * k <= layout.upper[i] - 0.08])
    values = []
    for combination in itertools.product(*choices):
        q = np.asarray(target, float).copy()
        q[indices] = combination
        values.append((q, {layout.names[i]: float(q[i] - target[i]) for i in indices if abs(q[i] - target[i]) > 1e-08}))
    values.sort(key=lambda pair: (float(np.max(abs(pair[0][indices] - reference[indices]))), float(np.linalg.norm(pair[0][indices] - reference[indices]))))
    return values

def minimum_ticks(start, goal, layout):
    limits = np.full(len(start), 0.08)
    arms = [layout.names.index(n) for side in ['right_arm', 'left_arm'] for n in layout.groups[side]]
    limits[arms] = 0.04
    return int(np.ceil(float(np.max(abs(np.asarray(goal) - start) / limits))))
