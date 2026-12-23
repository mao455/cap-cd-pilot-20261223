import numpy as np

class ContactProbe:

    def __init__(self):
        self.last = None
        self.count = 0

    def observe(self, tick, hand, previous, goal, start, groups, center_residual, arrived):
        data = np.stack((hand, previous, goal, start))
        if self.last is None or tick != self.last[0] + 1:
            self.count = 0
            stable = False
        else:
            stable = bool(np.max(abs(self.last[1] - hand)) < 0.004)
        self.last = (tick, hand.copy())
        self.count = self.count + 1 if stable else 0
        if not np.isfinite(data).all() or not groups or set(groups) != {1, 2, 3}:
            return (False, 'invalid')
        if not arrived or np.max(abs(previous - goal)) > 0.0001:
            return (False, 'moving_goal')
        if self.count < 4 or np.max(abs(hand - goal)) >= 0.045:
            return (False, 'tracking')
        if center_residual is None or not np.isfinite(center_residual).all() or np.linalg.norm(center_residual) > 0.008:
            return (False, 'missing_visual_support')
        direction = np.sign(goal - start)
        lag = (goal - hand) * direction
        response = {k: max((lag[j] for j in ix)) for k, ix in groups.items()}
        if response[1] <= 0.003 or max(response[2], response[3]) <= 0.003:
            return (False, 'no_opposition')
        moving = [i for ids in groups.values() for i in ids]
        idle = [i for i in range(len(hand)) if i not in moving]
        if np.min(((hand - start) * direction)[moving]) < -0.02 or (idle and max(abs(hand[idle] - goal[idle])) >= 0.025):
            return (False, 'contradiction')
        return (True, 'guarded_trial_only')
