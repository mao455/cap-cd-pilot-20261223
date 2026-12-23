import numpy as np
from contract import Obs, JointLayout

class Policy:

    def __init__(self, layout: JointLayout | None=None):
        self.layout = layout
        self.reset()

    def reset(self):
        self.initial_q = None
        self.last_target = None
        self.t = 0

    def observe(self, obs: Obs):
        if self.initial_q is None:
            self.initial_q = obs.q.copy()
            prior = self.layout.initial_target if self.layout is not None else None
            self.last_target = prior.copy() if prior is not None else obs.q.copy()
        self.t += 1

    def act(self, obs: Obs) -> np.ndarray:
        if self.layout is None:
            return self.last_target[None, :].copy()
        targets = self.layout.unpack(self.last_target)
        return self.layout.pack(targets)[None, :]
