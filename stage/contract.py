from dataclasses import dataclass
from typing import Mapping
import numpy as np

@dataclass(frozen=True)
class Obs:
    q: np.ndarray
    rgb: Mapping[str, np.ndarray]
    instruction: str

@dataclass(frozen=True)
class JointLayout:
    names: tuple[str, ...]
    groups: dict[str, tuple[str, ...]]
    lower: np.ndarray
    upper: np.ndarray
    initial_target: np.ndarray | None = None

    @classmethod
    def from_dict(cls, spec):
        names = tuple(spec['active_joint_names'])
        groups = {k: tuple(v) for k, v in spec['groups'].items()}
        required = {'left_arm', 'left_hand', 'right_arm', 'right_hand'}
        if groups.keys() != required or not all(groups.values()):
            raise ValueError('Need four non-empty named groups')
        flat = [n for part in groups.values() for n in part]
        if not all((isinstance(n, str) and n for n in names)) or len(names) != len(set(names)) or sorted(flat) != sorted(names):
            raise ValueError('Groups must partition the runtime active joints')
        lo, hi = (np.asarray(spec[k], dtype=np.float32) for k in ('lower', 'upper'))
        if lo.shape != (len(names),) or hi.shape != lo.shape or (not np.isfinite(lo).all()) or (not np.isfinite(hi).all()) or (not np.all(lo <= hi)):
            raise ValueError('Invalid joint limits')
        target = np.asarray(spec['initial_hold_target'], dtype=np.float32) if 'initial_hold_target' in spec else None
        layout = cls(names, groups, lo, hi, target)
        if target is not None:
            layout.pack(layout.unpack(target))
        return layout

    def pack(self, targets: Mapping[str, Mapping[str, float]]) -> np.ndarray:
        if set(targets) != set(self.groups):
            raise ValueError('Specify both arms and both hands')
        united = {}
        for key, group in self.groups.items():
            if set(targets[key]) != set(group):
                raise ValueError(f'Unexpected or incomplete names in {key}')
            united.update(targets[key])
        result = np.asarray([united[n] for n in self.names], dtype=np.float32)
        if result.shape != self.lower.shape or not np.isfinite(result).all():
            raise ValueError('Target must contain finite scalars')
        if np.any(result < self.lower) or np.any(result > self.upper):
            bad = np.flatnonzero((result < self.lower) | (result > self.upper))
            raise ValueError(f'Out-of-range targets: {[(self.names[i], float(result[i]), float(self.lower[i]), float(self.upper[i])) for i in bad]}')
        return result

    def unpack(self, q):
        arr = np.asarray(q, dtype=np.float32)
        if arr.shape != (len(self.names),) or not np.isfinite(arr).all():
            raise ValueError('Invalid joint vector')
        values = dict(zip(self.names, arr.tolist()))
        return {key: {name: values[name] for name in order} for key, order in self.groups.items()}
