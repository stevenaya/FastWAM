"""Executor-prior constraints for FastWAM: which rows follow the running trajectory.

The caller sends the trajectory the arms are executing (``Prior.actions``) and
how many rows of the new chunk will already have been executed at takeover
(``Prior.frozen``). Nothing here measures time.
"""

import numpy as np


class ExecutionRTC:
    def __init__(self, horizon, *, ramp_steps=6, ramp_rate=5):
        self.horizon = horizon
        self.ramp_steps, self.ramp_rate = ramp_steps, ramp_rate

    def prepare(self, prior, params):
        """Return (prior [horizon,16], update weights [horizon]); (None, None) starts afresh.

        ``prior`` is the runtime's ``Prior`` or None; its ``qpos`` rows are the targets.
        """
        if prior is None:
            return None, None
        frozen, prior = int(prior.frozen), prior.actions["qpos"]
        if frozen >= self.horizon:
            raise ValueError(
                f"prior.frozen {frozen} leaves nothing of the {self.horizon}-row horizon to predict"
            )
        prior = np.asarray(prior, dtype=np.float32)
        if prior.ndim != 2 or prior.shape[1] != 16 or not len(prior):
            raise ValueError("prior.actions must be [rows, 16] absolute targets")
        rows = min(len(prior), self.horizon)
        targets = np.empty((self.horizon, 16), dtype=np.float32)
        targets[:rows] = prior[:rows]
        targets[rows:] = prior[rows - 1]  # Past the planned rows the arms hold the last one.

        ramp_steps = int(params.get("rtc_ramp_steps", self.ramp_steps))
        rate = float(params.get("rtc_ramp_rate", self.ramp_rate))
        # The ramp starts at weight zero, so its first row is frozen too:
        # begin it on the last frozen row instead of freezing one row more.
        start = max(frozen - 1, 0) if ramp_steps else frozen
        count = min(ramp_steps, self.horizon - start)
        weights = np.ones(self.horizon, dtype=np.float32)
        weights[:start] = 0
        if count:
            ramp = np.arange(count, dtype=np.float32) / count
            # The first free row after the ramp has weight one. Rate 0 is linear.
            weights[start:start + count] = ramp if rate == 0 else (
                -np.expm1(-rate * ramp) / -np.expm1(-rate)
            )
        return targets, weights
