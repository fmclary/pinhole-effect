'''A bimodal thickness distribution for pinhole-effect sims.

A ray either passes through the full material thickness `t_full` (with
probability `fraction`, the material-filled fraction x) or through empty
space / a pinhole with thickness 0 (with probability 1 - x). This is the
canonical thickness distribution behind the pinhole effect and is bimodal,
so no continuous scipy.stats distribution represents it.

The object exposes the subset of the scipy frozen-distribution interface
that the Sample/Experiment pipeline uses: .rvs, .mean, and .pdf (present
for validation; a two-point law has no ordinary density, so .pdf returns
0 away from the two support points).

When creating an instance of the BimodalThickness class, the user inputs 
the average thickness, since this is most consistent with the information 
one has after performing a real experiment. The initialization calculates 
`t_full` from `t_avg` and `fraction`.
'''
import numpy as np


class BimodalThickness:
    def __init__(self, fraction, t_avg):
        if not 0.0 <= fraction <= 1.0:
            raise ValueError(f"fraction must be in [0, 1] (got {fraction})")
        if t_avg < 0:
            raise ValueError(f"t_avg must be >= 0 (got {t_avg})")
        self.fraction = float(fraction)   # x: probability of full thickness
        self.t_full = float(t_avg/fraction)

    def rvs(self, size=None, random_state=None):
        """Draw thickness(es): t_full with prob x, else 0."""
        rng = (random_state if isinstance(random_state, np.random.Generator)
               else np.random.default_rng(random_state))
        u = rng.random(size=size)
        draw = np.where(u < self.fraction, self.t_full, 0.0)
        return float(draw) if size is None else draw

    def mean(self):
        """Expected thickness <t> = fraction * t_full = t_avg."""
        return self.fraction * self.t_full

    def pdf(self, t):
        """Present for interface compatibility; a two-point law has no
        ordinary density, so this returns 0 everywhere off the support.
        (The Experiment pipeline never calls this during a run.)"""
        t = np.asarray(t, dtype=float)
        out = np.zeros_like(t)
        return float(out) if out.ndim == 0 else out

    def __repr__(self):
        return (f"TwoPointThickness(fraction={self.fraction:g}, "
                f"t_full={self.t_full:g})")