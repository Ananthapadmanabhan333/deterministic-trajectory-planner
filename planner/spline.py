"""Quintic polynomial trajectory segment implementation.

Guarantees C^2 continuity (position, velocity, acceleration) and bounded jerk.
Solves the boundary value problem analytically with exact closed-form coefficients:
p(0) = p0, v(0) = v0, a(0) = a0
p(T) = p1, v(T) = v1, a(T) = a1
"""

from __future__ import annotations
from dataclasses import dataclass
from typing import Tuple
import numpy as np


@dataclass
class QuinticSegment:
    """A multi-dimensional quintic polynomial segment over duration T."""
    duration: float
    c0: np.ndarray  # (dof,)
    c1: np.ndarray  # (dof,)
    c2: np.ndarray  # (dof,)
    c3: np.ndarray  # (dof,)
    c4: np.ndarray  # (dof,)
    c5: np.ndarray  # (dof,)

    @classmethod
    def fit(
        cls,
        p0: np.ndarray,
        v0: np.ndarray,
        a0: np.ndarray,
        p1: np.ndarray,
        v1: np.ndarray,
        a1: np.ndarray,
        duration: float,
    ) -> QuinticSegment:
        """Compute the unique quintic polynomial matching the boundary conditions."""
        if duration <= 1e-9:
            raise ValueError(f"Duration must be strictly positive, got {duration}")

        T = float(duration)
        T2 = T * T
        T3 = T2 * T
        T4 = T3 * T
        T5 = T4 * T

        # c0, c1, c2 from initial conditions at t=0
        c0 = np.array(p0, dtype=np.float64)
        c1 = np.array(v0, dtype=np.float64)
        c2 = 0.5 * np.array(a0, dtype=np.float64)

        # Delta position, velocity, and acceleration required at t=T
        dp = p1 - (c0 + c1 * T + c2 * T2)
        dv = v1 - (c1 + 2.0 * c2 * T)
        da = a1 - (2.0 * c2)

        # Invert the 3x3 linear system for [c3, c4, c5]:
        # [   T^3     T^4     T^5 ] [ c3 ]   [ dp ]
        # [ 3*T^2   4*T^3   5*T^4 ] [ c4 ] = [ dv ]
        # [ 6*T    12*T^2  20*T^3 ] [ c5 ]   [ da ]
        #
        # Closed-form inverse yields:
        c3 = (10.0 * dp - 4.0 * dv * T + 0.5 * da * T2) / T3
        c4 = (-15.0 * dp + 7.0 * dv * T - da * T2) / T4
        c5 = (6.0 * dp - 3.0 * dv * T + 0.5 * da * T2) / T5

        return cls(duration=T, c0=c0, c1=c1, c2=c2, c3=c3, c4=c4, c5=c5)

    def eval_position(self, t: float | np.ndarray) -> np.ndarray:
        """p(t) = c0 + c1*t + c2*t^2 + c3*t^3 + c4*t^4 + c5*t^5"""
        t = np.clip(t, 0.0, self.duration)
        if isinstance(t, np.ndarray):
            t_col = t[..., np.newaxis]
            return (
                self.c0
                + self.c1 * t_col
                + self.c2 * (t_col ** 2)
                + self.c3 * (t_col ** 3)
                + self.c4 * (t_col ** 4)
                + self.c5 * (t_col ** 5)
            )
        return (
            self.c0
            + self.c1 * t
            + self.c2 * (t ** 2)
            + self.c3 * (t ** 3)
            + self.c4 * (t ** 4)
            + self.c5 * (t ** 5)
        )

    def eval_velocity(self, t: float | np.ndarray) -> np.ndarray:
        """v(t) = c1 + 2*c2*t + 3*c3*t^2 + 4*c4*t^3 + 5*c5*t^4"""
        t = np.clip(t, 0.0, self.duration)
        if isinstance(t, np.ndarray):
            t_col = t[..., np.newaxis]
            return (
                self.c1
                + 2.0 * self.c2 * t_col
                + 3.0 * self.c3 * (t_col ** 2)
                + 4.0 * self.c4 * (t_col ** 3)
                + 5.0 * self.c5 * (t_col ** 4)
            )
        return (
            self.c1
            + 2.0 * self.c2 * t
            + 3.0 * self.c3 * (t ** 2)
            + 4.0 * self.c4 * (t ** 3)
            + 5.0 * self.c5 * (t ** 4)
        )

    def eval_acceleration(self, t: float | np.ndarray) -> np.ndarray:
        """a(t) = 2*c2 + 6*c3*t + 12*c4*t^2 + 20*c5*t^3"""
        t = np.clip(t, 0.0, self.duration)
        if isinstance(t, np.ndarray):
            t_col = t[..., np.newaxis]
            return (
                2.0 * self.c2
                + 6.0 * self.c3 * t_col
                + 12.0 * self.c4 * (t_col ** 2)
                + 20.0 * self.c5 * (t_col ** 3)
            )
        return (
            2.0 * self.c2
            + 6.0 * self.c3 * t
            + 12.0 * self.c4 * (t ** 2)
            + 20.0 * self.c5 * (t ** 3)
        )

    def eval_jerk(self, t: float | np.ndarray) -> np.ndarray:
        """j(t) = 6*c3 + 24*c4*t + 60*c5*t^2"""
        t = np.clip(t, 0.0, self.duration)
        if isinstance(t, np.ndarray):
            t_col = t[..., np.newaxis]
            return 6.0 * self.c3 + 24.0 * self.c4 * t_col + 60.0 * self.c5 * (t_col ** 2)
        return 6.0 * self.c3 + 24.0 * self.c4 * t + 60.0 * self.c5 * (t ** 2)

    def get_peak_extrema(self, num_samples: int = 100) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Compute maximum absolute velocity, acceleration, and jerk across the segment."""
        ts = np.linspace(0.0, self.duration, num_samples)
        vels = self.eval_velocity(ts)  # (N, dof)
        accs = self.eval_acceleration(ts)  # (N, dof)
        jerks = self.eval_jerk(ts)  # (N, dof)

        max_v = np.max(np.abs(vels), axis=0)
        max_a = np.max(np.abs(accs), axis=0)
        max_j = np.max(np.abs(jerks), axis=0)
        return max_v, max_a, max_j
