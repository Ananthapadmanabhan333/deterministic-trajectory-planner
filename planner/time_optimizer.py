"""Deterministic time scaling optimizer for kinematic limit satisfaction."""

from __future__ import annotations
from typing import Tuple
import numpy as np

from planner.spline import QuinticSegment
from planner.types import KinematicLimits


class TimeParameterizer:
    """Computes the minimal deterministic execution duration for a trajectory segment."""

    def __init__(self, limits: KinematicLimits, max_iterations: int = 20, tolerance: float = 1e-3):
        self.limits = limits
        self.max_iterations = max_iterations
        self.tolerance = tolerance

    def optimize_segment_duration(
        self,
        p0: np.ndarray,
        v0: np.ndarray,
        a0: np.ndarray,
        p1: np.ndarray,
        v1: np.ndarray,
        a1: np.ndarray,
        initial_duration_hint: float | None = None,
    ) -> Tuple[QuinticSegment, float]:
        """Find the minimal duration T such that all kinematic constraints are strictly satisfied."""
        dp = np.abs(p1 - p0)

        # Baseline analytical lower bound from physics
        t_v = np.max(dp / self.limits.max_velocity) * 1.875
        t_a = np.max(np.sqrt(np.maximum(0.0, dp * 5.77 / self.limits.max_acceleration)))
        t_j = np.max(np.cbrt(np.maximum(0.0, dp * 60.0 / self.limits.max_jerk)))

        T = max(float(max(t_v, t_a, t_j)), 0.05)
        if initial_duration_hint is not None and initial_duration_hint > T:
            T = float(initial_duration_hint)

        segment = QuinticSegment.fit(p0, v0, a0, p1, v1, a1, duration=T)

        for iteration in range(self.max_iterations):
            max_v, max_a, max_j = segment.get_peak_extrema(num_samples=120)

            ratio_v = np.max(max_v / self.limits.max_velocity)
            ratio_a = np.max(max_a / self.limits.max_acceleration)
            ratio_j = np.max(max_j / self.limits.max_jerk)

            worst_ratio = max(ratio_v, ratio_a, ratio_j)

            if worst_ratio <= 1.0 + self.tolerance:
                # All limits satisfied within tolerance
                return segment, T

            # Compute conservative scaling factor
            scale_v = ratio_v
            scale_a = np.sqrt(ratio_a)
            scale_j = np.cbrt(ratio_j)
            scale = max(scale_v, scale_a, scale_j)

            # Multiply by a safety margin of 1.02 to ensure quick monotonic convergence
            scale = max(scale * 1.02, 1.05)
            T = float(T * scale)
            segment = QuinticSegment.fit(p0, v0, a0, p1, v1, a1, duration=T)

        return segment, T
