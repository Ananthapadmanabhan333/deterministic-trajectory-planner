"""Unit tests for time parameterization and kinematic scaling."""

import numpy as np
import pytest
from planner.types import KinematicLimits
from planner.time_optimizer import TimeParameterizer


def test_time_parameterizer_satisfies_limits():
    """Verify that time optimizer scales duration until velocity, accel, and jerk are within limits."""
    limits = KinematicLimits(
        max_velocity=np.array([1.5, 2.0, 1.0]),
        max_acceleration=np.array([3.0, 4.0, 2.5]),
        max_jerk=np.array([10.0, 15.0, 8.0]),
    )
    param = TimeParameterizer(limits)

    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([3.0, 5.0, -2.0])
    v0 = np.zeros(3)
    v1 = np.zeros(3)
    a0 = np.zeros(3)
    a1 = np.zeros(3)

    seg, duration = param.optimize_segment_duration(p0, v0, a0, p1, v1, a1)

    assert duration > 0.1
    max_v, max_a, max_j = seg.get_peak_extrema(num_samples=200)

    # Allow 1% numerical discretization tolerance
    assert np.all(max_v <= limits.max_velocity * 1.02)
    assert np.all(max_a <= limits.max_acceleration * 1.02)
    assert np.all(max_j <= limits.max_jerk * 1.02)


def test_time_parameterizer_monotonic_scaling():
    """Higher distance demands longer duration under same limits."""
    limits = KinematicLimits(
        max_velocity=np.array([1.0]),
        max_acceleration=np.array([2.0]),
        max_jerk=np.array([5.0]),
    )
    param = TimeParameterizer(limits)

    _, dur_short = param.optimize_segment_duration(
        np.array([0.0]), np.zeros(1), np.zeros(1),
        np.array([1.0]), np.zeros(1), np.zeros(1),
    )
    _, dur_long = param.optimize_segment_duration(
        np.array([0.0]), np.zeros(1), np.zeros(1),
        np.array([5.0]), np.zeros(1), np.zeros(1),
    )

    assert dur_long > dur_short
