"""Unit tests for quintic polynomial segment."""

import numpy as np
import pytest
from planner.spline import QuinticSegment


def test_quintic_boundary_conditions():
    """Verify that p(0), v(0), a(0) and p(T), v(T), a(T) match analytically."""
    p0 = np.array([0.0, 1.0, -0.5])
    v0 = np.array([0.1, -0.2, 0.0])
    a0 = np.array([0.5, 0.0, -0.1])

    p1 = np.array([1.5, -0.5, 2.0])
    v1 = np.array([-0.1, 0.3, 0.2])
    a1 = np.array([0.0, -0.4, 0.1])

    duration = 2.5
    seg = QuinticSegment.fit(p0, v0, a0, p1, v1, a1, duration=duration)

    # Check t=0
    np.testing.assert_allclose(seg.eval_position(0.0), p0, atol=1e-10)
    np.testing.assert_allclose(seg.eval_velocity(0.0), v0, atol=1e-10)
    np.testing.assert_allclose(seg.eval_acceleration(0.0), a0, atol=1e-10)

    # Check t=T
    np.testing.assert_allclose(seg.eval_position(duration), p1, atol=1e-10)
    np.testing.assert_allclose(seg.eval_velocity(duration), v1, atol=1e-10)
    np.testing.assert_allclose(seg.eval_acceleration(duration), a1, atol=1e-10)


def test_quintic_continuity_and_derivatives():
    """Numerically verify velocity is derivative of position, acc is deriv of vel, jerk is deriv of acc."""
    p0 = np.array([0.2, -1.0])
    v0 = np.array([0.0, 0.5])
    a0 = np.array([0.1, 0.0])
    p1 = np.array([2.0, 1.5])
    v1 = np.array([0.0, -0.2])
    a1 = np.array([0.0, 0.0])

    duration = 3.0
    seg = QuinticSegment.fit(p0, v0, a0, p1, v1, a1, duration=duration)

    t = 1.25
    eps = 1e-6
    # Derivative of position vs velocity
    numerical_vel = (seg.eval_position(t + eps) - seg.eval_position(t - eps)) / (2 * eps)
    np.testing.assert_allclose(numerical_vel, seg.eval_velocity(t), rtol=1e-4)

    # Derivative of velocity vs acceleration
    numerical_acc = (seg.eval_velocity(t + eps) - seg.eval_velocity(t - eps)) / (2 * eps)
    np.testing.assert_allclose(numerical_acc, seg.eval_acceleration(t), rtol=1e-4)

    # Derivative of acceleration vs jerk
    numerical_jerk = (seg.eval_acceleration(t + eps) - seg.eval_acceleration(t - eps)) / (2 * eps)
    np.testing.assert_allclose(numerical_jerk, seg.eval_jerk(t), rtol=1e-4)
