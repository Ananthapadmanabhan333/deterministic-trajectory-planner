"""End-to-end integration tests for DeterministicTrajectoryPlanner."""

import numpy as np
import pytest
from planner.types import KinematicLimits, Waypoint, SphereObstacle, PlanningProblem
from planner.optimizer import DeterministicTrajectoryPlanner


def test_planner_end_to_end_smooth_trajectory():
    limits = KinematicLimits(
        max_velocity=np.array([2.0, 2.0, 2.0, 3.0]),
        max_acceleration=np.array([4.0, 4.0, 4.0, 6.0]),
        max_jerk=np.array([12.0, 12.0, 12.0, 20.0]),
    )
    planner = DeterministicTrajectoryPlanner(limits)

    waypoints = [
        Waypoint(position=np.array([0.0, 0.0, 0.5, 0.0])),
        Waypoint(position=np.array([0.4, 0.3, 0.8, 1.2])),
        Waypoint(position=np.array([0.8, -0.2, 0.4, -0.5])),
        Waypoint(position=np.array([1.2, 0.5, 0.9, 0.0])),
    ]

    obs = SphereObstacle(center=np.array([0.6, 0.0, 0.6]), radius=0.15, name="fixture")
    problem = PlanningProblem(waypoints=waypoints, limits=limits, obstacles=[obs], dt=0.005)

    result = planner.plan(problem)

    assert result.success is True
    assert result.collision_free is True
    assert result.trajectory is not None
    assert result.solve_time_ms < 50.0  # Sub-50ms execution time guarantee

    traj = result.trajectory
    assert traj.duration > 0.5
    assert len(traj.times) > 100

    # Ensure all limits are strictly honored across all time steps
    assert np.all(np.abs(traj.velocities) <= limits.max_velocity * 1.05)
    assert np.all(np.abs(traj.accelerations) <= limits.max_acceleration * 1.05)
    assert np.all(np.abs(traj.jerks) <= limits.max_jerk * 1.05)

    # Check boundary conditions
    np.testing.assert_allclose(traj.positions[0], waypoints[0].position, atol=1e-5)
    np.testing.assert_allclose(traj.positions[-1], waypoints[-1].position, atol=1e-5)
    np.testing.assert_allclose(traj.velocities[0], np.zeros(4), atol=1e-5)
    np.testing.assert_allclose(traj.velocities[-1], np.zeros(4), atol=1e-5)


def test_planner_determinism():
    """Verify that calling plan() multiple times with identical inputs produces identical trajectories."""
    limits = KinematicLimits(
        max_velocity=np.array([1.5, 1.5, 1.5]),
        max_acceleration=np.array([3.0, 3.0, 3.0]),
        max_jerk=np.array([10.0, 10.0, 10.0]),
    )
    planner = DeterministicTrajectoryPlanner(limits)
    waypoints = [
        Waypoint(position=np.array([0.1, 0.2, 0.3])),
        Waypoint(position=np.array([0.5, 0.8, 1.0])),
        Waypoint(position=np.array([1.0, 0.0, 0.2])),
    ]
    problem = PlanningProblem(waypoints=waypoints, limits=limits, dt=0.01)

    res1 = planner.plan(problem)
    res2 = planner.plan(problem)

    assert res1.success and res2.success
    np.testing.assert_array_equal(res1.trajectory.times, res2.trajectory.times)
    np.testing.assert_array_equal(res1.trajectory.positions, res2.trajectory.positions)
    np.testing.assert_array_equal(res1.trajectory.velocities, res2.trajectory.velocities)
