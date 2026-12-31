"""Unit tests for analytical collision detection and detour routing."""

import numpy as np
import pytest
from planner.types import SphereObstacle, Waypoint
from planner.collision import CollisionChecker, point_segment_distance


def test_point_segment_distance():
    seg_start = np.array([0.0, 0.0, 0.0])
    seg_end = np.array([10.0, 0.0, 0.0])

    # Perpendicular point at midpoint
    dist, t, closest = point_segment_distance(np.array([5.0, 2.0, 0.0]), seg_start, seg_end)
    assert abs(dist - 2.0) < 1e-9
    assert abs(t - 0.5) < 1e-9
    np.testing.assert_allclose(closest, np.array([5.0, 0.0, 0.0]))

    # Beyond start point
    dist, t, closest = point_segment_distance(np.array([-2.0, 0.0, 0.0]), seg_start, seg_end)
    assert abs(dist - 2.0) < 1e-9
    assert abs(t - 0.0) < 1e-9


def test_obstacle_detour_routing():
    obs = SphereObstacle(center=np.array([2.5, 0.0, 0.0]), radius=0.5, name="column")
    checker = CollisionChecker(obstacles=[obs], safety_margin=0.1)

    p0 = np.array([0.0, 0.0, 0.0])
    p1 = np.array([5.0, 0.0, 0.0])

    # Direct line intersects obstacle
    col = checker.check_segment(p0, p1)
    assert col is not None

    # Resolve detours
    waypoints = [Waypoint(position=p0), Waypoint(position=p1)]
    routed = checker.resolve_obstacle_detours(waypoints)

    assert len(routed) > 2
    # Verify no new segment intersects the obstacle
    for i in range(len(routed) - 1):
        c = checker.check_segment(routed[i].position, routed[i + 1].position)
        assert c is None
