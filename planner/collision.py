"""Analytical collision checking and deterministic obstacle bypass."""

from __future__ import annotations
from typing import List, Tuple, Optional
import numpy as np

from planner.types import SphereObstacle, Waypoint


def point_segment_distance(
    p: np.ndarray,
    seg_start: np.ndarray,
    seg_end: np.ndarray,
) -> Tuple[float, float, np.ndarray]:
    """Compute distance from point p to line segment [seg_start, seg_end].

    Returns (distance, projection_t, closest_point).
    """
    v = seg_end - seg_start
    v_norm_sq = float(np.dot(v, v))
    if v_norm_sq < 1e-12:
        dist = float(np.linalg.norm(p - seg_start))
        return dist, 0.0, seg_start.copy()

    u = p - seg_start
    t = float(np.clip(np.dot(u, v) / v_norm_sq, 0.0, 1.0))
    closest = seg_start + t * v
    dist = float(np.linalg.norm(p - closest))
    return dist, t, closest


class CollisionChecker:
    """Analytical collision detector and detour generator."""

    def __init__(self, obstacles: List[SphereObstacle], safety_margin: float = 0.05):
        self.obstacles = obstacles
        self.safety_margin = safety_margin

    def check_segment(
        self,
        p0: np.ndarray,
        p1: np.ndarray,
    ) -> Optional[Tuple[SphereObstacle, float, np.ndarray]]:
        """Check if segment [p0, p1] intersects any obstacle in 3D Cartesian coordinates.

        Returns (colliding_obstacle, t_collision, closest_point) or None.
        """
        # If DOF >= 3, use first 3 dimensions for Cartesian obstacle checking
        start_3d = p0[:3]
        end_3d = p1[:3]

        for obs in self.obstacles:
            dist, t, closest = point_segment_distance(obs.center, start_3d, end_3d)
            if dist < (obs.radius + self.safety_margin):
                return obs, t, closest

        return None

    def resolve_obstacle_detours(
        self,
        waypoints: List[Waypoint],
        max_detour_depth: int = 3,
    ) -> List[Waypoint]:
        """Deterministically insert detour waypoints around obstacles."""
        if not self.obstacles or len(waypoints) < 2:
            return waypoints

        current_pts = [wp.position.copy() for wp in waypoints]
        dof = current_pts[0].shape[0]

        for _ in range(max_detour_depth):
            detours_added = False
            new_pts = [current_pts[0]]

            for i in range(len(current_pts) - 1):
                p_a = current_pts[i]
                p_b = current_pts[i + 1]

                col = self.check_segment(p_a, p_b)
                if col is not None:
                    obs, t, closest_3d = col
                    detours_added = True

                    # Compute deterministic avoidance normal
                    v_3d = p_b[:3] - p_a[:3]
                    normal = closest_3d - obs.center
                    norm_len = np.linalg.norm(normal)

                    if norm_len < 1e-6:
                        # Closest point passed directly through sphere center: choose deterministic orthogonal
                        axis = np.array([0.0, 0.0, 1.0]) if abs(v_3d[2]) < 0.9 * np.linalg.norm(v_3d) else np.array([0.0, 1.0, 0.0])
                        normal = np.cross(v_3d, axis)
                        norm_len = np.linalg.norm(normal)
                        if norm_len < 1e-6:
                            normal = np.array([1.0, 0.0, 0.0])
                            norm_len = 1.0

                    normal_unit = normal / norm_len
                    detour_3d = obs.center + normal_unit * (obs.radius + self.safety_margin * 1.5)

                    # Build full-dof detour point
                    detour_full = (1.0 - t) * p_a + t * p_b
                    detour_full[:3] = detour_3d

                    new_pts.append(detour_full)

                new_pts.append(p_b)

            current_pts = new_pts
            if not detours_added:
                break

        # Convert back to Waypoint objects
        result_waypoints = []
        for i, pt in enumerate(current_pts):
            vel = waypoints[0].velocity if i == 0 else (waypoints[-1].velocity if i == len(current_pts) - 1 else None)
            result_waypoints.append(Waypoint(position=pt, velocity=vel))

        return result_waypoints
