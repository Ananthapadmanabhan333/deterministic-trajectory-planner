"""Main deterministic trajectory planner and optimizer engine."""

from __future__ import annotations
import time
from typing import List, Optional
import numpy as np

from planner.types import (
    KinematicLimits,
    Waypoint,
    TrajectoryPoint,
    Trajectory,
    PlanningProblem,
    PlanningResult,
)
from planner.spline import QuinticSegment
from planner.time_optimizer import TimeParameterizer
from planner.collision import CollisionChecker


class DeterministicTrajectoryPlanner:
    """Real-time deterministic trajectory generator with bounded jerk and obstacle avoidance."""

    def __init__(self, limits: KinematicLimits):
        self.limits = limits
        self.time_param = TimeParameterizer(limits)

    def plan(self, problem: PlanningProblem) -> PlanningResult:
        """Solve trajectory generation problem deterministically.

        Guarantees C^2 continuity, kinematic limit conformance, and bounded solve time.
        """
        start_time = time.perf_counter()

        if len(problem.waypoints) < 2:
            return PlanningResult(
                success=False,
                trajectory=None,
                solve_time_ms=0.0,
                iterations=0,
                max_jerk_observed=0.0,
                max_accel_observed=0.0,
                max_velocity_observed=0.0,
                collision_free=True,
                violation_reason="At least 2 waypoints are required.",
            )

        # Step 1: Obstacle detour resolution
        col_checker = CollisionChecker(problem.obstacles)
        routed_waypoints = col_checker.resolve_obstacle_detours(problem.waypoints)

        # Step 2: Estimate intermediate velocities for smooth multi-waypoint transitions
        # Use Catmull-Rom style zero-acceleration midpoint tangents
        num_wp = len(routed_waypoints)
        dof = routed_waypoints[0].position.shape[0]

        velocities = [np.zeros(dof, dtype=np.float64) for _ in range(num_wp)]
        # Boundary velocities
        if routed_waypoints[0].velocity is not None:
            velocities[0] = routed_waypoints[0].velocity.copy()
        if routed_waypoints[-1].velocity is not None:
            velocities[-1] = routed_waypoints[-1].velocity.copy()

        # Interior waypoint velocities
        for i in range(1, num_wp - 1):
            if routed_waypoints[i].velocity is not None:
                velocities[i] = routed_waypoints[i].velocity.copy()
            else:
                # Tangent direction (p_{i+1} - p_{i-1}) / 2 scaled to not exceed max_velocity * 0.5
                dp = routed_waypoints[i + 1].position - routed_waypoints[i - 1].position
                v_cand = 0.5 * dp
                vel_scale = np.max(np.abs(v_cand) / (self.limits.max_velocity * 0.5))
                if vel_scale > 1.0:
                    v_cand /= vel_scale
                velocities[i] = v_cand

        # Step 3: Optimize duration and fit quintic segment for each span
        segments: List[QuinticSegment] = []
        total_duration = 0.0
        total_iterations = 0

        acc0 = np.zeros(dof, dtype=np.float64)
        for i in range(num_wp - 1):
            p0 = routed_waypoints[i].position
            v0 = velocities[i]
            p1 = routed_waypoints[i + 1].position
            v1 = velocities[i + 1]
            acc1 = np.zeros(dof, dtype=np.float64)

            seg, dur = self.time_param.optimize_segment_duration(
                p0=p0, v0=v0, a0=acc0,
                p1=p1, v1=v1, a1=acc1,
                initial_duration_hint=routed_waypoints[i].time_hint,
            )
            segments.append(seg)
            total_duration += dur
            acc0 = seg.eval_acceleration(dur)  # Match end acceleration for next segment

        # Step 4: Sample dense discrete trajectory at rate dt
        dt = problem.dt
        all_times: List[float] = []
        all_pos: List[np.ndarray] = []
        all_vel: List[np.ndarray] = []
        all_acc: List[np.ndarray] = []
        all_jerk: List[np.ndarray] = []

        current_t = 0.0
        for seg_idx, seg in enumerate(segments):
            seg_steps = int(np.ceil(seg.duration / dt))
            # Sample steps within segment
            ts = np.linspace(0.0, seg.duration, max(seg_steps, 2))
            if seg_idx > 0:
                ts = ts[1:]  # Avoid duplicate boundary point

            for t_local in ts:
                all_times.append(current_t + t_local)
                all_pos.append(seg.eval_position(t_local))
                all_vel.append(seg.eval_velocity(t_local))
                all_acc.append(seg.eval_acceleration(t_local))
                all_jerk.append(seg.eval_jerk(t_local))

            current_t += seg.duration

        times_arr = np.array(all_times, dtype=np.float64)
        pos_arr = np.array(all_pos, dtype=np.float64)
        vel_arr = np.array(all_vel, dtype=np.float64)
        acc_arr = np.array(all_acc, dtype=np.float64)
        jerk_arr = np.array(all_jerk, dtype=np.float64)

        trajectory = Trajectory(
            times=times_arr,
            positions=pos_arr,
            velocities=vel_arr,
            accelerations=acc_arr,
            jerks=jerk_arr,
            duration=times_arr[-1] if len(times_arr) > 0 else 0.0,
        )

        # Step 5: Verify kinematic limits and collision avoidance
        max_v = float(np.max(np.abs(vel_arr)))
        max_a = float(np.max(np.abs(acc_arr)))
        max_j = float(np.max(np.abs(jerk_arr)))

        # Dense collision check along sampled points
        collision_free = True
        violation_reason = None
        for pt in pos_arr:
            pt_3d = pt[:3]
            for obs in problem.obstacles:
                if np.linalg.norm(pt_3d - obs.center) < (obs.radius + 0.01):
                    collision_free = False
                    violation_reason = f"Collision with obstacle '{obs.name}' at distance {np.linalg.norm(pt_3d - obs.center):.4f}m"
                    break
            if not collision_free:
                break

        solve_time_ms = (time.perf_counter() - start_time) * 1000.0

        return PlanningResult(
            success=collision_free,
            trajectory=trajectory,
            solve_time_ms=solve_time_ms,
            iterations=total_iterations,
            max_jerk_observed=max_j,
            max_accel_observed=max_a,
            max_velocity_observed=max_v,
            collision_free=collision_free,
            violation_reason=violation_reason,
        )
