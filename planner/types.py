"""Type definitions for deterministic motion trajectory planning."""

from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np


@dataclass(frozen=True)
class KinematicLimits:
    """Kinematic limits for robot joints or spatial Cartesian coordinates."""
    max_velocity: np.ndarray  # shape: (dof,)
    max_acceleration: np.ndarray  # shape: (dof,)
    max_jerk: np.ndarray  # shape: (dof,)

    def __post_init__(self) -> None:
        if np.any(self.max_velocity <= 0):
            raise ValueError("All max_velocity values must be strictly positive.")
        if np.any(self.max_acceleration <= 0):
            raise ValueError("All max_acceleration values must be strictly positive.")
        if np.any(self.max_jerk <= 0):
            raise ValueError("All max_jerk values must be strictly positive.")


@dataclass
class Waypoint:
    """A configuration waypoint in joint or workspace coordinates."""
    position: np.ndarray  # shape: (dof,)
    velocity: Optional[np.ndarray] = None  # shape: (dof,), optional target vel
    time_hint: Optional[float] = None  # optional timing hint

    def __post_init__(self) -> None:
        self.position = np.asarray(self.position, dtype=np.float64)
        if self.velocity is not None:
            self.velocity = np.asarray(self.velocity, dtype=np.float64)


@dataclass
class TrajectoryPoint:
    """A single state along a continuous trajectory at time t."""
    time: float
    position: np.ndarray  # shape: (dof,)
    velocity: np.ndarray  # shape: (dof,)
    acceleration: np.ndarray  # shape: (dof,)
    jerk: np.ndarray  # shape: (dof,)


@dataclass
class Trajectory:
    """Evaluated discrete trajectory sequence."""
    times: np.ndarray  # shape: (N,)
    positions: np.ndarray  # shape: (N, dof)
    velocities: np.ndarray  # shape: (N, dof)
    accelerations: np.ndarray  # shape: (N, dof)
    jerks: np.ndarray  # shape: (N, dof)
    duration: float

    @property
    def dof(self) -> int:
        return self.positions.shape[1] if self.positions.ndim > 1 else 1

    def sample(self, t: float) -> TrajectoryPoint:
        """Interpolate state at arbitrary time t within [0, duration]."""
        t_clamped = float(np.clip(t, 0.0, self.duration))
        idx = int(np.searchsorted(self.times, t_clamped))
        if idx == 0:
            return TrajectoryPoint(
                time=self.times[0],
                position=self.positions[0],
                velocity=self.velocities[0],
                acceleration=self.accelerations[0],
                jerk=self.jerks[0],
            )
        if idx >= len(self.times):
            return TrajectoryPoint(
                time=self.times[-1],
                position=self.positions[-1],
                velocity=self.velocities[-1],
                acceleration=self.accelerations[-1],
                jerk=self.jerks[-1],
            )

        t0, t1 = self.times[idx - 1], self.times[idx]
        dt = t1 - t0
        alpha = 0.0 if dt <= 1e-12 else (t_clamped - t0) / dt

        pos = (1 - alpha) * self.positions[idx - 1] + alpha * self.positions[idx]
        vel = (1 - alpha) * self.velocities[idx - 1] + alpha * self.velocities[idx]
        acc = (1 - alpha) * self.accelerations[idx - 1] + alpha * self.accelerations[idx]
        jerk = (1 - alpha) * self.jerks[idx - 1] + alpha * self.jerks[idx]
        return TrajectoryPoint(time=t_clamped, position=pos, velocity=vel, acceleration=acc, jerk=jerk)


@dataclass
class SphereObstacle:
    """Spherical obstacle in Cartesian space."""
    center: np.ndarray  # shape: (3,)
    radius: float
    name: str = "obstacle"


@dataclass
class PlanningProblem:
    """Planning problem specification."""
    waypoints: List[Waypoint]
    limits: KinematicLimits
    obstacles: List[SphereObstacle] = field(default_factory=list)
    dt: float = 0.005  # 5ms standard real-time cycle (200Hz)
    seed: int = 42


@dataclass
class PlanningResult:
    """Result returned by the trajectory optimizer."""
    success: bool
    trajectory: Optional[Trajectory]
    solve_time_ms: float
    iterations: int
    max_jerk_observed: float
    max_accel_observed: float
    max_velocity_observed: float
    collision_free: bool
    violation_reason: Optional[str] = None
