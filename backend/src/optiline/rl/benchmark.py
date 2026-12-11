"""Repeatable RL evaluation and an M4.1 centreline feedback baseline."""

from __future__ import annotations

import math
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from typing import cast

import numpy as np
import numpy.typing as npt

from optiline.core.planning.config import (
    ILLUSTRATIVE_LATERAL_ACCELERATION_MPS2,
    PLANNING_SCHEMA_VERSION,
    PlanningLimits,
)
from optiline.core.planning.contracts import SpeedProfile
from optiline.core.planning.path import build_baseline_path
from optiline.core.planning.speed_profile import build_grip_speed_profile, build_speed_profile
from optiline.core.track.schema import Track
from optiline.core.vehicle.config import VEHICLE_SCHEMA_VERSION, VehicleConfig
from optiline.core.vehicle.downforce import DownforceConfig
from optiline.core.vehicle.dynamic_config import DynamicVehicleConfig
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.state import VehicleControl, VehicleState
from optiline.core.vehicle.tyre_grip import TyreGripConfig
from optiline.rl.env import DrivingEnv

Float32Array = npt.NDArray[np.float32]
Policy = Callable[[Float32Array, dict[str, object]], npt.ArrayLike]
_PATH_SAMPLE_COUNT = 720
_START_LATERAL_VARIATION_M = 1.0
_START_HEADING_VARIATION_RAD = 0.08
_SPEED_GAIN_PER_S = 1.5
_HEADING_GAIN = 0.8
_LATERAL_GAIN_PER_S = 0.7
_DYNAMIC_SPEED_LOOKAHEAD_M = 20.0
_OBSERVATION_OFFSET_SCALE_M = 5.0
_OBSERVATION_CURVATURE_SCALE_M = 10.0


@dataclass(frozen=True)
class BenchmarkTrial:
    """Summary of one repeatable benchmark episode."""

    seed: int
    termination: str | None
    progress_m: float
    lap_time_s: float | None
    steps: int
    reward_sum: float

    @property
    def valid_lap(self) -> bool:
        return self.termination == "lap_complete" and self.lap_time_s is not None


def benchmark_vehicle() -> VehicleConfig:
    """Return the shared vehicle configuration for baseline and agent trials."""

    return VehicleConfig(
        schema_version=VEHICLE_SCHEMA_VERSION,
        name="OptiLine RL benchmark vehicle",
        model_type="kinematic_bicycle",
        wheelbase_m=2.5,
        max_steering_angle_rad=0.55,
        max_acceleration_mps2=3.0,
        max_braking_mps2=6.0,
        max_speed_mps=12.0,
    )


def benchmark_start(track: Track, seed: int) -> VehicleState:
    """Create a deterministic, slightly perturbed gate start for one seed."""

    if type(seed) is not int:
        raise ValueError("seed must be an integer")
    random = np.random.default_rng(seed)
    first, second = track.start_finish.line
    gate_x = (first[0] + second[0]) / 2.0
    gate_y = (first[1] + second[1]) / 2.0
    forward_x, forward_y = track.start_finish.forward
    lateral_offset = float(random.uniform(-_START_LATERAL_VARIATION_M, _START_LATERAL_VARIATION_M))
    heading_error = float(
        random.uniform(-_START_HEADING_VARIATION_RAD, _START_HEADING_VARIATION_RAD)
    )
    speed = float(random.uniform(5.0, 7.0))
    return VehicleState(
        x_m=gate_x - forward_y * lateral_offset,
        y_m=gate_y + forward_x * lateral_offset,
        heading_rad=math.atan2(forward_y, forward_x) + heading_error,
        speed_mps=speed,
    )


class CentrelineController:
    """Feedback controller using the M4.1 centreline and planned speed profile."""

    def __init__(
        self,
        track: Track,
        vehicle: VehicleConfig,
        *,
        road_load: RoadLoadConfig | None = None,
    ) -> None:
        self._vehicle = vehicle
        self._road_load = road_load
        self._path = build_baseline_path(track, sample_count=_PATH_SAMPLE_COUNT)
        limits = PlanningLimits(
            schema_version=PLANNING_SCHEMA_VERSION,
            max_speed_mps=vehicle.max_speed_mps,
            max_longitudinal_acceleration_mps2=vehicle.max_acceleration_mps2,
            max_braking_deceleration_mps2=vehicle.max_braking_mps2,
            max_lateral_acceleration_mps2=ILLUSTRATIVE_LATERAL_ACCELERATION_MPS2,
            source_vehicle_name=vehicle.name,
            source_vehicle_schema_version=vehicle.schema_version,
            lateral_limit_source=(
                "illustrative planning constraint; not a measured grip limit "
                "or universal vehicle property"
            ),
        )
        self._profile = build_speed_profile(self._path, limits)
        self._profile_s = np.asarray([sample.s_m for sample in self._profile.samples])
        self._profile_speeds = np.asarray([sample.speed_mps for sample in self._profile.samples])

    @property
    def planned_lap_time_s(self) -> float:
        """M4.1 profile lap time for reference alongside observed results."""

        return self._profile.lap_time_s

    def __call__(self, observation: Float32Array, info: dict[str, object]) -> Float32Array:
        progress_m = cast(float, info["progress_m"])
        arc_length = progress_m % self._path.length_m
        target_speed = float(np.interp(arc_length, self._profile_s, self._profile_speeds))
        speed_mps = float(observation[0]) * self._vehicle.max_speed_mps
        offset_m = _OBSERVATION_OFFSET_SCALE_M * math.atanh(
            float(np.clip(observation[1], -0.999999, 0.999999)),
        )
        heading_error = math.atan2(float(observation[2]), float(observation[3]))
        curvature = (
            math.atanh(
                float(np.clip(observation[4], -0.999999, 0.999999)),
            )
            / _OBSERVATION_CURVATURE_SCALE_M
        )
        steering = math.atan(self._vehicle.wheelbase_m * curvature)
        steering -= _HEADING_GAIN * heading_error
        steering -= math.atan2(_LATERAL_GAIN_PER_S * offset_m, max(speed_mps, 1.0))
        steering_action = float(
            np.clip(steering / self._vehicle.max_steering_angle_rad, -1.0, 1.0),
        )

        acceleration = _SPEED_GAIN_PER_S * (target_speed - speed_mps)
        if self._road_load is not None:
            acceleration += self._road_load.resistance_acceleration_mps2(target_speed)
        acceleration_limit = (
            self._vehicle.max_acceleration_mps2
            if acceleration >= 0.0
            else self._vehicle.max_braking_mps2
        )
        longitudinal_action = float(
            np.clip(acceleration / acceleration_limit, -1.0, 1.0),
        )
        return np.asarray([steering_action, longitudinal_action], dtype=np.float32)


class DynamicCentrelineController:
    """M4.1 path-following controller with a combined-grip speed profile.

    The target point is interpolated from the validated centreline at a
    speed-dependent lookahead. Controls are returned in physical SI units.
    """

    def __init__(
        self,
        track: Track,
        vehicle: DynamicVehicleConfig,
        tyre_grip: TyreGripConfig,
        *,
        road_load: RoadLoadConfig | None = None,
        downforce: DownforceConfig | None = None,
        reserve_fraction: float = 0.40,
        speed_lookahead_m: float = _DYNAMIC_SPEED_LOOKAHEAD_M,
        sample_count: int = _PATH_SAMPLE_COUNT,
    ) -> None:
        self._vehicle = vehicle
        self._road_load = road_load
        self._downforce = downforce
        if not math.isfinite(speed_lookahead_m) or speed_lookahead_m < 0.0:
            raise ValueError("speed_lookahead_m must be finite and non-negative")
        self._speed_lookahead_m = speed_lookahead_m
        self._path = build_baseline_path(track, sample_count=sample_count)
        self._profile = build_grip_speed_profile(
            self._path,
            vehicle,
            tyre_grip,
            reserve_fraction=reserve_fraction,
            road_load=road_load,
            downforce=downforce,
        )
        self._profile_s = np.asarray([sample.s_m for sample in self._profile.samples])
        self._profile_speeds = np.asarray([sample.speed_mps for sample in self._profile.samples])

    @property
    def profile(self) -> SpeedProfile:
        """The cyclic grip-aware plan used by this controller."""
        return self._profile

    def __call__(
        self,
        state: DynamicVehicleState,
        projected_arc_m: float,
        target_point: tuple[float, float],
    ) -> VehicleControl:
        arc_length = projected_arc_m % self._path.length_m
        speed_now = float(np.interp(arc_length, self._profile_s, self._profile_speeds))
        speed_ahead = float(
            np.interp(
                (arc_length + self._speed_lookahead_m) % self._path.length_m,
                self._profile_s,
                self._profile_speeds,
            ),
        )
        target_speed = min(speed_now, speed_ahead)
        dx = target_point[0] - state.x_m
        dy = target_point[1] - state.y_m
        distance_squared = max(dx * dx + dy * dy, 1e-12)
        curvature = (
            2.0
            * (-dx * math.sin(state.heading_rad) + dy * math.cos(state.heading_rad))
            / distance_squared
        )
        wheelbase = self._vehicle.wheelbase_m
        understeer = (
            self._vehicle.mass_kg
            * (
                self._vehicle.rear_axle_distance_m
                / self._vehicle.front_cornering_stiffness_n_per_rad
                - self._vehicle.front_axle_distance_m
                / self._vehicle.rear_cornering_stiffness_n_per_rad
            )
            / wheelbase
        )
        steering = math.atan(wheelbase * curvature) + understeer * curvature * state.v_x_mps**2
        steering = float(
            np.clip(
                steering,
                -self._vehicle.max_steering_angle_rad,
                self._vehicle.max_steering_angle_rad,
            ),
        )

        acceleration = _SPEED_GAIN_PER_S * (target_speed - state.v_x_mps)
        if self._road_load is not None:
            acceleration += self._road_load.resistance_acceleration_mps2(
                target_speed,
                mass_kg=self._vehicle.mass_kg,
            )
        acceleration = float(
            np.clip(
                acceleration,
                -self._vehicle.max_braking_mps2,
                self._vehicle.max_acceleration_mps2,
            ),
        )
        return VehicleControl(steering, acceleration)


def evaluate(
    track: Track,
    seeds: Iterable[int],
    policy: Policy,
    *,
    dt_s: float = 0.1,
    max_steps: int = 1200,
) -> tuple[BenchmarkTrial, ...]:
    """Evaluate a policy on fixed seeded starts and return one record per run."""

    seed_values = tuple(seeds)
    if not seed_values:
        raise ValueError("at least one benchmark seed is required")
    if any(type(seed) is not int for seed in seed_values):
        raise ValueError("benchmark seeds must be integers")

    vehicle = benchmark_vehicle()
    environment = DrivingEnv(track, vehicle, dt_s=dt_s, max_steps=max_steps)
    trials: list[BenchmarkTrial] = []
    for seed in seed_values:
        observation, info = environment.reset(
            seed=seed,
            options={"initial_state": benchmark_start(track, seed)},
        )
        reward_sum = 0.0
        steps = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = policy(observation, info)
            observation, reward, terminated, truncated, info = environment.step(
                np.asarray(action, dtype=np.float32),
            )
            reward_sum += reward
            steps += 1
        termination = info["termination"]
        trials.append(
            BenchmarkTrial(
                seed=seed,
                termination=termination if isinstance(termination, str) else None,
                progress_m=float(info["progress_m"]),
                lap_time_s=(float(info["lap_time_s"]) if info["lap_time_s"] is not None else None),
                steps=steps,
                reward_sum=reward_sum,
            ),
        )
    return tuple(trials)
