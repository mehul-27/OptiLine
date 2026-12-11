"""Closed-loop forward/backward speed-profile construction for M4.1."""

from __future__ import annotations

import math

import numpy as np

from optiline.core.planning.config import PLANNING_SCHEMA_VERSION, PlanningLimits
from optiline.core.planning.contracts import BaselinePath, SpeedProfile, SpeedProfileSample
from optiline.core.planning.lap_time import compute_lap_time
from optiline.core.vehicle.downforce import DownforceConfig
from optiline.core.vehicle.dynamic_config import DynamicVehicleConfig
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.tyre_grip import TyreGripConfig, tyre_force_limit_n

_CONVERGENCE_TOL = 1e-12


def build_speed_profile(
    path: BaselinePath,
    limits: PlanningLimits,
    *,
    max_iterations: int = 1000,
) -> SpeedProfile:
    """Build a feasible flying-lap speed profile by cyclic passes.

    Curvature caps and maximum speed initialize each unique sample. Forward
    acceleration and backward braking passes then run around the closed loop
    until no speed changes. The final sample is the repeated endpoint, and the
    final interval is included in acceleration, braking and lap-time
    calculations.
    """

    if not isinstance(max_iterations, int) or isinstance(max_iterations, bool):
        raise ValueError("max_iterations must be a positive integer")
    if max_iterations < 1:
        raise ValueError("max_iterations must be a positive integer")
    if not path.closed:
        raise ValueError("speed-profile construction requires a closed path")
    unique_count = path.unique_sample_count
    if len(path.samples) != unique_count + 1:
        raise ValueError("path must contain unique_sample_count + 1 samples")

    interval_lengths = np.asarray(
        [path.samples[index + 1].s_m - path.samples[index].s_m for index in range(unique_count)],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(interval_lengths)) or np.any(interval_lengths <= 0.0):
        raise ValueError("path intervals must be positive and finite")

    curvature = np.asarray(
        [abs(path.samples[index].curvature_1_per_m) for index in range(unique_count)],
        dtype=np.float64,
    )
    speeds = np.full(unique_count, limits.max_speed_mps, dtype=np.float64)
    curved = curvature > 0.0
    speeds[curved] = np.sqrt(limits.max_lateral_acceleration_mps2 / curvature[curved])
    speeds = np.minimum(speeds, limits.max_speed_mps)
    if np.any(speeds <= 0.0) or np.any(~np.isfinite(speeds)):
        raise ValueError("initial speed caps must be positive and finite")

    acceleration_limit = limits.max_longitudinal_acceleration_mps2
    braking_limit = limits.max_braking_deceleration_mps2
    for _ in range(max_iterations):
        changed = False

        # Acceleration pass around the closed loop.
        for index in range(unique_count):
            next_index = (index + 1) % unique_count
            candidate = math.sqrt(
                float(
                    speeds[index] * speeds[index]
                    + 2.0 * acceleration_limit * interval_lengths[index]
                ),
            )
            if candidate < float(speeds[next_index]) - _CONVERGENCE_TOL:
                speeds[next_index] = candidate
                changed = True

        # Braking pass around the closed loop.
        for index in range(unique_count - 1, -1, -1):
            next_index = (index + 1) % unique_count
            candidate = math.sqrt(
                float(
                    speeds[next_index] * speeds[next_index]
                    + 2.0 * braking_limit * interval_lengths[index]
                ),
            )
            if candidate < float(speeds[index]) - _CONVERGENCE_TOL:
                speeds[index] = candidate
                changed = True

        if not changed:
            break
    else:
        raise ValueError("speed profile did not converge within max_iterations")

    closed_speeds = np.concatenate((speeds, speeds[:1]))
    interval_accelerations = (
        closed_speeds[1:] * closed_speeds[1:] - closed_speeds[:-1] * closed_speeds[:-1]
    ) / (2.0 * interval_lengths)
    if np.any(~np.isfinite(interval_accelerations)):
        raise ValueError("speed profile produced a non-finite interval acceleration")

    timing = compute_lap_time(path, closed_speeds.tolist())
    samples = tuple(
        SpeedProfileSample(
            s_m=path.samples[index].s_m,
            speed_mps=float(closed_speeds[index]),
            curvature_1_per_m=path.samples[index].curvature_1_per_m,
            lateral_acceleration_mps2=float(
                closed_speeds[index]
                * closed_speeds[index]
                * abs(path.samples[index].curvature_1_per_m),
            ),
        )
        for index in range(len(closed_speeds))
    )
    return SpeedProfile(
        schema_version=PLANNING_SCHEMA_VERSION,
        source_track_id=path.source_track_id,
        path_length_m=path.length_m,
        unique_sample_count=unique_count,
        closed=True,
        samples=samples,
        interval_longitudinal_accelerations_mps2=tuple(
            float(value) for value in interval_accelerations
        ),
        lap_time_s=timing.lap_time_s,
        limits=limits,
    )


def build_grip_speed_profile(
    path: BaselinePath,
    vehicle: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    *,
    reserve_fraction: float = 0.40,
    road_load: RoadLoadConfig | None = None,
    downforce: DownforceConfig | None = None,
    max_iterations: int = 1000,
) -> SpeedProfile:
    """Build a cyclic profile with a combined lateral/longitudinal grip limit.

    At each path sample the available longitudinal acceleration is
    ``sqrt(max(0, (fraction * mu * g)^2 - (v^2 * abs(curvature))^2))``.
    The forward pass evaluates that bound at the current sample; the backward
    braking pass evaluates it at the next sample. This is a static-load
    friction-circle planning approximation, not a tire-specific model.
    """
    if not math.isfinite(reserve_fraction) or not 0.0 < reserve_fraction <= 1.0:
        raise ValueError("reserve_fraction must be finite and in (0, 1]")
    if (
        not isinstance(max_iterations, int)
        or isinstance(max_iterations, bool)
        or max_iterations < 1
    ):
        raise ValueError("max_iterations must be a positive integer")
    if not path.closed or len(path.samples) != path.unique_sample_count + 1:
        raise ValueError("grip speed-profile construction requires a closed path")

    count = path.unique_sample_count
    intervals = np.asarray(
        [path.samples[index + 1].s_m - path.samples[index].s_m for index in range(count)],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(intervals)) or np.any(intervals <= 0.0):
        raise ValueError("path intervals must be positive and finite")
    curvature = np.asarray(
        [abs(path.samples[index].curvature_1_per_m) for index in range(count)],
        dtype=np.float64,
    )
    if np.any(~np.isfinite(curvature)):
        raise ValueError("path curvature must be finite")

    base_grip = reserve_fraction * tyre_grip.mu * tyre_grip.gravity_mps2
    downforce_accel_coefficient = (
        0.5 * downforce.air_density_kg_m3 * downforce.coefficient_area_m2 / vehicle.mass_kg
        if downforce is not None
        else 0.0
    )

    reference_mass = tyre_grip.reference_mass_kg or vehicle.mass_kg
    reference_wheel_load = reference_mass * tyre_grip.gravity_mps2 / 4.0

    def grip_limit(speed: float) -> float:
        aero_acceleration = downforce_accel_coefficient * speed * speed
        if tyre_grip.load_sensitivity_exponent > 0.0:
            aero_force = (
                downforce.total_downforce_n(speed) if downforce is not None else 0.0
            )
            front_load_per_tyre = (
                vehicle.mass_kg
                * tyre_grip.gravity_mps2
                * tyre_grip.front_static_load_fraction
                + aero_force * (downforce.front_balance if downforce is not None else 0.0)
            ) / 2.0
            rear_load_per_tyre = (
                vehicle.mass_kg
                * tyre_grip.gravity_mps2
                * (1.0 - tyre_grip.front_static_load_fraction)
                + aero_force * (1.0 - downforce.front_balance if downforce is not None else 0.0)
            ) / 2.0
            front_capacity = 2.0 * tyre_force_limit_n(
                tyre_grip, front_load_per_tyre, reference_wheel_load
            )
            rear_capacity = 2.0 * tyre_force_limit_n(
                tyre_grip, rear_load_per_tyre, reference_wheel_load
            )
            return reserve_fraction * (front_capacity + rear_capacity) / vehicle.mass_kg
        return base_grip + reserve_fraction * tyre_grip.mu * aero_acceleration

    speeds = np.full(count, vehicle.max_speed_mps, dtype=np.float64)
    for index, curve in enumerate(curvature):
        if tyre_grip.load_sensitivity_exponent > 0.0:
            if curve > 0.0:
                low_speed = 0.0
                high_speed = vehicle.max_speed_mps
                for _ in range(48):
                    candidate_speed = (low_speed + high_speed) / 2.0
                    available_lateral = grip_limit(candidate_speed)
                    if candidate_speed**2 * curve <= available_lateral:
                        low_speed = candidate_speed
                    else:
                        high_speed = candidate_speed
                speeds[index] = low_speed
        else:
            effective_curve = curve - reserve_fraction * tyre_grip.mu * downforce_accel_coefficient
            if effective_curve > 0.0:
                speeds[index] = min(speeds[index], math.sqrt(base_grip / effective_curve))
    if np.any(speeds <= 0.0) or np.any(~np.isfinite(speeds)):
        raise ValueError("grip speed profile has invalid initial speed caps")

    def longitudinal_capacity(speed: float, curve: float) -> float:
        lateral = speed * speed * curve
        return math.sqrt(max(0.0, grip_limit(speed) ** 2 - lateral * lateral))

    for _ in range(max_iterations):
        changed = False
        for index in range(count):
            next_index = (index + 1) % count
            acceleration = min(
                vehicle.max_acceleration_mps2,
                longitudinal_capacity(float(speeds[index]), float(curvature[index])),
            )
            if road_load is not None:
                acceleration = max(
                    0.0,
                    acceleration
                    - road_load.resistance_acceleration_mps2(
                        float(speeds[index]),
                        mass_kg=vehicle.mass_kg,
                    ),
                )
            candidate = math.sqrt(
                float(speeds[index] * speeds[index] + 2.0 * acceleration * intervals[index]),
            )
            if candidate < float(speeds[next_index]) - _CONVERGENCE_TOL:
                speeds[next_index] = candidate
                changed = True

        for index in range(count - 1, -1, -1):
            next_index = (index + 1) % count
            braking = min(
                vehicle.max_braking_mps2,
                longitudinal_capacity(float(speeds[next_index]), float(curvature[next_index])),
            )
            if road_load is not None:
                braking += road_load.resistance_acceleration_mps2(
                    float(speeds[next_index]),
                    mass_kg=vehicle.mass_kg,
                )
            candidate = math.sqrt(
                float(speeds[next_index] * speeds[next_index] + 2.0 * braking * intervals[index]),
            )
            if candidate < float(speeds[index]) - _CONVERGENCE_TOL:
                speeds[index] = candidate
                changed = True
        if not changed:
            break
    else:
        raise ValueError("grip speed profile did not converge within max_iterations")

    closed_speeds = np.concatenate((speeds, speeds[:1]))
    interval_accelerations = (closed_speeds[1:] ** 2 - closed_speeds[:-1] ** 2) / (2.0 * intervals)
    lateral_accelerations = closed_speeds**2 * np.append(curvature, curvature[:1])
    limits = PlanningLimits(
        schema_version=PLANNING_SCHEMA_VERSION,
        max_speed_mps=vehicle.max_speed_mps,
        max_longitudinal_acceleration_mps2=vehicle.max_acceleration_mps2,
        max_braking_deceleration_mps2=vehicle.max_braking_mps2,
        max_lateral_acceleration_mps2=grip_limit(vehicle.max_speed_mps),
        source_vehicle_name=vehicle.name,
        source_vehicle_schema_version=vehicle.schema_version,
        lateral_limit_source=(
            f"illustrative friction circle uses {reserve_fraction:.0%} of nominal grip"
            + (" plus speed-dependent downforce" if downforce is not None else "")
            + "; not a measured tire property"
        ),
    )
    timing = compute_lap_time(path, closed_speeds.tolist())
    samples = tuple(
        SpeedProfileSample(
            s_m=path.samples[index].s_m,
            speed_mps=float(closed_speeds[index]),
            curvature_1_per_m=path.samples[index].curvature_1_per_m,
            lateral_acceleration_mps2=float(lateral_accelerations[index]),
        )
        for index in range(count + 1)
    )
    return SpeedProfile(
        schema_version=PLANNING_SCHEMA_VERSION,
        source_track_id=path.source_track_id,
        path_length_m=path.length_m,
        unique_sample_count=count,
        closed=True,
        samples=samples,
        interval_longitudinal_accelerations_mps2=tuple(
            float(value) for value in interval_accelerations
        ),
        lap_time_s=timing.lap_time_s,
        limits=limits,
    )
