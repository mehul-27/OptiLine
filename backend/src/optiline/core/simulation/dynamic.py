"""M3.1 dynamic single-track bicycle model with opt-in combined grip.

The rear axle is the reference point. Body axes are +x forward and +y left;
heading is counter-clockwise from world +x. The CG is ``l_r`` ahead of the
rear axle and the front axle is ``l_f`` ahead of the CG. Both ``v_x`` and
``v_y`` are rear-axle velocities.

Slip angles use the rear-axle velocity convention:

    beta_f = atan2(v_y + (l_f + l_r) * r, v_x)
    alpha_f = steering - beta_f
    beta_r = atan2(v_y, v_x)
    alpha_r = -beta_r
    F_yf = C_f * alpha_f
    F_yr = C_r * alpha_r

Positive steering, slip angle and lateral force are all to the left. By
default, linear tyres are valid only for small slip angles and do not model
saturation, load transfer, combined slip or high-slip behaviour. An opt-in
static-load friction-circle branch clips combined force per axle; this remains
an illustrative grip model rather than a calibrated tyre.

Derivation of the CG-offset terms:

    v_CG = (v_x, v_y + l_r * r)
    a_CG = (
        v_x_dot - r * v_y - l_r * r^2,
        v_y_dot + r * v_x + l_r * r_dot,
    )

Equating ``m * a_CG`` to the body forces and using
``I_z * r_dot = l_f * F_yf_body - l_r * F_yr`` gives the implemented
``v_x_dot`` and ``v_y_dot`` equations. The front axle velocity is
``(v_x, v_y + (l_f + l_r) * r)`` and the rear axle velocity is
``(v_x, v_y)``.

The longitudinal control is an acceleration-equivalent force request, not the
realised body acceleration. Without grip enabled, ``m * a_x`` is applied at
the body and front lateral force adds steering-induced longitudinal force
``-F_yf * sin(steering)``. With grip enabled, the request is distributed over
the axles by static normal load; each axle's local force vector is clipped to
its friction circle, and the front vector is rotated by steering. Road load,
when configured, is then subtracted as an external longitudinal force. The
realised ``v_x_dot`` also contains Coriolis and CG-offset terms.

The low-speed transition blends two states independently advanced by one
timestep from the same initial state, control and timestep; it does not blend
derivatives. The M2.1 kinematic branch uses ``v_y = 0`` and its kinematic yaw
rate, while the dynamic branch uses the six-state model. Heading is blended by
the shortest angular difference.
"""

from __future__ import annotations

import math
from collections.abc import Iterable
from dataclasses import dataclass

from optiline.core.simulation.kinematic import normalize_angle_rad, step_kinematic_bicycle
from optiline.core.vehicle.config import VEHICLE_SCHEMA_VERSION, VehicleConfig
from optiline.core.vehicle.double_track import DoubleTrackConfig
from optiline.core.vehicle.downforce import DownforceConfig
from optiline.core.vehicle.dynamic_config import (
    DynamicSimulationConfig,
    DynamicVehicleConfig,
)
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.powertrain import (
    PowertrainConfig,
    PowertrainSample,
    PowertrainState,
    advance_powertrain,
)
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.state import VehicleControl, VehicleState
from optiline.core.vehicle.tyre_grip import TyreGripConfig, tyre_force_limit_n


@dataclass(frozen=True)
class _Derivative:
    x_dot_mps: float
    y_dot_mps: float
    heading_dot_radps: float
    v_x_dot_mps2: float
    v_y_dot_mps2: float
    yaw_acceleration_radps2: float


@dataclass(frozen=True)
class _StateVector:
    x: float
    y: float
    heading: float
    v_x: float
    v_y: float
    yaw_rate: float


def _clamp(value: float, low: float, high: float) -> float:
    return min(max(value, low), high)


def _ensure_finite(values: tuple[float, ...], label: str) -> None:
    if not all(math.isfinite(value) for value in values):
        raise ValueError(f"dynamic integration produced a non-finite {label}")


def low_speed_blend_factor(
    speed_mps: float,
    config: DynamicVehicleConfig,
) -> float:
    """Return a smooth 0-to-1 blend between kinematic and dynamic behaviour."""

    if not math.isfinite(speed_mps) or speed_mps < 0.0:
        raise ValueError("speed_mps must be finite and non-negative")
    if speed_mps <= config.low_speed_transition_start_mps:
        return 0.0
    if speed_mps >= config.low_speed_transition_end_mps:
        return 1.0
    normalized = (speed_mps - config.low_speed_transition_start_mps) / (
        config.low_speed_transition_end_mps - config.low_speed_transition_start_mps
    )
    return normalized * normalized * (3.0 - 2.0 * normalized)


def slip_angles(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
) -> tuple[float, float]:
    """Return front and rear slip angles in radians.

    The longitudinal speed used in ``atan2`` is floored at zero so intermediate
    RK4 stages cannot produce a reverse-angle discontinuity. The actual
    low-speed transition is the smooth kinematic/dynamic blend.
    """

    v_x = max(state.v_x_mps, 0.0)
    front_beta = math.atan2(
        state.v_y_mps + config.wheelbase_m * state.yaw_rate_radps,
        v_x,
    )
    rear_beta = math.atan2(state.v_y_mps, v_x)
    return control.steering_angle_rad - front_beta, -rear_beta


def lateral_forces(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
) -> tuple[float, float]:
    """Return front and rear linear lateral forces in newtons."""

    front_slip, rear_slip = slip_angles(state, control, config)
    return (
        config.front_cornering_stiffness_n_per_rad * front_slip,
        config.rear_cornering_stiffness_n_per_rad * rear_slip,
    )


def _clip_friction_circle(
    longitudinal_force_n: float,
    lateral_force_n: float,
    limit_n: float,
) -> tuple[float, float, float]:
    force_norm = math.hypot(longitudinal_force_n, lateral_force_n)
    if limit_n <= 0.0:
        return 0.0, 0.0, 0.0
    if force_norm > limit_n:
        scale = limit_n / force_norm
        return longitudinal_force_n * scale, lateral_force_n * scale, 1.0
    return longitudinal_force_n, lateral_force_n, force_norm / limit_n


def _combined_tire_forces(
    v_x: float,
    v_y: float,
    yaw_rate: float,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None = None,
) -> tuple[float, float, float, float, float, float]:
    """Return clipped local Fx/Fy for both axles plus peak force utilization."""
    v_x_safe = max(v_x, 0.0)
    front_beta = math.atan2(v_y + config.wheelbase_m * yaw_rate, v_x_safe)
    rear_beta = math.atan2(v_y, v_x_safe)
    front_lateral = config.front_cornering_stiffness_n_per_rad * (
        control.steering_angle_rad - front_beta
    )
    rear_lateral = config.rear_cornering_stiffness_n_per_rad * -rear_beta

    front_share = tyre_grip.front_static_load_fraction
    requested_front_n = front_share * config.mass_kg * control.longitudinal_acceleration_mps2
    requested_rear_n = (1.0 - front_share) * config.mass_kg * control.longitudinal_acceleration_mps2
    front_normal_n, rear_normal_n = _axle_loads_from_demands(
        v_x,
        control,
        config,
        tyre_grip,
        downforce,
        front_lateral,
        rear_lateral,
        requested_front_n,
        requested_rear_n,
    )
    front = _clip_friction_circle(
        requested_front_n,
        front_lateral,
        tyre_grip.mu * front_normal_n,
    )
    rear = _clip_friction_circle(
        requested_rear_n,
        rear_lateral,
        tyre_grip.mu * rear_normal_n,
    )
    front_longitudinal, front_lateral, front_utilization = front
    rear_longitudinal, rear_lateral, rear_utilization = rear
    return (
        front_longitudinal,
        front_lateral,
        rear_longitudinal,
        rear_lateral,
        front_utilization,
        rear_utilization,
    )


def _axle_loads_from_demands(
    v_x: float,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None,
    front_lateral_n: float,
    rear_lateral_n: float,
    requested_front_longitudinal_n: float,
    requested_rear_longitudinal_n: float,
) -> tuple[float, float]:
    """Compute two-pass quasi-static axle loads from tire-force demands."""
    front_share = tyre_grip.front_static_load_fraction
    static_total = config.mass_kg * tyre_grip.gravity_mps2
    aero_total = downforce.total_downforce_n(max(v_x, 0.0)) if downforce else 0.0
    front_base = front_share * static_total
    rear_base = (1.0 - front_share) * static_total
    if downforce is not None:
        front_base += aero_total * downforce.front_balance
        rear_base += aero_total * (1.0 - downforce.front_balance)
    provisional_front, provisional_rear = (
        _clip_friction_circle(
            requested_front_longitudinal_n,
            front_lateral_n,
            tyre_grip.mu * front_base,
        ),
        _clip_friction_circle(
            requested_rear_longitudinal_n,
            rear_lateral_n,
            tyre_grip.mu * rear_base,
        ),
    )
    cos_steering = math.cos(control.steering_angle_rad)
    sin_steering = math.sin(control.steering_angle_rad)
    realized_tire_accel = (
        provisional_front[0] * cos_steering
        - provisional_front[1] * sin_steering
        + provisional_rear[0]
    ) / config.mass_kg
    transfer = (
        config.mass_kg
        * realized_tire_accel
        * tyre_grip.center_of_gravity_height_m
        / config.wheelbase_m
    )
    transfer = min(max(transfer, -rear_base), front_base)
    return front_base - transfer, rear_base + transfer


def axle_normal_loads(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None = None,
) -> tuple[float, float]:
    """Return front/rear normal loads after aero and one transfer pass, in N."""
    v_x_safe = max(state.v_x_mps, 0.0)
    front_beta = math.atan2(state.v_y_mps + config.wheelbase_m * state.yaw_rate_radps, v_x_safe)
    rear_beta = math.atan2(state.v_y_mps, v_x_safe)
    front_lateral = config.front_cornering_stiffness_n_per_rad * (
        control.steering_angle_rad - front_beta
    )
    rear_lateral = config.rear_cornering_stiffness_n_per_rad * -rear_beta
    front_share = tyre_grip.front_static_load_fraction
    return _axle_loads_from_demands(
        v_x_safe,
        control,
        config,
        tyre_grip,
        downforce,
        front_lateral,
        rear_lateral,
        front_share * config.mass_kg * control.longitudinal_acceleration_mps2,
        (1.0 - front_share) * config.mass_kg * control.longitudinal_acceleration_mps2,
    )


def _wheel_demands(
    v_x: float,
    v_y: float,
    yaw_rate: float,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    double_track: DoubleTrackConfig,
    powertrain_config: PowertrainConfig | None,
) -> tuple[tuple[float, float, float, float, bool], ...]:
    """Return local force requests and CG moments arms in FL,FR,RL,RR order."""
    demands: list[tuple[float, float, float, float, bool]] = []
    for front, axle_width in (
        (True, double_track.front_track_width_m),
        (False, double_track.rear_track_width_m),
    ):
        x_from_rear = config.wheelbase_m if front else 0.0
        x_from_cg = config.front_axle_distance_m if front else -config.rear_axle_distance_m
        cornering_stiffness = (
            config.front_cornering_stiffness_n_per_rad
            if front
            else config.rear_cornering_stiffness_n_per_rad
        ) / 2.0
        for y_side in (axle_width / 2.0, -axle_width / 2.0):
            contact_vx = v_x - yaw_rate * y_side
            contact_vy = v_y + yaw_rate * x_from_rear
            slip = math.atan2(contact_vy, max(contact_vx, 0.0))
            lateral = cornering_stiffness * (
                (control.steering_angle_rad - slip) if front else -slip
            )
            rear_drive_fraction = (
                powertrain_config.drive_force_rear_fraction
                if powertrain_config is not None
                else 0.5
            )
            wheel_force_fraction = (
                (rear_drive_fraction / 2.0 if not front else (1.0 - rear_drive_fraction) / 2.0)
                if control.longitudinal_acceleration_mps2 > 0.0
                else 0.25
            )
            longitudinal = (
                config.mass_kg * control.longitudinal_acceleration_mps2 * wheel_force_fraction
            )
            demands.append((longitudinal, lateral, x_from_cg, y_side, front))
    return tuple(demands)


def _four_wheel_quantities(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    double_track: DoubleTrackConfig,
    downforce: DownforceConfig | None,
    powertrain_config: PowertrainConfig | None = None,
) -> tuple[
    tuple[float, float, float, float],
    tuple[tuple[float, float, float, float], ...],
]:
    """Return normal loads and clipped body forces/utilizations in FL,FR,RL,RR order."""
    front_share = tyre_grip.front_static_load_fraction
    static_total = config.mass_kg * tyre_grip.gravity_mps2
    downforce_n = downforce.total_downforce_n(max(state.v_x_mps, 0.0)) if downforce else 0.0
    front_axle_base = static_total * front_share
    rear_axle_base = static_total * (1.0 - front_share)
    if downforce is not None:
        front_axle_base += downforce_n * downforce.front_balance
        rear_axle_base += downforce_n * (1.0 - downforce.front_balance)
    base_loads = (
        front_axle_base / 2.0,
        front_axle_base / 2.0,
        rear_axle_base / 2.0,
        rear_axle_base / 2.0,
    )
    demands = _wheel_demands(
        state.v_x_mps,
        state.v_y_mps,
        state.yaw_rate_radps,
        control,
        config,
        double_track,
        powertrain_config,
    )
    reference_mass = tyre_grip.reference_mass_kg or config.mass_kg
    reference_wheel_load = reference_mass * tyre_grip.gravity_mps2 / 4.0

    def clipped_forces(
        loads: tuple[float, float, float, float],
    ) -> tuple[tuple[float, float, float, float], ...]:
        result: list[tuple[float, float, float, float]] = []
        cos_steering = math.cos(control.steering_angle_rad)
        sin_steering = math.sin(control.steering_angle_rad)
        for demand, normal_load in zip(demands, loads, strict=True):
            fx_local, fy_local, x_cg, y_side, front = demand
            fx_local, fy_local, utilization = _clip_friction_circle(
                fx_local,
                fy_local,
                tyre_force_limit_n(tyre_grip, normal_load, reference_wheel_load),
            )
            if front:
                fx_body = fx_local * cos_steering - fy_local * sin_steering
                fy_body = fx_local * sin_steering + fy_local * cos_steering
            else:
                fx_body, fy_body = fx_local, fy_local
            moment = x_cg * fy_body - y_side * fx_body
            result.append((fx_body, fy_body, moment, utilization))
        return tuple(result)

    preliminary = clipped_forces(base_loads)
    tire_ax = sum(force[0] for force in preliminary) / config.mass_kg
    tire_ay = sum(force[1] for force in preliminary) / config.mass_kg
    transfer_long = (
        config.mass_kg * tire_ax * tyre_grip.center_of_gravity_height_m / config.wheelbase_m
    )
    transfer_long = min(max(transfer_long, -rear_axle_base), front_axle_base)
    front_axle_load = front_axle_base - transfer_long
    rear_axle_load = rear_axle_base + transfer_long

    front_lateral_shift = (
        double_track.front_roll_distribution
        * config.mass_kg
        * tire_ay
        * tyre_grip.center_of_gravity_height_m
        / double_track.front_track_width_m
    )
    rear_lateral_shift = (
        (1.0 - double_track.front_roll_distribution)
        * config.mass_kg
        * tire_ay
        * tyre_grip.center_of_gravity_height_m
        / double_track.rear_track_width_m
    )
    front_lateral_shift = min(
        max(front_lateral_shift, -front_axle_load / 2.0),
        front_axle_load / 2.0,
    )
    rear_lateral_shift = min(
        max(rear_lateral_shift, -rear_axle_load / 2.0),
        rear_axle_load / 2.0,
    )
    loads = (
        front_axle_load / 2.0 - front_lateral_shift,
        front_axle_load / 2.0 + front_lateral_shift,
        rear_axle_load / 2.0 - rear_lateral_shift,
        rear_axle_load / 2.0 + rear_lateral_shift,
    )
    return loads, clipped_forces(loads)


def wheel_normal_loads(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None = None,
    double_track: DoubleTrackConfig | None = None,
    powertrain_config: PowertrainConfig | None = None,
) -> tuple[float, float, float, float]:
    """Return wheel normal loads [FL, FR, RL, RR] in N."""
    if double_track is None:
        raise ValueError("double_track is required for wheel normal loads")
    return _four_wheel_quantities(
        state,
        control,
        config,
        tyre_grip,
        double_track,
        downforce,
        powertrain_config,
    )[0]


def wheel_tyre_utilization(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None,
    double_track: DoubleTrackConfig,
    powertrain_config: PowertrainConfig | None = None,
) -> tuple[float, float, float, float]:
    """Return per-wheel friction-circle use [FL, FR, RL, RR], in [0, 1]."""
    forces = _four_wheel_quantities(
        state,
        control,
        config,
        tyre_grip,
        double_track,
        downforce,
        powertrain_config,
    )[1]
    return (forces[0][3], forces[1][3], forces[2][3], forces[3][3])


def tyre_utilization(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None = None,
) -> tuple[float, float]:
    """Return front/rear utilization fractions after transfer and downforce."""
    forces = _combined_tire_forces(
        state.v_x_mps,
        state.v_y_mps,
        state.yaw_rate_radps,
        control,
        config,
        tyre_grip,
        downforce,
    )
    return forces[4], forces[5]


def _derivative_values(
    x: float,
    y: float,
    heading: float,
    v_x: float,
    v_y: float,
    yaw_rate: float,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    road_load: RoadLoadConfig | None = None,
) -> _Derivative:
    v_x_safe = max(v_x, 0.0)
    front_beta = math.atan2(
        v_y + config.wheelbase_m * yaw_rate,
        v_x_safe,
    )
    rear_beta = math.atan2(v_y, v_x_safe)
    front_slip = control.steering_angle_rad - front_beta
    rear_slip = -rear_beta

    front_lateral = config.front_cornering_stiffness_n_per_rad * front_slip
    rear_lateral = config.rear_cornering_stiffness_n_per_rad * rear_slip
    cos_steering = math.cos(control.steering_angle_rad)
    sin_steering = math.sin(control.steering_angle_rad)

    front_lateral_body = front_lateral * cos_steering
    front_longitudinal_body = -front_lateral * sin_steering
    longitudinal_force = (
        config.mass_kg * control.longitudinal_acceleration_mps2 + front_longitudinal_body
    )
    return _body_force_derivative(
        x,
        y,
        heading,
        v_x_safe,
        v_y,
        yaw_rate,
        longitudinal_force,
        front_lateral_body,
        rear_lateral,
        config,
        road_load,
    )


def _body_force_derivative(
    x: float,
    y: float,
    heading: float,
    v_x: float,
    v_y: float,
    yaw_rate: float,
    longitudinal_force: float,
    front_lateral_body: float,
    rear_lateral_body: float,
    config: DynamicVehicleConfig,
    road_load: RoadLoadConfig | None,
    *,
    yaw_moment_n_m: float | None = None,
) -> _Derivative:
    if road_load is not None:
        longitudinal_force -= config.mass_kg * road_load.resistance_acceleration_mps2(
            v_x,
            mass_kg=config.mass_kg,
        )
    lateral_force = front_lateral_body + rear_lateral_body
    yaw_moment = (
        yaw_moment_n_m
        if yaw_moment_n_m is not None
        else config.front_axle_distance_m * front_lateral_body
        - config.rear_axle_distance_m * rear_lateral_body
    )
    yaw_acceleration = yaw_moment / config.yaw_inertia_kg_m2
    # Rear-axle reference: the CG is l_r ahead of the state point.
    v_x_dot = (
        longitudinal_force / config.mass_kg
        + yaw_rate * v_y
        + yaw_rate * yaw_rate * config.rear_axle_distance_m
    )
    v_y_dot = (
        lateral_force / config.mass_kg
        - yaw_rate * v_x
        - yaw_acceleration * config.rear_axle_distance_m
    )
    derivative = _Derivative(
        x_dot_mps=v_x * math.cos(heading) - v_y * math.sin(heading),
        y_dot_mps=v_x * math.sin(heading) + v_y * math.cos(heading),
        heading_dot_radps=yaw_rate,
        v_x_dot_mps2=v_x_dot,
        v_y_dot_mps2=v_y_dot,
        yaw_acceleration_radps2=yaw_acceleration,
    )
    _ensure_finite(
        (
            derivative.x_dot_mps,
            derivative.y_dot_mps,
            derivative.heading_dot_radps,
            derivative.v_x_dot_mps2,
            derivative.v_y_dot_mps2,
            derivative.yaw_acceleration_radps2,
        ),
        "derivative",
    )
    return derivative


def _grip_derivative_values(
    x: float,
    y: float,
    heading: float,
    v_x: float,
    v_y: float,
    yaw_rate: float,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None,
    road_load: RoadLoadConfig | None,
) -> _Derivative:
    v_x_safe = max(v_x, 0.0)
    (
        front_longitudinal,
        front_lateral,
        rear_longitudinal,
        rear_lateral,
        _,
        _,
    ) = _combined_tire_forces(v_x, v_y, yaw_rate, control, config, tyre_grip, downforce)

    cos_steering = math.cos(control.steering_angle_rad)
    sin_steering = math.sin(control.steering_angle_rad)
    front_longitudinal_body = front_longitudinal * cos_steering - front_lateral * sin_steering
    front_lateral_body = front_longitudinal * sin_steering + front_lateral * cos_steering
    return _body_force_derivative(
        x,
        y,
        heading,
        v_x_safe,
        v_y,
        yaw_rate,
        front_longitudinal_body + rear_longitudinal,
        front_lateral_body,
        rear_lateral,
        config,
        road_load,
    )


def _four_wheel_derivative_values(
    x: float,
    y: float,
    heading: float,
    v_x: float,
    v_y: float,
    yaw_rate: float,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig | None,
    double_track: DoubleTrackConfig,
    powertrain_config: PowertrainConfig | None,
    road_load: RoadLoadConfig | None,
) -> _Derivative:
    loads, forces = _four_wheel_quantities(
        DynamicVehicleState(
            x_m=x,
            y_m=y,
            heading_rad=heading,
            v_x_mps=max(v_x, 0.0),
            v_y_mps=v_y,
            yaw_rate_radps=yaw_rate,
        ),
        control,
        config,
        tyre_grip,
        double_track,
        downforce,
        powertrain_config,
    )
    del loads
    longitudinal_force = sum(force[0] for force in forces)
    lateral_force = sum(force[1] for force in forces)
    yaw_moment = sum(force[2] for force in forces)
    return _body_force_derivative(
        x,
        y,
        heading,
        max(v_x, 0.0),
        v_y,
        yaw_rate,
        longitudinal_force,
        lateral_force,
        0.0,
        config,
        road_load,
        yaw_moment_n_m=yaw_moment,
    )


def _validate_step(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
) -> None:
    if state.v_x_mps > config.max_speed_mps:
        raise ValueError("state v_x_mps exceeds vehicle max_speed_mps")
    if abs(control.steering_angle_rad) > config.max_steering_angle_rad:
        raise ValueError("steering_angle_rad exceeds vehicle steering limit")
    if control.longitudinal_acceleration_mps2 > config.max_acceleration_mps2:
        raise ValueError("longitudinal acceleration exceeds vehicle acceleration limit")
    if control.longitudinal_acceleration_mps2 < -config.max_braking_mps2:
        raise ValueError("longitudinal acceleration exceeds vehicle braking limit")


def _finalize_state(
    x: float,
    y: float,
    heading: float,
    v_x: float,
    v_y: float,
    yaw_rate: float,
    config: DynamicVehicleConfig,
) -> DynamicVehicleState:
    values = (x, y, heading, v_x, v_y, yaw_rate)
    _ensure_finite(values, "state")
    return DynamicVehicleState(
        x_m=x,
        y_m=y,
        heading_rad=normalize_angle_rad(heading),
        v_x_mps=_clamp(v_x, 0.0, config.max_speed_mps),
        v_y_mps=v_y,
        yaw_rate_radps=yaw_rate,
    )


def _kinematic_config(config: DynamicVehicleConfig) -> VehicleConfig:
    return VehicleConfig(
        schema_version=VEHICLE_SCHEMA_VERSION,
        name=config.name,
        model_type="kinematic_bicycle",
        wheelbase_m=config.wheelbase_m,
        max_steering_angle_rad=config.max_steering_angle_rad,
        max_acceleration_mps2=config.max_acceleration_mps2,
        max_braking_mps2=config.max_braking_mps2,
        max_speed_mps=config.max_speed_mps,
    )


def _kinematic_next(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    dt_s: float,
    road_load: RoadLoadConfig | None = None,
) -> tuple[VehicleState, float]:
    kinematic_state = VehicleState(
        x_m=state.x_m,
        y_m=state.y_m,
        heading_rad=state.heading_rad,
        speed_mps=state.v_x_mps,
    )
    next_state = step_kinematic_bicycle(
        kinematic_state,
        control,
        _kinematic_config(config),
        dt_s,
        road_load=road_load,
    )
    yaw_rate = (next_state.speed_mps / config.wheelbase_m) * math.tan(control.steering_angle_rad)
    return next_state, yaw_rate


def _kinematic_grip_control(
    control: VehicleControl,
    config: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig | None,
    speed_mps: float,
    downforce: DownforceConfig | None,
) -> VehicleControl:
    """Keep kinematic low-speed behavior while bounding longitudinal tire demand."""
    if tyre_grip is None:
        return control
    aero_accel = (
        downforce.total_downforce_n(speed_mps) / config.mass_kg if downforce is not None else 0.0
    )
    longitudinal_limit = tyre_grip.mu * (tyre_grip.gravity_mps2 + aero_accel)
    acceleration = _clamp(
        control.longitudinal_acceleration_mps2,
        -min(config.max_braking_mps2, longitudinal_limit),
        min(config.max_acceleration_mps2, longitudinal_limit),
    )
    return VehicleControl(control.steering_angle_rad, acceleration)


def _kinematic_as_dynamic(
    kinematic: VehicleState,
    yaw_rate: float,
    config: DynamicVehicleConfig,
) -> DynamicVehicleState:
    return _finalize_state(
        kinematic.x_m,
        kinematic.y_m,
        kinematic.heading_rad,
        kinematic.speed_mps,
        0.0,
        yaw_rate,
        config,
    )


def _blend_states(
    kinematic: VehicleState,
    kinematic_yaw_rate: float,
    dynamic: DynamicVehicleState,
    blend: float,
    config: DynamicVehicleConfig,
) -> DynamicVehicleState:
    heading_delta = normalize_angle_rad(dynamic.heading_rad - kinematic.heading_rad)
    heading = normalize_angle_rad(kinematic.heading_rad + blend * heading_delta)
    return _finalize_state(
        x=(1.0 - blend) * kinematic.x_m + blend * dynamic.x_m,
        y=(1.0 - blend) * kinematic.y_m + blend * dynamic.y_m,
        heading=heading,
        v_x=(1.0 - blend) * kinematic.speed_mps + blend * dynamic.v_x_mps,
        v_y=blend * dynamic.v_y_mps,
        yaw_rate=(1.0 - blend) * kinematic_yaw_rate + blend * dynamic.yaw_rate_radps,
        config=config,
    )


def _semi_implicit_step(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    dt_s: float,
    road_load: RoadLoadConfig | None = None,
) -> DynamicVehicleState:
    derivative = _derivative_values(
        state.x_m,
        state.y_m,
        state.heading_rad,
        state.v_x_mps,
        state.v_y_mps,
        state.yaw_rate_radps,
        control,
        config,
        road_load,
    )
    v_x = _clamp(
        state.v_x_mps + dt_s * derivative.v_x_dot_mps2,
        0.0,
        config.max_speed_mps,
    )
    v_y = state.v_y_mps + dt_s * derivative.v_y_dot_mps2
    yaw_rate = state.yaw_rate_radps + dt_s * derivative.yaw_acceleration_radps2
    heading = normalize_angle_rad(state.heading_rad + dt_s * yaw_rate)
    x = state.x_m + dt_s * (v_x * math.cos(heading) - v_y * math.sin(heading))
    y = state.y_m + dt_s * (v_x * math.sin(heading) + v_y * math.cos(heading))
    return _finalize_state(x, y, heading, v_x, v_y, yaw_rate, config)


def _vector_from_state(state: DynamicVehicleState) -> _StateVector:
    return _StateVector(
        x=state.x_m,
        y=state.y_m,
        heading=state.heading_rad,
        v_x=state.v_x_mps,
        v_y=state.v_y_mps,
        yaw_rate=state.yaw_rate_radps,
    )


def _add_scaled(vector: _StateVector, derivative: _Derivative, scale: float) -> _StateVector:
    result = _StateVector(
        x=vector.x + scale * derivative.x_dot_mps,
        y=vector.y + scale * derivative.y_dot_mps,
        heading=vector.heading + scale * derivative.heading_dot_radps,
        v_x=vector.v_x + scale * derivative.v_x_dot_mps2,
        v_y=vector.v_y + scale * derivative.v_y_dot_mps2,
        yaw_rate=vector.yaw_rate + scale * derivative.yaw_acceleration_radps2,
    )
    _ensure_finite(
        (result.x, result.y, result.heading, result.v_x, result.v_y, result.yaw_rate),
        "intermediate state",
    )
    return result


def _rk4_step(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    dt_s: float,
    *,
    tyre_grip: TyreGripConfig | None = None,
    downforce: DownforceConfig | None = None,
    double_track: DoubleTrackConfig | None = None,
    powertrain_config: PowertrainConfig | None = None,
    road_load: RoadLoadConfig | None = None,
) -> DynamicVehicleState:
    initial = _vector_from_state(state)

    def evaluate(vector: _StateVector) -> _Derivative:
        if tyre_grip is None:
            return _derivative_values(
                vector.x,
                vector.y,
                vector.heading,
                vector.v_x,
                vector.v_y,
                vector.yaw_rate,
                control,
                config,
                road_load=road_load,
            )
        if double_track is not None:
            return _four_wheel_derivative_values(
                vector.x,
                vector.y,
                vector.heading,
                vector.v_x,
                vector.v_y,
                vector.yaw_rate,
                control,
                config,
                tyre_grip,
                downforce,
                double_track,
                powertrain_config,
                road_load,
            )
        return _grip_derivative_values(
            vector.x,
            vector.y,
            vector.heading,
            vector.v_x,
            vector.v_y,
            vector.yaw_rate,
            control,
            config,
            tyre_grip=tyre_grip,
            downforce=downforce,
            road_load=road_load,
        )

    k1 = evaluate(initial)
    second = _add_scaled(initial, k1, dt_s / 2.0)
    k2 = evaluate(second)
    third = _add_scaled(initial, k2, dt_s / 2.0)
    k3 = evaluate(third)
    fourth = _add_scaled(initial, k3, dt_s)
    k4 = evaluate(fourth)
    final = _StateVector(
        x=initial.x
        + dt_s / 6.0 * (k1.x_dot_mps + 2.0 * k2.x_dot_mps + 2.0 * k3.x_dot_mps + k4.x_dot_mps),
        y=initial.y
        + dt_s / 6.0 * (k1.y_dot_mps + 2.0 * k2.y_dot_mps + 2.0 * k3.y_dot_mps + k4.y_dot_mps),
        heading=initial.heading
        + dt_s
        / 6.0
        * (
            k1.heading_dot_radps
            + 2.0 * k2.heading_dot_radps
            + 2.0 * k3.heading_dot_radps
            + k4.heading_dot_radps
        ),
        v_x=initial.v_x
        + dt_s
        / 6.0
        * (k1.v_x_dot_mps2 + 2.0 * k2.v_x_dot_mps2 + 2.0 * k3.v_x_dot_mps2 + k4.v_x_dot_mps2),
        v_y=initial.v_y
        + dt_s
        / 6.0
        * (k1.v_y_dot_mps2 + 2.0 * k2.v_y_dot_mps2 + 2.0 * k3.v_y_dot_mps2 + k4.v_y_dot_mps2),
        yaw_rate=initial.yaw_rate
        + dt_s
        / 6.0
        * (
            k1.yaw_acceleration_radps2
            + 2.0 * k2.yaw_acceleration_radps2
            + 2.0 * k3.yaw_acceleration_radps2
            + k4.yaw_acceleration_radps2
        ),
    )
    return _finalize_state(
        final.x,
        final.y,
        final.heading,
        final.v_x,
        final.v_y,
        final.yaw_rate,
        config,
    )


def step_dynamic_bicycle(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    simulation_config: DynamicSimulationConfig,
    *,
    tyre_grip: TyreGripConfig | None = None,
    downforce: DownforceConfig | None = None,
    double_track: DoubleTrackConfig | None = None,
    powertrain_config: PowertrainConfig | None = None,
    road_load: RoadLoadConfig | None = None,
) -> DynamicVehicleState:
    """Advance the dynamic model by one configured fixed step."""

    _validate_step(state, control, config)
    if double_track is not None and tyre_grip is None:
        raise ValueError("double_track requires tyre_grip")
    if downforce is not None and tyre_grip is None:
        raise ValueError("downforce requires tyre_grip so axle loads can be calculated")
    if tyre_grip is not None and simulation_config.integration_method != "rk4":
        raise ValueError("tyre-grip integration requires integration_method='rk4'")
    kinematic_control = _kinematic_grip_control(
        control,
        config,
        tyre_grip,
        state.v_x_mps,
        downforce,
    )
    blend = low_speed_blend_factor(state.v_x_mps, config)
    if blend <= 0.0:
        kinematic, kinematic_yaw_rate = _kinematic_next(
            state,
            kinematic_control,
            config,
            simulation_config.dt_s,
            road_load,
        )
        return _kinematic_as_dynamic(kinematic, kinematic_yaw_rate, config)

    if tyre_grip is not None:
        substep_count = math.ceil(simulation_config.dt_s / 0.02)
        substep_s = simulation_config.dt_s / substep_count
        dynamic = state
        for _ in range(substep_count):
            dynamic = _rk4_step(
                dynamic,
                control,
                config,
                substep_s,
                tyre_grip=tyre_grip,
                downforce=downforce,
                double_track=double_track,
                powertrain_config=powertrain_config,
                road_load=road_load,
            )
    elif simulation_config.integration_method == "semi_implicit_euler":
        dynamic = _semi_implicit_step(
            state,
            control,
            config,
            simulation_config.dt_s,
            road_load,
        )
    else:
        dynamic = _rk4_step(state, control, config, simulation_config.dt_s, road_load=road_load)

    if blend >= 1.0:
        return dynamic

    kinematic, kinematic_yaw_rate = _kinematic_next(
        state,
        kinematic_control,
        config,
        simulation_config.dt_s,
        road_load,
    )
    return _blend_states(
        kinematic,
        kinematic_yaw_rate,
        dynamic,
        blend,
        config,
    )


def run_dynamic_steps(
    initial_state: DynamicVehicleState,
    controls: Iterable[VehicleControl],
    config: DynamicVehicleConfig,
    simulation_config: DynamicSimulationConfig,
    *,
    tyre_grip: TyreGripConfig | None = None,
    downforce: DownforceConfig | None = None,
    double_track: DoubleTrackConfig | None = None,
    powertrain_config: PowertrainConfig | None = None,
    road_load: RoadLoadConfig | None = None,
) -> tuple[DynamicVehicleState, ...]:
    """Run a fixed-step dynamic sequence and return every state."""

    states = [initial_state]
    state = initial_state
    for control in controls:
        state = step_dynamic_bicycle(
            state,
            control,
            config,
            simulation_config,
            tyre_grip=tyre_grip,
            downforce=downforce,
            double_track=double_track,
            powertrain_config=powertrain_config,
            road_load=road_load,
        )
        states.append(state)
    return tuple(states)


def step_dynamic_bicycle_powertrain(
    state: DynamicVehicleState,
    control: VehicleControl,
    config: DynamicVehicleConfig,
    simulation_config: DynamicSimulationConfig,
    powertrain_state: PowertrainState,
    powertrain_config: PowertrainConfig,
    *,
    tyre_grip: TyreGripConfig | None = None,
    downforce: DownforceConfig | None = None,
    double_track: DoubleTrackConfig | None = None,
    road_load: RoadLoadConfig | None = None,
) -> tuple[DynamicVehicleState, PowertrainState, PowertrainSample]:
    """Advance one vehicle step through torque-limited positive powertrain force."""
    _validate_step(state, control, config)
    next_powertrain_state, telemetry = advance_powertrain(
        state,
        control,
        config,
        powertrain_state,
        powertrain_config,
    )
    applied_control = VehicleControl(
        steering_angle_rad=control.steering_angle_rad,
        longitudinal_acceleration_mps2=telemetry.delivered_acceleration_mps2,
    )
    next_state = step_dynamic_bicycle(
        state,
        applied_control,
        config,
        simulation_config,
        tyre_grip=tyre_grip,
        downforce=downforce,
        double_track=double_track,
        powertrain_config=powertrain_config,
        road_load=road_load,
    )
    return next_state, next_powertrain_state, telemetry
