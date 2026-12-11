from __future__ import annotations

import math

import pytest

from optiline.core.simulation.dynamic import (
    axle_normal_loads,
    run_dynamic_steps,
    step_dynamic_bicycle,
    tyre_utilization,
    wheel_normal_loads,
    wheel_tyre_utilization,
)
from optiline.core.vehicle.double_track import DoubleTrackConfig
from optiline.core.vehicle.downforce import DownforceConfig
from optiline.core.vehicle.dynamic_config import DynamicSimulationConfig, DynamicVehicleConfig
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.state import VehicleControl
from optiline.core.vehicle.tyre_grip import TyreGripConfig


def vehicle() -> DynamicVehicleConfig:
    return DynamicVehicleConfig(
        schema_version=1,
        name="grip test vehicle",
        model_type="dynamic_single_track",
        mass_kg=800.0,
        yaw_inertia_kg_m2=900.0,
        front_axle_distance_m=1.1,
        rear_axle_distance_m=1.4,
        front_cornering_stiffness_n_per_rad=60_000.0,
        rear_cornering_stiffness_n_per_rad=60_000.0,
        max_steering_angle_rad=0.55,
        max_acceleration_mps2=3.0,
        max_braking_mps2=6.0,
        max_speed_mps=32.0,
        low_speed_transition_start_mps=2.0,
        low_speed_transition_end_mps=4.0,
    )


def grip(mu: float = 0.5) -> TyreGripConfig:
    return TyreGripConfig(
        schema_version=1,
        mu=mu,
        gravity_mps2=9.81,
        front_static_load_fraction=0.55,
        center_of_gravity_height_m=0.45,
    )


def sim(dt_s: float = 0.1) -> DynamicSimulationConfig:
    return DynamicSimulationConfig(dt_s=dt_s, integration_method="rk4")


def double_track(**overrides: object) -> DoubleTrackConfig:
    values: dict[str, object] = {
        "schema_version": 1,
        "front_track_width_m": 1.6,
        "rear_track_width_m": 1.6,
        "front_roll_distribution": 0.5,
    }
    values.update(overrides)
    return DoubleTrackConfig.model_validate(values)


def state(
    *, v_x: float = 15.0, v_y: float = 0.0, yaw_rate: float = 0.0,
) -> DynamicVehicleState:
    return DynamicVehicleState(
        x_m=0.0,
        y_m=0.0,
        heading_rad=0.0,
        v_x_mps=v_x,
        v_y_mps=v_y,
        yaw_rate_radps=yaw_rate,
    )


def control(*, steering: float = 0.0, acceleration: float = 0.0) -> VehicleControl:
    return VehicleControl(
        steering_angle_rad=steering,
        longitudinal_acceleration_mps2=acceleration,
    )


def test_pure_braking_is_bounded_by_total_friction_capacity() -> None:
    config = vehicle()
    parameters = grip(0.5)
    initial = state(v_x=15.0)
    final = step_dynamic_bicycle(
        initial,
        control(acceleration=-6.0),
        config,
        sim(),
        tyre_grip=parameters,
    )

    assert final.v_x_mps == pytest.approx(15.0 - 0.5 * 9.81 * 0.1, abs=2e-5)
    assert final.v_x_mps >= 0.0
    assert final.v_y_mps == pytest.approx(0.0, abs=1e-10)


def test_combined_braking_and_cornering_respects_each_axle_circle() -> None:
    config = vehicle()
    parameters = grip(0.5)
    initial = state(v_x=15.0, v_y=0.25, yaw_rate=0.12)
    command = control(steering=0.18, acceleration=-6.0)

    front, rear = tyre_utilization(initial, command, config, parameters)
    final = step_dynamic_bicycle(
        initial, command, config, sim(), tyre_grip=parameters
    )

    assert 0.0 < front <= 1.0 + 1e-12
    assert 0.0 < rear <= 1.0 + 1e-12
    assert math.isfinite(final.v_x_mps)
    assert math.isfinite(final.v_y_mps)
    assert math.isfinite(final.yaw_rate_radps)


def test_steady_cornering_forces_saturate_at_lower_grip() -> None:
    config = vehicle()
    initial = state(v_x=20.0)
    command = control(steering=0.03)
    low_front, low_rear = tyre_utilization(initial, command, config, grip(0.35))
    high_front, high_rear = tyre_utilization(initial, command, config, grip(1.0))

    assert low_front == pytest.approx(1.0)
    assert low_rear == pytest.approx(0.0)
    assert high_front < low_front
    assert high_rear == pytest.approx(0.0)


def test_grip_step_is_deterministic_and_uses_configured_outer_step() -> None:
    config = vehicle()
    initial = state(v_x=12.0, v_y=0.1, yaw_rate=0.05)
    command = control(steering=0.12, acceleration=-2.0)
    parameters = grip(0.7)
    first = step_dynamic_bicycle(
        initial, command, config, sim(0.1), tyre_grip=parameters
    )
    second = step_dynamic_bicycle(
        initial, command, config, sim(0.1), tyre_grip=parameters
    )

    assert first == second


def test_road_load_coast_and_braking_never_reverse_vehicle() -> None:
    config = vehicle()
    parameters = grip(0.65)
    road_load = RoadLoadConfig(
        schema_version=1,
        mass_kg=config.mass_kg,
        gravity_mps2=9.81,
        air_density_kg_m3=1.225,
        drag_coefficient=0.8,
        frontal_area_m2=2.0,
        rolling_resistance_coefficient=0.02,
    )

    for longitudinal_acceleration in (0.0, -6.0):
        states = run_dynamic_steps(
            state(v_x=1.0),
            [control(acceleration=longitudinal_acceleration)] * 100,
            config,
            sim(0.1),
            tyre_grip=parameters,
            road_load=road_load,
        )
        assert all(0.0 <= item.v_x_mps <= config.max_speed_mps for item in states)
        assert all(
            math.isfinite(item.v_y_mps) and math.isfinite(item.yaw_rate_radps)
            for item in states
        )

    controls = [control()] * 20
    loaded = run_dynamic_steps(
        state(v_x=20.0),
        controls,
        config,
        sim(0.1),
        tyre_grip=parameters,
        road_load=road_load,
    )[-1]
    unloaded = run_dynamic_steps(
        state(v_x=20.0),
        controls,
        config,
        sim(0.1),
        tyre_grip=parameters,
    )[-1]
    assert loaded.v_x_mps < unloaded.v_x_mps


def test_omitted_or_explicit_none_grip_preserves_legacy_step_exactly() -> None:
    config = vehicle()
    initial = state(v_x=14.0, v_y=0.12, yaw_rate=0.08)
    command = control(steering=0.09, acceleration=-1.5)
    simulation = sim(0.05)

    omitted = step_dynamic_bicycle(initial, command, config, simulation)
    explicit_none = step_dynamic_bicycle(
        initial, command, config, simulation, tyre_grip=None
    )
    assert omitted == explicit_none


def test_axle_loads_conserve_static_weight_and_transfer_under_longitudinal_force() -> None:
    config = vehicle()
    parameters = grip(0.7)
    aero_off = DownforceConfig(
        schema_version=1,
        coefficient_area_m2=0.0,
        front_balance=0.4,
        air_density_kg_m3=1.225,
    )
    initial = state(v_x=20.0)
    front_static, rear_static = axle_normal_loads(
        initial, control(), config, parameters, aero_off
    )
    assert front_static + rear_static == pytest.approx(
        config.mass_kg * parameters.gravity_mps2, abs=1e-8
    )

    acceleration = 2.0
    front_accel, rear_accel = axle_normal_loads(
        initial,
        control(acceleration=acceleration),
        config,
        parameters,
        aero_off,
    )
    braking = -2.0
    front_brake, rear_brake = axle_normal_loads(
        initial,
        control(acceleration=braking),
        config,
        parameters,
        aero_off,
    )
    transfer_n = (
        config.mass_kg
        * abs(acceleration)
        * parameters.center_of_gravity_height_m
        / config.wheelbase_m
    )

    assert front_accel == pytest.approx(front_static - transfer_n, abs=1e-7)
    assert rear_accel == pytest.approx(rear_static + transfer_n, abs=1e-7)
    assert front_brake == pytest.approx(front_static + transfer_n, abs=1e-7)
    assert rear_brake == pytest.approx(rear_static - transfer_n, abs=1e-7)
    assert front_accel + rear_accel == pytest.approx(front_static + rear_static, abs=1e-8)
    assert front_brake + rear_brake == pytest.approx(front_static + rear_static, abs=1e-8)


def test_downforce_scales_with_speed_squared_and_front_aero_balance() -> None:
    config = vehicle()
    parameters = grip(0.7)
    downforce = DownforceConfig(
        schema_version=1,
        coefficient_area_m2=2.8,
        front_balance=0.4,
        air_density_kg_m3=1.225,
    )
    zero_control = control()
    low_state = state(v_x=10.0)
    high_state = state(v_x=20.0)
    low_front, low_rear = axle_normal_loads(
        low_state, zero_control, config, parameters, downforce
    )
    high_front, high_rear = axle_normal_loads(
        high_state, zero_control, config, parameters, downforce
    )

    low_aero_n = downforce.total_downforce_n(10.0)
    high_aero_n = downforce.total_downforce_n(20.0)
    assert high_aero_n == pytest.approx(4.0 * low_aero_n)
    assert low_front == pytest.approx(
        config.mass_kg * parameters.gravity_mps2 * parameters.front_static_load_fraction
        + downforce.front_balance * low_aero_n,
        abs=1e-7,
    )
    assert low_rear == pytest.approx(
        config.mass_kg * parameters.gravity_mps2 * (1 - parameters.front_static_load_fraction)
        + (1 - downforce.front_balance) * low_aero_n,
        abs=1e-7,
    )
    assert high_front + high_rear == pytest.approx(
        config.mass_kg * parameters.gravity_mps2 + high_aero_n,
        abs=1e-7,
    )


def test_four_wheel_loads_conserve_and_are_symmetric_on_a_straight() -> None:
    config = vehicle()
    parameters = grip(0.7)
    tracks = double_track()
    loads = wheel_normal_loads(
        state(v_x=20.0), control(), config, parameters, double_track=tracks
    )
    axle_front, axle_rear = axle_normal_loads(
        state(v_x=20.0), control(), config, parameters
    )

    front_left, front_right, rear_left, rear_right = loads
    assert front_left == pytest.approx(front_right, abs=1e-8)
    assert rear_left == pytest.approx(rear_right, abs=1e-8)
    assert front_left + front_right == pytest.approx(axle_front, abs=1e-7)
    assert rear_left + rear_right == pytest.approx(axle_rear, abs=1e-7)
    assert sum(loads) == pytest.approx(config.mass_kg * parameters.gravity_mps2, abs=1e-7)


def test_left_turn_transfers_load_to_right_and_mirrors_exactly() -> None:
    config = vehicle()
    parameters = grip(0.7)
    tracks = double_track()
    initial = state(v_x=16.0)
    left_turn = control(steering=0.025)
    right_turn = control(steering=-0.025)
    left_loads = wheel_normal_loads(
        initial, left_turn, config, parameters, double_track=tracks
    )
    right_loads = wheel_normal_loads(
        initial, right_turn, config, parameters, double_track=tracks
    )

    assert left_loads[1] > left_loads[0]
    assert left_loads[3] > left_loads[2]
    assert right_loads[0] > right_loads[1]
    assert right_loads[2] > right_loads[3]
    assert right_loads == pytest.approx(
        (left_loads[1], left_loads[0], left_loads[3], left_loads[2]), abs=1e-7
    )
    assert sum(left_loads) == pytest.approx(sum(right_loads), abs=1e-7)


def test_four_wheel_braking_load_transfer_and_yaw_response() -> None:
    config = vehicle()
    parameters = grip(0.7)
    tracks = double_track()
    initial = state(v_x=16.0)
    turn_brake = control(steering=0.025, acceleration=-2.0)
    straight_accelerate = control(acceleration=2.0)
    turn_brake_loads = wheel_normal_loads(
        initial, turn_brake, config, parameters, double_track=tracks
    )
    accelerate_loads = wheel_normal_loads(
        initial, straight_accelerate, config, parameters, double_track=tracks
    )

    assert turn_brake_loads[0] + turn_brake_loads[1] > (
        accelerate_loads[0] + accelerate_loads[1]
    )
    assert turn_brake_loads[1] > turn_brake_loads[0]
    assert sum(turn_brake_loads) == pytest.approx(
        config.mass_kg * parameters.gravity_mps2, abs=1e-7
    )
    wheel_usage = wheel_tyre_utilization(
        initial, turn_brake, config, parameters, None, tracks
    )
    assert len(wheel_usage) == 4
    assert all(0.0 <= value <= 1.0 for value in wheel_usage)

    final = run_dynamic_steps(
        initial,
        [turn_brake] * 20,
        config,
        sim(0.05),
        tyre_grip=parameters,
        double_track=tracks,
    )[-1]
    assert final.v_x_mps < initial.v_x_mps
    assert final.yaw_rate_radps > 0.0
    assert math.isfinite(final.v_y_mps)
