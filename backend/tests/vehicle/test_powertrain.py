from __future__ import annotations

import math

import pytest

from optiline.core.simulation.dynamic import step_dynamic_bicycle_powertrain
from optiline.core.vehicle.dynamic_config import DynamicSimulationConfig, DynamicVehicleConfig
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.powertrain import (
    PowertrainConfig,
    PowertrainState,
    advance_powertrain,
    engine_rpm,
)
from optiline.core.vehicle.state import VehicleControl


def vehicle(**overrides: object) -> DynamicVehicleConfig:
    values: dict[str, object] = {
        "schema_version": 1,
        "name": "powertrain test vehicle",
        "model_type": "dynamic_single_track",
        "mass_kg": 800.0,
        "yaw_inertia_kg_m2": 900.0,
        "front_axle_distance_m": 1.1,
        "rear_axle_distance_m": 1.4,
        "front_cornering_stiffness_n_per_rad": 60_000.0,
        "rear_cornering_stiffness_n_per_rad": 60_000.0,
        "max_steering_angle_rad": 0.55,
        "max_acceleration_mps2": 3.0,
        "max_braking_mps2": 6.0,
        "max_speed_mps": 32.0,
        "low_speed_transition_start_mps": 2.0,
        "low_speed_transition_end_mps": 4.0,
    }
    values.update(overrides)
    return DynamicVehicleConfig.model_validate(values)


def powertrain(**overrides: object) -> PowertrainConfig:
    values: dict[str, object] = {
        "schema_version": 1,
        "wheel_radius_m": 0.3,
        "driveline_efficiency": 0.9,
        "final_drive_ratio": 4.0,
        "idle_rpm": 1_000.0,
        "shift_up_rpm": 6_000.0,
        "shift_down_rpm": 2_500.0,
        "torque_curve": [
            {"rpm": 1_000.0, "torque_nm": 30.0},
            {"rpm": 3_000.0, "torque_nm": 60.0},
            {"rpm": 6_000.0, "torque_nm": 75.0},
        ],
        "gear_ratios": [3.0, 2.0, 1.0],
    }
    values.update(overrides)
    return PowertrainConfig.model_validate(values)


def state(speed_mps: float) -> DynamicVehicleState:
    return DynamicVehicleState(
        x_m=0.0,
        y_m=0.0,
        heading_rad=0.0,
        v_x_mps=speed_mps,
        v_y_mps=0.0,
        yaw_rate_radps=0.0,
    )


def at_rpm(rpm: float, gear: int, config: PowertrainConfig) -> DynamicVehicleState:
    speed = (
        rpm
        * 2.0
        * math.pi
        / 60.0
        * config.wheel_radius_m
        / (config.gear_ratios[gear - 1] * config.final_drive_ratio)
    )
    return state(speed)


def control(acceleration: float) -> VehicleControl:
    return VehicleControl(
        steering_angle_rad=0.0,
        longitudinal_acceleration_mps2=acceleration,
    )


def test_torque_curve_interpolates_linearly_and_delivers_geared_force() -> None:
    car = vehicle()
    engine = powertrain()
    dynamic_state = at_rpm(2_000.0, 1, engine)
    _, sample = advance_powertrain(
        dynamic_state,
        control(1.0),
        car,
        PowertrainState(),
        engine,
    )

    expected_torque = 45.0
    expected_acceleration = (
        expected_torque
        * engine.gear_ratios[0]
        * engine.final_drive_ratio
        * engine.driveline_efficiency
        / (engine.wheel_radius_m * car.mass_kg)
    )
    assert sample.engine_rpm == pytest.approx(2_000.0)
    assert sample.engine_torque_nm == pytest.approx(expected_torque)
    assert sample.available_acceleration_mps2 == pytest.approx(expected_acceleration)
    assert sample.delivered_acceleration_mps2 == pytest.approx(1.0)
    assert sample.throttle == pytest.approx(1.0 / expected_acceleration)


def test_engine_rpm_tracks_vehicle_speed_and_new_gear() -> None:
    car = vehicle()
    engine = powertrain()
    dynamic_state = at_rpm(engine.shift_up_rpm, 1, engine)
    next_gear, sample = advance_powertrain(
        dynamic_state,
        control(2.0),
        car,
        PowertrainState(gear=1),
        engine,
    )

    expected_rpm = engine_rpm(dynamic_state.v_x_mps, 2, engine)
    assert next_gear.gear == sample.gear == 2
    assert sample.shifted
    assert sample.engine_rpm == pytest.approx(expected_rpm)
    assert sample.engine_rpm < engine.shift_up_rpm


def test_shift_hysteresis_prevents_adjacent_gear_chatter() -> None:
    car = vehicle()
    engine = powertrain()
    # At 6000 rpm in first, the adjacent second gear lands at 4000 rpm,
    # between the downshift and upshift thresholds.
    dynamic_state = at_rpm(engine.shift_up_rpm, 1, engine)
    shifted, first_sample = advance_powertrain(
        dynamic_state, control(0.0), car, PowertrainState(gear=1), engine
    )
    stable, second_sample = advance_powertrain(
        dynamic_state, control(0.0), car, shifted, engine
    )

    assert shifted.gear == 2
    assert first_sample.shifted
    assert stable.gear == 2
    assert not second_sample.shifted
    assert engine.shift_down_rpm < second_sample.engine_rpm < engine.shift_up_rpm


def test_downshift_guard_never_crosses_the_opposite_threshold() -> None:
    car = vehicle()
    engine = powertrain(gear_ratios=[3.0, 1.0])
    dynamic_state = at_rpm(2_200.0, 2, engine)
    next_state, sample = advance_powertrain(
        dynamic_state,
        control(-2.0),
        car,
        PowertrainState(gear=2),
        engine,
    )

    # First gear would overshoot the upshift threshold at this same speed.
    assert engine_rpm(dynamic_state.v_x_mps, 1, engine) > engine.shift_up_rpm
    assert next_state.gear == 2
    assert not sample.shifted
    assert sample.delivered_acceleration_mps2 == -2.0
    assert sample.throttle == 0.0


@pytest.mark.parametrize("requested_acceleration", [0.0, -2.0])
def test_automatic_shift_is_independent_of_throttle_and_brake(
    requested_acceleration: float,
) -> None:
    car = vehicle()
    engine = powertrain()
    dynamic_state = at_rpm(engine.shift_up_rpm, 1, engine)
    next_state, sample = advance_powertrain(
        dynamic_state,
        control(requested_acceleration),
        car,
        PowertrainState(gear=1),
        engine,
    )

    assert next_state.gear == 2
    assert sample.shifted
    assert sample.engine_rpm == pytest.approx(engine.shift_up_rpm * 2.0 / 3.0)
    assert sample.delivered_acceleration_mps2 == requested_acceleration
    assert sample.throttle == 0.0


def test_positive_request_is_torque_limited_and_braking_is_preserved() -> None:
    car = vehicle()
    engine = powertrain()
    dynamic_state = at_rpm(2_000.0, 1, engine)
    _, limited = advance_powertrain(
        dynamic_state, control(car.max_acceleration_mps2), car, PowertrainState(), engine
    )
    _, braking = advance_powertrain(
        dynamic_state, control(-4.0), car, PowertrainState(), engine
    )

    assert limited.delivered_acceleration_mps2 == pytest.approx(
        limited.available_acceleration_mps2
    )
    assert limited.throttle == pytest.approx(1.0)
    assert braking.delivered_acceleration_mps2 == -4.0
    assert braking.throttle == 0.0


def test_powertrain_step_respects_vehicle_speed_cap_and_returns_gear_state() -> None:
    car = vehicle(max_speed_mps=8.0, low_speed_transition_end_mps=4.0)
    engine = powertrain()
    dynamic_state = state(7.9)
    output = step_dynamic_bicycle_powertrain(
        dynamic_state,
        control(car.max_acceleration_mps2),
        car,
        DynamicSimulationConfig(dt_s=0.1, integration_method="rk4"),
        PowertrainState(),
        engine,
    )
    final_state, gear_state, sample = output

    assert final_state.v_x_mps <= car.max_speed_mps
    assert final_state.v_x_mps == car.max_speed_mps
    assert gear_state.gear == sample.gear
    assert sample.delivered_acceleration_mps2 <= sample.available_acceleration_mps2
