from __future__ import annotations

import numpy as np
import pytest

from optiline.core.simulation.kinematic import step_kinematic_bicycle
from optiline.core.vehicle.road_load import ROAD_LOAD_PRESETS, RoadLoadConfig
from optiline.core.vehicle.state import VehicleControl, VehicleState
from optiline.rl.benchmark import CentrelineController, benchmark_vehicle
from tests.fixtures.track_builders import make_circle_track


def test_presets_are_versioned_and_only_change_drag_coefficient() -> None:
    standard = ROAD_LOAD_PRESETS["standard"]
    low_drag = ROAD_LOAD_PRESETS["low_drag"]

    assert standard.schema_version == low_drag.schema_version == 1
    assert standard.mass_kg == low_drag.mass_kg == 800.0
    assert standard.gravity_mps2 == low_drag.gravity_mps2 == 9.80665
    assert standard.air_density_kg_m3 == low_drag.air_density_kg_m3 == 1.225
    assert standard.frontal_area_m2 == low_drag.frontal_area_m2 == 1.2
    assert (
        standard.rolling_resistance_coefficient == low_drag.rolling_resistance_coefficient == 0.012
    )
    assert standard.drag_coefficient == 0.75
    assert low_drag.drag_coefficient == 0.54
    assert standard.resistance_acceleration_mps2(0.0) == 0.0
    assert standard.resistance_acceleration_mps2(32.0) > low_drag.resistance_acceleration_mps2(
        32.0,
    )


def test_road_load_matches_force_equation() -> None:
    config = ROAD_LOAD_PRESETS["standard"]
    speed_mps = 12.0
    expected = (
        config.rolling_resistance_coefficient * config.mass_kg * config.gravity_mps2
        + 0.5
        * config.air_density_kg_m3
        * config.drag_coefficient
        * config.frontal_area_m2
        * speed_mps**2
    ) / config.mass_kg
    assert config.resistance_acceleration_mps2(speed_mps) == pytest.approx(expected)


def test_legacy_zero_load_is_bitwise_unchanged_and_resistance_cannot_reverse() -> None:
    vehicle = benchmark_vehicle()
    initial = VehicleState(x_m=0.0, y_m=0.0, heading_rad=0.0, speed_mps=12.0)
    control = VehicleControl(steering_angle_rad=0.1, longitudinal_acceleration_mps2=0.4)

    legacy = step_kinematic_bicycle(initial, control, vehicle, 0.1)
    explicit_none = step_kinematic_bicycle(initial, control, vehicle, 0.1, road_load=None)
    assert legacy == explicit_none

    almost_stopped = VehicleState(x_m=0.0, y_m=0.0, heading_rad=0.0, speed_mps=0.01)
    resisted = step_kinematic_bicycle(
        almost_stopped,
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=-6.0),
        vehicle,
        0.1,
        road_load=ROAD_LOAD_PRESETS["standard"],
    )
    assert resisted.speed_mps == 0.0
    at_rest = step_kinematic_bicycle(
        VehicleState(x_m=0.0, y_m=0.0, heading_rad=0.0, speed_mps=0.0),
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0),
        vehicle,
        0.1,
        road_load=ROAD_LOAD_PRESETS["standard"],
    )
    assert at_rest.speed_mps == 0.0


def test_road_load_can_be_balanced_by_throttle_at_speed_cap() -> None:
    vehicle = benchmark_vehicle()
    road_load = ROAD_LOAD_PRESETS["standard"]
    state = VehicleState(x_m=0.0, y_m=0.0, heading_rad=0.0, speed_mps=12.0)
    balancing_acceleration = road_load.resistance_acceleration_mps2(state.speed_mps)
    result = step_kinematic_bicycle(
        state,
        VehicleControl(
            steering_angle_rad=0.0, longitudinal_acceleration_mps2=balancing_acceleration
        ),
        vehicle,
        0.1,
        road_load=road_load,
    )
    assert result.speed_mps == pytest.approx(12.0)


def test_zero_pedal_coasts_down_and_controller_feeds_forward_at_cap() -> None:
    vehicle = benchmark_vehicle()
    road_load = ROAD_LOAD_PRESETS["standard"]
    state = VehicleState(x_m=0.0, y_m=0.0, heading_rad=0.0, speed_mps=12.0)
    coasted = step_kinematic_bicycle(
        state,
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0),
        vehicle,
        0.1,
        road_load=road_load,
    )
    expected_speed = 12.0 - road_load.resistance_acceleration_mps2(12.0) * 0.1
    assert coasted.speed_mps == pytest.approx(expected_speed)

    controller = CentrelineController(
        make_circle_track(count=360),
        vehicle,
        road_load=road_load,
    )
    command = controller(
        np.asarray([1.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        {"progress_m": 0.0},
    )
    assert command[1] > 0.0


def test_controller_adds_feedforward_for_capped_speed() -> None:
    track = make_circle_track(count=360)
    vehicle = benchmark_vehicle()
    observation = np.asarray([1.0, 0.0, 0.0, 1.0, 0.0], dtype=np.float32)
    info = {"progress_m": 0.0}

    legacy = CentrelineController(track, vehicle)(observation, info)
    standard = CentrelineController(
        track,
        vehicle,
        road_load=ROAD_LOAD_PRESETS["standard"],
    )(observation, info)
    assert legacy[1] == pytest.approx(0.0)
    assert standard[1] > 0.0
    assert standard[1] == pytest.approx(
        ROAD_LOAD_PRESETS["standard"].resistance_acceleration_mps2(12.0)
        / vehicle.max_acceleration_mps2,
        abs=1e-6,
    )


def test_road_load_config_rejects_invalid_speed_and_version() -> None:
    config = ROAD_LOAD_PRESETS["standard"]
    with pytest.raises(ValueError, match="speed_mps"):
        config.resistance_acceleration_mps2(-1.0)
    invalid = config.model_dump(by_alias=True)
    invalid["schemaVersion"] = 2
    with pytest.raises(ValueError, match="unsupported road-load schemaVersion"):
        RoadLoadConfig.model_validate(invalid)
