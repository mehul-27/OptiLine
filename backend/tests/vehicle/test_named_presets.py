from __future__ import annotations

import json
from pathlib import Path

import pytest

from optiline.core.simulation.dynamic import wheel_tyre_utilization
from optiline.core.track.io import load_track
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.presets import (
    MAZDA_MX5_2024_SPORT,
    MAZDA_MX5_2024_SPORT_ID,
    PORSCHE_911_GT3_RS,
    PORSCHE_911_GT3_RS_ID,
    RB19_2023_ID,
    RED_BULL_RB19_2023,
    TOYOTA_GR86,
    TOYOTA_GR86_ID,
    add_center_ballast,
)
from optiline.core.vehicle.state import VehicleControl
from optiline.core.vehicle.tyre_grip import effective_tyre_mu, tyre_force_limit_n
from scripts.export_browser_sandbox import TRACK_PATH, _dynamic_grip_rollout


def test_gt3_rs_preset_uses_porsche_anchors_and_explicit_estimates() -> None:
    preset = PORSCHE_911_GT3_RS
    assert preset.car_id == PORSCHE_911_GT3_RS_ID
    assert preset.dynamic_vehicle.mass_kg == 1450
    assert preset.dynamic_vehicle.wheelbase_m == pytest.approx(2.457)
    assert preset.dynamic_vehicle.max_speed_mps > preset.reference_top_speed_mps
    assert preset.powertrain_for_setup("stock").gear_ratios == pytest.approx(
        (3.75, 2.38, 1.72, 1.34, 1.11, 0.96, 0.84),
    )
    assert preset.downforce_config.coefficient_area_m2 == pytest.approx(2.122, abs=0.01)
    assert "409 kg" in preset.estimated_assumptions["aerodynamics"]
    assert "estimate" in preset.estimated_assumptions["tyres"]


def test_toyota_gr86_preset_uses_uk_manual_specification() -> None:
    preset = TOYOTA_GR86
    assert preset.car_id == TOYOTA_GR86_ID
    assert preset.dynamic_vehicle.mass_kg == 1276
    assert preset.peak_power_kw == 172
    assert preset.published_specs["peakTorqueNm"] == 250
    assert preset.published_specs["tyres"] == "215/40R18 summer tyres (UK manual specification)"
    assert preset.powertrain_for_setup("stock").gear_ratios == pytest.approx(
        (3.626, 2.189, 1.541, 1.213, 1.0, 0.767),
    )
    assert preset.powertrain_for_setup("stock").shift_down_rpm < 3700


def test_mazda_preset_has_published_anchors_and_explicit_estimates() -> None:
    preset = MAZDA_MX5_2024_SPORT
    specs = preset.published_specs

    assert preset.car_id == MAZDA_MX5_2024_SPORT_ID
    assert preset.year == 2024
    assert specs["curbWeightLb"] == 2368.0
    assert specs["peakPowerHp"] == 181.0
    assert specs["peakTorqueLbFt"] == 151.0
    assert specs["gearRatios"] == [5.087, 2.991, 2.035, 1.594, 1.286, 1.0]
    assert specs["stockFinalDriveRatio"] == 2.866
    assert specs["driveLayout"] == "front-engine rear-wheel drive"
    assert "illustrative estimates" in preset.estimated_assumptions["torqueCurveInterpolation"]
    assert preset.source_url.endswith("2024%20MX-5%20Spec%20Deck.pdf#page=10")
    assert preset.dynamic_vehicle.max_acceleration_mps2 == 8.0
    assert preset.dynamic_vehicle.max_braking_mps2 == 10.5
    assert preset.dynamic_vehicle.max_speed_mps == 65.0
    assert preset.default_grip_mu == 0.90
    assert preset.grip_config.load_sensitivity_exponent == pytest.approx(0.107)
    assert preset.grip_config.reference_mass_kg == pytest.approx(preset.dynamic_vehicle.mass_kg)
    assert preset.tyre_load_sensitivity_source_url.endswith("#sec3dot3-applsci-15-12269")
    assert preset.grip_planner_reserve_fraction == 0.40
    assert preset.speed_planner_lookahead_m == 80.0
    assert preset.reference_top_speed_mps == pytest.approx(60.79744)
    assert preset.reference_top_speed_source_url.endswith(
        "mx-5-price-and-spec-sept-2024.pdf#page=19",
    )
    assert preset.powertrain_for_setup("long").final_drive_ratio == 2.866
    assert preset.powertrain_for_setup("long").drive_force_rear_fraction == 1.0


def test_rb19_preset_separates_published_data_from_estimates() -> None:
    preset = RED_BULL_RB19_2023
    specs = preset.published_specs

    assert preset.car_id == RB19_2023_ID
    assert specs["minimumMassKgWithDriver"] == 798.0
    assert specs["engineMaximumRpm"] == 15000.0
    assert specs["mguKMaximumPowerKw"] == 120.0
    assert specs["maximumWheelbaseAllowedM"] == 3.6
    assert specs["publishedPeakPowerKw"] is None
    assert "estimate" in preset.name.lower()
    assert preset.dynamic_vehicle.mass_kg == 798.0
    assert preset.default_grip_mu == 1.8
    assert preset.downforce_config.coefficient_area_m2 == 8.0
    assert preset.powertrain_for_setup("race").shift_up_rpm == 15000.0
    assert preset.reference_top_speed_mps == pytest.approx(326.1 / 3.6)
    assert preset.grip_planner_reserve_fraction == pytest.approx(0.40)
    assert preset.speed_planner_lookahead_m == 65.0
    assert preset.steering_lookahead_time_s == pytest.approx(0.95)
    assert preset.rolling_start_speed_mps == pytest.approx(65.0)
    assert "not an independent" in preset.estimated_assumptions["aerodynamics"]


def test_rwd_positive_force_is_rear_only_and_braking_is_shared() -> None:
    preset = MAZDA_MX5_2024_SPORT
    moving_state = DynamicVehicleState(
        x_m=0.0,
        y_m=0.0,
        heading_rad=0.0,
        v_x_mps=10.0,
        v_y_mps=0.0,
        yaw_rate_radps=0.0,
    )
    powertrain = preset.powertrain_for_setup("long")

    drive = wheel_tyre_utilization(
        moving_state,
        VehicleControl(0.0, 2.0),
        preset.dynamic_vehicle,
        preset.grip_config,
        preset.downforce_config,
        preset.double_track_config,
        powertrain,
    )
    brake = wheel_tyre_utilization(
        moving_state,
        VehicleControl(0.0, -2.0),
        preset.dynamic_vehicle,
        preset.grip_config,
        preset.downforce_config,
        preset.double_track_config,
        powertrain,
    )

    assert drive[0:2] == pytest.approx((0.0, 0.0))
    assert drive[2] > 0.0 and drive[3] > 0.0
    assert brake[0] == pytest.approx(brake[1])
    assert brake[2] == pytest.approx(brake[3])
    assert all(value > 0.0 for value in brake)


def test_center_ballast_changes_mass_but_not_cg_or_yaw_inertia() -> None:
    vehicle = MAZDA_MX5_2024_SPORT.dynamic_vehicle
    loaded = add_center_ballast(vehicle, 75.0)

    assert loaded.mass_kg == pytest.approx(vehicle.mass_kg + 75.0)
    assert loaded.yaw_inertia_kg_m2 == vehicle.yaw_inertia_kg_m2
    assert loaded.front_axle_distance_m == vehicle.front_axle_distance_m
    assert loaded.rear_axle_distance_m == vehicle.rear_axle_distance_m
    assert loaded.wheelbase_m == vehicle.wheelbase_m


def test_center_ballast_rejects_invalid_mass() -> None:
    vehicle = MAZDA_MX5_2024_SPORT.dynamic_vehicle

    with pytest.raises(ValueError, match="finite and non-negative"):
        add_center_ballast(vehicle, -1.0)
    with pytest.raises(ValueError, match="finite and non-negative"):
        add_center_ballast(vehicle, float("nan"))


def test_load_sensitive_capacity_uses_stock_reference_load_for_ballast() -> None:
    preset = MAZDA_MX5_2024_SPORT
    grip = preset.grip_config
    stock = preset.dynamic_vehicle.mass_kg
    loaded = add_center_ballast(preset.dynamic_vehicle, 150.0)
    front_reference = stock * grip.gravity_mps2 / 4.0
    loaded_front_load = loaded.mass_kg * grip.gravity_mps2 * grip.front_static_load_fraction / 2.0

    rear_reference = front_reference
    stock_front_load = front_reference * grip.front_static_load_fraction * 2.0
    stock_rear_load = rear_reference * (1 - grip.front_static_load_fraction) * 2.0
    stock_capacity = 2.0 * tyre_force_limit_n(
        grip,
        stock_front_load,
        front_reference,
    ) + 2.0 * tyre_force_limit_n(grip, stock_rear_load, rear_reference)
    loaded_capacity = 2.0 * tyre_force_limit_n(
        grip,
        loaded_front_load,
        front_reference,
    ) + 2.0 * tyre_force_limit_n(
        grip,
        loaded.mass_kg * grip.gravity_mps2 * (1 - grip.front_static_load_fraction) / 2.0,
        rear_reference,
    )
    assert preset.grip_config.reference_mass_kg == pytest.approx(stock)
    assert (
        0.0
        < effective_tyre_mu(
            grip.mu,
            loaded_front_load,
            front_reference,
            grip.load_sensitivity_exponent,
        )
        < grip.mu
    )
    assert loaded_capacity / loaded.mass_kg < stock_capacity / stock


def test_positive_load_sensitivity_requires_fixed_reference_mass() -> None:
    values = MAZDA_MX5_2024_SPORT.grip_config.model_dump(mode="python")
    values["reference_mass_kg"] = None
    with pytest.raises(ValueError, match="fixed referenceMassKg"):
        type(MAZDA_MX5_2024_SPORT.grip_config).model_validate(values)


def test_silverstone_fixture_contains_completed_paired_mazda_goldens() -> None:
    project_root = Path(__file__).resolve().parents[3]
    fixture = json.loads(
        (project_root / "frontend/public/sandbox/silverstone.json").read_text(
            encoding="utf-8",
        ),
    )
    preset = fixture["vehiclePresets"][MAZDA_MX5_2024_SPORT_ID]
    runs = fixture["golden"]["mazdaByBallast"]
    stock = runs["stock"]
    ballast = runs["ballast_75kg"]

    assert preset["sourceUrl"] == MAZDA_MX5_2024_SPORT.source_url
    assert preset["driveForceRearFraction"] == 1.0
    assert preset["gripPlannerReserveFraction"] == 0.40
    assert preset["speedPlannerLookaheadM"] == 80.0
    assert preset["referenceTopSpeedMps"] == pytest.approx(60.79744)
    assert (
        preset["referenceTopSpeedSourceUrl"] == MAZDA_MX5_2024_SPORT.reference_top_speed_source_url
    )
    assert preset["stockGearSetupId"] == "long"
    assert stock["termination"] == ballast["termination"] == "lap_complete"
    assert stock["carId"] == ballast["carId"] == MAZDA_MX5_2024_SPORT_ID
    assert stock["ballastKg"] == 0.0
    assert ballast["ballastKg"] == 75.0
    assert stock["setupId"] == ballast["setupId"] == "long"
    assert stock["mu"] == ballast["mu"] == 0.7
    assert stock["downforceCoefficientAreaM2"] == ballast["downforceCoefficientAreaM2"] == 0.0
    assert stock["snapshots"][0]["state"] == ballast["snapshots"][0]["state"]
    assert stock["lapTimeS"] == pytest.approx(298.3823116219, abs=1e-6)
    assert ballast["lapTimeS"] == pytest.approx(298.5035136243, abs=1e-6)

    performance = fixture["golden"]["mazdaPerformanceByBallast"]
    for performance_run in performance.values():
        assert performance_run["termination"] == "lap_complete"
        assert performance_run["peakSpeedMps"] > 32.0
        assert performance_run["straightLineTopSpeedMps"] == pytest.approx(60.98, abs=0.2)
        assert performance_run["peakOneSecondCgLateralAccelMps2"] > 0.0
        assert performance_run["peakOneSecondCgLateralAccelMps2"] < 0.90 * 9.80665
    assert performance["stock"]["lapTimeS"] == pytest.approx(261.499, abs=0.01)


def test_python_miata_performance_matches_exported_lap_and_speed_references() -> None:
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[3] / "frontend/public/sandbox/silverstone.json"
        ).read_text(encoding="utf-8"),
    )
    preset = MAZDA_MX5_2024_SPORT
    track = load_track(TRACK_PATH)
    powertrain = preset.powertrain_for_setup(preset.stock_gear_setup_id)
    golden = fixture["golden"]["mazdaPerformanceByBallast"]

    for ballast_kg, run_id in ((0.0, "stock"), (75.0, "ballast_75kg")):
        vehicle = add_center_ballast(preset.dynamic_vehicle, ballast_kg)
        actual = _dynamic_grip_rollout(
            track,
            vehicle,
            preset.grip_config,
            preset.road_load_config,
            preset.downforce_config,
            preset.double_track_config,
            powertrain_config=powertrain,
            setup_id=preset.stock_gear_setup_id,
            car_id=preset.car_id,
            ballast_kg=ballast_kg,
            planner_reserve_fraction=preset.grip_planner_reserve_fraction,
            speed_planner_lookahead_m=preset.speed_planner_lookahead_m,
            measure_lateral=True,
        )
        expected = golden[run_id]
        assert actual["termination"] == expected["termination"] == "lap_complete"
        assert actual["lapTimeS"] == pytest.approx(expected["lapTimeS"], abs=1e-6)
        assert actual["peakSpeedMps"] == pytest.approx(expected["peakSpeedMps"], abs=1e-6)
        assert actual["peakOneSecondCgLateralAccelMps2"] == pytest.approx(
            expected["peakOneSecondCgLateralAccelMps2"],
            abs=1e-6,
        )


def test_python_rb19_performance_matches_exported_complete_lap() -> None:
    fixture = json.loads(
        (
            Path(__file__).resolve().parents[3] / "frontend/public/sandbox/silverstone.json"
        ).read_text(encoding="utf-8"),
    )
    preset = RED_BULL_RB19_2023
    track = load_track(TRACK_PATH)
    expected = fixture["golden"]["rb19Performance"]
    actual = _dynamic_grip_rollout(
        track,
        preset.dynamic_vehicle,
        preset.grip_config,
        preset.road_load_config,
        preset.downforce_config,
        preset.double_track_config,
        powertrain_config=preset.powertrain_for_setup(preset.stock_gear_setup_id),
        setup_id=preset.stock_gear_setup_id,
        car_id=preset.car_id,
        planner_reserve_fraction=preset.grip_planner_reserve_fraction,
        speed_planner_lookahead_m=preset.speed_planner_lookahead_m,
        measure_lateral=True,
        initial_speed_mps=preset.rolling_start_speed_mps,
        steering_lookahead_time_s=preset.steering_lookahead_time_s,
    )

    assert actual["termination"] == expected["termination"] == "lap_complete"
    assert actual["carId"] == expected["carId"] == RB19_2023_ID
    assert actual["lapTimeS"] == pytest.approx(expected["lapTimeS"], abs=1e-6)
    assert actual["peakSpeedMps"] == pytest.approx(expected["peakSpeedMps"], abs=1e-6)
    assert actual["progressM"] == pytest.approx(expected["progressM"], abs=1e-6)
    assert actual["snapshots"][0]["state"]["speed"] == pytest.approx(65.0)
