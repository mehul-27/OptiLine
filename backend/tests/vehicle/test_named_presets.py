from __future__ import annotations

import json
from pathlib import Path

import pytest

from optiline.core.simulation.dynamic import wheel_tyre_utilization
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.presets import (
    MAZDA_MX5_2024_SPORT,
    MAZDA_MX5_2024_SPORT_ID,
    add_center_ballast,
)
from optiline.core.vehicle.state import VehicleControl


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
    assert "illustrative estimates" in preset.estimated_assumptions[
        "torqueCurveInterpolation"
    ]
    assert preset.source_url.endswith("2024%20MX-5%20Spec%20Deck.pdf#page=10")
    assert preset.dynamic_vehicle.max_acceleration_mps2 == 8.0
    assert preset.grip_planner_reserve_fraction == 0.35
    assert preset.powertrain_for_setup("long").final_drive_ratio == 2.866
    assert preset.powertrain_for_setup("long").drive_force_rear_fraction == 1.0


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
    assert preset["gripPlannerReserveFraction"] == 0.35
    assert preset["stockGearSetupId"] == "long"
    assert stock["termination"] == ballast["termination"] == "lap_complete"
    assert stock["carId"] == ballast["carId"] == MAZDA_MX5_2024_SPORT_ID
    assert stock["ballastKg"] == 0.0
    assert ballast["ballastKg"] == 75.0
    assert stock["setupId"] == ballast["setupId"] == "long"
    assert stock["mu"] == ballast["mu"] == 0.7
    assert (
        stock["downforceCoefficientAreaM2"]
        == ballast["downforceCoefficientAreaM2"]
        == 0.0
    )
    assert stock["snapshots"][0]["state"] == ballast["snapshots"][0]["state"]
    assert stock["lapTimeS"] == pytest.approx(298.3823116219, abs=1e-6)
    assert ballast["lapTimeS"] == pytest.approx(298.5035136243, abs=1e-6)
