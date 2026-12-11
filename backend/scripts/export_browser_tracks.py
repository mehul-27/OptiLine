"""Export validated alternate tracks to the browser sandbox fixture format."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

from optiline.core.planning.path import build_baseline_path
from optiline.core.track.io import load_track
from optiline.core.track.validation import validate_track
from optiline.core.vehicle.dynamic_config import DynamicVehicleConfig
from optiline.core.vehicle.presets import (
    MAZDA_MX5_2024_SPORT,
    PORSCHE_911_GT3_RS,
    RED_BULL_RB19_2023,
    TOYOTA_GR86,
)
from optiline.rl.benchmark import benchmark_start, benchmark_vehicle
from scripts.export_browser_sandbox import (
    _DYNAMIC_CAR_VALUES,
    AIR_DENSITY_KG_M3,
    DOUBLE_TRACK_VALUES,
    DOWNFORCE_FRONT_BALANCE,
    DT_S,
    GRIP_CENTER_OF_GRAVITY_HEIGHT_M,
    GRIP_PLANNER_RESERVE,
    MAX_STEPS,
    PROJECT_ROOT,
    SEED,
    _dynamic_vehicle_json,
    _point_list,
    _state_dict,
    _vehicle_preset_json,
)

TRACK_ROOT = PROJECT_ROOT / "backend" / "tests" / "fixtures" / "track"
TRACK_FILES = (
    "circle_r50.json",
    "oval_100x60.json",
    "monaco_mapped.json",
)
OUTPUT_ROOT = PROJECT_ROOT / "frontend" / "public" / "sandbox"


def browser_fixture(track_path: Path) -> dict[str, Any]:
    track = load_track(track_path)
    validation = validate_track(track)
    if not validation.simulation_ready or validation.summary is None:
        raise ValueError(f"{track.track_id} is not simulation-ready")
    path = build_baseline_path(track, sample_count=720)
    if path.length_m <= 0:
        raise ValueError(f"{track.track_id} has an invalid baseline path")

    vehicle = benchmark_vehicle()
    dynamic_vehicle = DynamicVehicleConfig.model_validate(_DYNAMIC_CAR_VALUES)
    front_static_load_fraction = dynamic_vehicle.rear_axle_distance_m / dynamic_vehicle.wheelbase_m
    presets = (MAZDA_MX5_2024_SPORT, RED_BULL_RB19_2023, PORSCHE_911_GT3_RS, TOYOTA_GR86)
    vehicle_presets = {preset.car_id: _vehicle_preset_json(preset) for preset in presets}
    if track.track_id == "monaco-mapped":
        controller_defaults = {
            MAZDA_MX5_2024_SPORT.car_id: (0.32, 50.0, 1.4),
            RED_BULL_RB19_2023.car_id: (0.32, 43.0, 0.99),
        }
        for car_id, (grip_use, brake_preview_m, steering_preview_s) in controller_defaults.items():
            controller_preset = vehicle_presets[car_id]
            controller_preset["gripPlannerReserveFraction"] = grip_use
            controller_preset["speedPlannerLookaheadM"] = brake_preview_m
            controller_preset["steeringLookaheadTimeS"] = steering_preview_s
            controller_preset["estimatedAssumptions"]["trackSpecificControllerDefault"] = (
                "Track-specific driver starting settings selected from simulated laps. "
                "These change controller targets, not the vehicle physics."
            )
    rb19_preset = vehicle_presets[RED_BULL_RB19_2023.car_id]
    start_curvature = abs(path.samples[0].curvature_1_per_m)
    downforce_gain = (
        0.5
        * RED_BULL_RB19_2023.downforce_config.air_density_kg_m3
        * RED_BULL_RB19_2023.downforce_config.coefficient_area_m2
        / RED_BULL_RB19_2023.dynamic_vehicle.mass_kg
    )
    effective_grip = 0.92 * RED_BULL_RB19_2023.default_grip_mu
    denominator = start_curvature - GRIP_PLANNER_RESERVE * effective_grip * downforce_gain
    if denominator > 1e-9:
        safe_corner_speed = (
            GRIP_PLANNER_RESERVE
            * effective_grip
            * RED_BULL_RB19_2023.grip_config.gravity_mps2
            / denominator
        ) ** 0.5
        rb19_preset["rollingStartSpeedMps"] = round(
            min(float(rb19_preset["rollingStartSpeedMps"]), 0.9 * safe_corner_speed),
            2,
        )
    else:
        rb19_preset["rollingStartSpeedMps"] = min(
            float(rb19_preset["rollingStartSpeedMps"]),
            65.0,
        )
    return {
        "schemaVersion": 1,
        "trackId": track.track_id,
        "trackSha256": hashlib.sha256(track_path.read_bytes()).hexdigest(),
        "seed": SEED,
        "dtS": DT_S,
        "maxSteps": MAX_STEPS,
        "track": {
            "outer": _point_list(track.boundaries.outer.points),
            "inner": _point_list(track.boundaries.inner.points),
            "gate": {
                "line": _point_list(track.start_finish.line),
                "forward": [float(value) for value in track.start_finish.forward],
            },
        },
        "centerline": {
            "points": _point_list(validation.summary.centerline),
            "curvature": [float(value) for value in validation.summary.curvature],
        },
        "baselinePath": {
            "lengthM": float(path.length_m),
            "samples": [
                {
                    "x": float(sample.x_m),
                    "y": float(sample.y_m),
                    "s": float(sample.s_m),
                    "curvature": float(sample.curvature_1_per_m),
                }
                for sample in path.samples
            ],
        },
        "vehicle": {
            "wheelbaseM": float(vehicle.wheelbase_m),
            "maxSteeringAngleRad": float(vehicle.max_steering_angle_rad),
            "maxAccelerationMps2": float(vehicle.max_acceleration_mps2),
            "maxBrakingMps2": float(vehicle.max_braking_mps2),
        },
        "dynamicVehicle": _dynamic_vehicle_json(dynamic_vehicle),
        "gripConfig": {
            "schemaVersion": 1,
            "gravityMps2": 9.80665,
            "frontStaticLoadFraction": front_static_load_fraction,
            "centerOfGravityHeightM": GRIP_CENTER_OF_GRAVITY_HEIGHT_M,
        },
        "downforceConfig": {
            "schemaVersion": 1,
            "coefficientAreaM2": 0.0,
            "frontBalance": DOWNFORCE_FRONT_BALANCE,
            "airDensityKgM3": AIR_DENSITY_KG_M3,
        },
        "doubleTrackConfig": DOUBLE_TRACK_VALUES,
        "powertrainConfig": presets[0].powertrain_config,
        "vehiclePresets": vehicle_presets,
        "gripPlannerReserveFraction": GRIP_PLANNER_RESERVE,
        "initialState": _state_dict(benchmark_start(track, SEED)),
        "setups": {},
        "golden": {
            "method": (
                "Mapped track geometry and baseline path exported from a validated "
                "Python track fixture"
            ),
        },
    }


def export(output_root: Path = OUTPUT_ROOT) -> list[Path]:
    exported: list[Path] = []
    for filename in TRACK_FILES:
        track_path = TRACK_ROOT / filename
        fixture = browser_fixture(track_path)
        output_path = output_root / f"{fixture['trackId']}.json"
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(
            json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        exported.append(output_path)
        print(f"{fixture['trackId']}: {fixture['baselinePath']['lengthM']:.1f}m -> {output_path}")
    return exported


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUTPUT_ROOT)
    args = parser.parse_args()
    export(args.output_dir)


if __name__ == "__main__":
    main()
