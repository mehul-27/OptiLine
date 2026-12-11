"""Export authoritative Silverstone simulation inputs and Python golden runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from optiline.core.planning.path import build_baseline_path
from optiline.core.simulation.dynamic import (
    axle_normal_loads,
    step_dynamic_bicycle,
    step_dynamic_bicycle_powertrain,
    tyre_utilization,
    wheel_normal_loads,
    wheel_tyre_utilization,
)
from optiline.core.track.io import load_track
from optiline.core.track.validation import validate_track
from optiline.core.vehicle.config import VehicleConfig
from optiline.core.vehicle.double_track import DoubleTrackConfig
from optiline.core.vehicle.downforce import DownforceConfig
from optiline.core.vehicle.dynamic_config import (
    DYNAMIC_VEHICLE_SCHEMA_VERSION,
    DynamicSimulationConfig,
    DynamicVehicleConfig,
)
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.powertrain import (
    PowertrainConfig,
    PowertrainState,
    advance_powertrain,
)
from optiline.core.vehicle.presets import (
    MAZDA_MX5_2024_SPORT,
    PORSCHE_911_GT3_RS,
    RED_BULL_RB19_2023,
    TOYOTA_GR86,
    NamedVehiclePreset,
    add_center_ballast,
)
from optiline.core.vehicle.road_load import (
    ROAD_LOAD_PRESET_SCHEMA_VERSION,
    ROAD_LOAD_PRESETS,
    ROAD_LOAD_PROVENANCE,
    RoadLoadConfig,
)
from optiline.core.vehicle.state import VehicleControl, VehicleState
from optiline.core.vehicle.tyre_grip import TyreGripConfig
from optiline.rl.benchmark import (
    CentrelineController,
    DynamicCentrelineController,
    benchmark_start,
    benchmark_vehicle,
)
from optiline.rl.env import DrivingEnv
from optiline.rl.episode import DrivingEpisode

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACK_PATH = PROJECT_ROOT / "backend" / "tests" / "fixtures" / "track" / "silverstone_mapped.json"
DT_S = 0.1
MAX_STEPS = 9_000
SEED = 230_000
SPEED_CAPS_MPS = (12.0, 20.0, 32.0)
SNAPSHOT_STEPS = (0, 1, 100, 1_000)
GRIP_MU_VALUES = (0.55, 1.0)
LOAD_TRANSFER_MU = 0.70
DOWNFORCE_AREAS_M2 = (0.0, 2.8)
GRIP_CENTER_OF_GRAVITY_HEIGHT_M = 0.45
DOWNFORCE_FRONT_BALANCE = 0.40
AIR_DENSITY_KG_M3 = 1.225
DOUBLE_TRACK_VALUES = {
    "schemaVersion": 1,
    "frontTrackWidthM": 1.6,
    "rearTrackWidthM": 1.55,
    "frontRollDistribution": 0.55,
}
POWERTRAIN_VALUES: dict[str, Any] = {
    "schemaVersion": 1,
    "wheelRadiusM": 0.31,
    "drivelineEfficiency": 0.90,
    "idleRpm": 1000.0,
    "shiftUpRpm": 6200.0,
    "shiftDownRpm": 3300.0,
    "gearRatios": [3.0, 1.9, 1.35, 1.05],
    "driveForceRearFraction": 0.5,
    "torqueCurve": [
        {"rpm": 1000.0, "torqueNm": 50.0},
        {"rpm": 2000.0, "torqueNm": 65.0},
        {"rpm": 3500.0, "torqueNm": 110.0},
        {"rpm": 5000.0, "torqueNm": 115.0},
        {"rpm": 6200.0, "torqueNm": 105.0},
        {"rpm": 7000.0, "torqueNm": 80.0},
    ],
    "finalDriveBySetup": {"short": 4.8, "long": 3.7},
}
GRIP_PLANNER_RESERVE = 0.40
_DYNAMIC_CAR_VALUES: dict[str, Any] = {
    "schema_version": DYNAMIC_VEHICLE_SCHEMA_VERSION,
    "name": "Illustrative combined-grip benchmark vehicle",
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


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _vehicle_for_cap(cap_mps: float) -> VehicleConfig:
    values = benchmark_vehicle().model_dump(mode="python")
    values["max_speed_mps"] = cap_mps
    return VehicleConfig.model_validate(values)


def _point_list(points: Any) -> list[list[float]]:
    return [[float(point[0]), float(point[1])] for point in points]


def _state_dict(state: Any) -> dict[str, float]:
    return {
        "x": float(state.x_m),
        "y": float(state.y_m),
        "heading": float(state.heading_rad),
        "speed": float(state.speed_mps),
    }


def _dynamic_state_dict(state: DynamicVehicleState) -> dict[str, float]:
    return {
        "x": float(state.x_m),
        "y": float(state.y_m),
        "heading": float(state.heading_rad),
        "speed": float(np.hypot(state.v_x_mps, state.v_y_mps)),
        "vX": float(state.v_x_mps),
        "vY": float(state.v_y_mps),
        "yawRate": float(state.yaw_rate_radps),
    }


def _powertrain_sample_dict(sample: Any | None) -> dict[str, Any] | None:
    if sample is None:
        return None
    return {
        "gear": sample.gear,
        "engineRpm": float(sample.engine_rpm),
        "engineTorqueNm": float(sample.engine_torque_nm),
        "throttle": float(sample.throttle),
        "availableAccelerationMps2": float(sample.available_acceleration_mps2),
        "deliveredAccelerationMps2": float(sample.delivered_acceleration_mps2),
        "shifted": sample.shifted,
    }


def _dynamic_vehicle_json(vehicle: DynamicVehicleConfig) -> dict[str, Any]:
    return {
        "schemaVersion": vehicle.schema_version,
        "name": vehicle.name,
        "modelType": vehicle.model_type,
        "massKg": vehicle.mass_kg,
        "yawInertiaKgM2": vehicle.yaw_inertia_kg_m2,
        "frontAxleDistanceM": vehicle.front_axle_distance_m,
        "rearAxleDistanceM": vehicle.rear_axle_distance_m,
        "frontCorneringStiffnessNPerRad": vehicle.front_cornering_stiffness_n_per_rad,
        "rearCorneringStiffnessNPerRad": vehicle.rear_cornering_stiffness_n_per_rad,
        "maxSteeringAngleRad": vehicle.max_steering_angle_rad,
        "maxAccelerationMps2": vehicle.max_acceleration_mps2,
        "maxBrakingMps2": vehicle.max_braking_mps2,
        "maxSpeedMps": vehicle.max_speed_mps,
        "lowSpeedTransitionStartMps": vehicle.low_speed_transition_start_mps,
        "lowSpeedTransitionEndMps": vehicle.low_speed_transition_end_mps,
    }


def _vehicle_preset_json(preset: NamedVehiclePreset) -> dict[str, Any]:
    return {
        "schemaVersion": preset.schema_version,
        "carId": preset.car_id,
        "name": preset.name,
        "year": preset.year,
        "trim": preset.trim,
        "sourceUrl": preset.source_url,
        "publishedSpecs": preset.published_specs,
        "estimatedAssumptions": preset.estimated_assumptions,
        "dynamicVehicle": _dynamic_vehicle_json(preset.dynamic_vehicle),
        "gripConfig": preset.grip_config.model_dump(mode="json", by_alias=True),
        "downforceConfig": preset.downforce_config.model_dump(mode="json", by_alias=True),
        "doubleTrackConfig": preset.double_track_config.model_dump(mode="json", by_alias=True),
        "powertrainConfig": preset.powertrain_config,
        "roadLoadConfig": preset.road_load_config.model_dump(mode="json", by_alias=True),
        "driveForceRearFraction": preset.drive_force_rear_fraction,
        "peakPowerKw": preset.peak_power_kw,
        "defaultGripMu": preset.default_grip_mu,
        "referenceTopSpeedMps": preset.reference_top_speed_mps,
        "referenceTopSpeedSourceUrl": preset.reference_top_speed_source_url,
        "gripPlannerReserveFraction": preset.grip_planner_reserve_fraction,
        "speedPlannerLookaheadM": preset.speed_planner_lookahead_m,
        "stockGearSetupId": preset.stock_gear_setup_id,
        "steeringLookaheadTimeS": preset.steering_lookahead_time_s,
        "rollingStartSpeedMps": preset.rolling_start_speed_mps,
    }


def _golden_rollout(
    track: Any,
    cap_mps: float,
    *,
    setup_id: str | None = None,
    road_load: RoadLoadConfig | None = None,
) -> dict[str, Any]:
    vehicle = _vehicle_for_cap(cap_mps)
    environment = DrivingEnv(
        track,
        vehicle,
        dt_s=DT_S,
        max_steps=MAX_STEPS,
        road_load=road_load,
    )
    observation, info = environment.reset(
        seed=SEED,
        options={"initial_state": benchmark_start(track, SEED)},
    )
    controller = CentrelineController(track, vehicle, road_load=road_load)
    snapshots: list[dict[str, Any]] = []
    requested = set(SNAPSHOT_STEPS)

    def add_snapshot(
        step: int,
        current_observation: np.ndarray,
        current_info: dict[str, Any],
        action: np.ndarray,
    ) -> None:
        snapshots.append(
            {
                "step": step,
                "elapsedS": float(current_info["elapsed_s"]),
                "state": _state_dict(current_info["state"]),
                "observation": [float(value) for value in current_observation],
                "progressM": float(current_info["progress_m"]),
                "crossing": current_info["crossing"],
                "termination": current_info["termination"],
                "action": [float(value) for value in action],
            },
        )

    add_snapshot(0, observation, info, np.zeros(2, dtype=np.float32))
    steps = 0
    captured_cap_throttle = False
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.asarray(controller(observation, info), dtype=np.float32)
        observation, _, terminated, truncated, info = environment.step(action)
        steps += 1
        speed_mps = float(info["state"].speed_mps)
        on_cap_with_throttle = (
            not captured_cap_throttle and speed_mps >= cap_mps - 1e-4 and float(action[1]) > 1e-3
        )
        if steps in requested or on_cap_with_throttle:
            add_snapshot(steps, observation, info, action)
        captured_cap_throttle = captured_cap_throttle or on_cap_with_throttle

    if not snapshots or snapshots[-1]["step"] != steps:
        add_snapshot(steps, observation, info, action)
    result = {
        "speedCapMps": cap_mps,
        "termination": info["termination"],
        "lapTimeS": (float(info["lap_time_s"]) if info["lap_time_s"] is not None else None),
        "progressM": float(info["progress_m"]),
        "steps": steps,
        "snapshots": snapshots,
    }
    if setup_id is not None:
        result["setupId"] = setup_id
    if result["termination"] != "lap_complete":
        raise RuntimeError(
            f"Silverstone baseline failed at {cap_mps:g} m/s: {result['termination']}"
        )
    return result


def _reference_lap_time(cap_mps: float, track_hash: str) -> float | None:
    if cap_mps == 12.0:
        path = PROJECT_ROOT / "backend" / "data" / "rl" / "mapped_circuits" / "evaluation.json"
        if not path.exists():
            return None
        report = json.loads(path.read_text(encoding="utf-8"))
        if report.get("status") != "complete":
            raise RuntimeError("mapped-circuit evaluation is not complete")
        conditions = report["conditions"]
        if (
            conditions.get("dt_s") != DT_S
            or conditions.get("max_steps") != MAX_STEPS
            or conditions.get("vehicle", {}).get("max_speed_mps") != cap_mps
            or SEED not in conditions.get("seeds", [])
        ):
            raise RuntimeError("12 m/s evaluation settings do not match the sandbox")
        record = report["tracks"]["silverstone"]
        if record.get("track_sha256") != track_hash:
            raise RuntimeError("Silverstone track hash differs from the 12 m/s report")
        trial = next(row for row in record["trials"]["centreline_baseline"] if row["seed"] == SEED)
        if trial["termination"] != "lap_complete":
            raise RuntimeError("12 m/s Silverstone reference did not complete")
        return float(trial["lap_time_s"])
    if cap_mps == 32.0:
        path = (
            PROJECT_ROOT / "backend" / "data" / "rl" / "mapped_speed_confirm" / "silverstone.json"
        )
        if path.exists():
            report = json.loads(path.read_text(encoding="utf-8"))
            if (
                report.get("track_sha256") != track_hash
                or report.get("dt_s") != DT_S
                or report.get("max_steps") != MAX_STEPS
                or report.get("vehicle", {}).get("max_speed_mps") != cap_mps
            ):
                raise RuntimeError("32 m/s confirmation settings/hash mismatch")
            trial = next(row for row in report["trials"] if row["seed"] == SEED)
            if trial["termination"] != "lap_complete":
                raise RuntimeError("32 m/s Silverstone reference did not complete")
            return float(trial["lap_time_s"])

        sweep_path = (
            PROJECT_ROOT
            / "backend"
            / "data"
            / "rl"
            / "mapped_speed_sweep"
            / "silverstone_32mps_20starts.json"
        )
        if sweep_path.exists():
            report = json.loads(sweep_path.read_text(encoding="utf-8"))
            if (
                report.get("track_sha256") != track_hash
                or report.get("dt_s") != DT_S
                or report.get("max_steps") != MAX_STEPS
                or report.get("vehicle", {}).get("max_speed_mps") != cap_mps
            ):
                raise RuntimeError("32 m/s sweep settings/hash mismatch")
            trial = next(row for row in report["trials"] if row["seed"] == SEED)
            if trial["termination"] != "lap_complete":
                raise RuntimeError("32 m/s Silverstone sweep reference did not complete")
            return float(trial["lap_time_s"])
        return None
    return None


def _dynamic_grip_rollout(
    track: Any,
    vehicle: DynamicVehicleConfig,
    tyre_grip: TyreGripConfig,
    road_load: RoadLoadConfig,
    downforce: DownforceConfig | None,
    double_track: DoubleTrackConfig | None = None,
    powertrain_config: PowertrainConfig | None = None,
    setup_id: str = "standard",
    car_id: str | None = None,
    ballast_kg: float | None = None,
    planner_reserve_fraction: float = GRIP_PLANNER_RESERVE,
    speed_planner_lookahead_m: float = 20.0,
    measure_lateral: bool = False,
    initial_speed_mps: float | None = None,
    steering_lookahead_time_s: float = 1.4,
) -> dict[str, Any]:
    sim = DynamicSimulationConfig(dt_s=DT_S, integration_method="rk4")
    kinematic_vehicle = VehicleConfig(
        schema_version=1,
        name=vehicle.name,
        model_type="kinematic_bicycle",
        wheelbase_m=vehicle.wheelbase_m,
        max_steering_angle_rad=vehicle.max_steering_angle_rad,
        max_acceleration_mps2=vehicle.max_acceleration_mps2,
        max_braking_mps2=vehicle.max_braking_mps2,
        max_speed_mps=vehicle.max_speed_mps,
    )
    geometry_episode = DrivingEpisode(
        track,
        kinematic_vehicle,
        dt_s=DT_S,
        max_steps=MAX_STEPS,
        road_load=road_load,
    )
    start = benchmark_start(track, SEED)
    if initial_speed_mps is not None:
        start = VehicleState(
            x_m=start.x_m,
            y_m=start.y_m,
            heading_rad=start.heading_rad,
            speed_mps=initial_speed_mps,
        )
    geometry_step = geometry_episode.reset(start)
    state = DynamicVehicleState(
        x_m=start.x_m,
        y_m=start.y_m,
        heading_rad=start.heading_rad,
        v_x_mps=start.speed_mps,
        v_y_mps=0.0,
        yaw_rate_radps=0.0,
    )
    controller = DynamicCentrelineController(
        track,
        vehicle,
        tyre_grip,
        road_load=road_load,
        reserve_fraction=planner_reserve_fraction,
        speed_lookahead_m=speed_planner_lookahead_m,
        downforce=downforce,
    )
    powertrain_state = PowertrainState() if powertrain_config is not None else None
    snapshots: list[dict[str, Any]] = []
    requested = set(SNAPSHOT_STEPS)
    initial_control = VehicleControl(0.0, 0.0)
    initial_powertrain_sample = (
        advance_powertrain(
            state,
            initial_control,
            vehicle,
            powertrain_state,
            powertrain_config,
        )[1]
        if powertrain_state is not None and powertrain_config is not None
        else None
    )
    initial_wheel_loads = (
        wheel_normal_loads(
            state,
            initial_control,
            vehicle,
            tyre_grip,
            downforce,
            double_track,
            powertrain_config,
        )
        if double_track is not None
        else None
    )
    initial_axle_loads = (
        (sum(initial_wheel_loads[:2]), sum(initial_wheel_loads[2:]))
        if initial_wheel_loads is not None
        else axle_normal_loads(state, initial_control, vehicle, tyre_grip, downforce)
    )
    snapshots.append(
        {
            "step": 0,
            "elapsedS": 0.0,
            "state": _dynamic_state_dict(state),
            "progressM": 0.0,
            "crossing": None,
            "termination": None,
            "action": [0.0, 0.0],
            "normalizedAction": [0.0, 0.0],
            "tyreUtilization": 0.0,
            "frontNormalLoadN": float(initial_axle_loads[0]),
            "rearNormalLoadN": float(initial_axle_loads[1]),
            "downforceN": float(downforce.total_downforce_n(state.v_x_mps) if downforce else 0.0),
            "longitudinalLoadTransferN": 0.0,
            "wheelNormalLoadsN": (
                [float(value) for value in initial_wheel_loads]
                if initial_wheel_loads is not None
                else None
            ),
            "wheelUtilization": (
                [
                    float(value)
                    for value in wheel_tyre_utilization(
                        state,
                        VehicleControl(0.0, 0.0),
                        vehicle,
                        tyre_grip,
                        downforce,
                        double_track,
                        powertrain_config,
                    )
                ]
                if double_track is not None
                else None
            ),
            "powertrain": _powertrain_sample_dict(initial_powertrain_sample),
        },
    )
    peak_utilization = 0.0
    peak_downforce_n = 0.0
    peak_transfer_n = 0.0
    first_braking_limit_step: int | None = None
    time_to_80_kph_s: float | None = None
    peak_speed_mps = state.v_x_mps
    lateral_accelerations_mps2: list[float] = []
    shift_events: list[dict[str, Any]] = []
    action = VehicleControl(0.0, 0.0)
    terminated = False
    steps = 0
    while not terminated and steps < MAX_STEPS:
        lookahead = max(6.0, steering_lookahead_time_s * state.v_x_mps)
        target_point = geometry_episode.centerline_point_ahead(lookahead)
        action = controller(state, geometry_episode.projected_arc_m, target_point)
        state_before = state
        if powertrain_config is not None and powertrain_state is not None:
            state, powertrain_state, powertrain_sample = step_dynamic_bicycle_powertrain(
                state,
                action,
                vehicle,
                sim,
                powertrain_state,
                powertrain_config,
                tyre_grip=tyre_grip,
                downforce=downforce,
                double_track=double_track,
                road_load=road_load,
            )
            applied_action = VehicleControl(
                action.steering_angle_rad,
                powertrain_sample.delivered_acceleration_mps2,
            )
        else:
            powertrain_sample = None
            applied_action = action
            state = step_dynamic_bicycle(
                state,
                applied_action,
                vehicle,
                sim,
                tyre_grip=tyre_grip,
                downforce=downforce,
                double_track=double_track,
                road_load=road_load,
            )
        if double_track is None:
            front_util, rear_util = tyre_utilization(
                state_before,
                applied_action,
                vehicle,
                tyre_grip,
                downforce,
            )
            wheel_utils = None
            interval_utilization = max(front_util, rear_util)
            wheel_loads = None
        else:
            wheel_utils = wheel_tyre_utilization(
                state_before,
                applied_action,
                vehicle,
                tyre_grip,
                downforce,
                double_track,
                powertrain_config,
            )
            interval_utilization = max(wheel_utils)
            wheel_loads = wheel_normal_loads(
                state_before,
                applied_action,
                vehicle,
                tyre_grip,
                downforce,
                double_track,
                powertrain_config,
            )
        peak_utilization = max(peak_utilization, interval_utilization)
        if double_track is None:
            front_load, rear_load = axle_normal_loads(
                state_before,
                applied_action,
                vehicle,
                tyre_grip,
                downforce,
            )
        else:
            assert wheel_loads is not None
            front_load, rear_load = sum(wheel_loads[:2]), sum(wheel_loads[2:])
        current_downforce_n = (
            downforce.total_downforce_n(state_before.v_x_mps) if downforce else 0.0
        )
        front_base_load = (
            vehicle.mass_kg * tyre_grip.gravity_mps2 * tyre_grip.front_static_load_fraction
            + current_downforce_n * downforce.front_balance
            if downforce is not None
            else vehicle.mass_kg * tyre_grip.gravity_mps2 * tyre_grip.front_static_load_fraction
        )
        longitudinal_transfer_n = front_base_load - front_load
        peak_downforce_n = max(peak_downforce_n, current_downforce_n)
        peak_transfer_n = max(peak_transfer_n, abs(longitudinal_transfer_n))
        geometry_step = geometry_episode.advance_state(
            VehicleState(
                x_m=state.x_m,
                y_m=state.y_m,
                heading_rad=state.heading_rad,
                speed_mps=state.v_x_mps,
            ),
        )
        steps += 1
        peak_speed_mps = max(peak_speed_mps, state.v_x_mps)
        if measure_lateral:
            lateral_accelerations_mps2.append(
                abs(
                    (state.v_y_mps - state_before.v_y_mps) / DT_S
                    + state.v_x_mps * state.yaw_rate_radps
                    + vehicle.rear_axle_distance_m
                    * (state.yaw_rate_radps - state_before.yaw_rate_radps)
                    / DT_S,
                )
            )
        target_80_kph_mps = 80.0 / 3.6
        if time_to_80_kph_s is None and state_before.v_x_mps < target_80_kph_mps <= state.v_x_mps:
            fraction = (target_80_kph_mps - state_before.v_x_mps) / (
                state.v_x_mps - state_before.v_x_mps
            )
            time_to_80_kph_s = (steps - 1 + fraction) * DT_S
        if powertrain_sample is not None and powertrain_sample.shifted:
            shift_events.append(
                {
                    "step": steps,
                    "elapsedS": float(geometry_step.elapsed_s),
                    "gear": powertrain_sample.gear,
                    "engineRpm": float(powertrain_sample.engine_rpm),
                },
            )
        normalized_longitudinal = (
            action.longitudinal_acceleration_mps2 / vehicle.max_acceleration_mps2
            if action.longitudinal_acceleration_mps2 >= 0.0
            else action.longitudinal_acceleration_mps2 / vehicle.max_braking_mps2
        )
        braking_at_limit = (
            first_braking_limit_step is None
            and applied_action.longitudinal_acceleration_mps2 <= -0.3
            and interval_utilization >= 0.95
        )
        if steps in requested or braking_at_limit or geometry_step.termination is not None:
            snapshots.append(
                {
                    "step": steps,
                    "elapsedS": float(geometry_step.elapsed_s),
                    "state": _dynamic_state_dict(state),
                    "progressM": float(geometry_step.progress_m),
                    "crossing": geometry_step.crossing,
                    "termination": geometry_step.termination,
                    "action": [
                        float(action.steering_angle_rad),
                        float(action.longitudinal_acceleration_mps2),
                    ],
                    "normalizedAction": [
                        float(action.steering_angle_rad / vehicle.max_steering_angle_rad),
                        float(normalized_longitudinal),
                    ],
                    "tyreUtilization": float(interval_utilization),
                    "frontNormalLoadN": float(front_load),
                    "rearNormalLoadN": float(rear_load),
                    "downforceN": float(current_downforce_n),
                    "longitudinalLoadTransferN": float(longitudinal_transfer_n),
                    "wheelNormalLoadsN": (
                        [float(value) for value in wheel_loads] if wheel_loads is not None else None
                    ),
                    "wheelUtilization": (
                        [float(value) for value in wheel_utils] if wheel_utils is not None else None
                    ),
                    "powertrain": _powertrain_sample_dict(powertrain_sample),
                },
            )
        if braking_at_limit:
            first_braking_limit_step = steps
        terminated = geometry_step.termination is not None

    result = {
        "setupId": setup_id,
        "mu": tyre_grip.mu,
        "downforceCoefficientAreaM2": downforce.coefficient_area_m2 if downforce else None,
        "doubleTrack": double_track is not None,
        "timeTo80KphS": time_to_80_kph_s,
        "peakSpeedMps": peak_speed_mps,
        **(
            {
                "peakOneSecondCgLateralAccelMps2": (
                    max(
                        sum(lateral_accelerations_mps2[index : index + 10]) / 10
                        for index in range(len(lateral_accelerations_mps2) - 9)
                    )
                    if len(lateral_accelerations_mps2) >= 10
                    else 0.0
                ),
            }
            if measure_lateral
            else {}
        ),
        "gearShifts": shift_events,
        "gearShiftCount": len(shift_events),
        "termination": geometry_step.termination or "time_limit",
        "lapTimeS": (
            float(geometry_step.lap_time_s) if geometry_step.lap_time_s is not None else None
        ),
        "progressM": float(geometry_step.progress_m),
        "steps": steps,
        "peakTyreUtilization": peak_utilization,
        "peakDownforceN": peak_downforce_n,
        "peakAbsLoadTransferN": peak_transfer_n,
        "firstBrakingLimitStep": first_braking_limit_step,
        "plannerReserveFraction": planner_reserve_fraction,
        "plannerLapTimeS": controller.profile.lap_time_s,
        "snapshots": snapshots,
    }
    if car_id is not None:
        result["carId"] = car_id
    if ballast_kg is not None:
        result["ballastKg"] = ballast_kg
    return result


def _straight_line_top_speed(
    vehicle: DynamicVehicleConfig,
    road_load: RoadLoadConfig,
    tyre_grip: TyreGripConfig,
    downforce: DownforceConfig,
    double_track: DoubleTrackConfig,
    powertrain: PowertrainConfig,
) -> float:
    """Simulate full-throttle straight acceleration until road load balances drive."""
    sim = DynamicSimulationConfig(dt_s=DT_S, integration_method="rk4")
    state = DynamicVehicleState(
        x_m=0.0,
        y_m=0.0,
        heading_rad=0.0,
        v_x_mps=1.0,
        v_y_mps=0.0,
        yaw_rate_radps=0.0,
    )
    gearbox = PowertrainState()
    for _ in range(round(180 / DT_S)):
        state, gearbox, _sample = step_dynamic_bicycle_powertrain(
            state,
            VehicleControl(0.0, vehicle.max_acceleration_mps2),
            vehicle,
            sim,
            gearbox,
            powertrain,
            tyre_grip=tyre_grip,
            downforce=downforce,
            double_track=double_track,
            road_load=road_load,
        )
    if state.v_x_mps >= vehicle.max_speed_mps - 0.01:
        raise RuntimeError("straight-line simulation reached the numerical speed guard")
    return state.v_x_mps


def export(output_path: Path) -> dict[str, Any]:
    track = load_track(TRACK_PATH)
    validation = validate_track(track)
    if not validation.simulation_ready or validation.summary is None:
        raise RuntimeError("Silverstone mapped track is not simulation-ready")
    if validation.summary.centerline.shape != (4096, 2):
        raise RuntimeError("validate_track default centerline count changed")
    path = build_baseline_path(track, sample_count=720)
    vehicle = benchmark_vehicle()
    dynamic_vehicle = DynamicVehicleConfig.model_validate(_DYNAMIC_CAR_VALUES)
    front_static_load_fraction = dynamic_vehicle.rear_axle_distance_m / dynamic_vehicle.wheelbase_m
    grip_config_values = {
        "schemaVersion": 1,
        "gravityMps2": 9.80665,
        "frontStaticLoadFraction": front_static_load_fraction,
        "centerOfGravityHeightM": GRIP_CENTER_OF_GRAVITY_HEIGHT_M,
    }
    downforce_config_values = {
        "schemaVersion": 1,
        "coefficientAreaM2": 0.0,
        "frontBalance": DOWNFORCE_FRONT_BALANCE,
        "airDensityKgM3": AIR_DENSITY_KG_M3,
    }
    road_load = ROAD_LOAD_PRESETS["standard"]
    track_hash = _sha256(TRACK_PATH)
    golden: dict[str, Any] = {}
    for cap_mps in SPEED_CAPS_MPS:
        run = _golden_rollout(track, cap_mps)
        reference = _reference_lap_time(cap_mps, track_hash)
        if reference is not None and abs(run["lapTimeS"] - reference) > 1e-4:
            raise RuntimeError(f"{cap_mps:g} m/s golden disagrees with prior benchmark")
        golden[f"{cap_mps:g}"] = run
        print(f"{cap_mps:g} m/s: {run['lapTimeS']:.4f}s in {run['steps']} steps", flush=True)

    road_load_golden: dict[str, dict[str, Any]] = {}
    for setup_id, caps in (("standard", SPEED_CAPS_MPS), ("low_drag", (32.0,))):
        road_load_setup = ROAD_LOAD_PRESETS[setup_id]
        by_cap: dict[str, Any] = {}
        for cap_mps in caps:
            run = _golden_rollout(
                track,
                cap_mps,
                setup_id=setup_id,
                road_load=road_load_setup,
            )
            by_cap[f"{cap_mps:g}"] = run
            print(
                f"{setup_id} {cap_mps:g} m/s: {run['lapTimeS']:.4f}s in {run['steps']} steps",
                flush=True,
            )
        road_load_golden[setup_id] = by_cap

    dynamic_grip_golden: dict[str, Any] = {}
    for mu in GRIP_MU_VALUES:
        legacy_grip = TyreGripConfig.model_validate(
            {**grip_config_values, "centerOfGravityHeightM": 0.0, "mu": mu},
        )
        run = _dynamic_grip_rollout(track, dynamic_vehicle, legacy_grip, road_load, None)
        dynamic_grip_golden[f"{mu:g}"] = run
        print(
            f"legacy grip mu={mu:g}: {run['termination']} after {run['steps']} steps, "
            f"progress {run['progressM']:.1f}m, peak utilization "
            f"{run['peakTyreUtilization']:.3f}",
            flush=True,
        )

    dynamic_grip_setup_golden: dict[str, Any] = {}
    for area_m2 in DOWNFORCE_AREAS_M2:
        grip = TyreGripConfig.model_validate({**grip_config_values, "mu": LOAD_TRANSFER_MU})
        downforce = DownforceConfig.model_validate(
            {**downforce_config_values, "coefficientAreaM2": area_m2},
        )
        run = _dynamic_grip_rollout(track, dynamic_vehicle, grip, road_load, downforce)
        key = f"area_{area_m2:g}"
        dynamic_grip_setup_golden[key] = run
        print(
            f"transfer/aero mu={LOAD_TRANSFER_MU:g} area={area_m2:g}m2: "
            f"{run['termination']} after {run['steps']} steps, progress "
            f"{run['progressM']:.1f}m, peak utilization {run['peakTyreUtilization']:.3f}, "
            f"max downforce {run['peakDownforceN']:.1f}N",
            flush=True,
        )

    double_track = DoubleTrackConfig.model_validate(DOUBLE_TRACK_VALUES)
    double_track_grip_golden: dict[str, Any] = {}
    for area_m2 in DOWNFORCE_AREAS_M2:
        grip = TyreGripConfig.model_validate({**grip_config_values, "mu": LOAD_TRANSFER_MU})
        downforce = DownforceConfig.model_validate(
            {**downforce_config_values, "coefficientAreaM2": area_m2},
        )
        run = _dynamic_grip_rollout(
            track,
            dynamic_vehicle,
            grip,
            road_load,
            downforce,
            double_track,
        )
        key = f"area_{area_m2:g}"
        double_track_grip_golden[key] = run
        print(
            f"four-wheel mu={LOAD_TRANSFER_MU:g} area={area_m2:g}m2: "
            f"{run['termination']} after {run['steps']} steps, progress "
            f"{run['progressM']:.1f}m, peak utilization {run['peakTyreUtilization']:.3f}",
            flush=True,
        )

    powertrain_golden: dict[str, Any] = {}
    high_downforce = DownforceConfig.model_validate(
        {**downforce_config_values, "coefficientAreaM2": 2.8},
    )
    powertrain_grip = TyreGripConfig.model_validate(
        {**grip_config_values, "mu": LOAD_TRANSFER_MU},
    )
    powertrain_base = {
        key: value for key, value in POWERTRAIN_VALUES.items() if key != "finalDriveBySetup"
    }
    for setup_id, final_drive in POWERTRAIN_VALUES["finalDriveBySetup"].items():
        powertrain = PowertrainConfig.model_validate(
            {**powertrain_base, "finalDriveRatio": final_drive},
        )
        run = _dynamic_grip_rollout(
            track,
            dynamic_vehicle,
            powertrain_grip,
            road_load,
            high_downforce,
            double_track,
            powertrain_config=powertrain,
            setup_id=setup_id,
        )
        if (
            run["termination"] != "lap_complete"
            or run["timeTo80KphS"] is None
            or run["gearShiftCount"] < 1
        ):
            raise RuntimeError(f"powertrain {setup_id} benchmark did not complete as expected")
        powertrain_golden[setup_id] = run
        print(
            f"powertrain {setup_id}: {run['termination']} in {run['lapTimeS']:.3f}s, "
            f"t80={run['timeTo80KphS']:.3f}s, shifts={run['gearShiftCount']}",
            flush=True,
        )

    mazda = MAZDA_MX5_2024_SPORT
    mazda_powertrain = mazda.powertrain_for_setup(mazda.stock_gear_setup_id)
    legacy_mazda_vehicle = mazda.dynamic_vehicle.model_copy(
        update={"max_speed_mps": 32.0, "max_braking_mps2": 6.0},
    )
    legacy_mazda_grip = mazda.grip_config.model_copy(
        update={"mu": 0.70, "load_sensitivity_exponent": 0.0},
    )
    legacy_mazda_road_load = mazda.road_load_config.model_copy(
        update={"drag_coefficient": 0.34, "frontal_area_m2": 1.82},
    )
    mazda_legacy_runs: dict[str, Any] = {}
    mazda_performance_runs: dict[str, Any] = {}
    for ballast_kg, run_id in ((0.0, "stock"), (75.0, "ballast_75kg")):
        old_vehicle = add_center_ballast(legacy_mazda_vehicle, ballast_kg)
        legacy_run = _dynamic_grip_rollout(
            track,
            old_vehicle,
            legacy_mazda_grip,
            legacy_mazda_road_load,
            mazda.downforce_config,
            mazda.double_track_config,
            powertrain_config=mazda_powertrain,
            setup_id=mazda.stock_gear_setup_id,
            car_id=mazda.car_id,
            ballast_kg=ballast_kg,
            planner_reserve_fraction=0.35,
        )
        if legacy_run["termination"] != "lap_complete":
            raise RuntimeError(
                f"Mazda 32 m/s benchmark {run_id} ended as {legacy_run['termination']}"
            )
        mazda_legacy_runs[run_id] = legacy_run
        performance_vehicle = add_center_ballast(mazda.dynamic_vehicle, ballast_kg)
        performance_run = _dynamic_grip_rollout(
            track,
            performance_vehicle,
            mazda.grip_config,
            mazda.road_load_config,
            mazda.downforce_config,
            mazda.double_track_config,
            powertrain_config=mazda_powertrain,
            setup_id=mazda.stock_gear_setup_id,
            car_id=mazda.car_id,
            ballast_kg=ballast_kg,
            planner_reserve_fraction=mazda.grip_planner_reserve_fraction,
            speed_planner_lookahead_m=mazda.speed_planner_lookahead_m,
            measure_lateral=True,
        )
        if performance_run["termination"] != "lap_complete":
            raise RuntimeError(
                f"Mazda full-performance {run_id} ended as "
                f"{performance_run['termination']} at {performance_run['progressM']:.1f}m"
            )
        performance_run["straightLineTopSpeedMps"] = _straight_line_top_speed(
            performance_vehicle,
            mazda.road_load_config.model_copy(
                update={"mass_kg": performance_vehicle.mass_kg},
            ),
            mazda.grip_config,
            mazda.downforce_config,
            mazda.double_track_config,
            mazda_powertrain,
        )
        mazda_performance_runs[run_id] = performance_run
        print(
            f"Mazda performance {run_id}: {performance_run['termination']} "
            f"in {performance_run['lapTimeS']:.3f}s, "
            f"peak={performance_run['peakSpeedMps'] * 3.6:.1f}km/h, "
            f"straight={performance_run['straightLineTopSpeedMps'] * 3.6:.1f}km/h, "
            f"t80={performance_run['timeTo80KphS']:.3f}s, "
            f"shifts={performance_run['gearShiftCount']}",
            flush=True,
        )
    if (
        mazda_performance_runs["stock"]["snapshots"][0]["state"]
        != mazda_performance_runs["ballast_75kg"]["snapshots"][0]["state"]
    ):
        raise RuntimeError("Mazda ballast runs must share an identical initial state")
    if any(run["termination"] != "lap_complete" for run in mazda_performance_runs.values()):
        raise RuntimeError("Mazda stock and ballast performance laps must both complete")
    if any(
        abs(run["straightLineTopSpeedMps"] - mazda.reference_top_speed_mps) > 1.0
        for run in mazda_performance_runs.values()
    ):
        raise RuntimeError("Mazda straight-line speed is outside the reference tolerance")

    rb19 = RED_BULL_RB19_2023
    rb19_powertrain = rb19.powertrain_for_setup(rb19.stock_gear_setup_id)
    rb19_run = _dynamic_grip_rollout(
        track,
        rb19.dynamic_vehicle,
        rb19.grip_config,
        rb19.road_load_config,
        rb19.downforce_config,
        rb19.double_track_config,
        powertrain_config=rb19_powertrain,
        setup_id=rb19.stock_gear_setup_id,
        car_id=rb19.car_id,
        planner_reserve_fraction=rb19.grip_planner_reserve_fraction,
        speed_planner_lookahead_m=rb19.speed_planner_lookahead_m,
        measure_lateral=True,
        initial_speed_mps=rb19.rolling_start_speed_mps,
        steering_lookahead_time_s=rb19.steering_lookahead_time_s,
    )
    if rb19_run["termination"] != "lap_complete":
        raise RuntimeError(
            f"RB19 Silverstone lap ended as {rb19_run['termination']} "
            f"at {rb19_run['progressM']:.1f}m"
        )
    rb19_run["straightLineTopSpeedMps"] = _straight_line_top_speed(
        rb19.dynamic_vehicle,
        rb19.road_load_config,
        rb19.grip_config,
        rb19.downforce_config,
        rb19.double_track_config,
        rb19_powertrain,
    )
    print(
        f"RB19 estimated lap: {rb19_run['lapTimeS']:.3f}s, "
        f"peak={rb19_run['peakSpeedMps'] * 3.6:.1f}km/h, "
        f"modeled straight={rb19_run['straightLineTopSpeedMps'] * 3.6:.1f}km/h",
        flush=True,
    )

    fixture = {
        "schemaVersion": 1,
        "trackId": track.track_id,
        "trackSha256": track_hash,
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
        "gripConfig": grip_config_values,
        "downforceConfig": downforce_config_values,
        "doubleTrackConfig": DOUBLE_TRACK_VALUES,
        "powertrainConfig": POWERTRAIN_VALUES,
        "vehiclePresets": {
            mazda.car_id: _vehicle_preset_json(mazda),
            rb19.car_id: _vehicle_preset_json(rb19),
            PORSCHE_911_GT3_RS.car_id: _vehicle_preset_json(PORSCHE_911_GT3_RS),
            TOYOTA_GR86.car_id: _vehicle_preset_json(TOYOTA_GR86),
        },
        "gripPlannerReserveFraction": GRIP_PLANNER_RESERVE,
        "initialState": _state_dict(benchmark_start(track, SEED)),
        "setups": {
            name: config.model_dump(mode="json", by_alias=True)
            for name, config in ROAD_LOAD_PRESETS.items()
        },
        "roadLoadProvenance": {
            "schemaVersion": ROAD_LOAD_PRESET_SCHEMA_VERSION,
            **ROAD_LOAD_PROVENANCE,
        },
        "golden": {
            "method": "M4.1 centreline controller + DrivingEnv",
            "legacyZeroLoad": True,
            "baselineByCap": golden,
            "roadLoadBySetup": road_load_golden,
            "dynamicGripByMu": dynamic_grip_golden,
            "dynamicGripBySetup": dynamic_grip_setup_golden,
            "doubleTrackBySetup": double_track_grip_golden,
            "powertrainBySetup": powertrain_golden,
            "mazdaByBallast": mazda_legacy_runs,
            "mazdaPerformanceByBallast": mazda_performance_runs,
            "rb19Performance": rb19_run,
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    print(f"Saved {output_path} ({output_path.stat().st_size} bytes)", flush=True)
    return fixture


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=PROJECT_ROOT / "frontend" / "public" / "sandbox" / "silverstone.json",
    )
    args = parser.parse_args()
    export(args.output)


if __name__ == "__main__":
    main()
