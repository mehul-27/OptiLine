"""Export authoritative Silverstone simulation inputs and Python golden runs."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

from optiline.core.planning.path import build_baseline_path
from optiline.core.track.io import load_track
from optiline.core.track.validation import validate_track
from optiline.core.vehicle.config import VehicleConfig
from optiline.core.vehicle.road_load import (
    ROAD_LOAD_PRESET_SCHEMA_VERSION,
    ROAD_LOAD_PRESETS,
    ROAD_LOAD_PROVENANCE,
    RoadLoadConfig,
)
from optiline.rl.benchmark import CentrelineController, benchmark_start, benchmark_vehicle
from optiline.rl.env import DrivingEnv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
TRACK_PATH = PROJECT_ROOT / "backend" / "tests" / "fixtures" / "track" / "silverstone_mapped.json"
DT_S = 0.1
MAX_STEPS = 9_000
SEED = 230_000
SPEED_CAPS_MPS = (12.0, 20.0, 32.0)
SNAPSHOT_STEPS = (0, 1, 100, 1_000)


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


def export(output_path: Path) -> dict[str, Any]:
    track = load_track(TRACK_PATH)
    validation = validate_track(track)
    if not validation.simulation_ready or validation.summary is None:
        raise RuntimeError("Silverstone mapped track is not simulation-ready")
    if validation.summary.centerline.shape != (4096, 2):
        raise RuntimeError("validate_track default centerline count changed")
    path = build_baseline_path(track, sample_count=720)
    vehicle = benchmark_vehicle()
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
        road_load = ROAD_LOAD_PRESETS[setup_id]
        by_cap: dict[str, Any] = {}
        for cap_mps in caps:
            run = _golden_rollout(
                track,
                cap_mps,
                setup_id=setup_id,
                road_load=road_load,
            )
            by_cap[f"{cap_mps:g}"] = run
            print(
                f"{setup_id} {cap_mps:g} m/s: {run['lapTimeS']:.4f}s in {run['steps']} steps",
                flush=True,
            )
        road_load_golden[setup_id] = by_cap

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
        },
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(fixture, separators=(",", ":"), allow_nan=False) + "\n",
        encoding="utf-8",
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
