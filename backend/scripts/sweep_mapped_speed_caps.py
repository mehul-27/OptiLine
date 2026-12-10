"""Measure the centreline baseline at different caps on the mapped circuits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Any

from optiline.core.track.io import track_from_json
from optiline.core.track.schema import Track
from optiline.core.vehicle.config import VehicleConfig
from optiline.rl.benchmark import CentrelineController, benchmark_start, benchmark_vehicle
from optiline.rl.env import DrivingEnv

TRACKS = ("silverstone", "monaco", "spa")
CAPS_MPS = (12, 16, 20, 24, 28, 32)
DT_S = 0.1
MAX_STEPS = 9_000
FIRST_SEED = 230_000
BRAKE_THRESHOLD_MPS2 = 0.30
BELOW_CAP_RATIO = 0.95


def _evaluate(track: Track, vehicle: VehicleConfig, seeds: range) -> list[dict[str, Any]]:
    controller = CentrelineController(track, vehicle)
    env = DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
    trials = []
    for seed in seeds:
        observation, info = env.reset(
            seed=seed,
            options={"initial_state": benchmark_start(track, seed)},
        )
        brake_steps = 0
        below_cap_steps = 0
        for step in range(1, MAX_STEPS + 1):
            action = controller(observation, info)
            brake_steps += float(action[1]) * vehicle.max_braking_mps2 <= -BRAKE_THRESHOLD_MPS2
            below_cap_steps += info["state"].speed_mps < BELOW_CAP_RATIO * vehicle.max_speed_mps
            observation, _, terminated, truncated, info = env.step(action)
            if terminated or truncated:
                steps = step
                break
        else:
            raise RuntimeError("driving environment did not terminate at the episode limit")

        trials.append(
            {
                "seed": seed,
                "termination": info["termination"],
                "lap_time_s": info["lap_time_s"],
                "steps": steps,
                "brake_steps": brake_steps,
                "below_cap_steps": below_cap_steps,
            },
        )
    return trials


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tracks", choices=TRACKS, nargs="+", default=TRACKS)
    parser.add_argument("--caps", choices=CAPS_MPS, type=int, nargs="+", default=CAPS_MPS)
    parser.add_argument("--starts", choices=(4, 20), type=int, default=4)
    parser.add_argument("--output-dir", type=Path, default=Path("data/rl/mapped_speed_sweep"))
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = benchmark_vehicle().model_dump(mode="json")
    seeds = range(FIRST_SEED, FIRST_SEED + args.starts)
    for name in args.tracks:
        fixture = Path("tests/fixtures/track") / f"{name}_mapped.json"
        fixture_bytes = fixture.read_bytes()
        track = track_from_json(fixture_bytes.decode("utf-8"))
        for cap in args.caps:
            vehicle = VehicleConfig.model_validate(reference | {"max_speed_mps": cap})
            trials = _evaluate(track, vehicle, seeds)
            if fixture.read_bytes() != fixture_bytes:
                raise SystemExit(f"{name} fixture changed during evaluation")
            valid = [trial for trial in trials if trial["termination"] == "lap_complete"]
            report = {
                "schema_version": 1,
                "track": name,
                "track_id": track.track_id,
                "track_sha256": hashlib.sha256(fixture_bytes).hexdigest(),
                "vehicle": vehicle.model_dump(mode="json"),
                "dt_s": DT_S,
                "max_steps": MAX_STEPS,
                "minimum_brake_mps2": BRAKE_THRESHOLD_MPS2,
                "below_cap_ratio": BELOW_CAP_RATIO,
                "summary": {
                    "completed": len(valid),
                    "mean_lap_time_s": mean(trial["lap_time_s"] for trial in valid)
                    if valid
                    else None,
                    "mean_below_cap_fraction": (
                        mean(trial["below_cap_steps"] / trial["steps"] for trial in valid)
                        if valid
                        else None
                    ),
                    "mean_braking_fraction": (
                        mean(trial["brake_steps"] / trial["steps"] for trial in valid)
                        if valid
                        else None
                    ),
                },
                "trials": trials,
            }
            output_path = args.output_dir / f"{name}_{cap}mps_{args.starts}starts.json"
            temporary = output_path.with_suffix(".json.tmp")
            temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            temporary.replace(output_path)
            print(f"{name} at {cap} m/s: {len(valid)}/{args.starts} completed", flush=True)


if __name__ == "__main__":
    main()
