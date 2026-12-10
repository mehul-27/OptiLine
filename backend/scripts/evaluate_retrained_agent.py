"""Compare the original and retrained PPO checkpoints against the M4.1 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO

from optiline.core.planning.path import build_baseline_path
from optiline.core.track.io import load_track
from optiline.core.track.validation import validate_track
from optiline.rl.benchmark import (
    BenchmarkTrial,
    CentrelineController,
    benchmark_vehicle,
    evaluate,
)
from optiline.rl.env import Float32Array

DT_S = 0.1
MAX_STEPS = 1_200
EVALUATION_SEEDS = tuple(range(12_000, 12_020))
TRACK_FILES = {
    "circle": Path("tests/fixtures/track/circle_r50.json"),
    "oval": Path("tests/fixtures/track/oval_100x60.json"),
    "ellipse": Path("tests/fixtures/track/ellipse_70x40.json"),
}
SCHEMA_VERSION = 1


def _policy_summary(trials: tuple[BenchmarkTrial, ...]) -> dict[str, Any]:
    valid_times = [trial.lap_time_s for trial in trials if trial.valid_lap]
    return {
        "trial_count": len(trials),
        "valid_lap_count": len(valid_times),
        "valid_lap_rate": len(valid_times) / len(trials),
        "termination_counts": {
            reason: sum(trial.termination == reason for trial in trials)
            for reason in ("lap_complete", "off_track", "time_limit")
        },
        "valid_lap_time_s": {
            "mean": mean(valid_times) if valid_times else None,
            "median": median(valid_times) if valid_times else None,
            "min": min(valid_times) if valid_times else None,
            "max": max(valid_times) if valid_times else None,
        },
        "mean_reward_sum": mean(trial.reward_sum for trial in trials),
    }


def _trial_record(trial: BenchmarkTrial) -> dict[str, Any]:
    return {**asdict(trial), "valid_lap": trial.valid_lap}


def _load_policy(path: Path, expected_sha256: str, label: str) -> PPO:
    actual_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if actual_sha256 != expected_sha256:
        raise SystemExit(
            f"{label} checkpoint hash does not match its evaluation manifest: "
            f"{actual_sha256} != {expected_sha256}",
        )
    return PPO.load(path, device="cpu")


def _lap_deltas(
    trials: dict[str, tuple[BenchmarkTrial, ...]],
    left: str,
    right: str,
) -> list[float | None]:
    return [
        left_trial.lap_time_s - right_trial.lap_time_s
        if left_trial.valid_lap and right_trial.valid_lap
        else None
        for left_trial, right_trial in zip(trials[left], trials[right], strict=True)
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--first-agent-dir",
        type=Path,
        default=Path("data/rl/first_agent"),
    )
    parser.add_argument(
        "--retrained-dir",
        type=Path,
        default=Path("data/rl/three_track_retraining"),
    )
    parser.add_argument("--track-dir", type=Path, default=Path("tests/fixtures/track"))
    parser.add_argument("--seeds", type=int, nargs="*", default=EVALUATION_SEEDS)
    args = parser.parse_args()
    if tuple(args.seeds) != EVALUATION_SEEDS:
        parser.error("the final comparison must use paired seeds 12000 through 12019")

    first_dir = args.first_agent_dir
    retrained_dir = args.retrained_dir
    first_evaluation_path = first_dir / "evaluation.json"
    first_manifest = json.loads(first_evaluation_path.read_text("utf-8"))
    retrained_manifest_path = retrained_dir / "training.json"
    if not retrained_manifest_path.is_file():
        raise SystemExit(f"retraining manifest not found: {retrained_manifest_path}")
    retrained_manifest = json.loads(retrained_manifest_path.read_text("utf-8"))
    if retrained_manifest.get("source_checkpoint_sha256") != first_manifest.get(
        "checkpoint_sha256",
    ):
        raise SystemExit("retrained policy source hash does not match the original checkpoint")

    vehicle = benchmark_vehicle()
    first_policy_path = first_dir / "policy.zip"
    retrained_policy_path = retrained_dir / "policy.zip"
    first_model = _load_policy(
        first_policy_path,
        first_manifest["checkpoint_sha256"],
        "original",
    )
    retrained_model = _load_policy(
        retrained_policy_path,
        retrained_manifest["checkpoint_sha256"],
        "retrained",
    )
    first_sha256 = hashlib.sha256(first_policy_path.read_bytes()).hexdigest()
    retrained_sha256 = hashlib.sha256(retrained_policy_path.read_bytes()).hexdigest()

    def first_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = first_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    def retrained_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = retrained_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    results: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "paired three-track checkpoint comparison",
        "conditions": {
            "seeds": list(EVALUATION_SEEDS),
            "paired": True,
            "dt_s": DT_S,
            "max_steps": MAX_STEPS,
            "vehicle": vehicle.model_dump(mode="json"),
        },
        "policies": {
            "original": {
                "path": str(first_policy_path),
                "sha256": first_sha256,
                "manifest_path": str(first_evaluation_path),
                "manifest_checkpoint_sha256": first_manifest["checkpoint_sha256"],
                "selected_checkpoint_steps": first_manifest.get("selected_checkpoint_steps"),
                "additional_training_steps": 0,
            },
            "retrained": {
                "path": str(retrained_policy_path),
                "sha256": retrained_sha256,
                "manifest_path": str(retrained_manifest_path),
                "manifest_checkpoint_sha256": retrained_manifest["checkpoint_sha256"],
                "source_checkpoint_sha256": retrained_manifest["source_checkpoint_sha256"],
                "additional_training_steps": retrained_manifest["additional_training_steps"],
                "selected_additional_steps": retrained_manifest["selected_additional_steps"],
            },
        },
        "runtime_versions": {
            "stable_baselines3": stable_baselines3.__version__,
            "torch": str(torch.__version__),
        },
        "tracks": {},
    }

    for name, relative_path in TRACK_FILES.items():
        track_path = args.track_dir / relative_path.name
        track_bytes = track_path.read_bytes()
        track = load_track(track_path)
        recorded_track = retrained_manifest.get("tracks", {}).get(name)
        track_sha256 = hashlib.sha256(track_bytes).hexdigest()
        if (
            recorded_track is None
            or recorded_track.get("track_id") != track.track_id
            or recorded_track.get("track_sha256") != track_sha256
        ):
            raise SystemExit(
                f"track {track_path} does not match the retraining manifest for {name}",
            )
        validation = validate_track(track)
        if not validation.simulation_ready:
            raise SystemExit(f"track {track_path} is not simulation-ready")
        path = build_baseline_path(track, sample_count=720)
        controller = CentrelineController(track, vehicle)
        policies = {
            "centreline_baseline": controller,
            "original_agent": first_policy,
            "retrained_agent": retrained_policy,
        }
        trials = {
            policy_name: evaluate(
                track,
                EVALUATION_SEEDS,
                policy,
                dt_s=DT_S,
                max_steps=MAX_STEPS,
            )
            for policy_name, policy in policies.items()
        }
        trial_records = {
            policy_name: [_trial_record(trial) for trial in policy_trials]
            for policy_name, policy_trials in trials.items()
        }
        results["tracks"][name] = {
            "path": str(track_path),
            "track_id": track.track_id,
            "track_sha256": track_sha256,
            "simulation_ready": validation.simulation_ready,
            "centreline_length_m": path.length_m,
            "centreline_planner_estimate_s": controller.planned_lap_time_s,
            "summary": {
                policy_name: _policy_summary(policy_trials)
                for policy_name, policy_trials in trials.items()
            },
            "paired_lap_time_delta_s": {
                "original_minus_baseline": _lap_deltas(
                    trials,
                    "original_agent",
                    "centreline_baseline",
                ),
                "retrained_minus_baseline": _lap_deltas(
                    trials,
                    "retrained_agent",
                    "centreline_baseline",
                ),
                "retrained_minus_original": _lap_deltas(
                    trials,
                    "retrained_agent",
                    "original_agent",
                ),
            },
            "trials": trial_records,
        }

        for policy_name, summary in results["tracks"][name]["summary"].items():
            average = summary["valid_lap_time_s"]["mean"]
            average_label = f"{average:.3f}s" if average is not None else "no valid laps"
            print(
                f"{name} {policy_name}: {summary['valid_lap_count']}/20 valid, "
                f"mean {average_label}, terminations={summary['termination_counts']}",
                flush=True,
            )

    output_path = retrained_dir / "evaluation.json"
    output_path.write_text(json.dumps(results, indent=2) + "\n", "utf-8")
    print(f"Saved paired comparison to {output_path}")


if __name__ == "__main__":
    main()
