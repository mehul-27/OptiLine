"""Compare four-track fine-tuning with prior policies and the M4.1 baseline."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean, median
from typing import Any

import numpy as np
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
EVALUATION_SEEDS = tuple(range(14_000, 14_020))
TRACK_FILES = {
    "circle": "circle_r50.json",
    "oval": "oval_100x60.json",
    "ellipse": "ellipse_70x40.json",
    "clover": "clover_r61.json",
}
SCHEMA_VERSION = 1


def _summary(trials: tuple[BenchmarkTrial, ...]) -> dict[str, Any]:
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
            "values": valid_times,
        },
        "mean_reward_sum": mean(trial.reward_sum for trial in trials),
    }


def _trial_record(trial: BenchmarkTrial) -> dict[str, Any]:
    return {**asdict(trial), "valid_lap": trial.valid_lap}


def _paired_delta(
    left: tuple[BenchmarkTrial, ...],
    right: tuple[BenchmarkTrial, ...],
) -> list[float | None]:
    return [
        left_trial.lap_time_s - right_trial.lap_time_s
        if left_trial.valid_lap and right_trial.valid_lap
        else None
        for left_trial, right_trial in zip(left, right, strict=True)
    ]


def _load_verified_policy(path: Path, manifest: dict[str, Any], label: str) -> PPO:
    checkpoint_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if checkpoint_sha256 != manifest.get("checkpoint_sha256"):
        raise SystemExit(f"{label} checkpoint hash does not match its training manifest")
    return PPO.load(path, device="cpu")


def _check_track_manifest(
    name: str,
    track_id: str,
    track_sha256: str,
    manifests: tuple[dict[str, Any], ...],
) -> None:
    four_track_record = manifests[-1].get("tracks", {}).get(name)
    if (
        not isinstance(four_track_record, dict)
        or four_track_record.get("track_id") != track_id
        or four_track_record.get("track_sha256") != track_sha256
    ):
        raise SystemExit(f"{name} fixture does not match the four-track training manifest")

    for manifest in manifests[:-1]:
        for record in manifest.get("tracks", {}).values():
            if not isinstance(record, dict):
                continue
            if record.get("track_id") == track_id and record.get("track_sha256") != track_sha256:
                raise SystemExit(f"{name} fixture differs from an earlier training manifest")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=Path("tests/fixtures/track"))
    parser.add_argument("--first-agent-dir", type=Path, default=Path("data/rl/first_agent"))
    parser.add_argument(
        "--three-track-dir",
        type=Path,
        default=Path("data/rl/three_track_retraining"),
    )
    parser.add_argument(
        "--four-track-dir",
        type=Path,
        default=Path("data/rl/four_track_retraining"),
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=EVALUATION_SEEDS)
    args = parser.parse_args()
    if tuple(args.seeds) != EVALUATION_SEEDS:
        parser.error("the comparison must use paired seeds 14000 through 14019")

    first_manifest_path = args.first_agent_dir / "evaluation.json"
    three_manifest_path = args.three_track_dir / "training.json"
    four_manifest_path = args.four_track_dir / "training.json"
    manifest_paths = (first_manifest_path, three_manifest_path, four_manifest_path)
    manifest_bytes = tuple(path.read_bytes() for path in manifest_paths)
    first_manifest, three_manifest, four_manifest = tuple(
        json.loads(contents) for contents in manifest_bytes
    )

    original_policy_path = args.first_agent_dir / "policy.zip"
    three_track_policy_path = args.three_track_dir / "policy.zip"
    four_track_policy_path = args.four_track_dir / "policy.zip"
    original_policy_sha256 = hashlib.sha256(original_policy_path.read_bytes()).hexdigest()
    three_track_policy_sha256 = hashlib.sha256(three_track_policy_path.read_bytes()).hexdigest()
    four_track_policy_sha256 = hashlib.sha256(four_track_policy_path.read_bytes()).hexdigest()
    if original_policy_sha256 != first_manifest.get("checkpoint_sha256"):
        raise SystemExit("original checkpoint hash does not match its evaluation manifest")
    if three_track_policy_sha256 != three_manifest.get("checkpoint_sha256"):
        raise SystemExit("three-track checkpoint hash does not match its training manifest")
    if four_track_policy_sha256 != four_manifest.get("checkpoint_sha256"):
        raise SystemExit("four-track checkpoint hash does not match its training manifest")
    if three_manifest.get("source_checkpoint_sha256") != original_policy_sha256:
        raise SystemExit("three-track manifest does not source the original checkpoint")
    if four_manifest.get("source_checkpoint_sha256") != three_track_policy_sha256:
        raise SystemExit("four-track manifest does not source the three-track checkpoint")

    manifests = (first_manifest, three_manifest, four_manifest)
    original_model = _load_verified_policy(original_policy_path, first_manifest, "original")
    three_track_model = _load_verified_policy(
        three_track_policy_path,
        three_manifest,
        "three-track",
    )
    four_track_model = _load_verified_policy(
        four_track_policy_path,
        four_manifest,
        "four-track",
    )

    def original_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = original_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    def three_track_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = three_track_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    def four_track_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = four_track_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    vehicle = benchmark_vehicle()
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "paired four-track checkpoint comparison",
        "conditions": {
            "paired": True,
            "seeds": list(EVALUATION_SEEDS),
            "dt_s": DT_S,
            "max_steps": MAX_STEPS,
            "vehicle": vehicle.model_dump(mode="json"),
        },
        "policies": {
            "original_agent": {
                "sha256": original_policy_sha256,
                "manifest_sha256": hashlib.sha256(manifest_bytes[0]).hexdigest(),
                "selected_checkpoint_steps": first_manifest.get("selected_checkpoint_steps"),
            },
            "three_track_agent": {
                "sha256": three_track_policy_sha256,
                "manifest_sha256": hashlib.sha256(manifest_bytes[1]).hexdigest(),
                "source_checkpoint_sha256": three_manifest.get("source_checkpoint_sha256"),
                "selected_additional_steps": three_manifest.get("selected_additional_steps"),
                "additional_training_steps": three_manifest.get("additional_training_steps"),
            },
            "four_track_agent": {
                "sha256": four_track_policy_sha256,
                "manifest_sha256": hashlib.sha256(manifest_bytes[2]).hexdigest(),
                "source_checkpoint_sha256": four_manifest.get("source_checkpoint_sha256"),
                "selected_additional_steps": four_manifest.get("selected_additional_steps"),
                "additional_training_steps": four_manifest.get("additional_training_steps"),
            },
        },
        "tracks": {},
    }

    for name, filename in TRACK_FILES.items():
        track_path = args.track_dir / filename
        track_bytes = track_path.read_bytes()
        track_sha256 = hashlib.sha256(track_bytes).hexdigest()
        track = load_track(track_path)
        _check_track_manifest(name, track.track_id, track_sha256, manifests)
        validation = validate_track(track)
        if not validation.simulation_ready:
            raise SystemExit(f"track {track_path} is not simulation-ready")
        path = build_baseline_path(track, sample_count=720)
        controller = CentrelineController(track, vehicle)
        policies = {
            "original_agent": original_policy,
            "three_track_agent": three_track_policy,
            "four_track_agent": four_track_policy,
            "centreline_baseline": controller,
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
        report["tracks"][name] = {
            "path": str(track_path),
            "track_id": track.track_id,
            "track_sha256": track_sha256,
            "simulation_ready": validation.simulation_ready,
            "centreline_length_m": path.length_m,
            "centreline_planner_estimate_s": controller.planned_lap_time_s,
            "summary": {
                policy_name: _summary(policy_trials)
                for policy_name, policy_trials in trials.items()
            },
            "paired_lap_time_delta_s": {
                f"{policy_name}_minus_baseline": _paired_delta(
                    policy_trials,
                    trials["centreline_baseline"],
                )
                for policy_name, policy_trials in trials.items()
                if policy_name != "centreline_baseline"
            },
            "trials": {
                policy_name: [_trial_record(trial) for trial in policy_trials]
                for policy_name, policy_trials in trials.items()
            },
        }
        for policy_name, summary in report["tracks"][name]["summary"].items():
            average = summary["valid_lap_time_s"]["mean"]
            average_label = f"{average:.3f}s" if average is not None else "no valid laps"
            print(
                f"{name} {policy_name}: {summary['valid_lap_count']}/20 valid, "
                f"mean {average_label}, terminations={summary['termination_counts']}",
                flush=True,
            )

    if (
        hashlib.sha256(original_policy_path.read_bytes()).hexdigest() != original_policy_sha256
        or hashlib.sha256(three_track_policy_path.read_bytes()).hexdigest()
        != three_track_policy_sha256
        or hashlib.sha256(four_track_policy_path.read_bytes()).hexdigest()
        != four_track_policy_sha256
        or any(
            hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(contents).digest()
            for path, contents in zip(manifest_paths, manifest_bytes, strict=True)
        )
    ):
        raise SystemExit("a policy checkpoint or training manifest changed during evaluation")

    output_path = args.four_track_dir / "evaluation.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"Saved paired comparison to {output_path}")


if __name__ == "__main__":
    main()
