"""Compare seven-track fine-tuning with prior checkpoints and M4.1 baseline."""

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
from optiline.core.track.schema import Track
from optiline.core.track.validation import validate_track
from optiline.rl.benchmark import (
    BenchmarkTrial,
    CentrelineController,
    benchmark_start,
    benchmark_vehicle,
)
from optiline.rl.env import DrivingEnv, Float32Array

DT_S = 0.1
MAX_STEPS = 1_200
EVALUATION_SEEDS = tuple(range(200_000, 200_020))
TRACK_FILES = {
    "circle": "circle_r50.json",
    "oval": "oval_100x60.json",
    "ellipse": "ellipse_70x40.json",
    "clover": "clover_r61.json",
    "silverstone": "silverstone_simple.json",
    "monaco": "monaco_simple.json",
    "spa": "spa_simple.json",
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
    return {
        **asdict(trial),
        "valid_lap": trial.valid_lap,
        "elapsed_s": trial.steps * DT_S,
    }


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


def _verify_checkpoint(path: Path, manifest: dict[str, Any], label: str) -> str:
    checkpoint_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if checkpoint_sha256 != manifest.get("checkpoint_sha256"):
        raise SystemExit(f"{label} checkpoint hash does not match its manifest")
    return checkpoint_sha256


def _check_track_manifest(
    name: str,
    track: Track,
    track_sha256: str,
    manifests: tuple[dict[str, Any], ...],
) -> None:
    six_track_record = manifests[-1].get("tracks", {}).get(name)
    if (
        not isinstance(six_track_record, dict)
        or six_track_record.get("track_id") != track.track_id
        or six_track_record.get("track_sha256") != track_sha256
    ):
        raise SystemExit(f"{name} fixture does not match the six-track training manifest")
    for manifest in manifests[:-1]:
        for record in manifest.get("tracks", {}).values():
            if (
                isinstance(record, dict)
                and record.get("track_id") == track.track_id
                and record.get("track_sha256") != track_sha256
            ):
                raise SystemExit(f"{name} fixture differs from an earlier training manifest")


def _evaluate_policy(
    environment: DrivingEnv,
    track: Track,
    policy: Any,
) -> tuple[BenchmarkTrial, ...]:
    trials: list[BenchmarkTrial] = []
    for seed in EVALUATION_SEEDS:
        observation, info = environment.reset(
            seed=seed,
            options={"initial_state": benchmark_start(track, seed)},
        )
        reward_sum = 0.0
        steps = 0
        terminated = False
        truncated = False
        while not (terminated or truncated):
            action = policy(observation, info)
            observation, reward, terminated, truncated, info = environment.step(
                np.asarray(action, dtype=np.float32),
            )
            reward_sum += reward
            steps += 1
        termination = info["termination"]
        lap_time = info["lap_time_s"]
        trials.append(
            BenchmarkTrial(
                seed=seed,
                termination=termination if isinstance(termination, str) else None,
                progress_m=float(info["progress_m"]),
                lap_time_s=float(lap_time) if lap_time is not None else None,
                steps=steps,
                reward_sum=reward_sum,
            ),
        )
    return tuple(trials)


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
    parser.add_argument(
        "--five-track-dir",
        type=Path,
        default=Path("data/rl/five_track_retraining"),
    )
    parser.add_argument(
        "--six-track-dir",
        type=Path,
        default=Path("data/rl/six_track_retraining"),
    )
    parser.add_argument(
        "--seven-track-dir",
        type=Path,
        default=Path("data/rl/seven_track_retraining"),
    )
    parser.add_argument("--seeds", type=int, nargs="*", default=EVALUATION_SEEDS)
    args = parser.parse_args()
    if tuple(args.seeds) != EVALUATION_SEEDS:
        parser.error("the comparison must use paired seeds 200000 through 200019")

    manifest_paths = (
        args.first_agent_dir / "evaluation.json",
        args.three_track_dir / "training.json",
        args.four_track_dir / "training.json",
        args.five_track_dir / "training.json",
        args.six_track_dir / "training.json",
        args.seven_track_dir / "training.json",
    )
    manifest_bytes = tuple(path.read_bytes() for path in manifest_paths)
    manifests = tuple(json.loads(contents) for contents in manifest_bytes)
    policy_paths = {
        "original_agent": args.first_agent_dir / "policy.zip",
        "three_track_agent": args.three_track_dir / "policy.zip",
        "four_track_agent": args.four_track_dir / "policy.zip",
        "five_track_agent": args.five_track_dir / "policy.zip",
        "six_track_agent": args.six_track_dir / "policy.zip",
        "seven_track_agent": args.seven_track_dir / "policy.zip",
    }
    policy_sha256 = {
        name: _verify_checkpoint(path, manifests[index], name)
        for index, (name, path) in enumerate(policy_paths.items())
    }
    source_names = (
        "original_agent",
        "three_track_agent",
        "four_track_agent",
        "five_track_agent",
        "six_track_agent",
    )
    for manifest_index, source_name in enumerate(source_names, start=1):
        if manifests[manifest_index].get("source_checkpoint_sha256") != policy_sha256[source_name]:
            raise SystemExit(
                f"{source_name} source does not match its parent checkpoint in the lineage",
            )

    models = {name: PPO.load(path, device="cpu") for name, path in policy_paths.items()}

    def make_policy(name: str):
        model = models[name]

        def policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
            action, _ = model.predict(observation, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        return policy

    policy_functions = {name: make_policy(name) for name in policy_paths}
    vehicle = benchmark_vehicle()
    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "paired seven-track checkpoint comparison",
        "conditions": {
            "paired": True,
            "seeds": list(EVALUATION_SEEDS),
            "dt_s": DT_S,
            "max_steps": MAX_STEPS,
            "vehicle": vehicle.model_dump(mode="json"),
        },
        "policies": {
            name: {
                "path": str(policy_paths[name]),
                "sha256": policy_sha256[name],
                "manifest_path": str(manifest_paths[index]),
                "manifest_sha256": hashlib.sha256(manifest_bytes[index]).hexdigest(),
                "manifest_checkpoint_sha256": manifests[index]["checkpoint_sha256"],
                "source_checkpoint_sha256": manifests[index].get("source_checkpoint_sha256"),
                "selected_checkpoint_steps": manifests[index].get("selected_checkpoint_steps"),
                "selected_additional_steps": manifests[index].get("selected_additional_steps"),
                "additional_training_steps": manifests[index].get("additional_training_steps"),
            }
            for index, name in enumerate(policy_paths)
        },
        "tracks": {},
    }

    for name, filename in TRACK_FILES.items():
        track_path = args.track_dir / filename
        track_bytes = track_path.read_bytes()
        track_sha256 = hashlib.sha256(track_bytes).hexdigest()
        track = load_track(track_path)
        _check_track_manifest(name, track, track_sha256, manifests)
        validation = validate_track(track)
        if not validation.simulation_ready:
            raise SystemExit(f"track {track_path} is not simulation-ready")
        path = build_baseline_path(track, sample_count=720)
        controller = CentrelineController(track, vehicle)
        environment = DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
        trial_policies = {
            **policy_functions,
            "centreline_baseline": controller,
        }
        trials = {
            policy_name: _evaluate_policy(environment, track, policy)
            for policy_name, policy in trial_policies.items()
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
            }
            | {
                "seven_track_minus_six_track": _paired_delta(
                    trials["seven_track_agent"],
                    trials["six_track_agent"],
                ),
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

    if any(
        hashlib.sha256(path.read_bytes()).hexdigest() != policy_sha256[name]
        for name, path in policy_paths.items()
    ) or any(
        hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(contents).digest()
        for path, contents in zip(manifest_paths, manifest_bytes, strict=True)
    ):
        raise SystemExit("a policy checkpoint or manifest changed during evaluation")

    output_path = args.seven_track_dir / "evaluation.json"
    output_path.write_text(json.dumps(report, indent=2) + "\n", "utf-8")
    print(f"Saved paired comparison to {output_path}")


if __name__ == "__main__":
    main()
