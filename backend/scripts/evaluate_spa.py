"""Compare saved PPO checkpoints and the M4.1 baseline on frozen Spa geometry."""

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
    benchmark_start,
    benchmark_vehicle,
    evaluate,
)
from optiline.rl.env import DrivingEnv, Float32Array

DT_S = 0.1
MAX_STEPS = 1_200
EVALUATION_SEEDS = tuple(range(19_000, 19_020))
REPLAY_SEED = 19_000
DEFAULT_TRACK = Path("tests/fixtures/track/spa_simple.json")
SCHEMA_VERSION = 1


def _summary(trials: tuple[BenchmarkTrial, ...]) -> dict[str, Any]:
    valid_times = [trial.lap_time_s for trial in trials if trial.valid_lap]
    failed_trials = [trial for trial in trials if not trial.valid_lap]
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
        "failed_trials": [
            {
                "seed": trial.seed,
                "termination": trial.termination,
                "progress_m": trial.progress_m,
                "elapsed_s": trial.steps * DT_S,
            }
            for trial in failed_trials
        ],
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


def _load_verified_policy(path: Path, manifest: dict[str, Any], label: str) -> PPO:
    checkpoint_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
    if checkpoint_sha256 != manifest.get("checkpoint_sha256"):
        raise SystemExit(f"{label} checkpoint hash does not match its manifest")
    return PPO.load(path, device="cpu")


def _training_tracks(*manifests: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    records: list[tuple[str, str]] = []
    for manifest in manifests:
        for record in manifest.get("tracks", {}).values():
            if isinstance(record, dict):
                track_id = record.get("track_id")
                track_sha256 = record.get("track_sha256")
                if isinstance(track_id, str) and isinstance(track_sha256, str):
                    records.append((track_id, track_sha256))
    return tuple(records)


def _capture_rollout(track: Any, seed: int, policy: Any) -> dict[str, Any]:
    environment = DrivingEnv(track, benchmark_vehicle(), dt_s=DT_S, max_steps=MAX_STEPS)
    observation, info = environment.reset(
        seed=seed,
        options={"initial_state": benchmark_start(track, seed)},
    )
    state = info["state"]
    states = [[0.0, state.x_m, state.y_m, state.heading_rad, state.speed_mps, info["progress_m"]]]
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = np.asarray(policy(observation, info), dtype=np.float32)
        observation, _, terminated, truncated, info = environment.step(action)
        state = info["state"]
        states.append(
            [
                info["elapsed_s"],
                state.x_m,
                state.y_m,
                state.heading_rad,
                state.speed_mps,
                info["progress_m"],
            ],
        )
    return {
        "states": states,
        "termination": info["termination"],
        "lap_time_s": info["lap_time_s"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=DEFAULT_TRACK)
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
    parser.add_argument("--six-track-dir", type=Path, default=Path("data/rl/six_track_retraining"))
    parser.add_argument("--output-dir", type=Path, default=Path("data/rl/spa"))
    parser.add_argument("--seeds", type=int, nargs="*", default=EVALUATION_SEEDS)
    args = parser.parse_args()
    if tuple(args.seeds) != EVALUATION_SEEDS:
        parser.error("the evaluation must use paired seeds 19000 through 19019")

    manifest_paths = (
        args.first_agent_dir / "evaluation.json",
        args.three_track_dir / "training.json",
        args.four_track_dir / "training.json",
        args.five_track_dir / "training.json",
        args.six_track_dir / "training.json",
    )
    manifest_bytes = tuple(path.read_bytes() for path in manifest_paths)
    manifests = tuple(json.loads(contents) for contents in manifest_bytes)
    policy_paths = {
        "original_agent": args.first_agent_dir / "policy.zip",
        "three_track_agent": args.three_track_dir / "policy.zip",
        "four_track_agent": args.four_track_dir / "policy.zip",
        "five_track_agent": args.five_track_dir / "policy.zip",
        "six_track_agent": args.six_track_dir / "policy.zip",
    }
    policy_hashes = {
        name: hashlib.sha256(path.read_bytes()).hexdigest() for name, path in policy_paths.items()
    }
    manifest_hashes = {
        name: manifests[index].get("checkpoint_sha256") for index, name in enumerate(policy_paths)
    }
    for name, actual_hash in policy_hashes.items():
        if actual_hash != manifest_hashes[name]:
            raise SystemExit(f"{name} checkpoint hash does not match its manifest")
    if manifests[1].get("source_checkpoint_sha256") != policy_hashes["original_agent"]:
        raise SystemExit("three-track checkpoint source does not match the original policy")
    if manifests[2].get("source_checkpoint_sha256") != policy_hashes["three_track_agent"]:
        raise SystemExit("four-track checkpoint source does not match the three-track policy")
    if manifests[3].get("source_checkpoint_sha256") != policy_hashes["four_track_agent"]:
        raise SystemExit("five-track checkpoint source does not match the four-track policy")
    if manifests[4].get("source_checkpoint_sha256") != policy_hashes["five_track_agent"]:
        raise SystemExit("six-track checkpoint source does not match the five-track policy")

    track_bytes = args.track.read_bytes()
    track_sha256 = hashlib.sha256(track_bytes).hexdigest()
    track = load_track(args.track)
    if any(
        track.track_id == trained_id or track_sha256 == trained_sha256
        for trained_id, trained_sha256 in _training_tracks(*manifests)
    ):
        raise SystemExit("Spa fixture matches a track used during training")
    validation = validate_track(track)
    if not validation.simulation_ready or validation.summary is None:
        raise SystemExit("Spa fixture is not simulation-ready")
    path = build_baseline_path(track, sample_count=720)

    models = {
        name: _load_verified_policy(path, manifests[index], name)
        for index, (name, path) in enumerate(policy_paths.items())
    }

    def policy_for(name: str):
        model = models[name]

        def act(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
            action, _ = model.predict(observation, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        return act

    vehicle = benchmark_vehicle()
    controller = CentrelineController(track, vehicle)
    policies = {
        **{name: policy_for(name) for name in policy_paths},
        "centreline_baseline": controller,
    }
    trials = {
        name: evaluate(track, EVALUATION_SEEDS, policy, dt_s=DT_S, max_steps=MAX_STEPS)
        for name, policy in policies.items()
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "paired frozen-geometry Spa evaluation",
        "track": {
            "path": str(args.track),
            "name": track.name,
            "track_id": track.track_id,
            "track_sha256": track_sha256,
            "centreline_length_m": path.length_m,
            "simulation_ready": validation.simulation_ready,
        },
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
                "sha256": policy_hashes[name],
                "manifest_path": str(manifest_paths[index]),
                "manifest_sha256": hashlib.sha256(manifest_bytes[index]).hexdigest(),
                "manifest_checkpoint_sha256": manifest_hashes[name],
                "source_checkpoint_sha256": manifests[index].get("source_checkpoint_sha256"),
                "selected_checkpoint_steps": manifests[index].get("selected_checkpoint_steps"),
                "selected_additional_steps": manifests[index].get("selected_additional_steps"),
            }
            for index, name in enumerate(policy_paths)
        },
        "centreline_planner_estimate_s": controller.planned_lap_time_s,
        "summary": {name: _summary(rows) for name, rows in trials.items()},
        "paired_lap_time_delta_s": {
            f"{name}_minus_baseline": _paired_delta(rows, trials["centreline_baseline"])
            for name, rows in trials.items()
            if name != "centreline_baseline"
        },
        "trials": {name: [_trial_record(trial) for trial in rows] for name, rows in trials.items()},
    }
    replay = {
        "track": {
            "name": track.name,
            "outer": track.boundaries.outer.points,
            "inner": track.boundaries.inner.points,
            "gate": {"line": track.start_finish.line, "forward": track.start_finish.forward},
        },
        "dt_s": DT_S,
        "seed": REPLAY_SEED,
        "rollouts": {
            name: _capture_rollout(track, REPLAY_SEED, policy) for name, policy in policies.items()
        },
    }

    if (
        hashlib.sha256(args.track.read_bytes()).hexdigest() != track_sha256
        or any(
            hashlib.sha256(path.read_bytes()).hexdigest() != policy_hashes[name]
            for name, path in policy_paths.items()
        )
        or any(
            hashlib.sha256(path.read_bytes()).digest() != hashlib.sha256(contents).digest()
            for path, contents in zip(manifest_paths, manifest_bytes, strict=True)
        )
    ):
        raise SystemExit("a frozen track, policy, or manifest changed during evaluation")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n",
        "utf-8",
    )
    (args.output_dir / "replay.json").write_text(json.dumps(replay, indent=2) + "\n", "utf-8")
    for name, summary in report["summary"].items():
        valid = summary["valid_lap_time_s"]
        average = valid["mean"]
        average_label = f"{average:.3f}s" if average is not None else "no valid laps"
        print(
            f"{name}: {summary['valid_lap_count']}/20 valid, mean {average_label}, "
            f"terminations={summary['termination_counts']}",
            flush=True,
        )
    print(f"Saved {args.output_dir / 'evaluation.json'}")
    print(f"Saved {args.output_dir / 'replay.json'}")


if __name__ == "__main__":
    main()
