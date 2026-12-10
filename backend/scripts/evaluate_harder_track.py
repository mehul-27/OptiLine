"""Compare the saved policies and M4.1 baseline on a frozen harder circuit."""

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
EVALUATION_SEEDS = tuple(range(13_000, 13_020))
REPLAY_SEED = 13_000
DEFAULT_TRACK = Path("tests/fixtures/track/clover_r61.json")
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


def _lap_delta(
    left: tuple[BenchmarkTrial, ...],
    right: tuple[BenchmarkTrial, ...],
) -> list[float | None]:
    return [
        left_trial.lap_time_s - right_trial.lap_time_s
        if left_trial.valid_lap and right_trial.valid_lap
        else None
        for left_trial, right_trial in zip(left, right, strict=True)
    ]


def _capture_rollout(
    track: Any,
    seed: int,
    policy: Any,
) -> dict[str, Any]:
    environment = DrivingEnv(track, benchmark_vehicle(), dt_s=DT_S, max_steps=MAX_STEPS)
    observation, info = environment.reset(
        seed=seed,
        options={"initial_state": benchmark_start(track, seed)},
    )
    state = info["state"]
    states: list[list[float]] = [
        [0.0, state.x_m, state.y_m, state.heading_rad, state.speed_mps, info["progress_m"]],
    ]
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


def _recorded_training_tracks(*manifests: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    records: list[tuple[str, str]] = []
    for manifest in manifests:
        track_records = manifest.get("tracks", {})
        for record in track_records.values():
            if isinstance(record, dict):
                track_id = record.get("track_id")
                track_sha256 = record.get("track_sha256")
                if isinstance(track_id, str) and isinstance(track_sha256, str):
                    records.append((track_id, track_sha256))
    return tuple(records)


def _verify_policy_hashes(
    first_policy: Path,
    first_manifest: dict[str, Any],
    retrained_policy: Path,
    retrained_manifest: dict[str, Any],
) -> dict[str, str]:
    hashes = {
        "original_agent": hashlib.sha256(first_policy.read_bytes()).hexdigest(),
        "retrained_agent": hashlib.sha256(retrained_policy.read_bytes()).hexdigest(),
    }
    if hashes["original_agent"] != first_manifest.get("checkpoint_sha256"):
        raise SystemExit("original checkpoint hash does not match its evaluation manifest")
    if hashes["retrained_agent"] != retrained_manifest.get("checkpoint_sha256"):
        raise SystemExit("retrained checkpoint hash does not match its training manifest")
    if retrained_manifest.get("source_checkpoint_sha256") != hashes["original_agent"]:
        raise SystemExit("retrained manifest source hash does not match the original checkpoint")
    return hashes


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=DEFAULT_TRACK)
    parser.add_argument("--first-agent-dir", type=Path, default=Path("data/rl/first_agent"))
    parser.add_argument(
        "--retrained-dir",
        type=Path,
        default=Path("data/rl/three_track_retraining"),
    )
    parser.add_argument("--output-dir", type=Path, default=Path("data/rl/harder_track"))
    args = parser.parse_args()

    first_manifest_path = args.first_agent_dir / "evaluation.json"
    retrained_manifest_path = args.retrained_dir / "training.json"
    first_manifest_bytes = first_manifest_path.read_bytes()
    retrained_manifest_bytes = retrained_manifest_path.read_bytes()
    first_manifest = json.loads(first_manifest_bytes)
    retrained_manifest = json.loads(retrained_manifest_bytes)
    first_policy_path = args.first_agent_dir / "policy.zip"
    retrained_policy_path = args.retrained_dir / "policy.zip"
    policy_hashes = _verify_policy_hashes(
        first_policy_path,
        first_manifest,
        retrained_policy_path,
        retrained_manifest,
    )

    track_bytes = args.track.read_bytes()
    track_sha256 = hashlib.sha256(track_bytes).hexdigest()
    track = load_track(args.track)
    if any(
        track.track_id == training_id or track_sha256 == training_sha256
        for training_id, training_sha256 in _recorded_training_tracks(
            first_manifest,
            retrained_manifest,
        )
    ):
        raise SystemExit("harder-track fixture matches geometry used during training")
    validation = validate_track(track)
    if not validation.simulation_ready or validation.summary is None:
        raise SystemExit("harder-track fixture is not simulation-ready")
    path = build_baseline_path(track, sample_count=720)

    first_model = PPO.load(first_policy_path, device="cpu")
    retrained_model = PPO.load(retrained_policy_path, device="cpu")

    def original_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = first_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    def retrained_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = retrained_model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    vehicle = benchmark_vehicle()
    centreline_controller = CentrelineController(track, vehicle)
    policies = {
        "original_agent": original_policy,
        "retrained_agent": retrained_policy,
        "centreline_baseline": centreline_controller,
    }
    trials = {
        name: evaluate(
            track,
            EVALUATION_SEEDS,
            policy,
            dt_s=DT_S,
            max_steps=MAX_STEPS,
        )
        for name, policy in policies.items()
    }

    report = {
        "schema_version": SCHEMA_VERSION,
        "track": {
            "path": str(args.track),
            "name": track.name,
            "track_id": track.track_id,
            "track_sha256": track_sha256,
            "centreline_length_m": path.length_m,
            "simulation_ready": validation.simulation_ready,
            "outer": track.boundaries.outer.points,
            "inner": track.boundaries.inner.points,
            "gate": {"line": track.start_finish.line, "forward": track.start_finish.forward},
        },
        "conditions": {
            "paired": True,
            "seeds": list(EVALUATION_SEEDS),
            "dt_s": DT_S,
            "max_steps": MAX_STEPS,
            "vehicle": vehicle.model_dump(mode="json"),
        },
        "policies": {
            "original_agent": {
                "sha256": policy_hashes["original_agent"],
                "manifest_sha256": hashlib.sha256(first_manifest_bytes).hexdigest(),
                "checkpoint_steps": first_manifest.get("selected_checkpoint_steps"),
            },
            "retrained_agent": {
                "sha256": policy_hashes["retrained_agent"],
                "manifest_sha256": hashlib.sha256(retrained_manifest_bytes).hexdigest(),
                "source_checkpoint_sha256": retrained_manifest["source_checkpoint_sha256"],
                "additional_training_steps": retrained_manifest.get("additional_training_steps"),
                "selected_additional_steps": retrained_manifest.get("selected_additional_steps"),
            },
        },
        "centreline_planner_estimate_s": centreline_controller.planned_lap_time_s,
        "summary": {name: _summary(policy_trials) for name, policy_trials in trials.items()},
        "paired_lap_time_delta_s": {
            "retrained_minus_original": _lap_delta(
                trials["retrained_agent"],
                trials["original_agent"],
            ),
            "original_minus_baseline": _lap_delta(
                trials["original_agent"],
                trials["centreline_baseline"],
            ),
            "retrained_minus_baseline": _lap_delta(
                trials["retrained_agent"],
                trials["centreline_baseline"],
            ),
        },
        "trials": {
            name: [_trial_record(trial) for trial in policy_trials]
            for name, policy_trials in trials.items()
        },
    }

    replay_policies = {
        "original_agent": original_policy,
        "retrained_agent": retrained_policy,
        "centreline_baseline": centreline_controller,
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
            name: _capture_rollout(track, REPLAY_SEED, policy)
            for name, policy in replay_policies.items()
        },
    }

    if (
        hashlib.sha256(first_policy_path.read_bytes()).hexdigest()
        != policy_hashes["original_agent"]
        or hashlib.sha256(retrained_policy_path.read_bytes()).hexdigest()
        != policy_hashes["retrained_agent"]
        or hashlib.sha256(first_manifest_path.read_bytes()).hexdigest()
        != hashlib.sha256(first_manifest_bytes).hexdigest()
        or hashlib.sha256(retrained_manifest_path.read_bytes()).hexdigest()
        != hashlib.sha256(retrained_manifest_bytes).hexdigest()
        or hashlib.sha256(args.track.read_bytes()).hexdigest() != track_sha256
    ):
        raise SystemExit("a checkpoint, manifest, or frozen track changed during evaluation")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(report, indent=2) + "\n",
        "utf-8",
    )
    (args.output_dir / "replay.json").write_text(
        json.dumps(replay, indent=2) + "\n",
        "utf-8",
    )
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
