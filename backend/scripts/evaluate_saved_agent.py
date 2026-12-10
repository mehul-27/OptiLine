"""Evaluate the selected PPO checkpoint on a fixed, unseen analytic circuit."""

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
    benchmark_start,
    benchmark_vehicle,
    evaluate,
)
from optiline.rl.env import DrivingEnv, Float32Array

DT_S = 0.1
MAX_STEPS = 1_200
EVALUATION_SEEDS = tuple(range(11_000, 11_020))
REPLAY_SEED = EVALUATION_SEEDS[0]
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
        },
        "mean_reward_sum": mean(trial.reward_sum for trial in trials),
    }


def _trial_json(trial: BenchmarkTrial) -> dict[str, Any]:
    return {**asdict(trial), "valid_lap": trial.valid_lap}


def _require_unseen_track(
    track_id: str, track_sha256: str, original_results: dict[str, Any]
) -> None:
    for training_track in original_results.get("tracks", {}).values():
        if track_id == training_track.get("track_id"):
            raise SystemExit(f"track id {track_id!r} was used in the original training evaluation")
        if track_sha256 == training_track.get("track_sha256"):
            raise SystemExit("track file hash was used in the original training evaluation")


def _capture_replay(
    track: Any,
    seed: int,
    policy: Any,
    *,
    label: str,
) -> dict[str, Any]:
    vehicle = benchmark_vehicle()
    environment = DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
    observation, info = environment.reset(
        seed=seed,
        options={"initial_state": benchmark_start(track, seed)},
    )
    trajectory: list[dict[str, Any]] = []
    reward_sum = 0.0
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = np.asarray(policy(observation, info), dtype=np.float32)
        observation, reward, terminated, truncated, info = environment.step(action)
        reward_sum += reward
        state = info["state"]
        trajectory.append(
            {
                "step": len(trajectory) + 1,
                "time_s": info["elapsed_s"],
                "x_m": state.x_m,
                "y_m": state.y_m,
                "heading_rad": state.heading_rad,
                "speed_mps": state.speed_mps,
                "progress_m": info["progress_m"],
                "steering_action": float(action[0]),
                "longitudinal_action": float(action[1]),
                "reward": reward,
            },
        )
    termination = info["termination"]
    return {
        "policy": label,
        "termination": termination,
        "lap_time_s": info["lap_time_s"],
        "progress_m": info["progress_m"],
        "reward_sum": reward_sum,
        "trajectory": trajectory,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("data/rl/first_agent/policy.zip"))
    parser.add_argument(
        "--training-evaluation",
        type=Path,
        default=Path("data/rl/first_agent/evaluation.json"),
    )
    parser.add_argument(
        "--track",
        type=Path,
        default=Path("tests/fixtures/track/ellipse_70x40.json"),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("data/rl/unseen_track"),
    )
    args = parser.parse_args()

    policy_sha256 = hashlib.sha256(args.policy.read_bytes()).hexdigest()
    training_results = json.loads(args.training_evaluation.read_text("utf-8"))
    recorded_sha256 = training_results.get("checkpoint_sha256")
    if policy_sha256 != recorded_sha256:
        raise SystemExit(
            "saved policy hash does not match the checkpoint recorded by the original evaluation",
        )

    track = load_track(args.track)
    track_sha256 = hashlib.sha256(args.track.read_bytes()).hexdigest()
    _require_unseen_track(track.track_id, track_sha256, training_results)
    report = validate_track(track)
    if not report.simulation_ready or report.summary is None:
        raise SystemExit("unseen track is not simulation-ready")
    path = build_baseline_path(track, sample_count=720)
    vehicle = benchmark_vehicle()
    controller = CentrelineController(track, vehicle)
    model = PPO.load(args.policy, device="cpu")

    def saved_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        action, _ = model.predict(observation, deterministic=True)
        return np.asarray(action, dtype=np.float32)

    baseline_trials = evaluate(
        track,
        EVALUATION_SEEDS,
        controller,
        dt_s=DT_S,
        max_steps=MAX_STEPS,
    )
    agent_trials = evaluate(
        track,
        EVALUATION_SEEDS,
        saved_policy,
        dt_s=DT_S,
        max_steps=MAX_STEPS,
    )
    curvatures = [abs(sample.curvature_1_per_m) for sample in path.samples[:-1]]
    evaluation = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "predeclared unseen-track generalization",
        "track": {
            "path": str(args.track),
            "track_id": track.track_id,
            "track_sha256": track_sha256,
            "simulation_ready": report.simulation_ready,
            "centreline_length_m": path.length_m,
            "absolute_curvature_range_per_m": [min(curvatures), max(curvatures)],
            "centreline_sample_count": path.unique_sample_count,
        },
        "source_checkpoint": {
            "path": str(args.policy),
            "sha256": policy_sha256,
            "matches_original_evaluation": True,
            "original_evaluation_path": str(args.training_evaluation),
            "original_evaluation_sha256": hashlib.sha256(
                args.training_evaluation.read_bytes(),
            ).hexdigest(),
            "training_checkpoint_sha256": recorded_sha256,
        },
        "agent": {
            "algorithm": "Stable-Baselines3 PPO, deterministic actions",
            "stable_baselines3_version": stable_baselines3.__version__,
            "torch_version": str(torch.__version__),
        },
        "conditions": {
            "paired": True,
            "dt_s": DT_S,
            "max_steps": MAX_STEPS,
            "seeds": list(EVALUATION_SEEDS),
            "vehicle": vehicle.model_dump(mode="json"),
            "start_variation": {
                "lateral_offset_m": [-1.0, 1.0],
                "heading_error_rad": [-0.08, 0.08],
                "speed_mps": [5.0, 7.0],
            },
        },
        "centreline_planner_estimate_s": controller.planned_lap_time_s,
        "baseline": {
            "summary": _summary(baseline_trials),
            "trials": [_trial_json(trial) for trial in baseline_trials],
        },
        "saved_agent": {
            "summary": _summary(agent_trials),
            "trials": [_trial_json(trial) for trial in agent_trials],
        },
        "paired_lap_time_delta_agent_minus_baseline_s": [
            agent.lap_time_s - baseline.lap_time_s
            if agent.valid_lap and baseline.valid_lap
            else None
            for baseline, agent in zip(baseline_trials, agent_trials, strict=True)
        ],
    }

    baseline_replay = _capture_replay(
        track,
        REPLAY_SEED,
        controller,
        label="centreline_baseline",
    )
    agent_replay = _capture_replay(track, REPLAY_SEED, saved_policy, label="saved_agent")
    replay = {
        "schema_version": SCHEMA_VERSION,
        "track_id": track.track_id,
        "track_path": str(args.track),
        "track_sha256": evaluation["track"]["track_sha256"],
        "seed": REPLAY_SEED,
        "policy_sha256": policy_sha256,
        "dt_s": DT_S,
        "max_steps": MAX_STEPS,
        "episodes": {
            "centreline_baseline": baseline_replay,
            "saved_agent": agent_replay,
        },
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "evaluation.json").write_text(
        json.dumps(evaluation, indent=2) + "\n",
        "utf-8",
    )
    (args.output_dir / "replay.json").write_text(json.dumps(replay, indent=2) + "\n", "utf-8")

    for label, trials in (("centreline baseline", baseline_trials), ("saved agent", agent_trials)):
        summary_key = "baseline" if label == "centreline baseline" else "saved_agent"
        summary = evaluation[summary_key]["summary"]
        lap = summary["valid_lap_time_s"]["mean"]
        lap_label = f"{lap:.3f}s mean valid lap" if lap is not None else "no valid laps"
        print(
            f"{label}: {summary['valid_lap_count']}/{len(trials)} valid, "
            f"{lap_label}, terminations={summary['termination_counts']}",
            flush=True,
        )
    print(f"Policy SHA-256 verified against the original evaluation: {policy_sha256}")
    print(f"Evaluation saved to {args.output_dir / 'evaluation.json'}")
    print(f"Replay saved to {args.output_dir / 'replay.json'}")


if __name__ == "__main__":
    main()
