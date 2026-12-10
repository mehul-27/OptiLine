"""Train and evaluate the first OptiLine policy on the analytic track fixtures."""

from __future__ import annotations

import argparse
import hashlib
import json
from dataclasses import asdict
from pathlib import Path
from statistics import mean
from typing import Any

import gymnasium
import numpy as np
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from optiline.core.track.io import load_track
from optiline.core.track.schema import Track
from optiline.rl.benchmark import (
    BenchmarkTrial,
    CentrelineController,
    benchmark_start,
    benchmark_vehicle,
    evaluate,
)
from optiline.rl.env import DrivingEnv, Float32Array

SEED = 7
DT_S = 0.1
MAX_STEPS = 1_200
DEMONSTRATION_SEEDS = tuple(range(8))
VALIDATION_SEEDS = tuple(range(1000, 1004))
TEST_SEEDS = tuple(range(10_000, 10_020))
STEPS_PER_CHECKPOINT = 8_192
TRAINING_START_SEED_BASE = 20_000
PPO_SETTINGS = {
    "n_steps": 512,
    "batch_size": 256,
    "n_epochs": 5,
    "learning_rate": 7e-5,
    "gamma": 0.995,
    "gae_lambda": 0.95,
    "clip_range": 0.15,
    "policy_kwargs": {"net_arch": [32, 32], "log_std_init": -2.8},
}


class TrainingEnv(DrivingEnv):
    """Vary the gate state from a reproducible stream reserved for training."""

    def __init__(
        self,
        track: Track,
        worker: int,
        *,
        worker_count: int = 4,
        start_seed_base: int = TRAINING_START_SEED_BASE,
    ) -> None:
        super().__init__(track, benchmark_vehicle(), dt_s=DT_S, max_steps=MAX_STEPS)
        self._track = track
        self._worker = worker
        self._worker_count = worker_count
        self._start_seed_base = start_seed_base
        self._episode_number = 0

    def reset(
        self, *, seed: int | None = None, options: dict[str, Any] | None = None
    ) -> tuple[Float32Array, dict[str, Any]]:
        if seed is not None:
            self._episode_number = 0
        start_seed = (
            self._start_seed_base + self._worker + self._worker_count * self._episode_number
        )
        self._episode_number += 1
        initial_state = benchmark_start(self._track, start_seed)
        return super().reset(seed=seed, options={"initial_state": initial_state, **(options or {})})


def warm_start(
    model: PPO, tracks: dict[str, Track], controllers: dict[str, CentrelineController]
) -> int:
    """Fit the initial action means before updating the policy with the environment reward."""
    observations: list[Float32Array] = []
    actions: list[Float32Array] = []
    for name, track in tracks.items():
        teacher = controllers[name]
        env = DrivingEnv(track, benchmark_vehicle(), dt_s=DT_S, max_steps=MAX_STEPS)
        for seed in DEMONSTRATION_SEEDS:
            start = benchmark_start(track, seed)
            observation, info = env.reset(seed=seed, options={"initial_state": start})
            for _ in range(MAX_STEPS):
                action = teacher(observation, info)
                observations.append(observation)
                actions.append(action)
                observation, _, terminated, truncated, info = env.step(action)
                if terminated or truncated:
                    break
        env.close()

    inputs = torch.from_numpy(np.stack(observations))
    targets = torch.from_numpy(np.stack(actions))
    policy = model.policy
    optimizer = torch.optim.Adam(policy.parameters(), lr=0.002)
    generator = torch.Generator().manual_seed(SEED)
    policy.set_training_mode(True)
    for _ in range(60):
        for batch in torch.randperm(len(inputs), generator=generator).split(256):
            features = policy.extract_features(inputs[batch])
            means = policy.action_net(policy.mlp_extractor.forward_actor(features))
            loss = torch.nn.functional.mse_loss(means, targets[batch])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
    return len(inputs)


def policy_action(model: PPO, observation: Float32Array) -> Float32Array:
    action, _ = model.predict(observation, deterministic=True)
    return np.asarray(action, dtype=np.float32)


def policy_trials(
    model: PPO, tracks: dict[str, Track], seeds: tuple[int, ...]
) -> dict[str, tuple[BenchmarkTrial, ...]]:
    def learned_policy(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
        return policy_action(model, observation)

    return {name: evaluate(track, seeds, learned_policy) for name, track in tracks.items()}


def validation_score(trials: dict[str, tuple[BenchmarkTrial, ...]]) -> tuple[int, float]:
    all_trials = [trial for track_trials in trials.values() for trial in track_trials]
    return sum(trial.valid_lap for trial in all_trials), mean(
        trial.reward_sum for trial in all_trials
    )


def record_stage(
    model: PPO,
    environments: dict[str, DrivingEnv],
    tracks: dict[str, Track],
    label: str,
    score: tuple[int, float],
    *,
    seed: int = VALIDATION_SEEDS[0],
) -> dict[str, Any]:
    """Capture deterministic validation-seed rollouts without updating the policy."""
    rollouts = {}
    for name, env in environments.items():
        observation, info = env.reset(
            seed=seed, options={"initial_state": benchmark_start(tracks[name], seed)}
        )
        states = []
        while True:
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
            if info["termination"] is not None:
                break
            observation, _, _, _, info = env.step(policy_action(model, observation))
        rollouts[name] = {
            "states": states,
            "termination": info["termination"],
            "lap_time_s": info["lap_time_s"],
        }
    return {
        "label": label,
        "steps": model.num_timesteps,
        "validation_completions": score[0],
        "validation_mean_reward": score[1],
        "rollouts": rollouts,
    }


def write_checkpoint_replays(
    path: Path,
    tracks: dict[str, Track],
    stages: list[dict[str, Any]],
    *,
    validation_seeds: tuple[int, ...],
    selected_steps: int,
) -> None:
    replay = {
        "dt_s": DT_S,
        "seed": validation_seeds[0],
        "validation_trials_per_stage": len(tracks) * len(validation_seeds),
        "selected_steps": selected_steps,
        "tracks": {
            name: {
                "name": track.name,
                "outer": track.boundaries.outer.points,
                "inner": track.boundaries.inner.points,
                "gate": track.start_finish.line,
            }
            for name, track in tracks.items()
        },
        "stages": stages,
    }
    path.write_text(json.dumps(replay) + "\n", "utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track-dir", type=Path, default=Path("tests/fixtures/track"))
    parser.add_argument("--output", type=Path, default=Path("data/rl/first_agent"))
    parser.add_argument("--checkpoints", type=int, default=4)
    parser.add_argument("--record-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.checkpoints < 1:
        parser.error("--checkpoints must be positive")
    args.output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    track_paths = {
        "circle": args.track_dir / "circle_r50.json",
        "oval": args.track_dir / "oval_100x60.json",
    }
    tracks = {name: load_track(path) for name, path in track_paths.items()}
    vehicle = benchmark_vehicle()
    controllers = {name: CentrelineController(track, vehicle) for name, track in tracks.items()}
    track_list = list(tracks.values())
    vector_env = DummyVecEnv(
        [lambda worker=worker: TrainingEnv(track_list[worker % 2], worker) for worker in range(4)],
    )
    model = PPO("MlpPolicy", vector_env, seed=SEED, device="cpu", **PPO_SETTINGS)
    recordings = []
    capture_envs = {
        name: DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
        for name, track in tracks.items()
        if args.record_checkpoints
    }
    if capture_envs:
        initial_score = validation_score(policy_trials(model, tracks, VALIDATION_SEEDS))
        recordings.append(
            record_stage(model, capture_envs, tracks, "Untrained policy", initial_score)
        )
    sample_count = warm_start(model, tracks, controllers)
    warm_score = validation_score(policy_trials(model, tracks, VALIDATION_SEEDS))
    if capture_envs:
        recordings.append(
            record_stage(model, capture_envs, tracks, "After demonstrations", warm_score)
        )
    print(
        f"Warm start: {sample_count} demonstrations steps, validation score {warm_score}",
        flush=True,
    )

    checkpoint = args.output / "policy.zip"
    best_score: tuple[int, float] | None = None
    selected_steps = 0
    validation_log = []
    for _ in range(args.checkpoints):
        model.learn(total_timesteps=STEPS_PER_CHECKPOINT, reset_num_timesteps=False)
        score = validation_score(policy_trials(model, tracks, VALIDATION_SEEDS))
        steps = model.num_timesteps
        validation_log.append({"steps": steps, "completions": score[0], "mean_reward": score[1]})
        print(f"PPO {steps} steps: validation score {score}", flush=True)
        if capture_envs:
            recordings.append(
                record_stage(model, capture_envs, tracks, f"PPO · {steps:,} steps", score)
            )
        if best_score is None or score > best_score:
            best_score, selected_steps = score, steps
            model.save(checkpoint)
    vector_env.close()
    if capture_envs:
        for env in capture_envs.values():
            env.close()
        write_checkpoint_replays(
            args.output / "checkpoint_replays.json",
            tracks,
            recordings,
            validation_seeds=VALIDATION_SEEDS,
            selected_steps=selected_steps,
        )

    selected_model = PPO.load(checkpoint, device="cpu")
    agent_trials = policy_trials(selected_model, tracks, TEST_SEEDS)
    results = {
        "algorithm": "centreline warm start + PPO",
        "versions": {
            "stable_baselines3": stable_baselines3.__version__,
            "torch": str(torch.__version__),
            "gymnasium": gymnasium.__version__,
        },
        "training_seed": SEED,
        "training_start_seed_base": TRAINING_START_SEED_BASE,
        "demonstration_seeds": DEMONSTRATION_SEEDS,
        "demonstration_steps": sample_count,
        "validation_seeds": VALIDATION_SEEDS,
        "test_seeds": TEST_SEEDS,
        "ppo_settings": PPO_SETTINGS,
        "dt_s": DT_S,
        "max_steps": MAX_STEPS,
        "vehicle": vehicle.model_dump(mode="json"),
        "training_steps": model.num_timesteps,
        "selected_checkpoint_steps": selected_steps,
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "warm_start_validation_score": warm_score,
        "ppo_validation": validation_log,
        "tracks": {},
    }
    for name, track in tracks.items():
        controller = controllers[name]
        baseline_trials = evaluate(track, TEST_SEEDS, controller)
        results["tracks"][name] = {
            "track_id": track.track_id,
            "track_sha256": hashlib.sha256(track_paths[name].read_bytes()).hexdigest(),
            "centreline_planner_estimate_s": controller.planned_lap_time_s,
            "baseline": [asdict(trial) for trial in baseline_trials],
            "agent": [asdict(trial) for trial in agent_trials[name]],
        }
        for label, trials in (("baseline", baseline_trials), ("agent", agent_trials[name])):
            times = [trial.lap_time_s for trial in trials if trial.lap_time_s is not None]
            average = f"{mean(times):.3f} s" if times else "no valid laps"
            print(f"{name} {label}: {len(times)}/{len(trials)} laps, mean {average}", flush=True)

    (args.output / "evaluation.json").write_text(json.dumps(results, indent=2) + "\n", "utf-8")


if __name__ == "__main__":
    main()
