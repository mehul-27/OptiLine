"""Fine-tune the first OptiLine checkpoint on the circle, oval and ellipse."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from statistics import mean
from typing import Literal

import gymnasium
import stable_baselines3
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv
from train_first_agent import (
    DT_S,
    MAX_STEPS,
    TrainingEnv,
    policy_trials,
    record_stage,
    validation_score,
    write_checkpoint_replays,
)

from optiline.core.track.io import load_track
from optiline.rl.benchmark import benchmark_vehicle
from optiline.rl.env import DrivingEnv

CHECKPOINT_COUNT = 4
ROLLOUTS_PER_CHECKPOINT = 4


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(*, track_count: Literal[3, 4, 5, 6, 7] = 3) -> None:
    run_names = {
        2: "first_agent",
        3: "three_track_retraining",
        4: "four_track_retraining",
        5: "five_track_retraining",
        6: "six_track_retraining",
        7: "seven_track_retraining",
    }
    run_name = run_names[track_count]
    source_name = run_names[track_count - 1]
    source_manifest_name = "evaluation.json" if track_count == 3 else "training.json"
    training_seed = track_count * 10 - 13
    training_start_seed_base = track_count * 10_000
    validation_start = (track_count - 1) * 1_000
    validation_seeds = tuple(range(validation_start, validation_start + 4))

    parser = argparse.ArgumentParser(description="Fine-tune and record a saved OptiLine policy.")
    parser.add_argument("--source", type=Path, default=Path(f"data/rl/{source_name}/policy.zip"))
    parser.add_argument("--track-dir", type=Path, default=Path("tests/fixtures/track"))
    parser.add_argument("--output", type=Path, default=Path(f"data/rl/{run_name}"))
    args = parser.parse_args()
    checkpoint = args.output / "policy.zip"
    if checkpoint.resolve() == args.source.resolve():
        parser.error("--output must preserve the source checkpoint")
    source_manifest = args.source.with_name(source_manifest_name)
    original = json.loads(source_manifest.read_text("utf-8"))
    source_hash = sha256(args.source)
    if source_hash != original["checkpoint_sha256"]:
        parser.error("source checkpoint hash differs from its recorded manifest")
    args.output.mkdir(parents=True, exist_ok=True)

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    track_paths = {
        "circle": args.track_dir / "circle_r50.json",
        "oval": args.track_dir / "oval_100x60.json",
        "ellipse": args.track_dir / "ellipse_70x40.json",
    }
    if track_count >= 4:
        track_paths["clover"] = args.track_dir / "clover_r61.json"
    if track_count >= 5:
        track_paths["silverstone"] = args.track_dir / "silverstone_simple.json"
    if track_count >= 6:
        track_paths["monaco"] = args.track_dir / "monaco_simple.json"
    if track_count == 7:
        track_paths["spa"] = args.track_dir / "spa_simple.json"
    track_hashes = {name: sha256(path) for name, path in track_paths.items()}
    for name, track in original["tracks"].items():
        if track_hashes.get(name) != track["track_sha256"]:
            parser.error(f"{name} track differs from the source checkpoint's training fixture")
    tracks = {name: load_track(path) for name, path in track_paths.items()}
    vehicle = benchmark_vehicle()
    track_list = list(tracks.values())
    worker_count = len(track_list) * 2
    vector_env = DummyVecEnv(
        [
            lambda worker=worker: TrainingEnv(
                track_list[worker % len(track_list)],
                worker,
                worker_count=worker_count,
                start_seed_base=training_start_seed_base,
            )
            for worker in range(worker_count)
        ],
    )
    capture_envs = {
        name: DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
        for name, track in tracks.items()
    }
    model = PPO.load(args.source, env=vector_env, device="cpu", seed=training_seed)
    steps_per_checkpoint = ROLLOUTS_PER_CHECKPOINT * worker_count * model.n_steps
    validation_count = len(tracks) * len(validation_seeds)
    recordings = []
    validation_log = []
    best_score = (-1, -float("inf"))
    selected_steps = 0
    for index in range(CHECKPOINT_COUNT + 1):
        if index:
            model.learn(total_timesteps=steps_per_checkpoint, reset_num_timesteps=index == 1)
        steps = model.num_timesteps if index else 0
        label = (
            f"PPO · {steps:,} additional steps" if index else "Saved policy · before fine-tuning"
        )
        trials = policy_trials(model, tracks, validation_seeds)
        completions, reward = validation_score(trials)
        lap_times = [
            trial.lap_time_s
            for track_trials in trials.values()
            for trial in track_trials
            if trial.valid_lap and trial.lap_time_s is not None
        ]
        lap_mean = mean(lap_times) if lap_times else None
        stage = record_stage(
            model, capture_envs, tracks, label, (completions, reward), seed=validation_seeds[0]
        )
        stage["steps"] = steps
        recordings.append(stage)
        validation_log.append(
            {"steps": steps, "completions": completions, "mean_valid_lap_time_s": lap_mean},
        )
        print(f"{label}: {completions}/{validation_count} valid, mean {lap_mean} s", flush=True)
        score = (completions, -lap_mean if lap_mean is not None else -float("inf"))
        if index and score > best_score:
            best_score, selected_steps = score, steps
            model.save(checkpoint)

    vector_env.close()
    for env in capture_envs.values():
        env.close()
    if sha256(args.source) != source_hash:
        raise RuntimeError("source checkpoint changed during fine-tuning")
    write_checkpoint_replays(
        args.output / "checkpoint_replays.json",
        tracks,
        recordings,
        validation_seeds=validation_seeds,
        selected_steps=selected_steps,
    )
    source_steps = (
        original["selected_checkpoint_steps"]
        if track_count == 3
        else original["source_checkpoint_steps"] + original["selected_additional_steps"]
    )
    manifest = {
        "algorithm": "PPO fine-tuning from the saved policy and optimizer",
        "versions": {
            "gymnasium": gymnasium.__version__,
            "stable_baselines3": stable_baselines3.__version__,
            "torch": str(torch.__version__),
        },
        "source_checkpoint": str(args.source),
        "source_checkpoint_sha256": source_hash,
        "source_checkpoint_steps": source_steps,
        "checkpoint_sha256": sha256(checkpoint),
        "training_seed": training_seed,
        "training_start_seed_base": training_start_seed_base,
        "workers_per_track": 2,
        "dt_s": DT_S,
        "max_steps": MAX_STEPS,
        "vehicle": vehicle.model_dump(mode="json"),
        "additional_training_steps": model.num_timesteps,
        "selected_additional_steps": selected_steps,
        "selection": "most validation completions, then shortest mean valid lap time",
        "validation_seeds": validation_seeds,
        "validation": validation_log,
        "tracks": {
            name: {"track_id": tracks[name].track_id, "track_sha256": digest}
            for name, digest in track_hashes.items()
        },
    }
    (args.output / "training.json").write_text(json.dumps(manifest, indent=2) + "\n", "utf-8")
    print(f"Selected checkpoint: {selected_steps:,} additional steps", flush=True)


if __name__ == "__main__":
    main()
