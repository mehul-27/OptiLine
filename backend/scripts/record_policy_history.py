"""Replay historical OptiLine milestones on a common circle and oval start."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import torch
from stable_baselines3 import PPO
from train_first_agent import (
    DT_S,
    MAX_STEPS,
    VALIDATION_SEEDS,
    policy_trials,
    record_stage,
    validation_score,
    write_checkpoint_replays,
)

from optiline.core.track.io import load_track
from optiline.rl.benchmark import benchmark_vehicle
from optiline.rl.env import DrivingEnv


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/rl"))
    parser.add_argument("--track-dir", type=Path, default=Path("tests/fixtures/track"))
    args = parser.parse_args()
    recordings = args.data_dir / "training_recording" / "checkpoint_replays.json"
    archive = json.loads(recordings.read_text("utf-8"))
    if archive["seed"] != VALIDATION_SEEDS[0] or archive["dt_s"] != DT_S:
        raise ValueError("archived rollouts do not match the common replay settings")
    first, warm = archive["stages"][:2]
    stages = [
        {**first, "label": "First attempt · untrained"},
        {**warm, "label": "Warm start · demonstrations"},
    ]

    torch.set_num_threads(1)
    gym_tracks = {
        "circle": load_track(args.track_dir / "circle_r50.json"),
        "oval": load_track(args.track_dir / "oval_100x60.json"),
    }
    captures = {
        name: DrivingEnv(track, benchmark_vehicle(), dt_s=DT_S, max_steps=MAX_STEPS)
        for name, track in gym_tracks.items()
    }
    snapshots = (
        ("first_agent", "evaluation.json", "Saved policy · circle and oval"),
        ("three_track_retraining", "training.json", "Fine-tuned · ellipse added"),
        ("four_track_retraining", "training.json", "Latest · clover added"),
    )
    previous_hash = None
    for folder, manifest_name, label in snapshots:
        run = args.data_dir / folder
        manifest = json.loads((run / manifest_name).read_text("utf-8"))
        checkpoint = run / "policy.zip"
        digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        if digest != manifest["checkpoint_sha256"]:
            raise ValueError(f"{folder} checkpoint digest differs from its manifest")
        if previous_hash is not None and manifest["source_checkpoint_sha256"] != previous_hash:
            raise ValueError(f"{folder} checkpoint lineage differs from the previous policy")
        previous_hash = digest
        model = PPO.load(checkpoint, device="cpu")
        score = validation_score(policy_trials(model, gym_tracks, VALIDATION_SEEDS))
        stage = record_stage(model, captures, gym_tracks, label, score)
        stage["steps"] = (
            manifest["selected_checkpoint_steps"]
            if manifest_name == "evaluation.json"
            else manifest["source_checkpoint_steps"] + manifest["selected_additional_steps"]
        )
        stages.append(stage)

    for name, env in captures.items():
        env.close()
        initial = first["rollouts"][name]["states"][0]
        if any(stage["rollouts"][name]["states"][0] != initial for stage in stages):
            raise ValueError(f"{name} replay starts differ between milestones")
    output = args.data_dir / "policy_history"
    output.mkdir(parents=True, exist_ok=True)
    write_checkpoint_replays(
        output / "checkpoint_replays.json",
        gym_tracks,
        stages,
        validation_seeds=VALIDATION_SEEDS,
        selected_steps=stages[-1]["steps"],
    )
    for stage in stages:
        outcomes = {
            name: (rollout["termination"], rollout["lap_time_s"])
            for name, rollout in stage["rollouts"].items()
        }
        print(stage["label"], stage["validation_completions"], outcomes, flush=True)


if __name__ == "__main__":
    main()
