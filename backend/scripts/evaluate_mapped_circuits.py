"""Evaluate frozen PPO checkpoints and the centreline baseline on mapped circuits."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from evaluate_seven_track_retraining import (
    _paired_delta,
    _summary,
    _trial_record,
    _verify_checkpoint,
)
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
MAX_STEPS = 9_000
EVALUATION_SEEDS = tuple(range(230_000, 230_020))
REPLAY_SEED = 230_000
TRACK_FILES = {
    "silverstone": "silverstone_mapped.json",
    "monaco": "monaco_mapped.json",
    "spa": "spa_mapped.json",
}
POLICY_DIRS = {
    "original_agent": Path("data/rl/first_agent"),
    "three_track_agent": Path("data/rl/three_track_retraining"),
    "four_track_agent": Path("data/rl/four_track_retraining"),
    "five_track_agent": Path("data/rl/five_track_retraining"),
    "six_track_agent": Path("data/rl/six_track_retraining"),
    "seven_track_agent": Path("data/rl/seven_track_retraining"),
}
SCHEMA_VERSION = 1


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


def _evaluate_policy(
    environment: DrivingEnv,
    track: Track,
    policy: Any,
) -> tuple[tuple[BenchmarkTrial, ...], dict[str, Any]]:
    trials: list[BenchmarkTrial] = []
    replay: dict[str, Any] | None = None
    for seed in EVALUATION_SEEDS:
        observation, info = environment.reset(
            seed=seed,
            options={"initial_state": benchmark_start(track, seed)},
        )
        reward_sum = 0.0
        steps = 0
        terminated = False
        truncated = False
        state = info["state"]
        trace = (
            [
                [0.0, state.x_m, state.y_m, state.heading_rad, state.speed_mps, info["progress_m"]],
            ]
            if seed == REPLAY_SEED
            else None
        )
        while not (terminated or truncated):
            action = policy(observation, info)
            observation, reward, terminated, truncated, info = environment.step(
                np.asarray(action, dtype=np.float32),
            )
            reward_sum += reward
            steps += 1
            if trace is not None:
                state = info["state"]
                trace.append(
                    [
                        info["elapsed_s"],
                        state.x_m,
                        state.y_m,
                        state.heading_rad,
                        state.speed_mps,
                        info["progress_m"],
                    ],
                )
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
        if trace is not None:
            replay = {
                "states": trace,
                "termination": info["termination"],
                "lap_time_s": info["lap_time_s"],
            }
    if replay is None:
        raise RuntimeError(f"replay seed {REPLAY_SEED} was not included in evaluation seeds")
    return tuple(trials), replay


def _write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def _verify_unchanged(
    track_hashes: dict[str, str],
    policy_hashes: dict[str, str],
    policy_paths: dict[str, Path],
    manifest_paths: tuple[Path, ...],
    manifest_bytes: tuple[bytes, ...],
) -> None:
    for track_name, filename in TRACK_FILES.items():
        path = Path("tests/fixtures/track") / filename
        if hashlib.sha256(path.read_bytes()).hexdigest() != track_hashes[track_name]:
            raise SystemExit(f"{track_name} fixture changed during evaluation")
    if any(
        hashlib.sha256(path.read_bytes()).hexdigest() != policy_hashes[name]
        for name, path in policy_paths.items()
    ):
        raise SystemExit("a policy checkpoint changed during evaluation")
    if any(
        path.read_bytes() != contents
        for path, contents in zip(manifest_paths, manifest_bytes, strict=True)
    ):
        raise SystemExit("a checkpoint manifest changed during evaluation")


def main() -> None:
    argparse.ArgumentParser(description=__doc__).parse_args()
    output_dir = Path("data/rl/mapped_circuits")
    manifest_paths = tuple(
        directory / ("evaluation.json" if name == "original_agent" else "training.json")
        for name, directory in POLICY_DIRS.items()
    )
    manifest_bytes = tuple(path.read_bytes() for path in manifest_paths)
    manifests = tuple(json.loads(contents) for contents in manifest_bytes)
    policy_paths = {name: directory / "policy.zip" for name, directory in POLICY_DIRS.items()}
    policy_hashes = {
        name: _verify_checkpoint(path, manifests[index], name)
        for index, (name, path) in enumerate(policy_paths.items())
    }
    lineage = list(POLICY_DIRS)
    for index, name in enumerate(lineage[1:], start=1):
        if manifests[index].get("source_checkpoint_sha256") != policy_hashes[lineage[index - 1]]:
            raise SystemExit(f"{name} checkpoint source does not match {lineage[index - 1]}")

    models = {name: PPO.load(path, device="cpu") for name, path in policy_paths.items()}

    def make_policy(name: str):
        model = models[name]

        def act(observation: Float32Array, info: dict[str, Any]) -> Float32Array:
            action, _ = model.predict(observation, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        return act

    policy_functions = {name: make_policy(name) for name in POLICY_DIRS}
    vehicle = benchmark_vehicle()
    training_tracks = _training_tracks(*manifests)
    fixture_hashes: dict[str, str] = {}
    tracks: dict[str, Track] = {}
    for track_name, filename in TRACK_FILES.items():
        path = Path("tests/fixtures/track") / filename
        fixture_sha256 = hashlib.sha256(path.read_bytes()).hexdigest()
        track = load_track(path)
        if any(
            track.track_id == trained_id or fixture_sha256 == trained_sha256
            for trained_id, trained_sha256 in training_tracks
        ):
            raise SystemExit(f"{track_name} mapped fixture matches a training track")
        validation = validate_track(track)
        if not validation.simulation_ready:
            raise SystemExit(f"{track_name} fixture is not simulation-ready")
        fixture_hashes[track_name] = fixture_sha256
        tracks[track_name] = track

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "evaluation_type": "paired corrected mapped-circuit evaluation",
        "status": "running",
        "conditions": {
            "paired": True,
            "seeds": list(EVALUATION_SEEDS),
            "replay_seed": REPLAY_SEED,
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
                "manifest_checkpoint_sha256": manifests[index]["checkpoint_sha256"],
                "source_checkpoint_sha256": manifests[index].get("source_checkpoint_sha256"),
                "selected_checkpoint_steps": manifests[index].get("selected_checkpoint_steps"),
                "selected_additional_steps": manifests[index].get("selected_additional_steps"),
                "additional_training_steps": manifests[index].get("additional_training_steps"),
            }
            for index, name in enumerate(POLICY_DIRS)
        },
        "tracks": {},
    }
    _write_json(output_dir / "evaluation.json", report)

    for track_name, filename in TRACK_FILES.items():
        track_path = Path("tests/fixtures/track") / filename
        track = tracks[track_name]
        path = build_baseline_path(track, sample_count=720)
        controller = CentrelineController(track, vehicle)
        environment = DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
        policies = {**policy_functions, "centreline_baseline": controller}
        trials: dict[str, tuple[BenchmarkTrial, ...]] = {}
        rollouts: dict[str, dict[str, Any]] = {}
        for name, policy in policies.items():
            trials[name], rollouts[name] = _evaluate_policy(environment, track, policy)
        replay = {
            "track": {
                "name": track.name,
                "track_id": track.track_id,
                "track_sha256": fixture_hashes[track_name],
                "outer": track.boundaries.outer.points,
                "inner": track.boundaries.inner.points,
                "gate": {"line": track.start_finish.line, "forward": track.start_finish.forward},
            },
            "dt_s": DT_S,
            "seed": REPLAY_SEED,
            "rollouts": rollouts,
        }
        _verify_unchanged(
            fixture_hashes,
            policy_hashes,
            policy_paths,
            manifest_paths,
            manifest_bytes,
        )
        _write_json(output_dir / f"{track_name}_replay.json", replay)

        track_result = {
            "path": str(track_path),
            "track_id": track.track_id,
            "track_sha256": fixture_hashes[track_name],
            "simulation_ready": True,
            "centreline_length_m": path.length_m,
            "centreline_planner_estimate_s": controller.planned_lap_time_s,
            "summary": {name: _summary(rows) for name, rows in trials.items()},
            "paired_lap_time_delta_s": {
                f"{name}_minus_baseline": _paired_delta(rows, trials["centreline_baseline"])
                for name, rows in trials.items()
                if name != "centreline_baseline"
            }
            | {
                "seven_track_minus_six_track": _paired_delta(
                    trials["seven_track_agent"],
                    trials["six_track_agent"],
                ),
            },
            "trials": {
                name: [_trial_record(trial) for trial in rows] for name, rows in trials.items()
            },
            "replay_path": str(output_dir / f"{track_name}_replay.json"),
        }
        report["tracks"][track_name] = track_result
        report["completed_tracks"] = list(report["tracks"])
        _write_json(output_dir / "evaluation.json", report)
        for method, stats in track_result["summary"].items():
            times = stats["valid_lap_time_s"]
            label = f"{times['mean']:.3f}s" if times["mean"] is not None else "no valid laps"
            print(
                f"{track_name} {method}: {stats['valid_lap_count']}/20 valid, "
                f"mean {label}, terminations={stats['termination_counts']}",
                flush=True,
            )
        print(f"Saved {output_dir / f'{track_name}_replay.json'}", flush=True)

    _verify_unchanged(
        fixture_hashes,
        policy_hashes,
        policy_paths,
        manifest_paths,
        manifest_bytes,
    )
    report["status"] = "complete"
    report["completed_tracks"] = list(TRACK_FILES)
    _write_json(output_dir / "evaluation.json", report)
    print(f"Saved {output_dir / 'evaluation.json'}")


if __name__ == "__main__":
    main()
