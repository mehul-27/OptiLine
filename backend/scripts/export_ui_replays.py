"""Export deterministic mapped-circuit runs for the static frontend replay UI."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
from stable_baselines3 import PPO

from optiline.core.planning.path import build_baseline_path
from optiline.core.track.io import load_track
from optiline.core.track.validation import validate_track
from optiline.core.vehicle.config import VehicleConfig
from optiline.rl.benchmark import CentrelineController, benchmark_start, benchmark_vehicle
from optiline.rl.env import DrivingEnv, Float32Array

PROJECT_ROOT = Path(__file__).resolve().parents[2]
SEED = 230_000
DT_S = 0.1
MAX_STEPS = 9_000
AGENT_CAP_MPS = 12.0
BASELINE_CAP_MPS = 12.0
FAST_BASELINE_CAP_MPS = 32.0
TRACKS = (
    ("silverstone", "silverstone_mapped.json", "Silverstone", "silverstone.json"),
    ("monaco", "monaco_mapped.json", "Monaco", "monaco.json"),
    ("spa", "spa_mapped.json", "Spa-Francorchamps", "spa.json"),
)


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _vehicle_for_cap(cap_mps: float) -> VehicleConfig:
    base = benchmark_vehicle()
    values = base.model_dump(mode="python")
    values["max_speed_mps"] = cap_mps
    vehicle = VehicleConfig.model_validate(values)
    if any(
        getattr(vehicle, name) != value
        for name, value in base.model_dump(mode="python").items()
        if name != "max_speed_mps"
    ):
        raise AssertionError("speed cap was not the only changed vehicle field")
    return vehicle


def _number(value: float, digits: int) -> float:
    return round(float(value), digits)


def _frame(
    elapsed_s: float,
    state: Any,
    throttle: float,
    brake: float,
    progress_m: float,
) -> list[float]:
    return [
        _number(elapsed_s, 1),
        _number(state.x_m, 3),
        _number(state.y_m, 3),
        _number(state.heading_rad, 5),
        _number(state.speed_mps, 3),
        _number(throttle, 3),
        _number(brake, 3),
        _number(progress_m, 3),
    ]


def _rollout(
    track: Any,
    vehicle: VehicleConfig,
    policy: Any,
    *,
    label: str,
    cap_mps: float,
    policy_sha256: str | None = None,
) -> dict[str, Any]:
    environment = DrivingEnv(track, vehicle, dt_s=DT_S, max_steps=MAX_STEPS)
    observation, info = environment.reset(
        seed=SEED,
        options={"initial_state": benchmark_start(track, SEED)},
    )
    state = info["state"]
    frames = [_frame(0.0, state, 0.0, 0.0, float(info["progress_m"]))]
    terminated = False
    truncated = False
    while not (terminated or truncated):
        action = np.asarray(policy(observation, info), dtype=np.float32)
        longitudinal = float(action[1])
        throttle = max(longitudinal, 0.0)
        brake = max(-longitudinal, 0.0)
        observation, _, terminated, truncated, info = environment.step(action)
        state = info["state"]
        frames.append(
            _frame(
                float(info["elapsed_s"]),
                state,
                throttle,
                brake,
                float(info["progress_m"]),
            ),
        )

    lap_time = info["lap_time_s"]
    result = {
        "label": label,
        "speedCapMps": cap_mps,
        "outcome": info["termination"],
        "lapTime": _number(lap_time, 4) if lap_time is not None else None,
        "frames": frames,
    }
    if policy_sha256 is not None:
        result["policySha256"] = policy_sha256
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=PROJECT_ROOT / "frontend" / "public" / "replays",
    )
    args = parser.parse_args()

    backend = PROJECT_ROOT / "backend"
    policy_path = backend / "data" / "rl" / "seven_track_retraining" / "policy.zip"
    policy_manifest_path = backend / "data" / "rl" / "seven_track_retraining" / "training.json"
    policy_manifest = json.loads(policy_manifest_path.read_text(encoding="utf-8"))
    policy_sha256 = _sha256(policy_path)
    if policy_sha256 != policy_manifest.get("checkpoint_sha256"):
        raise RuntimeError("seven-track PPO checkpoint does not match training manifest")
    model = PPO.load(policy_path, device="cpu")

    tracks_manifest: list[dict[str, Any]] = []
    replay_bytes: list[int] = []
    for track_name, filename, display_name, replay_filename in TRACKS:
        track_path = backend / "tests" / "fixtures" / "track" / filename
        track_hash = _sha256(track_path)
        track = load_track(track_path)
        validation = validate_track(track)
        if not validation.simulation_ready:
            raise RuntimeError(f"{track_name} mapped fixture is not simulation-ready")
        agent_vehicle = _vehicle_for_cap(AGENT_CAP_MPS)
        baseline_vehicle = _vehicle_for_cap(BASELINE_CAP_MPS)
        fast_vehicle = _vehicle_for_cap(FAST_BASELINE_CAP_MPS)

        def agent_policy(observation: Float32Array, info: dict[str, Any]) -> np.ndarray:
            action, _ = model.predict(observation, deterministic=True)
            return np.asarray(action, dtype=np.float32)

        baseline_controller = CentrelineController(track, baseline_vehicle)
        fast_controller = CentrelineController(track, fast_vehicle)
        agent_run = _rollout(
            track,
            agent_vehicle,
            agent_policy,
            label="7-track PPO",
            cap_mps=AGENT_CAP_MPS,
            policy_sha256=policy_sha256,
        )
        baseline_run = _rollout(
            track,
            baseline_vehicle,
            baseline_controller,
            label="M4.1 centreline baseline",
            cap_mps=BASELINE_CAP_MPS,
        )
        fast_run = _rollout(
            track,
            fast_vehicle,
            fast_controller,
            label="M4.1 centreline baseline · 32 m/s cap",
            cap_mps=FAST_BASELINE_CAP_MPS,
        )
        path = build_baseline_path(track, sample_count=720)
        replay = {
            "schemaVersion": 1,
            "seed": SEED,
            "name": display_name,
            "trackId": track.track_id,
            "dt": DT_S,
            "lengthM": _number(path.length_m, 3),
            "trackSha256": track_hash,
            "track": {
                "outer": [[_number(x, 2), _number(y, 2)] for x, y in track.boundaries.outer.points],
                "inner": [[_number(x, 2), _number(y, 2)] for x, y in track.boundaries.inner.points],
                "gate": {
                    "line": [[_number(x, 3), _number(y, 3)] for x, y in track.start_finish.line],
                    "forward": [
                        _number(track.start_finish.forward[0], 6),
                        _number(track.start_finish.forward[1], 6),
                    ],
                },
            },
            "runs": {
                "agent": agent_run,
                "baseline": baseline_run,
                "fastBaseline": fast_run,
            },
        }
        serialized = json.dumps(replay, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
        output_path = args.output_dir / replay_filename
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(serialized + "\n", encoding="utf-8")
        replay_bytes.append(output_path.stat().st_size)
        tracks_manifest.append(
            {
                "id": track.track_id,
                "name": display_name,
                "file": replay_filename,
                "lengthM": replay["lengthM"],
                "trackSha256": track_hash,
            },
        )
        print(
            f"{track_name}: agent {agent_run['outcome']}, "
            f"baseline {baseline_run['outcome']}, "
            f"32 m/s baseline {fast_run['outcome']}, "
            f"{len(agent_run['frames'])}/{len(baseline_run['frames'])}/"
            f"{len(fast_run['frames'])} frames",
            flush=True,
        )

    manifest = {
        "schemaVersion": 1,
        "seed": SEED,
        "dt": DT_S,
        "maxSteps": MAX_STEPS,
        "commandSemantics": (
            "Frame pose/speed are the state at timestamp t. Throttle/brake are normalized "
            "commands applied over the preceding [t-dt,t] interval; t=0 has zero commands. "
            "Lap time is interpolated at the finish crossing; the last pose is the final "
            "native simulation sample."
        ),
        "frameFields": [
            "tSeconds",
            "xMeters",
            "yMeters",
            "headingRadians",
            "speedMetersPerSecond",
            "throttleNormalized",
            "brakeNormalized",
            "progressMeters",
        ],
        "speedCapsMps": {
            "agent": AGENT_CAP_MPS,
            "baseline": BASELINE_CAP_MPS,
            "fastBaseline": FAST_BASELINE_CAP_MPS,
        },
        "agentPolicy": {
            "label": "7-track PPO",
            "checkpointSha256": policy_sha256,
            "manifestPath": "backend/data/rl/seven_track_retraining/training.json",
            "manifestCheckpointSha256": policy_manifest.get("checkpoint_sha256"),
        },
        "tracks": tracks_manifest,
    }
    manifest_path = args.output_dir / "manifest.json"
    manifest_path.parent.mkdir(parents=True, exist_ok=True)
    manifest_path.write_text(
        json.dumps(manifest, separators=(",", ":"), ensure_ascii=False, allow_nan=False) + "\n",
        encoding="utf-8",
    )
    total_bytes = sum(replay_bytes) + manifest_path.stat().st_size
    print(f"Saved {manifest_path}; total replay bundle {total_bytes} bytes", flush=True)


if __name__ == "__main__":
    main()
