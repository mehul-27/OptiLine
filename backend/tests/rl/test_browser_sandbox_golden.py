from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest

from optiline.core.planning.path import build_baseline_path
from optiline.core.track.io import load_track
from optiline.core.track.validation import validate_track
from optiline.core.vehicle.config import VehicleConfig
from optiline.core.vehicle.road_load import ROAD_LOAD_PRESETS, RoadLoadConfig
from optiline.rl.benchmark import CentrelineController, benchmark_start, benchmark_vehicle
from optiline.rl.env import DrivingEnv

PROJECT_ROOT = Path(__file__).resolve().parents[3]
FIXTURE_PATH = PROJECT_ROOT / "frontend" / "public" / "sandbox" / "silverstone.json"
TRACK_PATH = PROJECT_ROOT / "backend" / "tests" / "fixtures" / "track" / "silverstone_mapped.json"


@pytest.fixture(scope="module")
def fixture_data() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def test_fixture_exports_authoritative_geometry_and_benchmark_start(fixture_data: dict) -> None:
    track = load_track(TRACK_PATH)
    report = validate_track(track)
    path = build_baseline_path(track, sample_count=720)

    assert fixture_data["schemaVersion"] == 1
    assert fixture_data["trackId"] == track.track_id
    assert fixture_data["seed"] == 230_000
    assert fixture_data["dtS"] == 0.1
    assert fixture_data["maxSteps"] == 9_000
    assert fixture_data["centerline"]["points"] == report.summary.centerline.tolist()
    assert fixture_data["centerline"]["curvature"] == report.summary.curvature.tolist()
    assert len(fixture_data["centerline"]["points"]) == 4096
    assert len(fixture_data["baselinePath"]["samples"]) == 721
    assert fixture_data["baselinePath"]["lengthM"] == pytest.approx(path.length_m)

    exported_start = fixture_data["initialState"]
    expected_start = benchmark_start(track, fixture_data["seed"])
    assert exported_start == {
        "x": expected_start.x_m,
        "y": expected_start.y_m,
        "heading": expected_start.heading_rad,
        "speed": expected_start.speed_mps,
    }
    assert fixture_data["vehicle"] == {
        "wheelbaseM": 2.5,
        "maxSteeringAngleRad": 0.55,
        "maxAccelerationMps2": 3.0,
        "maxBrakingMps2": 6.0,
    }


@pytest.mark.parametrize("cap_mps", [12.0, 20.0, 32.0])
def test_browser_baseline_matches_python_golden(fixture_data: dict, cap_mps: float) -> None:
    track = load_track(TRACK_PATH)
    values = benchmark_vehicle().model_dump(mode="python")
    values["max_speed_mps"] = cap_mps
    vehicle = VehicleConfig.model_validate(values)
    environment = DrivingEnv(
        track, vehicle, dt_s=fixture_data["dtS"], max_steps=fixture_data["maxSteps"]
    )
    observation, info = environment.reset(
        seed=fixture_data["seed"],
        options={"initial_state": benchmark_start(track, fixture_data["seed"])},
    )
    controller = CentrelineController(track, vehicle)
    golden = fixture_data["golden"]["baselineByCap"][f"{cap_mps:g}"]
    expected_by_step = {sample["step"]: sample for sample in golden["snapshots"]}

    def check_snapshot(step: int) -> None:
        expected = expected_by_step[step]
        state = info["state"]
        np.testing.assert_allclose(
            [state.x_m, state.y_m, state.heading_rad, state.speed_mps],
            [
                expected["state"]["x"],
                expected["state"]["y"],
                expected["state"]["heading"],
                expected["state"]["speed"],
            ],
            rtol=0.0,
            atol=1e-9,
        )
        np.testing.assert_array_equal(
            observation, np.asarray(expected["observation"], dtype=np.float32)
        )
        assert info["progress_m"] == pytest.approx(expected["progressM"], abs=1e-9)
        assert info["crossing"] == expected["crossing"]
        assert info["termination"] == expected["termination"]

    check_snapshot(0)
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = controller(observation, info)
        observation, _, terminated, truncated, info = environment.step(
            np.asarray(action, dtype=np.float32)
        )
        steps += 1
        if steps in expected_by_step:
            check_snapshot(steps)

    assert not truncated
    assert info["termination"] == golden["termination"] == "lap_complete"
    assert steps == golden["steps"]
    assert info["progress_m"] == pytest.approx(golden["progressM"], abs=1e-9)
    assert info["lap_time_s"] == pytest.approx(golden["lapTimeS"], abs=1e-9)


@pytest.mark.parametrize(
    ("setup_id", "cap_mps"),
    [("standard", 12.0), ("standard", 20.0), ("standard", 32.0), ("low_drag", 32.0)],
)
def test_road_load_browser_baseline_matches_python_golden(
    fixture_data: dict,
    setup_id: str,
    cap_mps: float,
) -> None:
    track = load_track(TRACK_PATH)
    vehicle_values = benchmark_vehicle().model_dump(mode="python")
    vehicle_values["max_speed_mps"] = cap_mps
    vehicle = VehicleConfig.model_validate(vehicle_values)
    road_load = RoadLoadConfig.model_validate(fixture_data["setups"][setup_id])
    assert road_load == ROAD_LOAD_PRESETS[setup_id]
    environment = DrivingEnv(
        track,
        vehicle,
        dt_s=fixture_data["dtS"],
        max_steps=fixture_data["maxSteps"],
        road_load=road_load,
    )
    observation, info = environment.reset(
        seed=fixture_data["seed"],
        options={"initial_state": benchmark_start(track, fixture_data["seed"])},
    )
    controller = CentrelineController(track, vehicle, road_load=road_load)
    golden = fixture_data["golden"]["roadLoadBySetup"][setup_id][f"{cap_mps:g}"]
    assert golden["setupId"] == setup_id
    expected_by_step = {sample["step"]: sample for sample in golden["snapshots"]}

    def check_snapshot(step: int, previous_action: np.ndarray) -> None:
        expected = expected_by_step[step]
        state = info["state"]
        np.testing.assert_allclose(
            [state.x_m, state.y_m, state.heading_rad, state.speed_mps],
            [
                expected["state"]["x"],
                expected["state"]["y"],
                expected["state"]["heading"],
                expected["state"]["speed"],
            ],
            rtol=0.0,
            atol=1e-9,
        )
        np.testing.assert_array_equal(
            observation, np.asarray(expected["observation"], dtype=np.float32)
        )
        np.testing.assert_array_equal(
            previous_action, np.asarray(expected["action"], dtype=np.float32)
        )
        assert info["progress_m"] == pytest.approx(expected["progressM"], abs=1e-9)
        assert info["crossing"] == expected["crossing"]
        assert info["termination"] == expected["termination"]

    zero_action = np.zeros(2, dtype=np.float32)
    check_snapshot(0, zero_action)
    steps = 0
    terminated = truncated = False
    while not (terminated or truncated):
        action = np.asarray(controller(observation, info), dtype=np.float32)
        observation, _, terminated, truncated, info = environment.step(action)
        steps += 1
        if steps in expected_by_step:
            check_snapshot(steps, action)

    assert not truncated
    assert info["termination"] == golden["termination"] == "lap_complete"
    assert steps == golden["steps"]
    assert info["progress_m"] == pytest.approx(golden["progressM"], abs=1e-9)
    assert info["lap_time_s"] == pytest.approx(golden["lapTimeS"], abs=1e-9)

    if setup_id == "standard" and cap_mps == 12.0:
        assert any(
            sample["state"]["speed"] >= cap_mps - 1e-4 and sample["action"][1] > 1e-3
            for sample in golden["snapshots"]
        )
