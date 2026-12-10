from __future__ import annotations

import math

import numpy as np
import pytest
from gymnasium.error import ResetNeeded
from gymnasium.utils.env_checker import check_env

from optiline.core.planning.path import build_baseline_path
from optiline.core.vehicle.config import VEHICLE_SCHEMA_VERSION, VehicleConfig
from optiline.core.vehicle.state import VehicleState
from optiline.rl.env import DrivingEnv
from tests.fixtures.track_builders import make_circle_track, make_oval_track


def make_vehicle() -> VehicleConfig:
    return VehicleConfig(
        schema_version=VEHICLE_SCHEMA_VERSION,
        name="RL environment test vehicle",
        model_type="kinematic_bicycle",
        wheelbase_m=2.5,
        max_steering_angle_rad=0.6,
        max_acceleration_mps2=5.0,
        max_braking_mps2=10.0,
        max_speed_mps=50.0,
    )


@pytest.fixture(params=[make_circle_track(count=360), make_oval_track(count=720)])
def track(request):
    return request.param


def test_environment_satisfies_gymnasium_api(track) -> None:
    environment = DrivingEnv(track, make_vehicle(), max_steps=20_000)
    check_env(environment, skip_render_check=True)


def test_actions_observation_and_reward_use_declared_contract() -> None:
    track = make_circle_track(count=360)
    max_steps = 100
    environment = DrivingEnv(track, make_vehicle(), dt_s=0.05, max_steps=max_steps)
    observation, _ = environment.reset(seed=7)

    assert environment.action_space.shape == (2,)
    assert environment.action_space.dtype == np.float32
    assert observation.shape == (5,)
    assert observation.dtype == np.float32
    assert environment.observation_space.contains(observation)

    next_observation, reward, terminated, truncated, info = environment.step(
        np.asarray([0.0, 1.0], dtype=np.float32),
    )
    track_length = build_baseline_path(track, sample_count=360).length_m
    expected_reward = info["delta_progress_m"] / track_length
    expected_reward -= 0.25 / max_steps
    assert reward == pytest.approx(expected_reward)
    assert not terminated
    assert not truncated
    assert info["state"].speed_mps == pytest.approx(0.25)
    assert info["elapsed_s"] == pytest.approx(0.05)
    assert next_observation.dtype == np.float32
    assert environment.observation_space.contains(next_observation)


def test_track_relative_features_and_configured_braking() -> None:
    vehicle = make_vehicle()
    environment = DrivingEnv(make_circle_track(count=360), vehicle)
    state = VehicleState(x_m=55.0, y_m=0.0, heading_rad=math.pi / 2, speed_mps=5.0)
    observation, _ = environment.reset(options={"initial_state": state})
    np.testing.assert_allclose(
        observation, [0.1, math.tanh(-1.0), 0.0, 1.0, math.tanh(0.2)], atol=0.015
    )

    _, _, _, _, info = environment.step(np.array([0.5, -1.0], dtype=np.float32))
    expected_speed = 5.0 - vehicle.max_braking_mps2 * 0.05
    expected_turn = (
        expected_speed / vehicle.wheelbase_m * math.tan(vehicle.max_steering_angle_rad / 2) * 0.05
    )
    assert info["state"].speed_mps == pytest.approx(expected_speed)
    assert info["state"].heading_rad == pytest.approx(state.heading_rad + expected_turn)


def test_reset_with_same_seed_is_repeatable(track) -> None:
    environment = DrivingEnv(track, make_vehicle(), max_steps=100)
    first_observation, first_info = environment.reset(seed=123)
    first_result = environment.step(np.asarray([0.2, 0.5], dtype=np.float32))
    second_observation, second_info = environment.reset(seed=123)
    second_result = environment.step(np.asarray([0.2, 0.5], dtype=np.float32))

    np.testing.assert_array_equal(first_observation, second_observation)
    assert first_info["state"] == second_info["state"]
    np.testing.assert_array_equal(first_result[0], second_result[0])
    assert first_result[1:] == second_result[1:]


def test_lap_completion_and_off_track_termination(track) -> None:
    path = build_baseline_path(track, sample_count=720)
    samples = np.asarray([(item.x_m, item.y_m) for item in path.samples[:-1]])
    curvatures = np.asarray([item.curvature_1_per_m for item in path.samples[:-1]])
    gate_x = sum(point[0] for point in track.start_finish.line) / 2.0
    gate_y = sum(point[1] for point in track.start_finish.line) / 2.0
    state = VehicleState(
        x_m=gate_x,
        y_m=gate_y,
        heading_rad=math.atan2(track.start_finish.forward[1], track.start_finish.forward[0]),
        speed_mps=5.0,
    )
    environment = DrivingEnv(track, make_vehicle(), dt_s=0.05, max_steps=20_000)
    observation, info = environment.reset(options={"initial_state": state})
    assert environment.observation_space.contains(observation)

    for _ in range(20_000):
        current = info["state"]
        nearest = int(np.argmin(np.linalg.norm(samples - (current.x_m, current.y_m), axis=1)))
        steering = math.atan(make_vehicle().wheelbase_m * curvatures[nearest])
        observation, reward, terminated, truncated, info = environment.step(
            np.asarray([steering / make_vehicle().max_steering_angle_rad, 0.0], dtype=np.float32),
        )
        assert environment.observation_space.contains(observation)
        if terminated or truncated:
            break

    assert terminated
    assert not truncated
    assert info["termination"] == "lap_complete"
    assert info["crossing"] == "forward"
    assert info["lap_time_s"] is not None
    assert reward == pytest.approx(1 + info["delta_progress_m"] / path.length_m - 0.25 / 20_000)

    start = path.samples[0]
    speed_mps = 10.0
    environment = DrivingEnv(
        track,
        make_vehicle(),
        dt_s=2.0 * abs(start.x_m) / speed_mps,
        max_steps=10,
    )
    environment.reset(
        options={
            "initial_state": VehicleState(
                x_m=start.x_m,
                y_m=start.y_m,
                heading_rad=math.pi,
                speed_mps=speed_mps,
            ),
        },
    )
    _, reward, terminated, truncated, info = environment.step(
        np.zeros(2, dtype=np.float32),
    )
    assert terminated
    assert not truncated
    assert info["termination"] == "off_track"
    assert reward == pytest.approx(-2.0 - 0.25 / 10)


def test_step_limit_uses_truncation() -> None:
    environment = DrivingEnv(make_circle_track(count=360), make_vehicle(), max_steps=1)
    environment.reset()
    _, reward, terminated, truncated, info = environment.step(np.zeros(2, dtype=np.float32))

    assert not terminated
    assert truncated
    assert info["termination"] == "time_limit"
    assert reward == pytest.approx(-0.25)

    with pytest.raises(ResetNeeded):
        environment.step(np.zeros(2, dtype=np.float32))


def test_malformed_action_is_rejected() -> None:
    environment = DrivingEnv(make_circle_track(count=360), make_vehicle())
    environment.reset()

    with pytest.raises(ValueError, match="two finite real values"):
        environment.step(np.zeros(1, dtype=np.float32))
