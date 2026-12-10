from __future__ import annotations

import math

import numpy as np
import pytest

from optiline.core.planning.path import build_baseline_path
from optiline.core.vehicle.config import VEHICLE_SCHEMA_VERSION, VehicleConfig
from optiline.core.vehicle.state import VehicleControl, VehicleState
from optiline.rl.episode import DrivingEpisode
from tests.fixtures.track_builders import make_circle_track, make_oval_track


def make_vehicle() -> VehicleConfig:
    return VehicleConfig(
        schema_version=VEHICLE_SCHEMA_VERSION,
        name="episode test vehicle",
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


def test_progress_and_forward_finish_crossing_on_circle_and_oval(track) -> None:
    path = build_baseline_path(track, sample_count=720)
    samples = np.asarray([(item.x_m, item.y_m) for item in path.samples[:-1]])
    curvature = np.asarray([item.curvature_1_per_m for item in path.samples[:-1]])
    start_x = sum(point[0] for point in track.start_finish.line) / 2.0
    start_y = sum(point[1] for point in track.start_finish.line) / 2.0
    state = VehicleState(
        x_m=start_x,
        y_m=start_y,
        heading_rad=math.atan2(track.start_finish.forward[1], track.start_finish.forward[0]),
        speed_mps=5.0,
    )
    episode = DrivingEpisode(track, make_vehicle(), dt_s=0.05, max_steps=20_000)
    result = episode.reset(state)
    assert result.termination is None

    last_progress = result.progress_m
    for _ in range(20_000):
        distances = np.linalg.norm(samples - (result.state.x_m, result.state.y_m), axis=1)
        nearest = int(np.argmin(distances))
        steering = math.atan(make_vehicle().wheelbase_m * curvature[nearest])
        result = episode.step(
            VehicleControl(steering_angle_rad=steering, longitudinal_acceleration_mps2=0.0)
        )
        assert result.progress_m >= last_progress - 1e-9
        last_progress = result.progress_m
        if result.termination is not None:
            break

    assert result.termination == "lap_complete"
    assert result.crossing == "forward"
    assert result.progress_m >= episode.track_length_m * 0.99
    assert result.lap_time_s is not None and result.lap_time_s > 0.0


def test_leaving_the_start_line_does_not_count_as_a_crossing(track) -> None:
    episode = DrivingEpisode(track, make_vehicle(), dt_s=0.05)
    result = episode.reset()
    result = episode.step(
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=1.0)
    )
    assert result.crossing is None
    assert result.termination is None


def test_first_forward_crossing_from_custom_start_arms_lap_clock(track) -> None:
    gate_x = sum(point[0] for point in track.start_finish.line) / 2.0
    gate_y = sum(point[1] for point in track.start_finish.line) / 2.0
    forward_x, forward_y = track.start_finish.forward
    episode = DrivingEpisode(track, make_vehicle(), dt_s=0.2)
    episode.reset(
        VehicleState(
            x_m=gate_x - forward_x * 0.5,
            y_m=gate_y - forward_y * 0.5,
            heading_rad=math.atan2(forward_y, forward_x),
            speed_mps=5.0,
        ),
    )
    result = episode.step(
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0),
    )
    assert result.crossing == "forward"
    assert result.termination is None
    assert result.lap_time_s is None


def test_reverse_crossing_does_not_finish_lap(track) -> None:
    gate_x = sum(point[0] for point in track.start_finish.line) / 2.0
    gate_y = sum(point[1] for point in track.start_finish.line) / 2.0
    forward_x, forward_y = track.start_finish.forward
    episode = DrivingEpisode(track, make_vehicle(), dt_s=0.05)
    episode.reset(
        VehicleState(
            x_m=gate_x + forward_x,
            y_m=gate_y + forward_y,
            heading_rad=math.atan2(-forward_y, -forward_x),
            speed_mps=5.0,
        ),
    )
    for _ in range(10):
        result = episode.step(
            VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0),
        )
        if result.crossing is not None:
            break
    assert result.crossing == "reverse"
    assert result.termination != "lap_complete"


def test_wrong_way_departure_and_tight_forward_recross_do_not_finish() -> None:
    track = make_circle_track(count=360)
    gate_x = sum(point[0] for point in track.start_finish.line) / 2.0
    gate_y = sum(point[1] for point in track.start_finish.line) / 2.0
    episode = DrivingEpisode(track, make_vehicle(), dt_s=0.05, max_steps=100)
    episode.reset(
        VehicleState(x_m=gate_x, y_m=gate_y, heading_rad=-math.pi / 2.0, speed_mps=3.0),
    )

    crossings = []
    for _ in range(100):
        result = episode.step(
            VehicleControl(steering_angle_rad=0.55, longitudinal_acceleration_mps2=0.0),
        )
        if result.crossing is not None:
            crossings.append(result.crossing)
        if len(crossings) == 2 or result.termination is not None:
            break

    assert crossings == ["reverse", "forward"]
    assert result.termination is None
    assert result.lap_time_s is None


def test_infinite_gate_line_crossing_outside_oval_gate_span_is_ignored() -> None:
    track = make_oval_track(count=720)
    episode = DrivingEpisode(track, make_vehicle(), dt_s=0.2)
    episode.reset(
        VehicleState(x_m=-80.0, y_m=0.5, heading_rad=-math.pi / 2.0, speed_mps=5.0),
    )
    result = episode.step(
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0),
    )
    assert result.crossing is None
    assert result.termination is None
    assert result.progress_m > 0.0


def test_timeout_requires_reset_before_stepping_again() -> None:
    episode = DrivingEpisode(make_circle_track(count=360), make_vehicle(), max_steps=1)
    result = episode.step(
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0),
    )
    assert result.termination == "time_limit"

    with pytest.raises(RuntimeError, match="reset"):
        episode.step(VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0))

    assert episode.reset().termination is None


def test_chord_through_inner_hole_terminates_off_track(track) -> None:
    start = build_baseline_path(track, sample_count=720).samples[0]
    speed_mps = 10.0
    dt_s = 2.0 * abs(start.x_m) / speed_mps
    episode = DrivingEpisode(track, make_vehicle(), dt_s=dt_s)
    episode.reset(
        VehicleState(x_m=start.x_m, y_m=start.y_m, heading_rad=math.pi, speed_mps=speed_mps),
    )
    result = episode.step(
        VehicleControl(steering_angle_rad=0.0, longitudinal_acceleration_mps2=0.0)
    )
    assert result.termination == "off_track"
    assert result.delta_progress_m == 0.0
