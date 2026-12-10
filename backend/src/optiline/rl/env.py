"""Gymnasium interface for deterministic OptiLine driving episodes."""

from __future__ import annotations

import math
from typing import Any

import numpy as np
from gymnasium import Env, spaces
from gymnasium.error import ResetNeeded
from numpy.typing import NDArray

from optiline.core.track.schema import Track
from optiline.core.vehicle.config import VehicleConfig
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.state import VehicleControl, VehicleState
from optiline.rl.episode import DrivingEpisode, EpisodeStep

Float32Array = NDArray[np.float32]
_OFFSET_SCALE_M = 5.0
_CURVATURE_LOOKAHEAD_M = 10.0
_CURVATURE_SCALE_M = 10.0
_TIME_BUDGET_COST = 0.25
_LAP_BONUS = 1.0
_OFF_TRACK_PENALTY = 2.0


class DrivingEnv(Env[Float32Array, Float32Array]):
    """Headless environment with continuous steering and signed acceleration.

    Action order is steering, then acceleration (negative for braking), both
    in [-1, 1]. Observation order is speed fraction, lateral offset, sine and
    cosine of heading error, and curvature ahead. Offset and curvature use
    tanh scaling to keep their observation bounds finite.
    """

    def __init__(
        self,
        track: Track,
        vehicle: VehicleConfig,
        *,
        dt_s: float = 0.05,
        max_steps: int = 10_000,
        road_load: RoadLoadConfig | None = None,
    ) -> None:
        self._episode = DrivingEpisode(
            track,
            vehicle,
            dt_s=dt_s,
            max_steps=max_steps,
            road_load=road_load,
        )
        self._vehicle = vehicle
        self._step_cost = _TIME_BUDGET_COST / max_steps
        self._needs_reset = True
        self.action_space = spaces.Box(-1.0, 1.0, shape=(2,), dtype=np.float32)
        self.observation_space = spaces.Box(
            low=np.array([0.0, -1.0, -1.0, -1.0, -1.0], dtype=np.float32),
            high=1.0,
            dtype=np.float32,
        )

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[Float32Array, dict[str, Any]]:
        """Start at the gate or at a VehicleState supplied as options['initial_state']."""
        super().reset(seed=seed)
        initial_state = None
        if options is not None:
            if options.keys() - {"initial_state"}:
                raise ValueError("only the initial_state reset option is supported")
            initial_state = options.get("initial_state")
            if initial_state is not None and not isinstance(initial_state, VehicleState):
                raise TypeError("initial_state must be a VehicleState")
        result = self._episode.reset(initial_state)
        self._needs_reset = False
        return self._observation(result), self._info(result)

    def step(
        self,
        action: Float32Array,
    ) -> tuple[Float32Array, float, bool, bool, dict[str, Any]]:
        if self._needs_reset:
            raise ResetNeeded("reset the environment before stepping")
        values = np.asarray(action)
        if (
            values.shape != (2,)
            or values.dtype.kind not in "fiu"
            or not np.all(np.isfinite(values) & (values >= -1.0) & (values <= 1.0))
        ):
            raise ValueError("action must contain two finite real values in [-1, 1]")

        steering, longitudinal = map(float, values)
        limit = (
            self._vehicle.max_acceleration_mps2
            if longitudinal >= 0.0
            else self._vehicle.max_braking_mps2
        )
        result = self._episode.step(
            VehicleControl(steering * self._vehicle.max_steering_angle_rad, longitudinal * limit),
        )
        reward = result.delta_progress_m / self._episode.track_length_m - self._step_cost
        if result.termination == "lap_complete":
            reward += _LAP_BONUS
        elif result.termination == "off_track":
            reward -= _OFF_TRACK_PENALTY

        terminated = result.termination in ("lap_complete", "off_track")
        truncated = result.termination == "time_limit"
        self._needs_reset = terminated or truncated
        return self._observation(result), reward, terminated, truncated, self._info(result)

    def _observation(self, result: EpisodeStep) -> Float32Array:
        offset, heading_error, curvature = self._episode.track_features(_CURVATURE_LOOKAHEAD_M)
        return np.array(
            [
                result.state.speed_mps / self._vehicle.max_speed_mps,
                math.tanh(offset / _OFFSET_SCALE_M),
                math.sin(heading_error),
                math.cos(heading_error),
                math.tanh(_CURVATURE_SCALE_M * curvature),
            ],
            dtype=np.float32,
        )

    @staticmethod
    def _info(result: EpisodeStep) -> dict[str, Any]:
        return {
            "state": result.state,
            "progress_m": result.progress_m,
            "delta_progress_m": result.delta_progress_m,
            "elapsed_s": result.elapsed_s,
            "crossing": result.crossing,
            "termination": result.termination,
            "lap_time_s": result.lap_time_s,
        }
