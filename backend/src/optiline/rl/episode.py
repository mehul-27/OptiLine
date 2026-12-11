"""Deterministic single-lap episodes over the kinematic bicycle simulation."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Literal

import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.prepared import prep

from optiline.core.simulation.kinematic import normalize_angle_rad, step_kinematic_bicycle
from optiline.core.track.geometry import FloatArray, project_point_to_closed_polyline
from optiline.core.track.schema import Point2D, Track
from optiline.core.track.validation import validate_track
from optiline.core.vehicle.config import VehicleConfig
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.state import VehicleControl, VehicleState

Crossing = Literal["forward", "reverse"]
Termination = Literal["lap_complete", "off_track", "time_limit"]
_GATE_TOLERANCE_M = 1e-9


@dataclass(frozen=True)
class EpisodeStep:
    """State and events at a fixed-step boundary, in SI units.

    Progress is signed centreline distance from reset. Lap time is reported
    only on completion and uses the interpolated start and finish crossings.
    """

    state: VehicleState
    progress_m: float = 0.0
    delta_progress_m: float = 0.0
    elapsed_s: float = 0.0
    crossing: Crossing | None = None
    termination: Termination | None = None
    lap_time_s: float | None = None


class DrivingEpisode:
    """Drive one valid lap or terminate on corridor departure or the step limit.

    The rear axle is the reference point for corridor and gate checks. The
    constructor starts an episode at rest in the middle of the start gate.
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
        if not math.isfinite(dt_s) or dt_s <= 0.0:
            raise ValueError("dt_s must be finite and positive")
        if type(max_steps) is not int or max_steps < 1:
            raise ValueError("max_steps must be a positive integer")

        report = validate_track(track)
        if not report.simulation_ready or report.summary is None:
            codes = ", ".join(sorted({i.code for i in report.issues if i.severity == "error"}))
            raise ValueError(f"track is not simulation-ready: {codes}")

        self._vehicle = vehicle
        self._road_load = road_load
        self._dt_s = dt_s
        self._max_steps = max_steps
        self._centreline = report.summary.centerline
        self._closed_x = np.append(self._centreline[:, 0], self._centreline[0, 0])
        self._closed_y = np.append(self._centreline[:, 1], self._centreline[0, 1])
        self._displacements = np.roll(self._centreline, -1, axis=0) - self._centreline
        self._segment_lengths = np.linalg.norm(self._displacements, axis=1)
        self._arc_lengths = np.concatenate(([0.0], np.cumsum(self._segment_lengths)))
        self._curvature = np.append(report.summary.curvature, report.summary.curvature[0])
        self.track_length_m = float(self._arc_lengths[-1])
        self._corridor = prep(
            Polygon(track.boundaries.outer.points, [track.boundaries.inner.points]),
        )

        first, second = track.start_finish.line
        forward_x, forward_y = track.start_finish.forward
        gate_dx, gate_dy = second[0] - first[0], second[1] - first[1]
        self._gate_length = math.hypot(gate_dx, gate_dy)
        self._gate_origin = first
        self._gate_tangent = (gate_dx / self._gate_length, gate_dy / self._gate_length)
        tx, ty = self._gate_tangent
        orientation = 1.0 if -ty * forward_x + tx * forward_y > 0.0 else -1.0
        self._gate_normal = (-ty * orientation, tx * orientation)
        self._default_state = VehicleState(
            x_m=(first[0] + second[0]) / 2.0,
            y_m=(first[1] + second[1]) / 2.0,
            heading_rad=math.atan2(forward_y, forward_x),
            speed_mps=0.0,
        )
        self.reset()

    def reset(self, initial_state: VehicleState | None = None) -> EpisodeStep:
        """Start at the gate or at a supplied in-corridor rear-axle state.

        A start on the gate starts the lap clock immediately. A start elsewhere
        starts the clock at the first forward crossing.
        """
        state = self._default_state if initial_state is None else initial_state
        position = (state.x_m, state.y_m)
        if state.speed_mps > self._vehicle.max_speed_mps:
            raise ValueError("initial state speed exceeds vehicle max_speed_mps")
        if not self._corridor.covers(Point(position)):
            raise ValueError("initial state is outside the track corridor")

        self._steps = 0
        self._projection = self._project(position)
        on_gate = self._gate_side(position) == 0.0 and self._on_gate_span(position)
        self._lap_start_s = 0.0 if on_gate else None
        self._gate_winding = 0
        self._last = EpisodeStep(state=state)
        return self._last

    def step(self, control: VehicleControl) -> EpisodeStep:
        """Advance one fixed timestep and report progress and episode events."""
        previous = self._last
        if previous.termination is not None:
            raise RuntimeError("reset the episode before stepping after termination")

        state = step_kinematic_bicycle(
            previous.state,
            control,
            self._vehicle,
            self._dt_s,
            road_load=self._road_load,
        )
        return self.advance_state(state)

    def advance_state(self, state: VehicleState) -> EpisodeStep:
        """Record a state produced by another integrator against episode geometry.

        This keeps the progress, finite-gate, corridor-chord and timeout rules
        shared by kinematic and dynamic vehicle simulations.
        """
        previous = self._last
        if previous.termination is not None:
            raise RuntimeError("reset the episode before stepping after termination")
        if state.speed_mps > self._vehicle.max_speed_mps:
            raise ValueError("state speed exceeds vehicle max_speed_mps")
        start = (previous.state.x_m, previous.state.y_m)
        end = (state.x_m, state.y_m)
        self._steps += 1
        elapsed_s = self._steps * self._dt_s
        projection = self._project(end)
        movement = Point(end) if start == end else LineString((start, end))
        if not self._corridor.covers(movement):
            self._projection = projection
            self._last = EpisodeStep(
                state=state,
                progress_m=previous.progress_m,
                elapsed_s=elapsed_s,
                termination="off_track",
            )
            return self._last

        delta = self._progress_delta(projection[0])
        progress = previous.progress_m + delta
        crossing, lap_time = self._check_gate(start, end)
        termination: Termination | None = None
        if lap_time is not None:
            termination = "lap_complete"
        elif self._steps == self._max_steps:
            termination = "time_limit"

        self._projection = projection
        self._last = EpisodeStep(state, progress, delta, elapsed_s, crossing, termination, lap_time)
        return self._last

    def track_features(self, lookahead_m: float) -> tuple[float, float, float]:
        """Return left-positive offset, heading error and curvature ahead in SI units."""
        if not math.isfinite(lookahead_m) or lookahead_m < 0.0:
            raise ValueError("lookahead_m must be finite and non-negative")
        arc_length, projected, segment = self._projection
        dx, dy = self._displacements[segment]
        tangent = math.atan2(dy, dx)
        state = self._last.state
        offset = math.cos(tangent) * (state.y_m - projected[1]) - math.sin(tangent) * (
            state.x_m - projected[0]
        )
        heading_error = normalize_angle_rad(state.heading_rad - tangent)
        ahead = (arc_length + lookahead_m) % self.track_length_m
        curvature = float(np.interp(ahead, self._arc_lengths, self._curvature))
        return float(offset), heading_error, curvature

    @property
    def projected_arc_m(self) -> float:
        """Current rear-axle projection along the validated closed centreline."""
        return self._projection[0]

    def centerline_point_ahead(self, distance_m: float) -> tuple[float, float]:
        """Interpolate the validated centreline at a wrapped distance ahead."""
        if not math.isfinite(distance_m):
            raise ValueError("distance_m must be finite")
        arc = (self._projection[0] + distance_m) % self.track_length_m
        x = float(np.interp(arc, self._arc_lengths, self._closed_x))
        y = float(np.interp(arc, self._arc_lengths, self._closed_y))
        return x, y

    def _project(self, position: Point2D) -> tuple[float, FloatArray, int]:
        projected, segment, fraction, _ = project_point_to_closed_polyline(
            self._centreline, position
        )
        arc_length = self._arc_lengths[segment] + fraction * self._segment_lengths[segment]
        return float(arc_length), projected, segment

    def _progress_delta(self, next_s: float) -> float:
        half = self.track_length_m / 2.0
        return (next_s - self._projection[0] + half) % self.track_length_m - half

    def _gate_side(self, position: Point2D) -> float:
        nx, ny = self._gate_normal
        x, y = self._gate_origin
        distance = nx * (position[0] - x) + ny * (position[1] - y)
        return distance if abs(distance) > _GATE_TOLERANCE_M else 0.0

    def _on_gate_span(self, position: Point2D) -> bool:
        tx, ty = self._gate_tangent
        x, y = self._gate_origin
        distance = tx * (position[0] - x) + ty * (position[1] - y)
        return -_GATE_TOLERANCE_M <= distance <= self._gate_length + _GATE_TOLERANCE_M

    def _check_gate(self, start: Point2D, end: Point2D) -> tuple[Crossing | None, float | None]:
        before, after = self._gate_side(start), self._gate_side(end)
        # Treat contact as the forward side so a step landing on the gate is counted once.
        if (before < 0.0) == (after < 0.0):
            return None, None

        fraction = before / (before - after)
        point = (
            start[0] + fraction * (end[0] - start[0]),
            start[1] + fraction * (end[1] - start[1]),
        )
        if not self._on_gate_span(point):
            return None, None
        if before >= 0.0:
            if self._lap_start_s is not None:
                self._gate_winding -= 1
            return "reverse", None

        time = (self._steps - 1 + fraction) * self._dt_s
        if self._lap_start_s is None:
            self._lap_start_s = time
            return "forward", None

        # Reverse crossings cancel forward recrossings, even if projection jumps.
        self._gate_winding += 1
        lap_time = time - self._lap_start_s if self._gate_winding == 1 else None
        return "forward", lap_time
