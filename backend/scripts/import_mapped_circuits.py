"""Convert a planar ordered circuit centreline into a synthetic Track fixture."""

from __future__ import annotations

import argparse
import json
import math
import re
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any

import numpy as np
from shapely.geometry import LineString, Polygon

from optiline.core.planning.path import build_baseline_path
from optiline.core.track.io import save_track
from optiline.core.track.schema import (
    SCHEMA_VERSION,
    Boundary,
    Calibration,
    StartFinish,
    Track,
    TrackBoundaries,
)
from optiline.core.track.validation import validate_track


def _sample_svg_path(data: str, spacing: float) -> np.ndarray:
    tokens = re.findall(r"[A-Za-z]|[-+]?(?:\d*\.\d+|\d+\.?\d*)(?:[eE][-+]?\d+)?", data)
    points: list[tuple[float, float]] = []
    index = 0
    command = ""
    current = np.zeros(2, dtype=np.float64)
    start = np.zeros(2, dtype=np.float64)

    def values(count: int) -> list[float]:
        nonlocal index
        if index + count > len(tokens):
            raise ValueError("truncated SVG path command")
        result = [float(value) for value in tokens[index : index + count]]
        if any(token.isalpha() for token in tokens[index : index + count]):
            raise ValueError("missing numeric SVG path value")
        index += count
        return result

    def point_pair() -> np.ndarray:
        return np.asarray(values(2), dtype=np.float64)

    while index < len(tokens):
        if tokens[index].isalpha():
            command = tokens[index]
            index += 1
        if command == "Z":
            if np.linalg.norm(current - start) > 1e-9:
                points.append((float(start[0]), float(start[1])))
            current = start.copy()
            command = ""
            continue
        if command == "M":
            current = point_pair()
            start = current.copy()
            points.append((float(current[0]), float(current[1])))
            command = "L"
        elif command == "L":
            endpoint = point_pair()
            distance = float(np.linalg.norm(endpoint - current))
            count = max(1, math.ceil(distance / spacing))
            for fraction in np.linspace(0.0, 1.0, count + 1)[1:]:
                sample = current + fraction * (endpoint - current)
                points.append((float(sample[0]), float(sample[1])))
            current = endpoint
        elif command == "C":
            control1, control2, endpoint = np.asarray(values(6), dtype=np.float64).reshape(3, 2)
            control_length = float(
                np.linalg.norm(control1 - current)
                + np.linalg.norm(control2 - control1)
                + np.linalg.norm(endpoint - control2),
            )
            count = max(2, math.ceil(control_length / spacing))
            origin = current.copy()
            for fraction in np.linspace(0.0, 1.0, count + 1)[1:]:
                inverse = 1.0 - fraction
                sample = (
                    inverse**3 * origin
                    + 3.0 * inverse**2 * fraction * control1
                    + 3.0 * inverse * fraction**2 * control2
                    + fraction**3 * endpoint
                )
                points.append((float(sample[0]), float(sample[1])))
            current = endpoint
        else:
            raise ValueError(f"unsupported SVG path command {command!r}; expected M/L/C/Z")

    return np.asarray(points, dtype=np.float64)


def _load_svg(path: Path, spacing: float = 0.5) -> tuple[np.ndarray, dict[str, Any]]:
    root = ET.parse(path).getroot()
    group = next(
        (node for node in root.iter() if node.tag.rsplit("}", maxsplit=1)[-1] == "g"),
        None,
    )
    path_node = next(
        (node for node in root.iter() if node.tag.rsplit("}", maxsplit=1)[-1] == "path"),
        None,
    )
    if path_node is None or not path_node.get("d"):
        raise ValueError("SVG must contain one path with a d attribute")
    if any(
        node.tag.rsplit("}", maxsplit=1)[-1] == "path"
        for node in root.iter()
        if node is not path_node
    ):
        raise ValueError("SVG import currently requires exactly one path")

    transform_text = group.get("transform", "") if group is not None else ""
    translation = np.zeros(2, dtype=np.float64)
    rotation = 0.0
    for operation, arguments in re.findall(r"(translate|rotate)\s*\(([^)]*)\)", transform_text):
        numbers = [float(value) for value in re.findall(r"[-+]?(?:\d*\.\d+|\d+\.?\d*)", arguments)]
        if operation == "translate":
            if not numbers:
                raise ValueError("SVG translate transform requires coordinates")
            translation = np.asarray((numbers[0], numbers[1] if len(numbers) > 1 else 0.0))
        else:
            if len(numbers) != 1:
                raise ValueError("SVG rotate transform must contain one angle")
            rotation = math.radians(numbers[0])

    points = _sample_svg_path(path_node.attrib["d"], spacing)
    cosine, sine = math.cos(rotation), math.sin(rotation)
    rotation_matrix = np.asarray(((cosine, -sine), (sine, cosine)))
    points = points @ rotation_matrix.T + translation
    points[:, 1] *= -1.0  # convert SVG's y-down coordinates to OptiLine's y-up system
    if np.linalg.norm(points[0] - points[-1]) <= 1e-9:
        points = points[:-1]
    if len(points) < 8:
        raise ValueError("SVG path is too short to form a closed circuit")
    source_line = LineString(np.vstack((points, points[0])))
    if not source_line.is_simple or source_line.length <= 0.0:
        raise ValueError("transformed SVG path must be a simple closed loop")
    area = _signed_area(points)
    return points, {
        "svg_transform": transform_text,
        "coordinate_conversion": "SVG transform applied, then y axis reflected into x-right/y-up",
        "source_direction": "counter-clockwise" if area > 0 else "clockwise",
        "sample_spacing_source_units": spacing,
        "sampled_point_count": len(points),
    }


def _resample_closed(points: np.ndarray, count: int) -> np.ndarray:
    vectors = np.roll(points, -1, axis=0) - points
    lengths = np.linalg.norm(vectors, axis=1)
    cumulative = np.concatenate(([0.0], np.cumsum(lengths)))
    targets = np.linspace(0.0, cumulative[-1], count, endpoint=False)
    indices = np.searchsorted(cumulative, targets, side="right") - 1
    indices = np.clip(indices, 0, len(points) - 1)
    fractions = (targets - cumulative[indices]) / lengths[indices]
    return points[indices] + fractions[:, None] * vectors[indices]


def _smooth_closed(points: np.ndarray, weight: float, passes: int) -> np.ndarray:
    smoothed = points.copy()
    for _ in range(passes):
        smoothed += weight * (
            np.roll(smoothed, 1, axis=0) + np.roll(smoothed, -1, axis=0) - 2.0 * smoothed
        )
    return smoothed


def _signed_area(points: np.ndarray) -> float:
    following = np.roll(points, -1, axis=0)
    return 0.5 * float(
        np.sum(points[:, 0] * following[:, 1] - following[:, 0] * points[:, 1]),
    )


def minimum_radius_m(centerline: np.ndarray) -> float:
    previous = np.roll(centerline, 4, axis=0)
    following = np.roll(centerline, -4, axis=0)
    first = np.linalg.norm(centerline - previous, axis=1)
    second = np.linalg.norm(following - centerline, axis=1)
    chord = np.linalg.norm(following - previous, axis=1)
    cross = (centerline[:, 0] - previous[:, 0]) * (following[:, 1] - previous[:, 1]) - (
        centerline[:, 1] - previous[:, 1]
    ) * (following[:, 0] - previous[:, 0])
    denominator = first * second * chord
    curvature = np.divide(
        2.0 * cross,
        denominator,
        out=np.zeros_like(cross),
        where=denominator > 1e-12,
    )
    nonzero = np.abs(curvature) > 1e-9
    return float(np.min(1.0 / np.abs(curvature[nonzero]))) if np.any(nonzero) else math.inf


def make_track(
    source_points: np.ndarray,
    *,
    track_id: str,
    name: str,
    source: str,
    target_length_m: float,
    width_m: float,
    sample_count: int,
    smoothing: float,
    smoothing_passes: int,
    gate_fraction: float,
) -> tuple[Track, dict[str, float]]:
    if not math.isfinite(target_length_m) or target_length_m <= 0.0:
        raise ValueError("target length must be finite and positive")
    if not math.isfinite(width_m) or width_m <= 0.0:
        raise ValueError("corridor width must be finite and positive")
    if sample_count < 64:
        raise ValueError("sample count must be at least 64")
    if not 0.0 <= smoothing <= 0.45:
        raise ValueError("smoothing weight must be between 0 and 0.45")
    if smoothing_passes < 0:
        raise ValueError("smoothing passes must be non-negative")
    if not 0.0 <= gate_fraction < 1.0:
        raise ValueError("gate fraction must be in [0, 1)")

    source_samples = _resample_closed(source_points, sample_count)
    gate_index = round(gate_fraction * sample_count) % sample_count
    source_samples = np.roll(source_samples, -gate_index, axis=0)
    smoothed = _smooth_closed(source_samples, smoothing, smoothing_passes)
    smoothed = _resample_closed(smoothed, sample_count)
    source_length = float(
        np.linalg.norm(np.roll(smoothed, -1, axis=0) - smoothed, axis=1).sum(),
    )
    scale = target_length_m / source_length
    origin = smoothed.mean(axis=0)
    centerline = (smoothed - origin) * scale
    fidelity_source = (source_points - origin) * scale

    centerline_line = LineString(np.vstack((centerline, centerline[0])))
    fidelity_line = LineString(np.vstack((fidelity_source, fidelity_source[0])))
    max_deviation = float(centerline_line.hausdorff_distance(fidelity_line))

    forward_differences = np.roll(centerline, -1, axis=0) - np.roll(centerline, 1, axis=0)
    tangent_lengths = np.linalg.norm(forward_differences, axis=1)
    if np.any(tangent_lengths <= 1e-10):
        raise ValueError("smoothed route has a degenerate tangent")
    tangents = forward_differences / tangent_lengths[:, None]
    left_normals = np.column_stack((-tangents[:, 1], tangents[:, 0]))
    ccw = _signed_area(centerline) > 0.0
    inward = left_normals if ccw else -left_normals
    half_width = width_m / 2.0
    inner_points = centerline + inward * half_width
    outer_points = centerline - inward * half_width

    outer_polygon = Polygon(outer_points)
    inner_polygon = Polygon(inner_points)
    if not outer_polygon.is_valid or not inner_polygon.is_valid:
        raise ValueError("chosen width creates a self-intersecting boundary")
    if not outer_polygon.contains(inner_polygon):
        raise ValueError("chosen width does not form a contained inner corridor")

    # The source's ordered direction is the direction of travel; normalizing
    # the boundaries reverses them as needed without changing the gate vector.
    outer_order = outer_points if ccw else outer_points[::-1]
    inner_order = inner_points[::-1] if ccw else inner_points
    first = outer_points[0]
    second = inner_points[0]
    translation = (-float(origin[0] * scale), -float(origin[1] * scale))
    reference_distance = float(np.linalg.norm(source_points[1] - source_points[0]) * scale)
    if reference_distance <= 1e-10:
        raise ValueError("source calibration reference points are degenerate")

    track = Track(
        schema_version=SCHEMA_VERSION,
        track_id=track_id,
        name=name,
        units="m",
        boundaries=TrackBoundaries(
            outer=Boundary(points=[tuple(point) for point in outer_order]),
            inner=Boundary(points=[tuple(point) for point in inner_order]),
        ),
        start_finish=StartFinish(
            line=(tuple(first), tuple(second)),
            forward=tuple(tangents[0]),
        ),
        calibration=Calibration(
            status="calibrated",
            method="known_distance",
            scale_m_per_unit=scale,
            rotation_rad=0.0,
            translation=translation,
            reference_points=(tuple(source_points[0]), tuple(source_points[1])),
            reference_distance_m=reference_distance,
            source=(
                f"{source}; uniformly scaled to the published {target_length_m:g} m lap length; "
                f"gate at source lap fraction {gate_fraction:.6f}; not a survey-grade measurement"
            ),
        ),
    )
    report = validate_track(track)
    if not report.simulation_ready:
        codes = sorted({issue.code for issue in report.issues if issue.severity == "error"})
        raise ValueError(f"generated geometry is not simulation-ready: {', '.join(codes)}")
    baseline = build_baseline_path(track, sample_count=720)
    metrics = {
        "source_length_units": source_length,
        "scale_m_per_source_unit": scale,
        "target_length_m": target_length_m,
        "baseline_length_m": baseline.length_m,
        "max_source_deviation_m": max_deviation,
        "min_width_m": report.summary.min_width_m if report.summary else 0.0,
        "max_width_m": report.summary.max_width if report.summary else 0.0,
        "sample_count": sample_count,
        "baseline_sample_count": 720,
        "gate_fraction": gate_fraction,
        "minimum_radius_m": minimum_radius_m(centerline),
    }
    return track, metrics


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path, help="single-path circuit SVG")
    parser.add_argument("output", type=Path, help="output Track JSON path")
    parser.add_argument("--track-id", required=True)
    parser.add_argument("--name", required=True)
    parser.add_argument("--source", help="source attribution; defaults to original SVG filename")
    parser.add_argument("--length-m", required=True, type=float)
    parser.add_argument("--width-m", required=True, type=float)
    parser.add_argument("--samples", type=int, default=1440)
    parser.add_argument("--smoothing", type=float, default=0.12)
    parser.add_argument("--smoothing-passes", type=int, default=3)
    parser.add_argument("--gate-fraction", type=float, default=0.0)
    parser.add_argument("--metrics-output", type=Path)
    args = parser.parse_args()
    if args.input.suffix.lower() != ".svg":
        parser.error("input must be an SVG file")
    points, source_info = _load_svg(args.input)
    source_text = (
        f"{args.source or args.input.name}; SVG transform={source_info['svg_transform']}; "
        f"{source_info['coordinate_conversion']}; route order="
        f"{source_info['source_direction']}; sampled at "
        f"{source_info['sample_spacing_source_units']} source units"
    )
    print(json.dumps(source_info, indent=2))
    track, metrics = make_track(
        points,
        track_id=args.track_id,
        name=args.name,
        source=source_text,
        target_length_m=args.length_m,
        width_m=args.width_m,
        sample_count=args.samples,
        smoothing=args.smoothing,
        smoothing_passes=args.smoothing_passes,
        gate_fraction=args.gate_fraction,
    )
    save_track(track, args.output)
    if args.metrics_output:
        args.metrics_output.parent.mkdir(parents=True, exist_ok=True)
        args.metrics_output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), **metrics}, indent=2))


if __name__ == "__main__":
    main()
