"""Illustrative engine torque curve and automatic gearbox for the dynamic model."""

from __future__ import annotations

import math
from dataclasses import dataclass

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from optiline.core.vehicle.dynamic_config import DynamicVehicleConfig
from optiline.core.vehicle.dynamic_state import DynamicVehicleState
from optiline.core.vehicle.state import VehicleControl

POWERTRAIN_SCHEMA_VERSION = 1


class TorquePoint(BaseModel):
    """One engine torque sample in rpm and newton-metres."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    rpm: float = Field(gt=0.0, allow_inf_nan=False)
    torque_nm: float = Field(alias="torqueNm", gt=0.0, allow_inf_nan=False)


class PowertrainConfig(BaseModel):
    """Engine, gearing and automatic shift thresholds in SI units."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: StrictInt = Field(alias="schemaVersion")
    wheel_radius_m: float = Field(alias="wheelRadiusM", gt=0.0, allow_inf_nan=False)
    driveline_efficiency: float = Field(
        alias="drivelineEfficiency",
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    final_drive_ratio: float = Field(alias="finalDriveRatio", gt=0.0, allow_inf_nan=False)
    drive_force_rear_fraction: float = Field(
        default=0.5,
        alias="driveForceRearFraction",
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )
    idle_rpm: float = Field(alias="idleRpm", gt=0.0, allow_inf_nan=False)
    shift_up_rpm: float = Field(alias="shiftUpRpm", gt=0.0, allow_inf_nan=False)
    shift_down_rpm: float = Field(alias="shiftDownRpm", gt=0.0, allow_inf_nan=False)
    torque_curve: tuple[TorquePoint, ...] = Field(alias="torqueCurve", min_length=2)
    gear_ratios: tuple[float, ...] = Field(alias="gearRatios", min_length=1)

    @model_validator(mode="after")
    def validate_powertrain(self) -> PowertrainConfig:
        if self.schema_version != POWERTRAIN_SCHEMA_VERSION:
            raise ValueError(f"unsupported powertrain schemaVersion: {self.schema_version}")
        rpms = [point.rpm for point in self.torque_curve]
        if rpms != sorted(rpms) or len(set(rpms)) != len(rpms):
            raise ValueError("torqueCurve rpm values must be strictly increasing")
        if self.shift_down_rpm >= self.shift_up_rpm:
            raise ValueError("shiftDownRpm must be less than shiftUpRpm")
        if self.shift_down_rpm < self.idle_rpm:
            raise ValueError("shiftDownRpm must not be below idleRpm")
        if any(not math.isfinite(ratio) or ratio <= 0.0 for ratio in self.gear_ratios):
            raise ValueError("gearRatios must be finite and positive")
        if any(a <= b for a, b in zip(self.gear_ratios, self.gear_ratios[1:], strict=False)):
            raise ValueError("gearRatios must be strictly decreasing")
        return self

    def torque_at_rpm(self, rpm: float) -> float:
        """Linearly interpolate engine torque, clamping beyond curve endpoints."""
        if not math.isfinite(rpm):
            raise ValueError("rpm must be finite")
        if rpm <= self.torque_curve[0].rpm:
            return self.torque_curve[0].torque_nm
        if rpm >= self.torque_curve[-1].rpm:
            return self.torque_curve[-1].torque_nm
        for left, right in zip(self.torque_curve, self.torque_curve[1:], strict=False):
            if left.rpm <= rpm <= right.rpm:
                fraction = (rpm - left.rpm) / (right.rpm - left.rpm)
                return left.torque_nm + fraction * (right.torque_nm - left.torque_nm)
        raise RuntimeError("torque interpolation failed")


@dataclass(frozen=True)
class PowertrainState:
    """Automatic gearbox state; gear numbers are one-based."""

    gear: int = 1

    def __post_init__(self) -> None:
        if type(self.gear) is not int or self.gear < 1:
            raise ValueError("gear must be a positive integer")


@dataclass(frozen=True)
class PowertrainSample:
    """Engine and gearbox telemetry for one simulated control interval."""

    gear: int
    engine_rpm: float
    engine_torque_nm: float
    throttle: float
    available_acceleration_mps2: float
    delivered_acceleration_mps2: float
    shifted: bool


def engine_rpm(
    speed_mps: float,
    gear: int,
    config: PowertrainConfig,
) -> float:
    """Return engine rpm from speed and the engaged overall ratio, with idle floor."""
    if not math.isfinite(speed_mps) or speed_mps < 0.0:
        raise ValueError("speed_mps must be finite and non-negative")
    if type(gear) is not int or not 1 <= gear <= len(config.gear_ratios):
        raise ValueError("gear is outside the configured range")
    wheel_rad_s = speed_mps / config.wheel_radius_m
    crank_rad_s = wheel_rad_s * config.gear_ratios[gear - 1] * config.final_drive_ratio
    return max(config.idle_rpm, crank_rad_s * 60.0 / (2.0 * math.pi))


def advance_powertrain(
    vehicle_state: DynamicVehicleState,
    control: VehicleControl,
    vehicle: DynamicVehicleConfig,
    state: PowertrainState,
    config: PowertrainConfig,
) -> tuple[PowertrainState, PowertrainSample]:
    """Choose one gear and derive torque-limited acceleration and telemetry.

    Positive longitudinal control is an acceleration request. It is applied
    unchanged below drivetrain capacity and limited by available wheel torque
    above it. Negative control remains a physical braking deceleration; zero
    control coasts while the automatic gearbox still shifts from engine rpm.
    """
    if state.gear > len(config.gear_ratios):
        raise ValueError("powertrain state gear exceeds configured gear count")
    requested_gear = state.gear
    current_rpm = engine_rpm(vehicle_state.v_x_mps, requested_gear, config)
    shifted = False
    if current_rpm >= config.shift_up_rpm and requested_gear < len(config.gear_ratios):
        next_gear = requested_gear + 1
        next_rpm = engine_rpm(vehicle_state.v_x_mps, next_gear, config)
        if next_rpm > config.shift_down_rpm:
            requested_gear = next_gear
            shifted = True
    elif current_rpm <= config.shift_down_rpm and requested_gear > 1:
        next_gear = requested_gear - 1
        next_rpm = engine_rpm(vehicle_state.v_x_mps, next_gear, config)
        if next_rpm < config.shift_up_rpm:
            requested_gear = next_gear
            shifted = True

    rpm = engine_rpm(vehicle_state.v_x_mps, requested_gear, config)
    torque = config.torque_at_rpm(rpm)
    available = min(
        vehicle.max_acceleration_mps2,
        torque
        * config.gear_ratios[requested_gear - 1]
        * config.final_drive_ratio
        * config.driveline_efficiency
        / (config.wheel_radius_m * vehicle.mass_kg),
    )
    if control.longitudinal_acceleration_mps2 > 0.0:
        delivered = min(control.longitudinal_acceleration_mps2, available)
        throttle = delivered / available if available > 0.0 else 0.0
    else:
        delivered = control.longitudinal_acceleration_mps2
        throttle = 0.0
    return (
        PowertrainState(gear=requested_gear),
        PowertrainSample(
            gear=requested_gear,
            engine_rpm=rpm,
            engine_torque_nm=torque,
            throttle=throttle,
            available_acceleration_mps2=available,
            delivered_acceleration_mps2=delivered,
            shifted=shifted,
        ),
    )
