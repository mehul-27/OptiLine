"""Optional static-load combined-slip tyre capacity configuration."""

from __future__ import annotations

import math

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

TYRE_GRIP_SCHEMA_VERSION = 1


class TyreGripConfig(BaseModel):
    """Tyre friction and optional normal-load sensitivity, in SI units."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: StrictInt = Field(alias="schemaVersion")
    mu: float = Field(gt=0.0, allow_inf_nan=False)
    gravity_mps2: float = Field(alias="gravityMps2", gt=0.0, allow_inf_nan=False)
    front_static_load_fraction: float = Field(
        alias="frontStaticLoadFraction",
        gt=0.0,
        lt=1.0,
        allow_inf_nan=False,
    )
    center_of_gravity_height_m: float = Field(
        default=0.0,
        alias="centerOfGravityHeightM",
        ge=0.0,
        allow_inf_nan=False,
    )
    load_sensitivity_exponent: float = Field(
        default=0.0,
        alias="loadSensitivityExponent",
        ge=0.0,
        le=0.5,
        allow_inf_nan=False,
    )
    reference_mass_kg: float | None = Field(
        default=None,
        alias="referenceMassKg",
        gt=0.0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_grip_config(self) -> TyreGripConfig:
        if self.schema_version != TYRE_GRIP_SCHEMA_VERSION:
            raise ValueError(f"unsupported tyre-grip schemaVersion: {self.schema_version}")
        if self.load_sensitivity_exponent > 0.0 and self.reference_mass_kg is None:
            raise ValueError("load sensitivity requires a fixed referenceMassKg")
        return self


def effective_tyre_mu(
    nominal_mu: float,
    normal_load_n: float,
    reference_load_n: float,
    load_sensitivity_exponent: float,
) -> float:
    """Scale nominal friction by the normalized tyre load.

    The power law represents decreasing friction efficiency as normal load
    rises. Clamp the adjustment outside the calibrated neighborhood so the
    simplified model remains numerically bounded.
    """
    if normal_load_n <= 0.0:
        return 0.0
    load_ratio = max(normal_load_n / reference_load_n, 0.1)
    multiplier = min(1.5, max(0.5, math.pow(load_ratio, -load_sensitivity_exponent)))
    return nominal_mu * multiplier


def tyre_force_limit_n(
    tyre_grip: TyreGripConfig,
    normal_load_n: float,
    reference_wheel_load_n: float,
) -> float:
    """Return the wheel's combined-force limit at its current normal load."""
    if normal_load_n <= 0.0:
        return 0.0
    if tyre_grip.load_sensitivity_exponent == 0.0:
        return tyre_grip.mu * normal_load_n
    return (
        effective_tyre_mu(
            tyre_grip.mu,
            normal_load_n,
            reference_wheel_load_n,
            tyre_grip.load_sensitivity_exponent,
        )
        * normal_load_n
    )
