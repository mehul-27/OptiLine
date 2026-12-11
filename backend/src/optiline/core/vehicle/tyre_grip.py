"""Optional static-load combined-slip tyre capacity configuration."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

TYRE_GRIP_SCHEMA_VERSION = 1


class TyreGripConfig(BaseModel):
    """Illustrative per-axle friction-circle parameters, in SI units."""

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

    @model_validator(mode="after")
    def check_version(self) -> TyreGripConfig:
        if self.schema_version != TYRE_GRIP_SCHEMA_VERSION:
            raise ValueError(f"unsupported tyre-grip schemaVersion: {self.schema_version}")
        return self
