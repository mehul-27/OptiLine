"""Optional coefficient-area model for aerodynamic downforce."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

DOWNFORCE_SCHEMA_VERSION = 1


class DownforceConfig(BaseModel):
    """Illustrative downforce coefficient-area and axle balance in SI units."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: StrictInt = Field(alias="schemaVersion")
    coefficient_area_m2: float = Field(alias="coefficientAreaM2", ge=0.0, allow_inf_nan=False)
    front_balance: float = Field(alias="frontBalance", ge=0.0, le=1.0, allow_inf_nan=False)
    air_density_kg_m3: float = Field(
        alias="airDensityKgM3",
        gt=0.0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def check_version(self) -> DownforceConfig:
        if self.schema_version != DOWNFORCE_SCHEMA_VERSION:
            raise ValueError(f"unsupported downforce schemaVersion: {self.schema_version}")
        return self

    def total_downforce_n(self, speed_mps: float) -> float:
        """Return ``0.5 * rho * coefficient_area * speed**2`` in newtons."""
        import math

        if not math.isfinite(speed_mps):
            raise ValueError("speed_mps must be finite")
        speed = max(speed_mps, 0.0)
        return 0.5 * self.air_density_kg_m3 * self.coefficient_area_m2 * speed * speed
