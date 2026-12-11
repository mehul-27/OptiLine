"""Optional validated geometry and lateral load-transfer split for four wheels."""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

DOUBLE_TRACK_SCHEMA_VERSION = 1


class DoubleTrackConfig(BaseModel):
    """Front/rear wheel spacing and roll-moment allocation, in SI units."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: StrictInt = Field(alias="schemaVersion")
    front_track_width_m: float = Field(alias="frontTrackWidthM", gt=0.0, allow_inf_nan=False)
    rear_track_width_m: float = Field(alias="rearTrackWidthM", gt=0.0, allow_inf_nan=False)
    front_roll_distribution: float = Field(
        alias="frontRollDistribution",
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def check_version(self) -> DoubleTrackConfig:
        if self.schema_version != DOUBLE_TRACK_SCHEMA_VERSION:
            raise ValueError(f"unsupported double-track schemaVersion: {self.schema_version}")
        return self
