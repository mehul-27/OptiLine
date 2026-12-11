"""Optional aerodynamic and rolling road-load model for kinematic vehicles."""

from __future__ import annotations

import json
import math
from importlib.resources import files
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

ROAD_LOAD_SCHEMA_VERSION = 1


class RoadLoadConfig(BaseModel):
    """Versioned illustrative road-load coefficients in SI units."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: StrictInt = Field(alias="schemaVersion")
    mass_kg: float = Field(alias="massKg", gt=0.0, allow_inf_nan=False)
    gravity_mps2: float = Field(alias="gravityMps2", gt=0.0, allow_inf_nan=False)
    air_density_kg_m3: float = Field(alias="airDensityKgM3", gt=0.0, allow_inf_nan=False)
    drag_coefficient: float = Field(alias="dragCoefficient", ge=0.0, allow_inf_nan=False)
    frontal_area_m2: float = Field(alias="frontalAreaM2", gt=0.0, allow_inf_nan=False)
    rolling_resistance_coefficient: float = Field(
        alias="rollingResistanceCoefficient",
        ge=0.0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def check_version(self) -> RoadLoadConfig:
        if self.schema_version != ROAD_LOAD_SCHEMA_VERSION:
            raise ValueError(f"unsupported road-load schemaVersion: {self.schema_version}")
        return self

    def resistance_acceleration_mps2(
        self,
        speed_mps: float,
        *,
        mass_kg: float | None = None,
    ) -> float:
        """Return rolling plus aerodynamic resistance as forward deceleration."""
        if not math.isfinite(speed_mps) or speed_mps < 0.0:
            raise ValueError("speed_mps must be finite and non-negative")
        reference_mass_kg = self.mass_kg if mass_kg is None else mass_kg
        if not math.isfinite(reference_mass_kg) or reference_mass_kg <= 0.0:
            raise ValueError("mass_kg must be finite and positive")
        if speed_mps == 0.0:
            return 0.0
        rolling_force_n = (
            self.rolling_resistance_coefficient * reference_mass_kg * self.gravity_mps2
        )
        drag_force_n = (
            0.5
            * self.air_density_kg_m3
            * self.drag_coefficient
            * self.frontal_area_m2
            * speed_mps
            * speed_mps
        )
        return (rolling_force_n + drag_force_n) / reference_mass_kg


def load_road_load_presets() -> tuple[int, dict[str, RoadLoadConfig], dict[str, Any]]:
    """Load the checked-in versioned presets and provenance metadata."""
    resource = files(__package__).joinpath("road_load_presets.json")
    document = json.loads(resource.read_text(encoding="utf-8"))
    schema_version = document.get("schemaVersion")
    if schema_version != ROAD_LOAD_SCHEMA_VERSION:
        raise ValueError(f"unsupported road-load preset document version: {schema_version}")
    raw_presets = document.get("presets")
    if not isinstance(raw_presets, dict) or not raw_presets:
        raise ValueError("road-load preset document must contain presets")
    presets = {name: RoadLoadConfig.model_validate(config) for name, config in raw_presets.items()}
    return (
        schema_version,
        presets,
        {
            "description": document["description"],
            "model": document["model"],
            "sources": document["sources"],
        },
    )


ROAD_LOAD_PRESET_SCHEMA_VERSION, ROAD_LOAD_PRESETS, ROAD_LOAD_PROVENANCE = load_road_load_presets()
