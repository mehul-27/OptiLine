"""Versioned named vehicle data and centered ballast transformations."""

from __future__ import annotations

import math
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, StrictInt, model_validator

from optiline.core.vehicle.double_track import DoubleTrackConfig
from optiline.core.vehicle.downforce import DownforceConfig
from optiline.core.vehicle.dynamic_config import DynamicVehicleConfig
from optiline.core.vehicle.powertrain import PowertrainConfig
from optiline.core.vehicle.road_load import RoadLoadConfig
from optiline.core.vehicle.tyre_grip import TyreGripConfig

VEHICLE_PRESET_SCHEMA_VERSION = 1

MAZDA_MX5_2024_SPORT_ID = "mazda-mx5-2024-sport"

MAZDA_SPEC_SOURCE_URL = (
    "https://filecache.mediaroom.com/mr5mr_mazdausa2/223524/download/"
    "2024%20MX-5%20Spec%20Deck.pdf#page=10"
)

MAZDA_TOP_SPEED_SOURCE_URL = (
    "https://media-assets.mazda.eu/raw/upload/mazdauk/globalassets/uk/pdfs/fy159/"
    "p2/4.09.24/mx-5/mx-5-price-and-spec-sept-2024.pdf#page=19"
)

PASSENGER_TYRE_LOAD_SENSITIVITY_SOURCE_URL = (
    "https://www.mdpi.com/2076-3417/15/22/12269#sec3dot3-applsci-15-12269"
)

RB19_2023_SOURCE_URL = "https://global.honda/en/F1/machine/2023_RedBullRB19/"

RB19_2023_POWER_UNIT_SOURCE_URL = "https://global.honda/en/POWEREDbyHONDA/2023_Honda_rbpth001/"

RB19_2023_ID = "red-bull-rb19-2023"

PORSCHE_911_GT3_RS_ID = "porsche-911-gt3-rs-992"

TOYOTA_GR86_ID = "toyota-gr86-6mt"

PORSCHE_911_GT3_RS_SOURCE_URL = "https://newsroom.porsche.com/dam/jcr%3A1d390f77-93c3-49c0-89c7-634f5f02b26a/S22_3515_en.pdf#page=1"

TOYOTA_GR86_SOURCE_URL = (
    "https://media.toyota.co.uk/wp-content/uploads/sites/5/pdf/230123M-GR86-Press-Pack.pdf#page=16"
)

RB19_2023_FIA_SPEED_TRAP_URL = (
    "https://www.fia.com/sites/default/files/2023_11_gbr_f1_q0_timing_"
    "qualifyingsessionmaximumspeeds_v01.pdf#page=1"
)

FIA_2023_TECHNICAL_REGULATIONS_URL = (
    "https://www.fia.com/sites/default/files/fia_2023_formula_1_technical_regulations_-_"
    "issue_6_-_2023-04-25.pdf"
)

TYRE_LOAD_SENSITIVITY_RESEARCH_URL = "https://doi.org/10.1080/00423114.2015.1093150"


class NamedVehiclePreset(BaseModel):
    """A measured-spec anchored vehicle preset with explicit estimates."""

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_version: StrictInt = Field(alias="schemaVersion")

    car_id: str = Field(alias="carId", min_length=1)

    name: str = Field(min_length=1)

    year: StrictInt

    trim: str = Field(min_length=1)

    source_url: str = Field(alias="sourceUrl", min_length=1)

    published_specs: dict[str, Any] = Field(alias="publishedSpecs")

    estimated_assumptions: dict[str, Any] = Field(alias="estimatedAssumptions")

    dynamic_vehicle: DynamicVehicleConfig = Field(alias="dynamicVehicle")

    grip_config: TyreGripConfig = Field(alias="gripConfig")

    downforce_config: DownforceConfig = Field(alias="downforceConfig")

    double_track_config: DoubleTrackConfig = Field(alias="doubleTrackConfig")

    powertrain_config: dict[str, Any] = Field(alias="powertrainConfig")

    road_load_config: RoadLoadConfig = Field(alias="roadLoadConfig")

    drive_force_rear_fraction: float = Field(
        alias="driveForceRearFraction",
        ge=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    peak_power_kw: float = Field(alias="peakPowerKw", gt=0.0, allow_inf_nan=False)

    default_grip_mu: float = Field(alias="defaultGripMu", gt=0.0, allow_inf_nan=False)

    reference_top_speed_mps: float = Field(
        alias="referenceTopSpeedMps",
        gt=0.0,
        allow_inf_nan=False,
    )

    reference_top_speed_source_url: str = Field(
        alias="referenceTopSpeedSourceUrl",
        min_length=1,
    )

    tyre_load_sensitivity_source_url: str = Field(
        alias="tyreLoadSensitivitySourceUrl",
        min_length=1,
    )

    grip_planner_reserve_fraction: float = Field(
        alias="gripPlannerReserveFraction",
        gt=0.0,
        le=1.0,
        allow_inf_nan=False,
    )

    speed_planner_lookahead_m: float = Field(
        alias="speedPlannerLookaheadM",
        ge=0.0,
        le=500.0,
        allow_inf_nan=False,
    )

    stock_gear_setup_id: str = Field(alias="stockGearSetupId", min_length=1)

    steering_lookahead_time_s: float = Field(
        default=1.4,
        alias="steeringLookaheadTimeS",
        gt=0.0,
        le=5.0,
        allow_inf_nan=False,
    )

    rolling_start_speed_mps: float | None = Field(
        default=None,
        alias="rollingStartSpeedMps",
        gt=0.0,
        allow_inf_nan=False,
    )

    @model_validator(mode="after")
    def validate_preset(self) -> NamedVehiclePreset:

        if self.schema_version != VEHICLE_PRESET_SCHEMA_VERSION:
            raise ValueError(f"unsupported vehicle preset schemaVersion: {self.schema_version}")

        if self.grip_config.mu != self.default_grip_mu:
            raise ValueError("gripConfig.mu must match defaultGripMu")

        if self.double_track_config.schema_version != 1:
            raise ValueError("unsupported doubleTrackConfig version")

        if (
            self.rolling_start_speed_mps is not None
            and self.rolling_start_speed_mps > self.dynamic_vehicle.max_speed_mps
        ):
            raise ValueError("rollingStartSpeedMps must not exceed maxSpeedMps")

        if not math.isclose(
            self.drive_force_rear_fraction,
            float(self.powertrain_config.get("driveForceRearFraction", -1.0)),
        ):
            raise ValueError("driveForceRearFraction must match powertrainConfig")

        setup_ids = self.powertrain_config.get("finalDriveBySetup", {})

        if not isinstance(setup_ids, dict) or self.stock_gear_setup_id not in setup_ids:
            raise ValueError("stockGearSetupId must be present in finalDriveBySetup")

        return self

    def powertrain_for_setup(self, setup_id: str) -> PowertrainConfig:
        """Return a validated powertrain config with one named final drive."""

        final_drive_by_setup = self.powertrain_config.get("finalDriveBySetup")

        if not isinstance(final_drive_by_setup, dict) or setup_id not in final_drive_by_setup:
            raise ValueError(f"unknown powertrain setup: {setup_id}")

        values = {
            key: value
            for key, value in self.powertrain_config.items()
            if key != "finalDriveBySetup"
        }

        values["finalDriveRatio"] = final_drive_by_setup[setup_id]

        return PowertrainConfig.model_validate(values)


MAZDA_MX5_2024_SPORT = NamedVehiclePreset.model_validate(
    {
        "schemaVersion": 1,
        "carId": MAZDA_MX5_2024_SPORT_ID,
        "name": "2024 Mazda MX-5 Miata Sport 6MT",
        "year": 2024,
        "trim": "Sport 6MT soft top",
        "sourceUrl": MAZDA_SPEC_SOURCE_URL,
        "publishedSpecs": {
            "curbWeightLb": 2368.0,
            "curbMassKg": 2368.0 * 0.45359237,
            "frontWeightDistributionFraction": 0.52,
            "rearWeightDistributionFraction": 0.48,
            "peakPowerHp": 181.0,
            "peakPowerRpm": 7000.0,
            "peakTorqueLbFt": 151.0,
            "peakTorqueRpm": 4000.0,
            "redlineRpm": 7500.0,
            "gearRatios": [5.087, 2.991, 2.035, 1.594, 1.286, 1.0],
            "stockFinalDriveRatio": 2.866,
            "wheelbaseIn": 90.9,
            "frontTrackIn": 58.9,
            "rearTrackIn": 59.17,
            "tireSize": "P195/50R16",
            "driveLayout": "front-engine rear-wheel drive",
            "ukRoadsterReferenceTopSpeedMph": 136.0,
        },
        "estimatedAssumptions": {
            "yawInertiaKgM2": 1200.0,
            "frontCorneringStiffnessNPerRad": 80000.0,
            "rearCorneringStiffnessNPerRad": 80000.0,
            "centerOfGravityHeightM": 0.45,
            "frontRollDistribution": 0.55,
            "drivelineEfficiency": 0.90,
            "aeroDragCoefficient": 0.41,
            "frontalAreaM2": 2.0,
            "rollingResistanceCoefficient": 0.012,
            "tyreLoadSensitivity": (
                "Power-law exponent 0.107 proxies a published passenger-car dry-"
                "concrete fit; it is not a measured MX-5 Sport tyre parameter."
            ),
            "topSpeedCalibration": (
                "Drag coefficient times frontal area is calibrated so the modeled "
                "stock gearbox approaches the published 136 mph roadster top speed."
            ),
            "corneringGripCalibration": (
                "Estimated mu 0.90 is informed by a comparable 2024 MX-5 Club soft-top "
                "0.92 g skidpad result. Skidpad acceleration is not a direct tyre "
                "friction measurement and Sport tyres may differ."
            ),
            "torqueCurveInterpolation": (
                "Linear segments; 151 lb-ft at 4000 rpm is a published anchor, "
                "184.13 Nm at 7000 rpm is derived from published 181 hp, "
                "and remaining torque points are illustrative estimates."
            ),
            "centerBallast": (
                "Added as a point mass at the existing CG; it leaves yaw inertia, "
                "CG location, axle distances and static distribution unchanged."
            ),
        },
        "dynamicVehicle": {
            "schema_version": 1,
            "name": "2024 Mazda MX-5 Miata Sport 6MT (illustrative model)",
            "model_type": "dynamic_single_track",
            "mass_kg": 2368.0 * 0.45359237,
            "yaw_inertia_kg_m2": 1200.0,
            "front_axle_distance_m": 0.48 * 90.9 * 0.0254,
            "rear_axle_distance_m": 0.52 * 90.9 * 0.0254,
            "front_cornering_stiffness_n_per_rad": 80000.0,
            "rear_cornering_stiffness_n_per_rad": 80000.0,
            "max_steering_angle_rad": 0.55,
            "max_acceleration_mps2": 8.0,
            "max_braking_mps2": 10.5,
            "max_speed_mps": 65.0,
            "low_speed_transition_start_mps": 2.0,
            "low_speed_transition_end_mps": 4.0,
        },
        "gripConfig": {
            "schemaVersion": 1,
            "mu": 0.90,
            "gravityMps2": 9.80665,
            "frontStaticLoadFraction": 0.52,
            "centerOfGravityHeightM": 0.45,
            "loadSensitivityExponent": 0.107,
            "referenceMassKg": 2368.0 * 0.45359237,
        },
        "downforceConfig": {
            "schemaVersion": 1,
            "coefficientAreaM2": 0.0,
            "frontBalance": 0.40,
            "airDensityKgM3": 1.225,
        },
        "doubleTrackConfig": {
            "schemaVersion": 1,
            "frontTrackWidthM": 58.9 * 0.0254,
            "rearTrackWidthM": 59.17 * 0.0254,
            "frontRollDistribution": 0.55,
        },
        "powertrainConfig": {
            "schemaVersion": 1,
            "wheelRadiusM": 0.3007,
            "drivelineEfficiency": 0.90,
            "driveForceRearFraction": 1.0,
            "idleRpm": 1000.0,
            "shiftUpRpm": 7200.0,
            "shiftDownRpm": 3300.0,
            "gearRatios": [5.087, 2.991, 2.035, 1.594, 1.286, 1.0],
            "finalDriveBySetup": {"short": 3.3, "long": 2.866},
            "torqueCurve": [
                {"rpm": 1000.0, "torqueNm": 140.0},
                {"rpm": 2000.0, "torqueNm": 180.0},
                {"rpm": 3000.0, "torqueNm": 198.0},
                {"rpm": 4000.0, "torqueNm": 151.0 * 1.3558179483314},
                {"rpm": 5000.0, "torqueNm": 200.0},
                {"rpm": 6000.0, "torqueNm": 190.0},
                {"rpm": 7000.0, "torqueNm": 184.1263675304113},
                {"rpm": 7500.0, "torqueNm": 172.0},
            ],
        },
        "roadLoadConfig": {
            "schemaVersion": 1,
            "massKg": 2368.0 * 0.45359237,
            "gravityMps2": 9.80665,
            "airDensityKgM3": 1.225,
            "dragCoefficient": 0.41,
            "frontalAreaM2": 2.0,
            "rollingResistanceCoefficient": 0.012,
        },
        "driveForceRearFraction": 1.0,
        "peakPowerKw": 181.0 * 0.745699872,
        "defaultGripMu": 0.90,
        "referenceTopSpeedMps": 136.0 * 0.44704,
        "referenceTopSpeedSourceUrl": MAZDA_TOP_SPEED_SOURCE_URL,
        "tyreLoadSensitivitySourceUrl": PASSENGER_TYRE_LOAD_SENSITIVITY_SOURCE_URL,
        "gripPlannerReserveFraction": 0.40,
        "speedPlannerLookaheadM": 80.0,
        "stockGearSetupId": "long",
        "steeringLookaheadTimeS": 1.4,
        "rollingStartSpeedMps": None,
    },
)


# Public team/manufacturer data is sparse for contemporary F1 cars. Only the

# architecture and regulatory minimum mass are treated as anchors; the hidden

# torque curve, aero map, tyre curve and inertias below are explicit estimates.

RED_BULL_RB19_2023 = NamedVehiclePreset.model_validate(
    {
        "schemaVersion": 1,
        "carId": RB19_2023_ID,
        "name": "2023 Red Bull Racing RB19 (estimated model)",
        "year": 2023,
        "trim": "RB19, representative race setup",
        "sourceUrl": RB19_2023_SOURCE_URL,
        "publishedSpecs": {
            "powerUnitArchitecture": "1.6 L turbocharged V6 hybrid",
            "gearbox": "8 forward ratios represented; exact RB19 gear ratios are not public",
            "minimumMassKgWithDriver": 798.0,
            "fuelExcludedFromMinimumMass": True,
            "driverReferenceMassKg": 80.0,
            "engineMaximumRpm": 15000.0,
            "mguKMaximumPowerKw": 120.0,
            "mguKEnergyRecoveryMjPerLap": 2.0,
            "mguKEnergyDeploymentMjPerLap": 4.0,
            "driveLayout": "mid-engine rear-wheel drive",
            "maximumWheelbaseAllowedM": 3.6,
            "tyres": "Pirelli 18-inch F1 slicks (dry compound represented)",
            "publishedPeakPowerKw": None,
            "publishedAeroMap": None,
            "manufacturerCarSourceUrl": RB19_2023_SOURCE_URL,
            "manufacturerPowerUnitSourceUrl": RB19_2023_POWER_UNIT_SOURCE_URL,
            "regulationSourceUrl": FIA_2023_TECHNICAL_REGULATIONS_URL,
        },
        "estimatedAssumptions": {
            "mass": (
                "798 kg with driver reference (80 kg), excluding fuel, as stated by Honda; "
                "real race mass is higher with fuel and varies by event."
            ),
            "powertrain": (
                "Approximate 750 kW combined peak envelope; 2023 race deployment and "
                "recovery are not simulated."
            ),
            "tyres": (
                "Nominal mu 1.8 is an effective dry-tyre estimate, not a published Pirelli "
                "coefficient or compound model."
            ),
            "aerodynamics": (
                "Downforce coefficient-area is an estimated representative high-downforce "
                "setup. Drag area is calibrated to the FIA 326.1 km/h British GP qualifying "
                "session maximum-speed trap, not an independent RB19 measurement. No "
                "ride-height, DRS, yaw, wind, or floor map model."
            ),
            "geometry": (
                "Wheelbase is set to the 3.6 m regulatory maximum, not a disclosed RB19 "
                "measurement; track widths, CG, yaw inertia and cornering stiffness are "
                "estimated because homologated values are not public."
            ),
            "simulationLimit": (
                "Four tyre contact loads with a quasi-steady combined-slip capacity; not a "
                "full vehicle CFD, transient tyre, hybrid-energy, or suspension simulation."
            ),
            "lapReference": (
                "Silverstone lap time is a model output; official 2023 pole 86.720 s and "
                "race fastest 90.275 s are comparisons, not lap-time calibration targets."
            ),
        },
        "dynamicVehicle": {
            "schema_version": 1,
            "name": "2023 RB19 (estimated four-wheel capacity model)",
            "model_type": "dynamic_single_track",
            "mass_kg": 798.0,
            "yaw_inertia_kg_m2": 1450.0,
            "front_axle_distance_m": 1.98,
            "rear_axle_distance_m": 1.62,
            "front_cornering_stiffness_n_per_rad": 260000.0,
            "rear_cornering_stiffness_n_per_rad": 300000.0,
            "max_steering_angle_rad": 0.55,
            "max_acceleration_mps2": 16.0,
            "max_braking_mps2": 25.0,
            "max_speed_mps": 110.0,
            "low_speed_transition_start_mps": 2.0,
            "low_speed_transition_end_mps": 4.0,
        },
        "gripConfig": {
            "schemaVersion": 1,
            "mu": 1.8,
            "gravityMps2": 9.80665,
            "frontStaticLoadFraction": 0.45,
            "centerOfGravityHeightM": 0.35,
            "loadSensitivityExponent": 0.08,
            "referenceMassKg": 798.0,
        },
        "downforceConfig": {
            "schemaVersion": 1,
            "coefficientAreaM2": 8.0,
            "frontBalance": 0.42,
            "airDensityKgM3": 1.225,
        },
        "doubleTrackConfig": {
            "schemaVersion": 1,
            "frontTrackWidthM": 1.65,
            "rearTrackWidthM": 1.60,
            "frontRollDistribution": 0.50,
        },
        "powertrainConfig": {
            "schemaVersion": 1,
            "wheelRadiusM": 0.36,
            "drivelineEfficiency": 0.94,
            "driveForceRearFraction": 1.0,
            "idleRpm": 4000.0,
            "shiftUpRpm": 15000.0,
            "shiftDownRpm": 9500.0,
            "gearRatios": [3.05, 2.48, 2.08, 1.78, 1.56, 1.39, 1.24, 1.11],
            "finalDriveBySetup": {"race": 5.0},
            "torqueCurve": [
                {"rpm": 4000.0, "torqueNm": 300.0},
                {"rpm": 6000.0, "torqueNm": 430.0},
                {"rpm": 8000.0, "torqueNm": 560.0},
                {"rpm": 10000.0, "torqueNm": 716.2},
                {"rpm": 12000.0, "torqueNm": 596.8},
                {"rpm": 15000.0, "torqueNm": 477.5},
            ],
        },
        "roadLoadConfig": {
            "schemaVersion": 1,
            "massKg": 798.0,
            "gravityMps2": 9.80665,
            "airDensityKgM3": 1.225,
            "dragCoefficient": 1.0,
            "frontalAreaM2": 1.53,
            "rollingResistanceCoefficient": 0.015,
        },
        "driveForceRearFraction": 1.0,
        "peakPowerKw": 750.0,
        "defaultGripMu": 1.8,
        "referenceTopSpeedMps": 326.1 / 3.6,
        "referenceTopSpeedSourceUrl": RB19_2023_FIA_SPEED_TRAP_URL,
        "tyreLoadSensitivitySourceUrl": TYRE_LOAD_SENSITIVITY_RESEARCH_URL,
        "gripPlannerReserveFraction": 0.40,
        "speedPlannerLookaheadM": 65.0,
        "stockGearSetupId": "race",
        "steeringLookaheadTimeS": 0.95,
        "rollingStartSpeedMps": 65.0,
    },
)


def _road_car_preset(
    *,
    car_id: str,
    name: str,
    year: int,
    trim: str,
    source_url: str,
    published: dict[str, Any],
    assumptions: dict[str, Any],
    mass: float,
    wheelbase: float,
    front_track: float,
    rear_track: float,
    front_fraction: float,
    power_kw: float,
    max_speed: float,
    top_speed: float,
    grip: float,
    front_stiffness: float,
    rear_stiffness: float,
    cg_height: float,
    downforce_area: float,
    drag: float,
    frontal_area: float,
    wheel_radius: float,
    ratios: list[float],
    final_drive: float,
    shift_up: float,
    idle: float,
    torque_curve: list[dict[str, float]],
    planner_reserve: float,
    lookahead: float,
    max_accel: float,
    max_braking: float,
    driveline_efficiency: float = 0.90,
) -> NamedVehiclePreset:
    """Build a road-car preset with public anchors and visibly estimated dynamics."""

    data = MAZDA_MX5_2024_SPORT.model_dump(mode="json", by_alias=True)

    data.update(
        carId=car_id,
        name=name,
        year=year,
        trim=trim,
        sourceUrl=source_url,
        publishedSpecs=published,
        estimatedAssumptions=assumptions,
        driveForceRearFraction=1.0,
        peakPowerKw=power_kw,
        defaultGripMu=grip,
        referenceTopSpeedMps=top_speed,
        referenceTopSpeedSourceUrl=source_url,
        tyreLoadSensitivitySourceUrl=TYRE_LOAD_SENSITIVITY_RESEARCH_URL,
        gripPlannerReserveFraction=planner_reserve,
        speedPlannerLookaheadM=lookahead,
        stockGearSetupId="stock",
        steeringLookaheadTimeS=1.15,
        rollingStartSpeedMps=None,
        dynamicVehicle={
            "schema_version": 1,
            "name": name,
            "model_type": "dynamic_single_track",
            "mass_kg": mass,
            "yaw_inertia_kg_m2": mass * (0.45 * wheelbase) ** 2,
            "front_axle_distance_m": wheelbase * (1 - front_fraction),
            "rear_axle_distance_m": wheelbase * front_fraction,
            "front_cornering_stiffness_n_per_rad": front_stiffness,
            "rear_cornering_stiffness_n_per_rad": rear_stiffness,
            "max_steering_angle_rad": 0.55,
            "max_acceleration_mps2": max_accel,
            "max_braking_mps2": max_braking,
            "max_speed_mps": max_speed,
            "low_speed_transition_start_mps": 2.0,
            "low_speed_transition_end_mps": 4.0,
        },
        gripConfig={
            "schemaVersion": 1,
            "mu": grip,
            "gravityMps2": 9.80665,
            "frontStaticLoadFraction": front_fraction,
            "centerOfGravityHeightM": cg_height,
            "loadSensitivityExponent": 0.10,
            "referenceMassKg": mass,
        },
        downforceConfig={
            "schemaVersion": 1,
            "coefficientAreaM2": downforce_area,
            "frontBalance": 0.42 if downforce_area else 0.5,
            "airDensityKgM3": 1.225,
        },
        doubleTrackConfig={
            "schemaVersion": 1,
            "frontTrackWidthM": front_track,
            "rearTrackWidthM": rear_track,
            "frontRollDistribution": 0.52,
        },
        powertrainConfig={
            "schemaVersion": 1,
            "wheelRadiusM": wheel_radius,
            "drivelineEfficiency": driveline_efficiency,
            "driveForceRearFraction": 1.0,
            "idleRpm": idle,
            "shiftUpRpm": shift_up,
            "shiftDownRpm": max(idle + 200, shift_up * 0.46),
            "gearRatios": ratios,
            "finalDriveBySetup": {"stock": final_drive},
            "torqueCurve": torque_curve,
        },
        roadLoadConfig={
            "schemaVersion": 1,
            "massKg": mass,
            "gravityMps2": 9.80665,
            "airDensityKgM3": 1.225,
            "dragCoefficient": drag,
            "frontalAreaM2": frontal_area,
            "rollingResistanceCoefficient": 0.013,
        },
    )

    return NamedVehiclePreset.model_validate(data)


PORSCHE_911_GT3_RS = _road_car_preset(
    car_id=PORSCHE_911_GT3_RS_ID,
    name="2023 Porsche 911 GT3 RS (992 PDK)",
    year=2023,
    trim="992 GT3 RS, seven-speed PDK",
    source_url=PORSCHE_911_GT3_RS_SOURCE_URL,
    published={
        "unladenMassDINkg": 1450,
        "powerKw": 386,
        "powerPS": 525,
        "powerAtRpm": 8500,
        "peakTorqueNm": 465,
        "peakTorqueAtRpm": 6300,
        "topSpeedKmh": 296,
        "wheelbaseMm": 2457,
        "frontTrackMm": 1630,
        "rearTrackMm": 1582,
        "dragCoefficient": 0.39,
        "frontalAreaM2": 2.21,
        "pdkGearRatios": [3.75, 2.38, 1.72, 1.34, 1.11, 0.96, 0.84],
        "finalDriveRatio": 4.27,
        "rearWheelDrive": True,
        "dryTyre": "275/35 ZR20 front, 335/30 ZR21 rear",
    },
    assumptions={
        "tyres": "Sport road tyre grip is estimated, not a published coefficient.",
        "aerodynamics": (
            "Published peak downforce is 409 kg at 200 km/h, giving 2.12 m2 coefficient-area. "
            "Its speed, ride-height, yaw and active aero maps are not modelled."
        ),
        "powertrain": (
            "Published peak power and torque anchor an interpolated engine curve; "
            "non-published intermediate torque samples are estimates."
        ),
        "geometry": (
            "Wheelbase and track widths use Porsche data. CG height, yaw inertia, "
            "cornering stiffness and brake limit are estimates."
        ),
        "simulationLimit": (
            "Four-wheel quasi-steady tyre forces, no transient suspension or tyre "
            "temperature model."
        ),
    },
    mass=1450,
    wheelbase=2.457,
    front_track=1.630,
    rear_track=1.582,
    front_fraction=0.40,
    power_kw=386,
    max_speed=90,
    top_speed=296 / 3.6,
    grip=1.10,
    front_stiffness=120000,
    rear_stiffness=195000,
    cg_height=0.48,
    downforce_area=2.122,
    drag=0.39,
    frontal_area=2.21,
    wheel_radius=0.355,
    ratios=[3.75, 2.38, 1.72, 1.34, 1.11, 0.96, 0.84],
    final_drive=4.27,
    shift_up=9000,
    idle=900,
    torque_curve=[
        {"rpm": 900, "torqueNm": 180},
        {"rpm": 3000, "torqueNm": 400},
        {"rpm": 6300, "torqueNm": 465},
        {"rpm": 8500, "torqueNm": 433},
        {"rpm": 9000, "torqueNm": 400},
    ],
    planner_reserve=0.45,
    lookahead=70,
    max_accel=9.0,
    max_braking=13.0,
    driveline_efficiency=0.84,
)


TOYOTA_GR86 = _road_car_preset(
    car_id=TOYOTA_GR86_ID,
    name="2024 Toyota GR86 6MT",
    year=2024,
    trim="Base, six-speed manual",
    source_url=TOYOTA_GR86_SOURCE_URL,
    published={
        "kerbMassKg": 1276,
        "peakPowerBhp": 231,
        "peakPowerKw": 172.0,
        "powerAtRpm": 7000,
        "peakTorqueLbFt": 184,
        "peakTorqueNm": 250,
        "torqueAtRpm": 3700,
        "topSpeedMph": 140,
        "wheelbaseMm": 2575,
        "frontTrackMm": 1520,
        "rearTrackMm": 1550,
        "gearRatios": [3.626, 2.189, 1.541, 1.213, 1, 0.767],
        "rearWheelDrive": True,
        "tyres": "215/40R18 summer tyres (UK manual specification)",
    },
    assumptions={
        "tyres": "Base-trim summer road tyre grip is estimated, not a published coefficient.",
        "aerodynamics": (
            "No downforce map is published or modelled. Effective Cd 0.412 is an estimated "
            "lumped road-load calibration to Toyota's published 140 mph top speed, since "
            "its complete drag map is not published."
        ),
        "powertrain": (
            "Published peak power, torque, manual gearing and 140 mph top speed anchor the "
            "model. Intermediate torque curve samples are estimated."
        ),
        "geometry": (
            "Published wheelbase and track widths are used. CG height, yaw inertia, cornering "
            "stiffness, brake and rolling resistance are estimates."
        ),
        "simulationLimit": (
            "Four-wheel quasi-steady tyre forces, no transient suspension or tyre "
            "temperature model."
        ),
    },
    mass=1276,
    wheelbase=2.575,
    front_track=1.520,
    rear_track=1.550,
    front_fraction=0.53,
    power_kw=172,
    max_speed=70,
    top_speed=140 * 0.44704,
    grip=0.96,
    front_stiffness=82000,
    rear_stiffness=78000,
    cg_height=0.46,
    downforce_area=0,
    drag=0.412,
    frontal_area=2.0,
    wheel_radius=0.315,
    ratios=[3.626, 2.189, 1.541, 1.213, 1, 0.767],
    final_drive=4.10,
    shift_up=7400,
    idle=800,
    torque_curve=[
        {"rpm": 800, "torqueNm": 150},
        {"rpm": 2000, "torqueNm": 205},
        {"rpm": 3700, "torqueNm": 250},
        {"rpm": 5000, "torqueNm": 239},
        {"rpm": 7000, "torqueNm": 234.65},
    ],
    planner_reserve=0.40,
    lookahead=80,
    max_accel=7.5,
    max_braking=10.5,
)


def add_center_ballast(vehicle: DynamicVehicleConfig, ballast_kg: float) -> DynamicVehicleConfig:
    """Add centered mass without moving CG or changing static axle distribution."""

    if not math.isfinite(ballast_kg) or ballast_kg < 0.0:
        raise ValueError("ballast_kg must be finite and non-negative")

    total_mass = vehicle.mass_kg + ballast_kg

    return vehicle.model_copy(
        update={
            "mass_kg": total_mass,
        },
    )
