from pydantic import BaseModel
from typing import List, Optional
from datetime import datetime


class Vec3(BaseModel):
    x: float
    y: float
    z: float


class TelemetryObject(BaseModel):
    id: str
    type: str
    r: Vec3
    v: Vec3


class TelemetryRequest(BaseModel):
    timestamp: datetime
    objects: List[TelemetryObject]


class TelemetryResponse(BaseModel):
    status: str = "ACK"
    processed_count: int
    active_cdm_warnings: int


class BurnCommand(BaseModel):
    burn_id: str
    burnTime: datetime
    deltaV_vector: Vec3


class ManeuverRequest(BaseModel):
    satelliteId: str
    maneuver_sequence: List[BurnCommand]


class ManeuverValidation(BaseModel):
    ground_station_los: bool
    sufficient_fuel: bool
    projected_mass_remaining_kg: float


class ManeuverResponse(BaseModel):
    status: str = "SCHEDULED"
    validation: ManeuverValidation


class SimStepRequest(BaseModel):
    step_seconds: float


class SimStepResponse(BaseModel):
    status: str = "STEP_COMPLETE"
    new_timestamp: datetime
    collisions_detected: int
    maneuvers_executed: int
