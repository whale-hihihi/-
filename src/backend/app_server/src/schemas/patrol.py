from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel, Field


class WaypointInput(BaseModel):
    sequence_order: int
    latitude: Decimal = Field(decimal_places=7)
    longitude: Decimal = Field(decimal_places=7)
    altitude: Decimal = Field(default=Decimal("0"), decimal_places=2)
    action_type: str = "PASS"
    dwell_time_sec: int = 0
    heading_deg: Decimal | None = None


class WaypointResponse(BaseModel):
    waypoint_id: str
    task_id: str
    sequence_order: int
    latitude: Decimal
    longitude: Decimal
    altitude: Decimal
    action_type: str
    dwell_time_sec: int
    heading_deg: Decimal | None

    model_config = {"from_attributes": True}


class PatrolCreate(BaseModel):
    task_name: str = Field(min_length=1, max_length=200)
    description: str | None = None
    assigned_dog_id: str | None = None
    schedule_type: str = "ONCE"
    schedule_config: dict | None = None
    waypoints: list[WaypointInput] = []


class PatrolUpdate(BaseModel):
    task_name: str | None = None
    description: str | None = None
    assigned_dog_id: str | None = None
    status: str | None = None
    schedule_type: str | None = None
    schedule_config: dict | None = None
    progress: float | None = None
    waypoints: list[WaypointInput] | None = None


class PatrolResponse(BaseModel):
    task_id: str
    task_name: str
    description: str | None
    status: str
    assigned_dog_id: str | None
    created_by: str
    created_at: datetime
    updated_at: datetime
    started_at: datetime | None
    completed_at: datetime | None
    schedule_type: str
    schedule_config: dict | None
    progress: float
    waypoints: list[WaypointResponse] = []

    model_config = {"from_attributes": True}
