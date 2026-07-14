from datetime import datetime

from pydantic import BaseModel


class DogCreate(BaseModel):
    name: str
    serial_number: str | None = None
    model: str = "GO2"
    ip_address: str | None = None


class DogUpdate(BaseModel):
    name: str | None = None
    serial_number: str | None = None
    model: str | None = None
    ip_address: str | None = None
    status: str | None = None


class DogResponse(BaseModel):
    id: str
    name: str
    serial_number: str | None
    model: str
    ip_address: str | None
    status: str
    last_heartbeat: datetime | None
    created_at: datetime

    model_config = {"from_attributes": True}
