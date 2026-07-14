from datetime import datetime
from decimal import Decimal

from pydantic import BaseModel


class AlertResponse(BaseModel):
    alert_id: str
    threat_id: str | None
    dog_id: str | None
    alert_level: str
    status: str
    message: str
    created_at: datetime
    acknowledged_at: datetime | None
    acknowledged_by: str | None
    resolved_at: datetime | None

    model_config = {"from_attributes": True}


class AlertAckRequest(BaseModel):
    action: str  # "acknowledge" or "resolve" or "dismiss"


class ThreatResponse(BaseModel):
    threat_id: str
    threat_type: str
    threat_level: str
    status: str
    detected_by_dog: str
    detected_at: datetime
    latitude: Decimal | None
    longitude: Decimal | None
    confidence: float
    class_label: str | None
    description: str | None
    image_url: str | None
    resolved_at: datetime | None
    notes: str | None

    model_config = {"from_attributes": True}


class ThreatMarkCreate(BaseModel):
    mark_type: str  # KEEP_OUT, CAUTION, POINT_OF_INTEREST, INCIDENT
    latitude: Decimal
    longitude: Decimal
    radius_meters: Decimal = Decimal("10.0")
    priority: int = 0
    threat_id: str | None = None
    expires_at: datetime | None = None
    notes: str | None = None


class ThreatMarkUpdate(BaseModel):
    mark_type: str | None = None
    latitude: Decimal | None = None
    longitude: Decimal | None = None
    radius_meters: Decimal | None = None
    priority: int | None = None
    expires_at: datetime | None = None
    notes: str | None = None


class ThreatMarkResponse(BaseModel):
    mark_id: str
    threat_id: str | None
    mark_type: str
    priority: int
    latitude: Decimal
    longitude: Decimal
    radius_meters: Decimal
    created_by: str
    created_at: datetime
    expires_at: datetime | None
    notes: str | None

    model_config = {"from_attributes": True}


class ThreatRuleCreate(BaseModel):
    rule_name: str
    rule_type: str  # e.g. "classification", "threshold", "anomaly"
    rule_condition: dict
    rule_action: dict
    priority: int = 0
    is_active: bool = True


class ThreatRuleUpdate(BaseModel):
    rule_name: str | None = None
    rule_type: str | None = None
    rule_condition: dict | None = None
    rule_action: dict | None = None
    priority: int | None = None
    is_active: bool | None = None


class ThreatRuleResponse(BaseModel):
    rule_id: str
    rule_name: str
    rule_type: str
    rule_condition: dict
    rule_action: dict
    priority: int
    is_active: bool
    created_at: datetime
    updated_at: datetime

    model_config = {"from_attributes": True}
