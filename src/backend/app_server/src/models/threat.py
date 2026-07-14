import uuid
from datetime import datetime
from decimal import Decimal

from sqlalchemy import DateTime, Float, ForeignKey, Integer, Numeric, String, Text
from sqlalchemy.dialects.mysql import ENUM, JSON
from sqlalchemy.orm import Mapped, mapped_column

from src.models.user import Base


class ThreatArchive(Base):
    __tablename__ = "threat_archive"

    threat_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    threat_type: Mapped[str] = mapped_column(String(100), nullable=False)
    threat_level: Mapped[str] = mapped_column(
        ENUM("LOW", "MEDIUM", "HIGH", "CRITICAL"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        ENUM("PENDING", "CONFIRMED", "DISMISSED", "TRACKING", "ESCALATED", "RESOLVED"),
        default="PENDING",
    )
    detected_by_dog: Mapped[str] = mapped_column(String(36), ForeignKey("dog.id"), nullable=False)
    detected_at: Mapped[datetime] = mapped_column(DateTime, nullable=False)
    latitude: Mapped[Decimal | None] = mapped_column(Numeric(10, 7))
    longitude: Mapped[Decimal | None] = mapped_column(Numeric(10, 7))
    altitude: Mapped[Decimal] = mapped_column(Numeric(8, 2), default=Decimal("0"))
    confidence: Mapped[float] = mapped_column(Float, nullable=False)
    class_label: Mapped[str | None] = mapped_column(String(100))
    description: Mapped[str | None] = mapped_column(Text)
    image_url: Mapped[str | None] = mapped_column(String(500))
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    resolved_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("user.id"), nullable=True)
    notes: Mapped[str | None] = mapped_column(Text)


class ThreatAlert(Base):
    __tablename__ = "threat_alert"

    alert_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    threat_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("threat_archive.threat_id"))
    dog_id: Mapped[str | None] = mapped_column(String(36), nullable=True)
    alert_level: Mapped[str] = mapped_column(
        ENUM("LOW", "MEDIUM", "HIGH", "CRITICAL"), nullable=False
    )
    status: Mapped[str] = mapped_column(
        ENUM("INITIAL", "PENDING", "CONFIRMED", "DISMISSED", "TRACKING", "ESCALATED", "RESOLVED"),
        default="INITIAL",
    )
    message: Mapped[str] = mapped_column(Text, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    acknowledged_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    acknowledged_by: Mapped[str | None] = mapped_column(String(36), ForeignKey("user.id"), nullable=True)
    resolved_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


class ThreatMark(Base):
    __tablename__ = "threat_mark"

    mark_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    threat_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("threat_archive.threat_id"))
    mark_type: Mapped[str] = mapped_column(
        ENUM("KEEP_OUT", "CAUTION", "POINT_OF_INTEREST", "INCIDENT"), nullable=False
    )
    priority: Mapped[int] = mapped_column(Integer, default=0)
    latitude: Mapped[Decimal] = mapped_column(Numeric(10, 7), nullable=False)
    longitude: Mapped[Decimal] = mapped_column(Numeric(10, 7), nullable=False)
    radius_meters: Mapped[Decimal] = mapped_column(Numeric(8, 2), default=Decimal("10.0"))
    created_by: Mapped[str] = mapped_column(String(36), ForeignKey("user.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    expires_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    notes: Mapped[str | None] = mapped_column(Text)


class ThreatRule(Base):
    __tablename__ = "threat_rules"

    rule_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    rule_name: Mapped[str] = mapped_column(String(200), nullable=False)
    rule_type: Mapped[str] = mapped_column(String(50), nullable=False)
    rule_condition: Mapped[dict] = mapped_column(JSON, nullable=False)
    rule_action: Mapped[dict] = mapped_column(JSON, nullable=False)
    priority: Mapped[int] = mapped_column(Integer, default=0)
    is_active: Mapped[bool] = mapped_column(default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)


class AlertEvent(Base):
    __tablename__ = "alert_event"

    event_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    alert_id: Mapped[str] = mapped_column(String(36), ForeignKey("threat_alert.alert_id"), nullable=False)
    event_type: Mapped[str] = mapped_column(
        ENUM("CREATED", "ACKNOWLEDGED", "DISMISSED", "CONFIRMED", "TRACKING", "ESCALATED", "RESOLVED"),
        nullable=False,
    )
    performed_by: Mapped[str | None] = mapped_column(String(36))
    performed_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    details: Mapped[dict | None] = mapped_column(JSON)
