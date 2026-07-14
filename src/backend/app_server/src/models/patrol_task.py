import uuid
from datetime import datetime

from sqlalchemy import DateTime, Float, ForeignKey, String, Text
from sqlalchemy.dialects.mysql import ENUM, JSON
from sqlalchemy.orm import Mapped, mapped_column, relationship

from src.models.user import Base


class PatrolTask(Base):
    __tablename__ = "patrol_task"

    task_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    task_name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    status: Mapped[str] = mapped_column(
        ENUM("DRAFT", "SAVED", "DEPLOYED", "EXECUTING", "COMPLETED", "CANCELLED", "ABORTED"),
        default="DRAFT",
    )
    assigned_dog_id: Mapped[str | None] = mapped_column(String(36), ForeignKey("dog.id"))
    created_by: Mapped[str] = mapped_column(String(36), ForeignKey("user.id"), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)
    started_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    schedule_type: Mapped[str] = mapped_column(
        ENUM("ONCE", "PERIODIC", "CRON"), default="ONCE"
    )
    schedule_config: Mapped[dict | None] = mapped_column(JSON)
    progress: Mapped[float] = mapped_column(Float, default=0.0)

    waypoints: Mapped[list["Waypoint"]] = relationship(  # noqa: F821
        "Waypoint",
        backref="patrol_task",
        cascade="all, delete-orphan",
        lazy="selectin",
    )
