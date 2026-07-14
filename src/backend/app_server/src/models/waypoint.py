import uuid
from decimal import Decimal

from sqlalchemy import ForeignKey, Integer, Numeric, String
from sqlalchemy.dialects.mysql import ENUM
from sqlalchemy.orm import Mapped, mapped_column

from src.models.user import Base


class Waypoint(Base):
    __tablename__ = "waypoint"

    waypoint_id: Mapped[str] = mapped_column(
        String(36), primary_key=True, default=lambda: str(uuid.uuid4())
    )
    task_id: Mapped[str] = mapped_column(
        String(36), ForeignKey("patrol_task.task_id", ondelete="CASCADE"), nullable=False
    )
    sequence_order: Mapped[int] = mapped_column(Integer, nullable=False)
    latitude: Mapped[Decimal] = mapped_column(Numeric(10, 7), nullable=False)
    longitude: Mapped[Decimal] = mapped_column(Numeric(10, 7), nullable=False)
    altitude: Mapped[Decimal] = mapped_column(Numeric(8, 2), default=Decimal("0"))
    action_type: Mapped[str] = mapped_column(
        ENUM("PASS", "SCAN", "HOVER", "OBSERVE"), default="PASS"
    )
    dwell_time_sec: Mapped[int] = mapped_column(Integer, default=0)
    heading_deg: Mapped[Decimal | None] = mapped_column(Numeric(5, 2), nullable=True)
