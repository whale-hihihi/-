import uuid
from datetime import datetime

from sqlalchemy import DateTime, String
from sqlalchemy.dialects.mysql import ENUM
from sqlalchemy.orm import Mapped, mapped_column

from src.models.user import Base


class Dog(Base):
    __tablename__ = "dog"

    id: Mapped[str] = mapped_column(String(36), primary_key=True, default=lambda: str(uuid.uuid4()))
    name: Mapped[str] = mapped_column(String(100), unique=True, nullable=False)
    serial_number: Mapped[str | None] = mapped_column(String(100), unique=True)
    model: Mapped[str] = mapped_column(String(50), default="GO2")
    ip_address: Mapped[str | None] = mapped_column(String(45))
    status: Mapped[str] = mapped_column(
        ENUM("ONLINE", "OFFLINE", "MAINTENANCE", "EMERGENCY"), default="OFFLINE"
    )
    last_heartbeat: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now)
