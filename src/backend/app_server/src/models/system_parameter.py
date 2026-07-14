from datetime import datetime

from sqlalchemy import DateTime, String, Text
from sqlalchemy.dialects.mysql import JSON
from sqlalchemy.orm import Mapped, mapped_column

from src.models.user import Base


class SystemParameter(Base):
    __tablename__ = "system_parameter"

    param_key: Mapped[str] = mapped_column(String(200), primary_key=True)
    param_value: Mapped[str | int | float | dict | list] = mapped_column(JSON, nullable=False)
    param_section: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[str | None] = mapped_column(Text)
    updated_by: Mapped[str | None] = mapped_column(String(36))
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=datetime.now, onupdate=datetime.now)
