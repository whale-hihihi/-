from datetime import datetime
from typing import Any

from pydantic import BaseModel


class SystemParamResponse(BaseModel):
    param_key: str
    param_value: Any
    param_section: str
    description: str | None
    updated_by: str | None
    updated_at: datetime

    model_config = {"from_attributes": True}


class SystemParamUpdate(BaseModel):
    param_value: Any
    description: str | None = None
