from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from src.dependencies import get_current_user, get_db, require_role
from src.models import SystemParameter, User
from src.schemas.auth import UserResponse
from src.schemas.settings import SystemParamResponse, SystemParamUpdate

router = APIRouter(prefix="/settings", tags=["settings"])


@router.get("/params", response_model=list[SystemParamResponse])
async def list_params(
    section: str | None = None,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    q = select(SystemParameter).order_by(SystemParameter.param_section, SystemParameter.param_key)
    if section:
        q = q.where(SystemParameter.param_section == section)
    result = await db.execute(q)
    return result.scalars().all()


@router.put("/params/{param_key}", response_model=SystemParamResponse)
async def update_param(
    param_key: str,
    body: SystemParamUpdate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(SystemParameter).where(SystemParameter.param_key == param_key))
    param = result.scalar_one_or_none()
    if not param:
        raise HTTPException(status_code=404, detail="参数不存在")

    param.param_value = body.param_value
    param.updated_by = current_user["user_id"]
    if body.description is not None:
        param.description = body.description
    await db.commit()
    await db.refresh(param)
    return param


# ── User management (admin only) ──


@router.get("/users", response_model=list[UserResponse])
async def list_users(
    current_user: dict = Depends(require_role("ADMIN")),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(User).order_by(User.created_at))
    return result.scalars().all()


@router.put("/users/{user_id}", response_model=UserResponse)
async def update_user(
    user_id: str,
    display_name: str | None = None,
    role: str | None = None,
    is_active: bool | None = None,
    current_user: dict = Depends(require_role("ADMIN")),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(User).where(User.id == user_id))
    user = result.scalar_one_or_none()
    if not user:
        raise HTTPException(status_code=404, detail="用户不存在")

    if display_name is not None:
        user.display_name = display_name
    if role is not None:
        user.role = role
    if is_active is not None:
        user.is_active = is_active
    await db.commit()
    await db.refresh(user)
    return user
