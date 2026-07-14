import json
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession
from sqlalchemy.orm import selectinload

from src.core.redis import get_redis
from src.dependencies import get_current_user, get_db
from src.models import PatrolTask, Waypoint
from src.schemas.patrol import (
    PatrolCreate,
    PatrolResponse,
    PatrolUpdate,
    WaypointResponse,
)

logger = logging.getLogger(__name__)
router = APIRouter(prefix="/patrols", tags=["patrols"])


@router.get("", response_model=list[PatrolResponse])
async def list_patrols(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(
        select(PatrolTask).order_by(PatrolTask.created_at.desc())
    )
    return result.scalars().all()


async def _load_patrol(task_id: str, db: AsyncSession) -> PatrolTask:
    result = await db.execute(
        select(PatrolTask)
        .options(selectinload(PatrolTask.waypoints))
        .where(PatrolTask.task_id == task_id)
    )
    task = result.scalar_one_or_none()
    if not task:
        raise HTTPException(status_code=404, detail="巡逻任务不存在")
    return task


def _waypoints_to_response(task: PatrolTask) -> list[WaypointResponse]:
    return [
        WaypointResponse.model_validate(w)
        for w in sorted(task.waypoints, key=lambda x: x.sequence_order)
    ]


def _patrol_to_response(task: PatrolTask) -> PatrolResponse:
    resp = PatrolResponse.model_validate(task)
    resp.waypoints = _waypoints_to_response(task)
    return resp


@router.post("", response_model=PatrolResponse, status_code=201)
async def create_patrol(
    body: PatrolCreate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    data = body.model_dump(exclude={"waypoints"})

    task = PatrolTask(**data, created_by=current_user["user_id"])
    db.add(task)
    await db.flush()

    for wp in (body.waypoints or []):
        waypoint = Waypoint(task_id=task.task_id, **wp.model_dump())
        db.add(waypoint)

    await db.commit()
    task = await _load_patrol(task.task_id, db)
    return _patrol_to_response(task)


@router.get("/{task_id}", response_model=PatrolResponse)
async def get_patrol(
    task_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    task = await _load_patrol(task_id, db)
    return _patrol_to_response(task)


@router.put("/{task_id}", response_model=PatrolResponse)
async def update_patrol(
    task_id: str,
    body: PatrolUpdate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    task = await _load_patrol(task_id, db)
    update_data = body.model_dump(exclude_unset=True, exclude={"waypoints"})

    for key, value in update_data.items():
        setattr(task, key, value)

    if body.waypoints is not None:
        for wp in task.waypoints:
            await db.delete(wp)
        await db.flush()

        for wp in body.waypoints:
            waypoint = Waypoint(task_id=task_id, **wp.model_dump())
            db.add(waypoint)

    await db.commit()
    task = await _load_patrol(task_id, db)
    return _patrol_to_response(task)


@router.post("/{task_id}/deploy", response_model=PatrolResponse)
async def deploy_patrol(
    task_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    task = await _load_patrol(task_id, db)

    if not task.assigned_dog_id:
        raise HTTPException(status_code=400, detail="任务未分配机器狗")
    if task.status not in ("DRAFT", "SAVED"):
        raise HTTPException(status_code=400, detail=f"任务状态 {task.status} 不可部署")

    # Update status
    task.status = "DEPLOYED"
    task.started_at = datetime.now()
    await db.commit()
    task = await _load_patrol(task_id, db)

    # Send task to comm_server via Redis pub/sub → dog
    deploy_msg = {
        "type": "task_deploy",
        "task_id": task.task_id,
        "dog_id": task.assigned_dog_id,
        "waypoints": [
            {
                "index": wp.sequence_order,
                "latitude": float(wp.latitude),
                "longitude": float(wp.longitude),
                "action_type": wp.action_type,
                "dwell_time_sec": wp.dwell_time_sec,
            }
            for wp in sorted(task.waypoints, key=lambda x: x.sequence_order)
        ],
    }

    try:
        redis = get_redis()
        await redis.publish("comm:command", json.dumps(deploy_msg))
        logger.info(f"Deployed task {task_id} to dog {task.assigned_dog_id}")
    except Exception as e:
        logger.warning(f"Failed to publish deploy command via Redis: {e}")

    return _patrol_to_response(task)


@router.post("/{task_id}/cancel", response_model=PatrolResponse)
async def cancel_patrol(
    task_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    task = await _load_patrol(task_id, db)
    if task.status not in ("DEPLOYED", "EXECUTING"):
        raise HTTPException(status_code=400, detail="只能取消已部署或执行中的任务")

    task.status = "CANCELLED"
    await db.commit()
    task = await _load_patrol(task_id, db)

    cancel_msg = {
        "type": "task_cancel",
        "task_id": task.task_id,
        "dog_id": task.assigned_dog_id,
    }
    try:
        redis = get_redis()
        await redis.publish("comm:command", json.dumps(cancel_msg))
    except Exception as e:
        logger.warning(f"Failed to publish cancel command: {e}")

    return _patrol_to_response(task)


@router.delete("/{task_id}", status_code=204)
async def delete_patrol(
    task_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    task = await _load_patrol(task_id, db)
    await db.delete(task)
    await db.commit()
