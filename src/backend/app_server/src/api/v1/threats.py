import json
import logging
from datetime import datetime

from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel
from sqlalchemy import select, func
from sqlalchemy.ext.asyncio import AsyncSession

from src.dependencies import get_current_user, get_db
from src.models import AlertEvent, ThreatAlert, ThreatArchive, ThreatMark, ThreatRule
from src.schemas.threat import (
    AlertAckRequest, AlertResponse, ThreatMarkCreate, ThreatMarkResponse,
    ThreatMarkUpdate, ThreatResponse, ThreatRuleCreate, ThreatRuleResponse,
    ThreatRuleUpdate,
)

logger = logging.getLogger("threats_api")
router = APIRouter(prefix="/threats", tags=["threats"])


async def _broadcast_alert(alert: ThreatAlert):
    """Publish new alert to comm_server for browser broadcast."""
    try:
        from src.core.redis import get_redis
        redis = get_redis()
        msg = {
            "type": "alert",
            "data": {
                "alert_id": alert.alert_id,
                "threat_id": alert.threat_id,
                "dog_id": alert.dog_id,
                "alert_level": alert.alert_level,
                "status": alert.status,
                "message": alert.message,
                "created_at": alert.created_at.isoformat() if alert.created_at else None,
            },
        }
        await redis.publish("comm:broadcast", json.dumps(msg))
    except Exception as e:
        logger.warning(f"Failed to broadcast alert: {e}")


# ── Alerts ──


@router.get("/alerts", response_model=list[AlertResponse])
async def list_alerts(
    status_filter: str | None = Query(None, alias="status"),
    level: str | None = Query(None, alias="level"),
    limit: int = Query(50, le=200),
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    q = select(ThreatAlert).order_by(ThreatAlert.created_at.desc()).limit(limit)
    if status_filter:
        q = q.where(ThreatAlert.status == status_filter)
    if level:
        q = q.where(ThreatAlert.alert_level == level)
    result = await db.execute(q)
    return result.scalars().all()


@router.get("/alerts/stats")
async def alert_stats(
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    total = await db.scalar(select(func.count(ThreatAlert.alert_id)))
    unack = await db.scalar(
        select(func.count(ThreatAlert.alert_id)).where(
            ThreatAlert.status.in_(["INITIAL", "PENDING"])
        )
    )
    critical = await db.scalar(
        select(func.count(ThreatAlert.alert_id)).where(ThreatAlert.alert_level == "CRITICAL")
    )
    return {"total": total or 0, "unacknowledged": unack or 0, "critical": critical or 0}


class AlertCreate(BaseModel):
    dog_id: str | None = None
    threat_id: str | None = None
    alert_level: str  # LOW, MEDIUM, HIGH, CRITICAL
    message: str


@router.post("/alerts", response_model=AlertResponse, status_code=201)
async def create_alert(
    body: AlertCreate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    alert = ThreatAlert(
        dog_id=body.dog_id,
        threat_id=body.threat_id,
        alert_level=body.alert_level,
        message=body.message,
    )
    db.add(alert)
    await db.commit()
    await db.refresh(alert)
    await _broadcast_alert(alert)
    return alert


@router.post("/alerts/{alert_id}/action", response_model=AlertResponse)
async def alert_action(
    alert_id: str,
    body: AlertAckRequest,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(ThreatAlert).where(ThreatAlert.alert_id == alert_id))
    alert = result.scalar_one_or_none()
    if not alert:
        raise HTTPException(status_code=404, detail="警报不存在")

    user_id = current_user["user_id"]
    now = datetime.now()

    if body.action == "acknowledge":
        alert.status = "CONFIRMED"
        alert.acknowledged_at = now
        alert.acknowledged_by = user_id
        event_type = "ACKNOWLEDGED"
    elif body.action == "resolve":
        alert.status = "RESOLVED"
        alert.resolved_at = now
        event_type = "RESOLVED"
    elif body.action == "dismiss":
        alert.status = "DISMISSED"
        event_type = "DISMISSED"
    else:
        raise HTTPException(status_code=400, detail=f"未知操作: {body.action}")

    event = AlertEvent(
        alert_id=alert_id,
        event_type=event_type,
        performed_by=user_id,
    )
    db.add(event)
    await db.commit()
    await db.refresh(alert)
    return alert


# ── Threat Archive ──


@router.get("/archive", response_model=list[ThreatResponse])
async def list_threats(
    status_filter: str | None = Query(None, alias="status"),
    level: str | None = Query(None, alias="level"),
    limit: int = Query(50, le=200),
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    q = select(ThreatArchive).order_by(ThreatArchive.detected_at.desc()).limit(limit)
    if status_filter:
        q = q.where(ThreatArchive.status == status_filter)
    if level:
        q = q.where(ThreatArchive.threat_level == level)
    result = await db.execute(q)
    return result.scalars().all()


@router.get("/archive/{threat_id}", response_model=ThreatResponse)
async def get_threat(
    threat_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(ThreatArchive).where(ThreatArchive.threat_id == threat_id))
    threat = result.scalar_one_or_none()
    if not threat:
        raise HTTPException(status_code=404, detail="威胁记录不存在")
    return threat


# ── Threat Marks (map markers) ──


@router.get("/marks", response_model=list[ThreatMarkResponse])
async def list_marks(
    mark_type: str | None = Query(None),
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    q = select(ThreatMark).order_by(ThreatMark.created_at.desc())
    if mark_type:
        q = q.where(ThreatMark.mark_type == mark_type)
    result = await db.execute(q)
    return result.scalars().all()


@router.post("/marks", response_model=ThreatMarkResponse, status_code=201)
async def create_mark(
    body: ThreatMarkCreate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    mark = ThreatMark(
        mark_type=body.mark_type,
        latitude=body.latitude,
        longitude=body.longitude,
        radius_meters=body.radius_meters,
        priority=body.priority,
        threat_id=body.threat_id,
        expires_at=body.expires_at,
        notes=body.notes,
        created_by=current_user["user_id"],
    )
    db.add(mark)
    await db.commit()
    await db.refresh(mark)
    return mark


@router.put("/marks/{mark_id}", response_model=ThreatMarkResponse)
async def update_mark(
    mark_id: str,
    body: ThreatMarkUpdate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(ThreatMark).where(ThreatMark.mark_id == mark_id))
    mark = result.scalar_one_or_none()
    if not mark:
        raise HTTPException(status_code=404, detail="标记不存在")
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(mark, field, value)
    await db.commit()
    await db.refresh(mark)
    return mark


@router.delete("/marks/{mark_id}", status_code=204)
async def delete_mark(
    mark_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(ThreatMark).where(ThreatMark.mark_id == mark_id))
    mark = result.scalar_one_or_none()
    if not mark:
        raise HTTPException(status_code=404, detail="标记不存在")
    await db.delete(mark)
    await db.commit()


# ── Threat Rules ──


@router.get("/rules", response_model=list[ThreatRuleResponse])
async def list_rules(
    rule_type: str | None = Query(None),
    is_active: bool | None = Query(None),
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    q = select(ThreatRule).order_by(ThreatRule.priority.desc(), ThreatRule.created_at.desc())
    if rule_type:
        q = q.where(ThreatRule.rule_type == rule_type)
    if is_active is not None:
        q = q.where(ThreatRule.is_active == is_active)
    result = await db.execute(q)
    return result.scalars().all()


@router.post("/rules", response_model=ThreatRuleResponse, status_code=201)
async def create_rule(
    body: ThreatRuleCreate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    rule = ThreatRule(
        rule_name=body.rule_name,
        rule_type=body.rule_type,
        rule_condition=body.rule_condition,
        rule_action=body.rule_action,
        priority=body.priority,
        is_active=body.is_active,
    )
    db.add(rule)
    await db.commit()
    await db.refresh(rule)
    return rule


@router.put("/rules/{rule_id}", response_model=ThreatRuleResponse)
async def update_rule(
    rule_id: str,
    body: ThreatRuleUpdate,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(ThreatRule).where(ThreatRule.rule_id == rule_id))
    rule = result.scalar_one_or_none()
    if not rule:
        raise HTTPException(status_code=404, detail="规则不存在")
    for field, value in body.model_dump(exclude_unset=True).items():
        setattr(rule, field, value)
    await db.commit()
    await db.refresh(rule)
    return rule


@router.delete("/rules/{rule_id}", status_code=204)
async def delete_rule(
    rule_id: str,
    current_user: dict = Depends(get_current_user),
    db: AsyncSession = Depends(get_db),
):
    result = await db.execute(select(ThreatRule).where(ThreatRule.rule_id == rule_id))
    rule = result.scalar_one_or_none()
    if not rule:
        raise HTTPException(status_code=404, detail="规则不存在")
    await db.delete(rule)
    await db.commit()
