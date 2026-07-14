"""业务实体转换映射。

在 RGB 上游管道（pipeline.VerifiedTarget）、追踪实体（verified_target.VerifiedTarget）
与黑板会话（types.TrackSession）之间做转换。

任务 B1.3 扩展：RGB bbox → IR thermal_roi 投影便捷函数（依赖 RGBIRAligner）。
"""
from __future__ import annotations

from typing import Any

from src.data.interfaces.config import (
    DECISION_SMOOTH_FRAMES,
    DISTANCE_BBOX_HEIGHT_FLOOR_PX,
    DISTANCE_CAMERA_FX_PX,
    DISTANCE_REF_PERSON_HEIGHT_M,
)
from src.data.interfaces.types import TrackSession


def estimate_distance_from_bbox(
    bbox_height_px: float,
    ref_height_m: float = DISTANCE_REF_PERSON_HEIGHT_M,
    fx_px: float = DISTANCE_CAMERA_FX_PX,
    floor_px: int = DISTANCE_BBOX_HEIGHT_FLOOR_PX,
) -> float | None:
    """根据 bbox 像素高度反推相机到目标的距离（米）。

    使用针孔成像公式:  d = fx * H_real / h_pixel

    bbox 高度过小时（背景误检/远景小人）返回 None。
    """
    if bbox_height_px <= floor_px:
        return None
    return fx_px * ref_height_m / bbox_height_px


def pipeline_target_to_session(
    target: Any,
    distance: float | None = None,
    distance_source: str = "bbox",
) -> TrackSession:
    """从 RGB 管道的 VerifiedTarget 初始化一个空白的 TrackSession。

    Args:
        target: src.data.entities.data_structures.VerifiedTarget 实例
                （包含 track_id、bbox、face_crop、silhouette_seq 等字段）。
        distance: 预计算距离（米）。若为 None，则尝试从 target.bbox 反推。
        distance_source: 距离来源，"bbox" 或 "lidar"。

    Returns:
        尚未写入任何模态分数的 TrackSession。
    """
    track_id = getattr(target, "track_id", None)
    if not track_id:
        raise ValueError("VerifiedTarget 缺少 track_id 字段，无法创建 TrackSession")

    if distance is None:
        bbox = getattr(target, "bbox", None)
        # data_structures.BBox 暴露 height 属性；tuple 形式 (x1,y1,x2,y2) 取 y2 - y1
        if bbox is not None:
            if hasattr(bbox, "height"):
                bbox_h = float(bbox.height)
            else:
                try:
                    bbox_h = float(bbox[3]) - float(bbox[1])
                except (TypeError, IndexError):
                    bbox_h = 0.0
            distance = estimate_distance_from_bbox(bbox_h)

    session = TrackSession(
        track_id=track_id,
        distance=distance,
        distance_source=distance_source,
    )
    # 把 RGB 上游已有的轻量元数据（速度、置信度等）带进会话，便于后续融合/判决参考
    session.meta["rgb_pipeline"] = {
        "frame_count": int(getattr(target, "frame_count", 0)),
        "confidence": float(getattr(target, "confidence", 0.0)),
        "is_valid": bool(getattr(target, "is_valid", False)),
        "velocity": tuple(getattr(target, "velocity", (0.0, 0.0))),
    }
    return session


def session_to_verification_payload(session: TrackSession) -> dict[str, Any]:
    """把 TrackSession 序列化为可下发到 WebSocket/前端/日志的扁平字典。"""
    snapshot = session.snapshot()
    snapshot["velocity"] = session.meta.get("rgb_pipeline", {}).get("velocity", (0.0, 0.0))
    return snapshot


def merge_session_into_verified_target(
    high_level: Any,
    session: TrackSession,
) -> None:
    """把黑板融合结果回写到 verified_target.VerifiedTarget（高层实体）。

    若传入对象不是 src.data.entities.verified_target.VerifiedTarget，则跳过。
    """
    update = getattr(high_level, "update_verification", None)
    if not callable(update):
        return

    # 延迟导入以避免 entities 包循环依赖
    from src.data.entities.verified_target import (
        DecisionColor,
        VerificationResult,
        VerificationStatus,
    )

    color_map = {
        "GREEN": (DecisionColor.GREEN, VerificationStatus.VERIFIED),
        "YELLOW": (DecisionColor.YELLOW, VerificationStatus.PENDING),
        "RED": (DecisionColor.RED, VerificationStatus.REJECTED),
    }
    color, status = color_map.get(
        session.decision or "YELLOW",
        (DecisionColor.YELLOW, VerificationStatus.UNKNOWN),
    )

    update(VerificationResult(
        identity=session.matched_identity,
        confidence=session.s_total or 0.0,
        status=status,
        decision=color,
        details={
            "scores": dict(session.scores),
            "weights": dict(session.fusion_weights),
            "distance": session.distance,
            # decision_history 是 deque（不支持切片），先转 list 再切最近 N 条
            "decision_history": list(session.decision_history)[-DECISION_SMOOTH_FRAMES:],
        },
        timestamp=session.last_update,
    ))


__all__ = [
    "estimate_distance_from_bbox",
    "pipeline_target_to_session",
    "session_to_verification_payload",
    "merge_session_into_verified_target",
    "project_bbox_to_ir",
    "attach_thermal_roi_to_target",
]


# ───────── B1.3: RGB→IR 投影便捷函数 ─────────


def project_bbox_to_ir(
    bbox_rgb: tuple[int, int, int, int] | list[int],
    aligner: Any,
) -> tuple[int, int, int, int] | None:
    """把 RGB bbox 投到 IR 坐标系，返回 IR bbox 或 None（失败）。

    Args:
        bbox_rgb: (x1, y1, x2, y2) RGB 像素。
        aligner: RGBIRAligner 实例（已加载 H 矩阵）。

    Returns:
        (x1, y1, x2, y2) IR 像素坐标，或 None。
    """
    result = aligner.project_bbox(bbox_rgb)
    return result.bbox_ir


def attach_thermal_roi_to_target(
    target: Any,
    ir_frame: Any,
    aligner: Any,
) -> tuple[Any | None, str]:
    """从 target.bbox 投影到 IR 并裁剪 thermal_roi，写到 target.thermal_roi。

    Args:
        target: VerifiedTarget（至少要有 bbox 属性）。
        ir_frame: IR 帧（单通道 ndarray）。
        aligner: RGBIRAligner 实例。

    Returns:
        (roi, reason)：成功 roi 为 ndarray；失败 roi 为 None，reason 解释原因。
        target.thermal_roi 字段也会被设置（成功时）。
    """
    bbox = getattr(target, "bbox", None)
    if bbox is None:
        return None, "no_bbox"

    if hasattr(bbox, "to_list"):
        bbox = bbox.to_list()
    elif hasattr(bbox, "x1"):
        bbox = (int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2))

    if aligner is None:
        return None, "no_aligner"

    try:
        roi, result = aligner.align_bbox_to_thermal_roi(bbox, ir_frame)
    except Exception as e:  # noqa: BLE001
        return None, f"aligner_exception: {type(e).__name__}: {e}"

    if roi is None:
        return None, result.reason or "align_failed"

    # 写回 target（duck-typed）
    try:
        setattr(target, "thermal_roi", roi)
    except (AttributeError, TypeError):
        pass  # 不可变对象，调用方需自己持有 roi
    return roi, "ok"
