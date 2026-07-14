"""人脸 + 身体横纵比 业务处理器。

按阶段A任务2分工，face 和 body 合并为一个 processor（共享一次人脸/ bbox 提取），
但内部拆成两个 BaseModalityProcessor 以保证单一职责：

    FaceProcessor: face_crop → FaceEmbeddingExtractor.process → write_feature('face', S_face, {Q_face, occlusion, feature})
    BodyProcessor: bbox → BodyRatioExtractor.process (内部 EMA) → write_feature('body', S_body)
    FaceBodyProcessor: 组合 helper，串行调用两个子处理器
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.business.base_processor import BaseModalityProcessor
from src.data.interfaces.config import (
    FACE_QUALITY_THRESHOLD,
    OCCLUSION_FACE_WEIGHT_ADJUSTMENT,
)


class FaceProcessor(BaseModalityProcessor):
    """人脸模态处理器。"""

    MODALITY = "face"

    def __init__(
        self,
        extractor: Any,  # src.models.face.face_embedder.FaceEmbeddingExtractor
        blackboard: Any = None,
    ):
        super().__init__(blackboard=blackboard)
        self.extractor = extractor

    def _extract(self, target: Any, **kwargs: Any) -> tuple[float, dict | None]:
        face_crop = getattr(target, "face_crop", None)
        if face_crop is None or not hasattr(face_crop, "size") or face_crop.size == 0:
            return 0.0, {"reason": "no_face_crop", "Q_face": 0.0,
                         "occlusion_type": "none", "occlusion_level": 0.0}

        pre_kps = kwargs.get("pre_detected_kps")
        track_id = self._get_track_id(target)

        # 优先使用带遮挡检测的完整流程
        if hasattr(self.extractor, "process_with_occlusion"):
            s_face, q_face, occlusion, embedding = self.extractor.process_with_occlusion(
                track_id, face_crop, pre_kps)
        else:
            s_face, q_face = self.extractor.process(track_id, face_crop, pre_kps)
            occlusion = {"occlusion_type": "none", "occlusion_level": 0.0,
                         "mask_confidence": 0.0, "cover_confidence": 0.0}
            embedding = None

        meta: dict[str, Any] = {
            "Q_face": float(q_face),
            "below_threshold": bool(q_face < FACE_QUALITY_THRESHOLD),
            "occlusion_type": occlusion.get("occlusion_type", "none"),
            "occlusion_level": float(occlusion.get("occlusion_level", 0.0)),
            "mask_confidence": float(occlusion.get("mask_confidence", 0.0)),
            "cover_confidence": float(occlusion.get("cover_confidence", 0.0)),
        }

        # 写入原始特征向量（供 WhitelistMatcher HNSW 检索）
        if embedding is not None:
            meta["feature"] = embedding.tolist()

        # 遮挡时下调人脸权重（通过 weight_adjustments 传递到 FusionScorer）
        if occlusion.get("occlusion_type") in ("mask", "full_cover"):
            meta["weight_adjustments"] = {"face": OCCLUSION_FACE_WEIGHT_ADJUSTMENT}

        return float(s_face), meta


class BodyProcessor(BaseModalityProcessor):
    """身体横纵比模态处理器。"""

    MODALITY = "body"

    def __init__(
        self,
        extractor: Any,  # src.models.body.ratio_calculator.BodyRatioExtractor
        blackboard: Any = None,
    ):
        super().__init__(blackboard=blackboard)
        self.extractor = extractor

    def _extract(self, target: Any, **kwargs: Any) -> tuple[float, dict | None]:
        bbox = getattr(target, "bbox", None)
        if bbox is None:
            return 0.0, {"reason": "no_bbox"}

        # bbox 可能是 (x1, y1, x2, y2) 元组或 BBox dataclass
        bbox_tuple = self._bbox_to_tuple(bbox)
        track_id = self._get_track_id(target)
        s_body = self.extractor.process(track_id, bbox_tuple)
        # 透出 EMA 后的比例便于审计
        ema_ratio = float(getattr(self.extractor, "_ema_dict", {}).get(track_id, 0.0))
        return float(s_body), {"ema_ratio": ema_ratio}

    @staticmethod
    def _bbox_to_tuple(bbox: Any) -> tuple[int, int, int, int]:
        if isinstance(bbox, (tuple, list)) and len(bbox) >= 4:
            return (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        if hasattr(bbox, "to_list"):
            bl = bbox.to_list()
            return (int(bl[0]), int(bl[1]), int(bl[2]), int(bl[3]))
        if hasattr(bbox, "x1"):
            return (int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2))
        raise ValueError(f"unsupported bbox type: {type(bbox).__name__}")


class FaceBodyProcessor:
    """组合 helper：一次调用同时跑 Face + Body。

    用于阶段A任务2"人脸嵌入 + 身体横纵比"的合并模块。
    """

    def __init__(
        self,
        face_extractor: Any,
        body_extractor: Any,
        blackboard: Any = None,
    ):
        self.face_proc = FaceProcessor(face_extractor, blackboard=blackboard)
        self.body_proc = BodyProcessor(body_extractor, blackboard=blackboard)

    def process(self, target: Any, **kwargs: Any) -> dict[str, dict]:
        face_result = self.face_proc.process(target, **kwargs)
        body_result = self.body_proc.process(target, **kwargs)
        return {"face": face_result, "body": body_result}

    def reset_track(self, track_id: str) -> None:
        """track 消失时清理 Body EMA 状态。"""
        if hasattr(self.body_proc.extractor, "reset_track"):
            self.body_proc.extractor.reset_track(track_id)


__all__ = [
    "FaceProcessor",
    "BodyProcessor",
    "FaceBodyProcessor",
]
