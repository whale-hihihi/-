"""装束预筛选 Processor（任务 B2.4）。

软过滤：装束完全不匹配时 → 在 blackboard 写 dress 调整信号 →
FusionScorer 应用 weight_multiplier 把 thermal/gait 权重 × 0.5。

设计：
- DressFilterProcessor 写黑板时，meta 含 `weight_adjustments` 字段：
    {"thermal": 0.5, "gait": 0.5}  # 装束不匹配时调降
    {} 或缺省                          # 装束匹配或不确定时不调
- FusionScorer 在 compute_total 前读取该字段并应用 multiplier。
- 这是"软过滤"：装束不直接拒绝，只调权重让其他模态更难主导决策。

模态分数本身（S_dress）写入 blackboard.scores["dress"]，
但当前 ALL_MODALITIES 不包含 dress，所以不参与加权求和（避免双重计数）。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.business.base_processor import BaseModalityProcessor
from src.business.dress_filter.whitelist import DressWhitelist
from src.models.dress.attribute_classifier import (
    DressAttributes,
    HeuristicAttributeClassifier,
)
from src.models.dress.color_histogram import extract_histogram


# 装束模态名（不进 ALL_MODALITIES，仅作元数据 / 软过滤信号）
MODALITY_DRESS = "dress"

# 装束分数低于此阈值 → 触发权重调整
DEFAULT_DRESS_MISMATCH_THRESHOLD = 0.4
# 调降后的权重倍率
DEFAULT_DOWNGRADE_MULTIPLIER = 0.5
# 装束不匹配时被调降的模态
DEFAULT_DOWNGRADE_MODALITIES = ("thermal", "gait")


class DressFilterProcessor(BaseModalityProcessor):
    """装束预筛选 Processor（软过滤）。

    工作流：
        target.bbox 上半部裁剪（衣物所在区域）
            → extract_histogram
            → attribute_classifier.classify
            → whitelist.match
            → write_feature('dress', s_dress, meta)
            → 若 s_dress < threshold，meta 含 weight_adjustments
    """

    MODALITY = MODALITY_DRESS

    def __init__(
        self,
        whitelist: DressWhitelist,
        classifier: HeuristicAttributeClassifier | None = None,
        blackboard: Any = None,
        rgb_frame_provider: Any = None,
        crop_top_ratio: float = 0.6,
        mismatch_threshold: float = DEFAULT_DRESS_MISMATCH_THRESHOLD,
        downgrade_multiplier: float = DEFAULT_DOWNGRADE_MULTIPLIER,
        downgrade_modalities: tuple[str, ...] = DEFAULT_DOWNGRADE_MODALITIES,
    ):
        """
        Args:
            whitelist: 装束白名单（已加载成员档案）。
            classifier: 属性分类器（默认 HeuristicAttributeClassifier）。
            rgb_frame_provider: 可调用对象，接收 target 返回当前 RGB 帧。
                None 时尝试从 target.frame 取（无则用 face_crop 代替）。
            crop_top_ratio: 从 bbox 顶部取多大比例作为衣物区域（默认 0.6，
                即上半部，避开腿部颜色干扰）。
            mismatch_threshold: s_dress 低于此值触发权重调降。
            downgrade_multiplier: 调降倍率（0.5 = 权重减半）。
            downgrade_modalities: 被调降的模态列表。
        """
        super().__init__(blackboard=blackboard)
        self.whitelist = whitelist
        self.classifier = classifier or HeuristicAttributeClassifier()
        self.rgb_frame_provider = rgb_frame_provider
        self.crop_top_ratio = float(crop_top_ratio)
        self.mismatch_threshold = float(mismatch_threshold)
        self.downgrade_multiplier = float(downgrade_multiplier)
        self.downgrade_modalities = tuple(downgrade_modalities)

    def _extract(self, target: Any, **kwargs: Any) -> tuple[float, dict | None]:
        crop = self._get_dress_crop(target, kwargs)
        if crop is None or crop.size == 0:
            # 无法裁剪衣物区域 → 返回中性分数，不调权重
            return 0.5, {"reason": "no_dress_crop"}

        histogram = extract_histogram(crop)
        attributes = self.classifier.classify(crop)
        match = self.whitelist.match(histogram, attributes)
        s_dress = float(match.get("score", 0.0))

        meta: dict = {
            "matched_id": match.get("person_id"),
            "outfit_label": match.get("outfit_label"),
            "histogram_score": float(match.get("histogram_score", 0.0)),
            "attribute_score": float(match.get("attribute_score", 0.0)),
            "attributes": attributes.to_dict(),
        }

        # 软过滤：不匹配时写入 weight_adjustments
        if s_dress < self.mismatch_threshold:
            meta["weight_adjustments"] = {
                m: self.downgrade_multiplier for m in self.downgrade_modalities
            }
            meta["dress_mismatch"] = True
        else:
            meta["weight_adjustments"] = {}
            meta["dress_mismatch"] = False

        return s_dress, meta

    # ───────── 衣物区域裁剪 ─────────
    def _get_dress_crop(self, target: Any, kwargs: dict) -> np.ndarray | None:
        """从 target + 当前 RGB 帧裁剪衣物区域。

        优先级：
            1. kwargs['dress_crop']（调用方直接提供）
            2. target.dress_crop（已预裁剪）
            3. rgb_frame_provider(target) + target.bbox 实时裁剪
            4. target.face_crop（fallback：用 face_crop 近似）
        """
        explicit = kwargs.get("dress_crop")
        if explicit is not None:
            return explicit

        existing = getattr(target, "dress_crop", None)
        if existing is not None:
            return existing

        frame = kwargs.get("rgb_frame")
        if frame is None and self.rgb_frame_provider is not None:
            try:
                frame = self.rgb_frame_provider(target)
            except Exception:  # noqa: BLE001
                frame = None
        if frame is None:
            frame = getattr(target, "frame", None)

        bbox = getattr(target, "bbox", None)
        if frame is not None and bbox is not None:
            return self._crop_from_frame(frame, bbox)

        # 最后 fallback：face_crop（脸下方区域近似上半身衣物，不准但能用）
        return getattr(target, "face_crop", None)

    def _crop_from_frame(
        self,
        frame: np.ndarray,
        bbox: Any,
    ) -> np.ndarray | None:
        """根据 bbox 从整帧裁剪衣物区域（上半部）。"""
        if not hasattr(frame, "shape") or frame.size == 0:
            return None

        # bbox 可能是 tuple/list 或有 x1/y1/x2/y2 的对象
        if hasattr(bbox, "to_list"):
            bl = bbox.to_list()
        elif hasattr(bbox, "x1"):
            bl = [bbox.x1, bbox.y1, bbox.x2, bbox.y2]
        elif isinstance(bbox, (tuple, list)) and len(bbox) >= 4:
            bl = list(bbox[:4])
        else:
            return None

        x1, y1, x2, y2 = (int(v) for v in bl)
        h_frame, w_frame = frame.shape[:2]
        x1 = max(0, min(x1, w_frame - 1))
        x2 = max(x1 + 1, min(x2, w_frame))
        y1 = max(0, min(y1, h_frame - 1))
        y2 = max(y1 + 1, min(y2, h_frame))

        # 取上半部
        y_top_end = y1 + int((y2 - y1) * self.crop_top_ratio)
        crop = frame[y1:y_top_end, x1:x2]
        if crop.size == 0:
            return None
        return crop


__all__ = [
    "MODALITY_DRESS",
    "DEFAULT_DRESS_MISMATCH_THRESHOLD",
    "DEFAULT_DOWNGRADE_MULTIPLIER",
    "DEFAULT_DOWNGRADE_MODALITIES",
    "DressFilterProcessor",
]
