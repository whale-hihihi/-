"""热辐射业务处理器。

工作流：
    (target.thermal_roi 或 kwargs["thermal_roi"])
        → feature_extractor.extract_feature → 多千维特征向量
        → ThermalWhitelist.match → 余弦相似度 → S_thermal
        → write_feature(track_id, "thermal", S_thermal, {matched_id})

阶段A §3 任务3 说明：IR 是独立通道，不依赖 RGB bbox。
本处理器接受显式 thermal_roi（已是单通道 16-bit 温度 → 8-bit 灰度），
因此 coordinator 层需要负责 IR/RGB 配准（阶段B工作），
当前阶段 A 简化处理：直接接收已经 normalize 好的 ROI。
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.business.base_processor import BaseModalityProcessor
from src.business.thermal_recognition.whitelist import ThermalWhitelist


class ThermalProcessor(BaseModalityProcessor):
    """热辐射模态处理器。"""

    MODALITY = "thermal"

    def __init__(
        self,
        whitelist: ThermalWhitelist,
        blackboard: Any = None,
        feature_extractor: Any = None,  # 默认用 src.models.thermal.feature_extractor.extract_feature
    ):
        super().__init__(blackboard=blackboard)
        self.whitelist = whitelist
        if feature_extractor is None:
            # 延迟导入避免在缺少 cv2 的测试环境失败
            from src.models.thermal.feature_extractor import extract_feature
            feature_extractor = extract_feature
        self._extract_feature = feature_extractor

    def _extract(self, target: Any, **kwargs: Any) -> tuple[float, dict | None]:
        roi = kwargs.get("thermal_roi")
        if roi is None:
            roi = getattr(target, "thermal_roi", None)
        if roi is None or not hasattr(roi, "size") or roi.size == 0:
            return 0.0, {"reason": "no_thermal_roi"}

        feature = self._extract_feature(roi)
        match = self.whitelist.match(feature)
        meta = {
            "matched_id": match.get("person_id"),
            "raw_similarity": float(match.get("raw_similarity", 0.0)),
            "feature_dim": int(np.asarray(feature).shape[0]),
            "metric": match.get("metric", "cosine"),
            "feature": np.asarray(feature, dtype=np.float32).tolist(),
        }
        return float(match.get("score", 0.0)), meta


__all__ = ["ThermalProcessor"]
