"""业务模态处理器基类。

约定：
    算法层（src/models/）只产出原始相似度分数与元数据。
    业务层（src/business/）通过 Processor 适配算法层，把分数写入黑板。

    每个 Processor 接收一个 VerifiedTarget（RGB 上游管道产出），
    返回 {"score": float, "meta": dict} 用于审计，同时通过
    Blackboard.write_feature 写入对应模态。

    算法调用失败时不抛异常，写入 score=0.0 + meta={"error": str(e)}，
    保证主循环不被单模态故障打断。
"""
from __future__ import annotations

import time
from typing import Any

from src.data.interfaces.blackboard_interface import Blackboard, get_blackboard


class BaseModalityProcessor:
    """单模态处理器基类。

    子类必须：
        - 设置类属性 MODALITY（与 src.data.interfaces.config.ALL_MODALITIES 一致）
        - 实现 _extract(target, **kwargs) -> (score, meta_or_None)
    """

    MODALITY: str = ""

    def __init__(self, blackboard: Blackboard | None = None):
        if not self.MODALITY:
            raise ValueError(f"{type(self).__name__}.MODALITY must be set by subclass")
        self.blackboard = blackboard or get_blackboard()

    def process(self, target: Any, **kwargs: Any) -> dict[str, Any]:
        """主入口：算法提取 → 黑板写入 → 返回审计载荷。

        Args:
            target: RGB 上游产出的 VerifiedTarget（duck-typed，至少有 track_id）。
            **kwargs: 模态特定补充输入（如 ThermalProcessor 需要 thermal_roi）。

        Returns:
            {"track_id": str, "modality": str, "score": float,
             "meta": dict, "elapsed_ms": float, "ok": bool, "error": str | None}
        """
        track_id = self._get_track_id(target)
        t0 = time.time()
        try:
            score, meta = self._extract(target, **kwargs)
            ok = True
            error = None
        except Exception as e:  # noqa: BLE001 - 业务层吞掉算法异常以保证 pipeline 不中断
            score, meta = 0.0, {"error": f"{type(e).__name__}: {e}"}
            ok = False
            error = str(e)

        elapsed_ms = (time.time() - t0) * 1000.0
        self.blackboard.write_feature(track_id, self.MODALITY, float(score), meta)

        return {
            "track_id": track_id,
            "modality": self.MODALITY,
            "score": float(score),
            "meta": meta or {},
            "elapsed_ms": elapsed_ms,
            "ok": ok,
            "error": error,
        }

    # ───────── 子类覆盖 ─────────
    def _extract(self, target: Any, **kwargs: Any) -> tuple[float, dict | None]:
        raise NotImplementedError

    # ───────── 公共工具 ─────────
    @staticmethod
    def _get_track_id(target: Any) -> str:
        track_id = getattr(target, "track_id", None)
        if not track_id:
            raise ValueError("target 缺少 track_id 字段")
        return str(track_id)


__all__ = ["BaseModalityProcessor"]
