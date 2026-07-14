"""IR-aware thermal provider（任务 B1.5）。

把 RGBIRAligner（B1.2）+ SyncedCapture（B1.4）封装为一个
可注入 FrameOrchestrator.thermal_provider 的回调。

用法：
    aligner = RGBIRAligner.from_calibration("data/calibration/rgb_ir_extrinsics.json")
    cap = SyncedCapture(rgb_source=camera_rgb, ir_source=camera_ir)
    cap.start()
    provider = IRAwareThermalProvider(aligner=aligner, capture=cap)

    orch = FrameOrchestrator(..., thermal_provider=provider)
    # frame_orchestrator 调用 provider(target) 时：
    #   1. 从 capture 拿当前 IR 帧（与当前 RGB 帧时间对齐）
    #   2. 用 aligner 把 target.bbox 投到 IR 坐标
    #   3. 裁剪 thermal_roi 返回
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.core.logging.logging_config import get_safe_logger
from src.data.acquisition.rgb_ir_aligner import RGBIRAligner
from src.data.acquisition.synced_capture import SyncedCapture


class IRAwareThermalProvider:
    """IR-aware thermal_roi provider。

    线程安全说明：本类本身无锁，但 SyncedCapture 内部已加锁。
    一个 provider 实例不应被多个 FrameOrchestrator 共享（除非各自
    持有独立的 capture 实例）。
    """

    def __init__(
        self,
        aligner: RGBIRAligner,
        capture: SyncedCapture,
        max_dt: float = 0.033,
        fallback_to_none: bool = True,
    ):
        """
        Args:
            aligner: 已加载 H 矩阵的 RGBIRAligner。
            capture: 已 start 的 SyncedCapture。
            max_dt: 同步时间偏差阈值（秒）。
            fallback_to_none: True 时任何失败都返回 None（让 ThermalProcessor 写 0 分）；
                False 时抛异常（用于测试）。
        """
        self.aligner = aligner
        self.capture = capture
        self.max_dt = float(max_dt)
        self.fallback_to_none = bool(fallback_to_none)
        self.logger = get_safe_logger("IRAwareThermalProvider")

        # 缓存最近一次同步结果，避免每个 target 都触发 capture.get_synced_pair
        # （一帧内多个 target 复用同一对 RGB/IR）
        self._cached_pair: tuple[Any, Any, float] | None = None
        self._cached_pair_frame_id: int | None = None

    def __call__(self, target: Any, *, frame_id: int | None = None) -> np.ndarray | None:
        """FrameOrchestrator 调用入口。

        Args:
            target: VerifiedTarget（含 bbox 属性）。
            frame_id: 可选的帧 ID，相同 frame_id 复用同一对 RGB/IR。

        Returns:
            thermal_roi ndarray 或 None。
        """
        try:
            ir_frame = self._get_ir_frame(frame_id)
            if ir_frame is None:
                return None
            bbox = self._extract_bbox(target)
            if bbox is None:
                return None
            roi, reason = self.aligner.align_bbox_to_thermal_roi(bbox, ir_frame)
            if roi is None:
                self.logger.debug(f"thermal_roi 投影失败: {reason}")
                return None
            return roi
        except Exception as e:  # noqa: BLE001
            if self.fallback_to_none:
                self.logger.warning(f"thermal provider 异常: {type(e).__name__}: {e}")
                return None
            raise

    def _get_ir_frame(self, frame_id: int | None) -> np.ndarray | None:
        """从 capture 取当前 IR 帧（同帧 ID 复用缓存）。"""
        if frame_id is not None and frame_id == self._cached_pair_frame_id and self._cached_pair is not None:
            return self._cached_pair[1]
        rgb, ir, dt = self.capture.get_synced_pair(max_dt=self.max_dt, timeout=0.05)
        self._cached_pair = (rgb, ir, dt)
        self._cached_pair_frame_id = frame_id
        return ir

    @staticmethod
    def _extract_bbox(target: Any) -> tuple[int, int, int, int] | None:
        bbox = getattr(target, "bbox", None)
        if bbox is None:
            return None
        if hasattr(bbox, "to_list"):
            bl = bbox.to_list()
            return (int(bl[0]), int(bl[1]), int(bl[2]), int(bl[3]))
        if hasattr(bbox, "x1"):
            return (int(bbox.x1), int(bbox.y1), int(bbox.x2), int(bbox.y2))
        if isinstance(bbox, (tuple, list)) and len(bbox) >= 4:
            return (int(bbox[0]), int(bbox[1]), int(bbox[2]), int(bbox[3]))
        return None

    def invalidate_cache(self) -> None:
        """显式清缓存（测试用）。"""
        self._cached_pair = None
        self._cached_pair_frame_id = None


# ───────── 简化工厂：无需 SyncedCapture 的轻量版 ─────────


class StaticIRProvider:
    """静态 IR 帧 + aligner 的 provider（用于测试或单帧处理场景）。

    每次调用都返回同一个 IR 帧的投影 ROI；不涉及多线程。
    """

    def __init__(self, aligner: RGBIRAligner, ir_frame: np.ndarray | None):
        self.aligner = aligner
        self.ir_frame = ir_frame

    def __call__(self, target: Any, **kwargs: Any) -> np.ndarray | None:
        if self.ir_frame is None:
            return None
        bbox = IRAwareThermalProvider._extract_bbox(target)
        if bbox is None:
            return None
        roi, _ = self.aligner.align_bbox_to_thermal_roi(bbox, self.ir_frame)
        return roi


__all__ = ["IRAwareThermalProvider", "StaticIRProvider"]
