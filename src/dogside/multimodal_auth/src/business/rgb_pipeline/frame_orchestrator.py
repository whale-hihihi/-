"""端到端帧处理协调器（任务2.3.4）。

协调 RGB 上游管道 + 4 模态处理器 + 融合评分 + 三色灯判决。
不导入 cv2 / ultralytics / torch 等重依赖：组件由调用方注入。

向后兼容：通过 src/business/rgb_pipeline/coordinator.py 再 re-export 一次，
任务文档约定的导入路径仍然有效。
"""
from __future__ import annotations

import time
from collections import deque
from typing import Any, Callable, Deque

import numpy as np

from src.core.logging.logging_config import get_safe_logger
from src.data.entities.mapping import estimate_distance_from_bbox


class FrameOrchestrator:
    """端到端帧处理协调器。"""

    def __init__(
        self,
        rgb_pipeline: Any,
        gait_processor: Any,
        face_processor: Any,
        body_processor: Any,
        fusion_scorer: Any,
        traffic_light: Any,
        thermal_processor: Any | None = None,
        thermal_provider: Callable[[Any], Any] | None = None,
        dress_processor: Any | None = None,
        fence_handler: Any | None = None,
        rgb_frame_provider: Callable[[Any], Any] | None = None,
        distance_estimator: Callable[[Any], float | None] | None = None,
        enable_logging: bool = True,
    ):
        self.rgb_pipeline = rgb_pipeline
        self.gait_processor = gait_processor
        self.face_processor = face_processor
        self.body_processor = body_processor
        self.thermal_processor = thermal_processor
        self.thermal_provider = thermal_provider
        # 任务 B2.5：装束预筛选（软过滤）
        self.dress_processor = dress_processor
        # 任务 B3.5：电子围栏（RED 旁路）
        self.fence_handler = fence_handler
        self.rgb_frame_provider = rgb_frame_provider
        self.fusion_scorer = fusion_scorer
        self.traffic_light = traffic_light

        if distance_estimator is None:
            distance_estimator = self._default_distance_estimator
        self.distance_estimator = distance_estimator

        self.enable_logging = enable_logging
        self.logger = get_safe_logger("FrameOrchestrator") if enable_logging else None

        self.frame_count: int = 0
        self.recent_latency_ms: Deque[float] = deque(maxlen=60)

    # ───────── 主流程 ─────────
    def process_frame(self, frame: np.ndarray) -> dict:
        """端到端处理一帧。"""
        t0 = time.time()
        self.frame_count += 1

        targets = self.rgb_pipeline.process_frame(frame)
        active_track_ids: set[str] = set()
        results: list[dict] = []

        for target in targets:
            track_id = self._get(target, "track_id")
            active_track_ids.add(track_id)
            if not self._get(target, "is_valid", True):
                continue
            results.append(self._process_target(target))

        self._prune_stale_tracks(active_track_ids)

        elapsed_ms = (time.time() - t0) * 1000.0
        self.recent_latency_ms.append(elapsed_ms)

        if self.logger:
            self.logger.debug(
                f"frame {self.frame_count}: targets={len(targets)} "
                f"valid={len(results)} elapsed={elapsed_ms:.1f}ms"
            )

        return {
            "frame_id": self.frame_count,
            "n_targets": len(targets),
            "n_valid": len(results),
            "results": results,
            "elapsed_ms": elapsed_ms,
        }

    def _process_target(self, target: Any) -> dict:
        track_id = self._get(target, "track_id")
        bbox = self._get(target, "bbox")
        distance = self.distance_estimator(target)

        # 任务 B3.5：电子围栏先验检查（命中即跳过融合，节省计算）
        # 在写任何模态分数前检查，保证决策可被 fence 直接覆盖
        fence_violation = None
        if self.fence_handler is not None:
            try:
                fence_violation = self.fence_handler.check_bbox(target, distance=distance)
            except Exception as e:  # noqa: BLE001
                if self.logger:
                    self.logger.warning(f"fence_handler failed for {track_id}: {e}")

        if fence_violation is not None and fence_violation.decision is not None:
            # 命中围栏 → 跳过融合，直接写决策到黑板
            return self._process_fence_violation(
                target, distance, fence_violation,
            )

        per_modality: dict[str, dict] = {}
        per_modality["gait"] = self.gait_processor.process(target)
        per_modality["face"] = self.face_processor.process(target)
        per_modality["body"] = self.body_processor.process(target)
        if self.thermal_processor is not None:
            thermal_roi = None
            if self.thermal_provider is not None:
                try:
                    thermal_roi = self.thermal_provider(target)
                except Exception as e:  # noqa: BLE001
                    if self.logger:
                        self.logger.warning(f"thermal_provider failed for {track_id}: {e}")
            per_modality["thermal"] = self.thermal_processor.process(
                target, thermal_roi=thermal_roi,
            )

        # 任务 B2.5：装束预筛选（软过滤，在融合前写黑板）
        # 把 weight_adjustments 写入 meta，FusionScorer 会自动读取并应用
        if self.dress_processor is not None:
            extra_kwargs: dict[str, Any] = {}
            if self.rgb_frame_provider is not None:
                try:
                    extra_kwargs["rgb_frame"] = self.rgb_frame_provider(target)
                except Exception:  # noqa: BLE001
                    pass
            per_modality["dress"] = self.dress_processor.process(target, **extra_kwargs)

        s_total = self.fusion_scorer.score_session(track_id, distance=distance)
        decision = self.traffic_light.decide(track_id)

        scores = {m: r["score"] for m, r in per_modality.items()}
        modality_meta = {m: r["meta"] for m, r in per_modality.items() if r.get("meta")}
        modality_errors = {
            m: r["error"] for m, r in per_modality.items() if not r["ok"]
        }
        elapsed_per_modality = {m: r["elapsed_ms"] for m, r in per_modality.items()}

        return {
            "track_id": track_id,
            "bbox": tuple(bbox) if bbox else None,
            "distance": distance,
            "scores": scores,
            "s_total": s_total,
            "decision": decision,
            "modality_meta": modality_meta,
            "modality_errors": modality_errors,
            "elapsed_ms": elapsed_per_modality,
            "fence_violation": None,
        }

    def _process_fence_violation(
        self,
        target: Any,
        distance: float | None,
        violation: Any,
    ) -> dict:
        """命中围栏：跳过融合，直接把决策写入黑板。

        策略：
            - forbidden → RED：完全跳过所有 processor，节省算力
            - restricted → YELLOW：跳过融合，但写一个保守的 s_total=0.5
            - safe → 不应进入此分支（decision 为 None）
        """
        track_id = self._get(target, "track_id")
        bbox = self._get(target, "bbox")

        # 直接覆盖黑板的决策字段
        # 用 traffic_light 的回写路径保持一致性
        try:
            if violation.decision is not None:
                def _force_decision(session: Any) -> None:
                    # 写一个 sentinel s_total 强制 traffic_light 进入期望决策
                    if violation.decision == "RED":
                        session.s_total = 0.0
                    elif violation.decision == "YELLOW":
                        session.s_total = (self.traffic_light.theta_alarm +
                                           self.traffic_light.theta_pass) / 2.0
                    session.decision = violation.decision
                    session.decision_history.append(violation.decision)
                    session.meta["fence"] = {
                        "region_name": violation.region_name,
                        "level": violation.level,
                        "bbox_center": violation.bbox_center,
                    }

                self.traffic_light.blackboard.update_session(
                    track_id, _force_decision, create_if_missing=True,
                )
                # 通知 traffic_light 内部状态同步（绕过 raw_decision 平滑）
                with self.traffic_light._lock:
                    self.traffic_light._confirmed[track_id] = violation.decision
                    # 同时填满 raw_history 让后续 frames 也保持
                    history = self.traffic_light._raw_history.setdefault(
                        track_id,
                        __import__("collections").deque(maxlen=self.traffic_light.smooth_frames),
                    )
                    history.append(violation.decision)
        except Exception as e:  # noqa: BLE001
            if self.logger:
                self.logger.warning(f"fence force-decision failed for {track_id}: {e}")

        return {
            "track_id": track_id,
            "bbox": tuple(bbox) if bbox else None,
            "distance": distance,
            "scores": {},
            "s_total": None,
            "decision": violation.decision,
            "modality_meta": {
                "fence": {
                    "region_name": violation.region_name,
                    "level": violation.level,
                    "bbox_center": violation.bbox_center,
                },
            },
            "modality_errors": {},
            "elapsed_ms": {},
            "fence_violation": {
                "region_name": violation.region_name,
                "level": violation.level,
                "decision": violation.decision,
                "bbox_center": violation.bbox_center,
            },
        }

    # ───────── 辅助 ─────────
    @staticmethod
    def _default_distance_estimator(target: Any) -> float | None:
        bbox = getattr(target, "bbox", None)
        if bbox is None:
            return None
        if hasattr(bbox, "height"):
            h = float(bbox.height)
        elif isinstance(bbox, (tuple, list)) and len(bbox) >= 4:
            h = float(bbox[3]) - float(bbox[1])
        else:
            return None
        return estimate_distance_from_bbox(h)

    def _prune_stale_tracks(self, active_track_ids: set[str]) -> None:
        """清理已消失 track 的本地状态。"""
        body_ext = getattr(self.body_processor, "extractor", None)
        if body_ext is not None and hasattr(body_ext, "_ema_dict"):
            stale = [t for t in body_ext._ema_dict if t not in active_track_ids]
            for t in stale:
                body_ext.reset_track(t)
        if hasattr(self.traffic_light, "prune"):
            self.traffic_light.prune(active_track_ids)

    @staticmethod
    def _get(obj: Any, attr: str, default: Any = None) -> Any:
        return getattr(obj, attr, default)

    def get_stats(self) -> dict:
        if not self.recent_latency_ms:
            avg = max_ = min_ = 0.0
            fps = 0.0
        else:
            lat = list(self.recent_latency_ms)
            avg = float(np.mean(lat))
            max_ = float(np.max(lat))
            min_ = float(np.min(lat))
            fps = 1000.0 / avg if avg > 0 else 0.0
        return {
            "frame_count": self.frame_count,
            "avg_latency_ms": avg,
            "max_latency_ms": max_,
            "min_latency_ms": min_,
            "fps": fps,
        }

    def reset(self) -> None:
        self.frame_count = 0
        self.recent_latency_ms.clear()
        if hasattr(self.rgb_pipeline, "reset"):
            self.rgb_pipeline.reset()
        if hasattr(self.traffic_light, "reset"):
            self.traffic_light.reset()


__all__ = ["FrameOrchestrator"]
