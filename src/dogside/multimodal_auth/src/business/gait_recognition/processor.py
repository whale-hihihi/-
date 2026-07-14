"""步态业务处理器。

工作流：
    VerifiedTarget.silhouette_seq (RGB 裁剪队列)
        → YOLO-seg 或 Otsu → 二值剪影 (64, 44)
        → 滑动窗口 encode_single → 多个 256-dim 嵌入
        → GaitWhitelist.match (k-NN + 共识投票)
        → write_feature(track_id, "gait", S_gait, {consensus, matched_id, feature})
"""
from __future__ import annotations

from typing import Any

import numpy as np

from src.business.base_processor import BaseModalityProcessor
from src.data.interfaces.config import (
    GAIT_MIN_CONSENSUS,
    GAIT_SEQ_LENGTH,
    SILHOUETTE_METHOD,
    SILHOUETTE_TARGET_H,
    SILHOUETTE_TARGET_W,
    YOLO_SEG_CONF_THRESHOLD,
    YOLO_SEG_MODEL_PATH,
)


class GaitProcessor(BaseModalityProcessor):
    """步态模态处理器。

    Args:
        encoder: OpenGaitEncoder 实例。
        whitelist: GaitWhitelist 实例。
        blackboard: Blackboard 实例。
        seq_length: 步态序列帧数。
        window_stride: 滑动窗口步长。
        min_pixel_ratio: Otsu 模式下的最小像素占比（YOLO 模式下忽略）。
        silhouette_extractor: YOLOSilhouetteExtractor 实例，None 时根据配置自动创建。
    """

    MODALITY = "gait"

    def __init__(
        self,
        encoder: Any,           # src.models.gait.gait_encoder.OpenGaitEncoder
        whitelist: Any,         # src.models.gait.gait_encoder.GaitWhitelist
        blackboard: Any = None,
        seq_length: int = GAIT_SEQ_LENGTH,
        window_stride: int = 5,
        min_pixel_ratio: float = 0.005,
        silhouette_extractor: Any = None,
    ):
        super().__init__(blackboard=blackboard)
        self.encoder = encoder
        self.whitelist = whitelist
        self.seq_length = int(seq_length)
        self.window_stride = int(window_stride)
        self.min_pixel_ratio = float(min_pixel_ratio)

        # 剪影提取器：如果未显式传入且配置为 yolo_seg，自动创建
        if silhouette_extractor is not None:
            self.silhouette_extractor = silhouette_extractor
        elif SILHOUETTE_METHOD == "yolo_seg":
            try:
                from src.models.gait.silhouette_yolo import YOLOSilhouetteExtractor
                self.silhouette_extractor = YOLOSilhouetteExtractor(
                    model_path=YOLO_SEG_MODEL_PATH,
                    conf_threshold=YOLO_SEG_CONF_THRESHOLD,
                    target_size=(SILHOUETTE_TARGET_H, SILHOUETTE_TARGET_W),
                )
            except (ImportError, Exception):
                self.silhouette_extractor = None
        else:
            self.silhouette_extractor = None

    def _extract(self, target: Any, **kwargs: Any) -> tuple[float, dict | None]:
        seq = self._collect_silhouette_seq(target)
        if len(seq) < self.seq_length:
            return 0.0, {
                "reason": "insufficient_frames",
                "frames": len(seq),
                "required": self.seq_length,
            }

        silhouettes = self._rgb_seq_to_silhouettes(seq[-self.seq_length:])
        if silhouettes is None or len(silhouettes) < self.seq_length:
            return 0.0, {"reason": "no_valid_silhouettes"}

        # 滑动窗口产生多个嵌入用于共识投票
        embeddings = self._slide_encode(silhouettes)
        if embeddings.size == 0:
            return 0.0, {"reason": "encode_failed"}

        match = self.whitelist.match(embeddings)
        score = float(match.get("score", 0.0))
        meta: dict[str, Any] = {
            "matched_id": match.get("person_id"),
            "consensus": float(match.get("consensus", 0.0)),
            "n_embeddings": int(embeddings.shape[0]),
            "min_consensus": GAIT_MIN_CONSENSUS,
            "silhouette_method": SILHOUETTE_METHOD if self.silhouette_extractor else "otsu",
            "feature": embeddings.tolist() if embeddings.size > 0 else [],
        }
        return score, meta

    # ───────── 内部工具 ─────────
    @staticmethod
    def _collect_silhouette_seq(target: Any) -> list[np.ndarray]:
        seq = getattr(target, "silhouette_seq", None)
        if seq is None:
            return []
        if isinstance(seq, (list, tuple)):
            return list(seq)
        # collections.deque 等可迭代
        return list(seq)

    def _rgb_seq_to_silhouettes(self, frames: list[np.ndarray]) -> np.ndarray | None:
        out: list[np.ndarray] = []
        use_yolo = self.silhouette_extractor is not None

        for frame in frames:
            if frame is None or not hasattr(frame, "shape"):
                continue
            if use_yolo:
                sil = self.silhouette_extractor.extract_mask(frame)
            else:
                sil = self._to_silhouette(frame)
            if sil is None:
                continue
            out.append(sil)

        if len(out) < self.seq_length:
            return None

        # 统一到相同 HxW（取第一帧大小）
        ref_h, ref_w = out[0].shape[:2]
        try:
            import cv2
        except ImportError as e:
            raise RuntimeError(
                "GaitProcessor 需要 opencv-python 才能做剪影统一化: "
                f"{e}"
            )
        out = [
            (f if f.shape[:2] == (ref_h, ref_w)
             else cv2.resize(f, (ref_w, ref_h), interpolation=cv2.INTER_NEAREST))
            for f in out
        ]
        return np.stack(out).astype(np.uint8)

    def _to_silhouette(self, rgb_crop: np.ndarray) -> np.ndarray | None:
        """简易剪影：grayscale → Otsu → 形态学闭运算 → 像素占比过滤。

        像素占比过低说明可能没有完整人体，返回 None。
        """
        try:
            import cv2
        except ImportError as e:
            raise RuntimeError(
                "GaitProcessor 需要 opencv-python 才能做剪影提取: "
                f"{e}"
            )
        if rgb_crop.ndim == 2:
            gray = rgb_crop
        elif rgb_crop.ndim == 3:
            gray = cv2.cvtColor(rgb_crop, cv2.COLOR_BGR2GRAY)
        else:
            return None

        if gray.size == 0:
            return None

        _, binary = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
        binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)

        # 像素占比过滤：过小说明没有可信前景
        fg_ratio = float(np.count_nonzero(binary)) / binary.size
        if fg_ratio < self.min_pixel_ratio:
            return None
        return binary

    def _slide_encode(self, silhouettes: np.ndarray) -> np.ndarray:
        if self.encoder is None:
            return np.zeros((0, 256), dtype=np.float32)
        n = len(silhouettes)
        embs: list[np.ndarray] = []
        for start in range(0, n - self.seq_length + 1, self.window_stride):
            window = silhouettes[start:start + self.seq_length]
            emb = self.encoder.encode_single(window)
            embs.append(emb)
        if not embs:
            return np.zeros((0, 256), dtype=np.float32)
        return np.stack(embs).astype(np.float32)


__all__ = ["GaitProcessor"]
