"""YOLO-seg 人体剪影提取器（Task 3.3）。

替代传统 Otsu 二值化：YOLOv8/v11-seg 分割模型实时输出人体 mask，
对衣着颜色、光照、移动背景鲁棒。

技术路线 §5 明确要求：
    "YOLO 剪影提取 — 替代传统背景减除（移动背景下背景建模失效），从 RGB 帧实时分割人体剪影"

用法：
    extractor = YOLOSilhouetteExtractor(model_path="yolov8n-seg.pt")
    mask = extractor.extract_mask(rgb_crop)  # (64, 44) uint8 binary mask or None
    masks = extractor.extract_from_video("walk.mp4")  # list of masks
"""
from __future__ import annotations

from typing import Sequence

import numpy as np

# ───────── 可选依赖 ─────────
try:
    import cv2 as _cv2
except ImportError:
    _cv2 = None

try:
    from ultralytics import YOLO as _YOLO
except ImportError:
    _YOLO = None


class YOLOSilhouetteExtractor:
    """YOLO 分割模型剪影提取器。

    Args:
        model_path: YOLOv8/v11-seg 模型路径（.pt / .engine / .onnx）。
        conf_threshold: 检测置信度阈值。
        target_size: 输出 mask 尺寸 (H, W)，默认 64×44（GaitSet 输入）。
        use_tensorrt: Jetson 上是否使用 TensorRT 引擎（需预导出 .engine）。
    """

    def __init__(
        self,
        model_path: str = "yolov8n-seg.pt",
        conf_threshold: float = 0.5,
        target_size: tuple[int, int] = (64, 44),
        use_tensorrt: bool = False,
    ):
        if _cv2 is None:
            raise ImportError(
                "YOLOSilhouetteExtractor 需要 opencv-python: pip install opencv-python"
            )
        if _YOLO is None:
            raise ImportError(
                "YOLOSilhouetteExtractor 需要 ultralytics: pip install ultralytics"
            )

        self.model_path = str(model_path)
        self.conf_threshold = float(conf_threshold)
        self.target_h, self.target_w = int(target_size[0]), int(target_size[1])
        self.use_tensorrt = bool(use_tensorrt)

        # 延迟加载模型
        self._model = None

    # ───────── 公开 API ─────────

    def extract_mask(self, rgb_crop: np.ndarray) -> np.ndarray | None:
        """从 RGB 人体裁剪提取剪影 mask。

        Args:
            rgb_crop: (H, W, 3) BGR/ RGB 人体区域裁剪。

        Returns:
            (target_H, target_W) uint8 二值 mask（0/255），或 None（未检出人体）。
        """
        if rgb_crop is None or rgb_crop.size == 0:
            return None
        if rgb_crop.ndim != 3 or rgb_crop.shape[2] != 3:
            return None

        model = self._get_model()
        h, w = rgb_crop.shape[:2]
        if h < 20 or w < 20:
            return None

        results = model(rgb_crop, conf=self.conf_threshold, verbose=False)
        if not results or len(results) == 0:
            return None

        result = results[0]
        if result.masks is None:
            return None

        # 取第一个 person 类别的 mask
        masks_data = result.masks.data
        if masks_data is None or len(masks_data) == 0:
            return None

        # 聚合所有检测到的 mask（OR 操作）
        combined = np.zeros((h, w), dtype=np.uint8)
        for mask_tensor in masks_data:
            mask_np = (mask_tensor.cpu().numpy() * 255).astype(np.uint8)
            mask_np = _cv2.resize(mask_np, (w, h), interpolation=_cv2.INTER_NEAREST)
            combined = np.maximum(combined, mask_np)

        if np.count_nonzero(combined) == 0:
            return None

        # 缩放到目标尺寸
        mask_resized = _cv2.resize(
            combined, (self.target_w, self.target_h),
            interpolation=_cv2.INTER_NEAREST,
        )
        return mask_resized

    def extract_from_video(
        self,
        video_path: str,
        stride: int = 5,
    ) -> list[np.ndarray]:
        """从视频文件提取全部剪影序列。

        Args:
            video_path: 视频文件路径。
            stride: 帧间隔（每 N 帧取一帧）。

        Returns:
            非空 mask 列表，每个 (target_H, target_W) uint8。
        """
        masks: list[np.ndarray] = []
        try:
            cap = _cv2.VideoCapture(video_path)
            if not cap.isOpened():
                return masks

            frame_idx = 0
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if frame_idx % stride == 0:
                    mask = self.extract_mask(frame)
                    if mask is not None:
                        masks.append(mask)
                frame_idx += 1
            cap.release()
        except Exception:
            pass
        return masks

    # ───────── 内部 ─────────

    def _get_model(self):
        if self._model is None:
            self._model = _YOLO(self.model_path)
        return self._model

    # ───────── 兼容旧 Otsu 接口 ─────────

    @staticmethod
    def otsu_silhouette(
        rgb_crop: np.ndarray,
        min_pixel_ratio: float = 0.005,
    ) -> np.ndarray | None:
        """Otsu 二值化剪影（兼容旧接口，作为 fallback）。

        当 YOLO 模型不可用时，可通过此静态方法回退到传统方案。
        """
        if _cv2 is None:
            return None
        if rgb_crop.ndim == 2:
            gray = rgb_crop
        elif rgb_crop.ndim == 3:
            gray = _cv2.cvtColor(rgb_crop, _cv2.COLOR_BGR2GRAY)
        else:
            return None
        if gray.size == 0:
            return None

        _, binary = _cv2.threshold(gray, 0, 255, _cv2.THRESH_BINARY + _cv2.THRESH_OTSU)
        kernel = _cv2.getStructuringElement(_cv2.MORPH_ELLIPSE, (3, 3))
        binary = _cv2.morphologyEx(binary, _cv2.MORPH_CLOSE, kernel)

        fg_ratio = float(np.count_nonzero(binary)) / binary.size
        if fg_ratio < min_pixel_ratio:
            return None
        return binary


__all__ = ["YOLOSilhouetteExtractor"]
