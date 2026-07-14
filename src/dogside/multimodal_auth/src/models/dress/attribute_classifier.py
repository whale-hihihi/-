"""服装属性分类（任务 B2.2）。

阶段B MVP：基于图像统计的**启发式**属性估计。
真实生产应换成轻量 CNN（MobileNetV3 微调）；本模块预留可注入接口。

属性定义（与白名单模板字段对齐）：
    sleeve_length:  袖长 ∈ [0, 1]（0 = 短袖，1 = 长袖）
    layer_count:    层数 ∈ [0, 1]（0 = 单层，1 = 多层外套）
    brightness:     亮度 ∈ [0, 1]
    edge_density:   边缘密度 ∈ [0, 1]（高 = 复杂图案）

启发式逻辑：
    sleeve_length:  人体框上半部 vs 下半部边缘密度差异（粗略）
    layer_count:    整体亮度方差（外套多层 → 方差大）
    brightness:     V 通道均值
    edge_density:   Sobel 边缘像素占比（用 numpy 实现）
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import numpy as np


@dataclass
class DressAttributes:
    """装束属性集合，每个值 ∈ [0, 1]。"""

    sleeve_length: float = 0.5
    layer_count: float = 0.5
    brightness: float = 0.5
    edge_density: float = 0.5

    def to_vector(self) -> np.ndarray:
        """转 4-dim 向量，用于距离比对。"""
        return np.array(
            [self.sleeve_length, self.layer_count, self.brightness, self.edge_density],
            dtype=np.float32,
        )

    @classmethod
    def from_vector(cls, v: np.ndarray) -> "DressAttributes":
        v = np.asarray(v, dtype=np.float32).flatten()
        if v.size < 4:
            v = np.pad(v, (0, 4 - v.size), constant_values=0.5)
        return cls(
            sleeve_length=float(v[0]),
            layer_count=float(v[1]),
            brightness=float(v[2]),
            edge_density=float(v[3]),
        )

    def to_dict(self) -> dict:
        return {
            "sleeve_length": self.sleeve_length,
            "layer_count": self.layer_count,
            "brightness": self.brightness,
            "edge_density": self.edge_density,
        }


# ───────── 启发式分类器 ─────────


class HeuristicAttributeClassifier:
    """启发式属性分类器（不依赖 cv2 / torch）。

    可注入 `model_loader` 接受真实 CNN 加载函数（生产路径）；
    若 `model_loader is None` 则走启发式回退。
    """

    def __init__(
        self,
        model_loader: Callable[[], Any] | None = None,
        edge_threshold: float = 0.15,
    ):
        """
        Args:
            model_loader: 加载真实 CNN 模型的工厂函数。若返回 None 走启发式。
            edge_threshold: 边缘检测的归一化阈值。
        """
        self._model = None
        self._model_loader = model_loader
        self.edge_threshold = float(edge_threshold)
        if model_loader is not None:
            try:
                self._model = model_loader()
            except Exception:  # noqa: BLE001
                self._model = None

    @property
    def uses_cnn(self) -> bool:
        return self._model is not None

    def classify(self, image: np.ndarray) -> DressAttributes:
        """提取装束属性。"""
        if image is None or image.size == 0 or image.ndim != 3:
            return DressAttributes()  # 默认值 0.5

        if self._model is not None:
            try:
                return self._classify_with_cnn(image)
            except Exception:  # noqa: BLE001
                pass  # CNN 失败回退到启发式

        return self._classify_heuristic(image)

    # ───────── 启发式实现 ─────────
    def _classify_heuristic(self, image: np.ndarray) -> DressAttributes:
        """基于亮度、边缘、上下文对比的启发式属性估计。"""
        # 1. brightness: V 通道均值（用 RGB → 灰度近似）
        gray = self._rgb_to_gray(image)
        brightness = float(gray.mean() / 255.0)
        brightness = float(np.clip(brightness, 0.0, 1.0))

        # 2. edge_density: Sobel 边缘像素占比
        edges = self._sobel_edges(gray)
        edge_density = float(np.count_nonzero(edges) / edges.size)
        edge_density = float(np.clip(edge_density / 0.3, 0.0, 1.0))  # 归一化到 [0,1]

        # 3. sleeve_length: 上半部 vs 下半部边缘密度
        # 简化：上半部边缘密度低 → 短袖（手臂外露皮肤纹理少）
        # 上半部边缘密度高 → 长袖（衣服纹理多）
        h = gray.shape[0]
        upper = edges[: h // 2]
        lower = edges[h // 2 :]
        upper_density = float(np.count_nonzero(upper) / max(upper.size, 1))
        lower_density = float(np.count_nonzero(lower) / max(lower.size, 1))
        # 归一化差值
        sleeve_signal = (upper_density - lower_density) / max(upper_density + lower_density, 1e-6)
        sleeve_length = float(np.clip(0.5 + sleeve_signal * 2.0, 0.0, 1.0))

        # 4. layer_count: 全图亮度方差
        layer_signal = float(gray.std() / 80.0)
        layer_count = float(np.clip(layer_signal, 0.0, 1.0))

        return DressAttributes(
            sleeve_length=sleeve_length,
            layer_count=layer_count,
            brightness=brightness,
            edge_density=edge_density,
        )

    def _classify_with_cnn(self, image: np.ndarray) -> DressAttributes:
        """真实 CNN 推理（占位接口，model_loader 注入时调用）。"""
        # 期望 self._model 有 .predict(image) -> DressAttributes | dict | vector
        result = self._model.predict(image)
        if isinstance(result, DressAttributes):
            return result
        if isinstance(result, dict):
            return DressAttributes(
                sleeve_length=float(result.get("sleeve_length", 0.5)),
                layer_count=float(result.get("layer_count", 0.5)),
                brightness=float(result.get("brightness", 0.5)),
                edge_density=float(result.get("edge_density", 0.5)),
            )
        return DressAttributes.from_vector(np.asarray(result, dtype=np.float32))

    # ───────── 工具 ─────────
    @staticmethod
    def _rgb_to_gray(rgb: np.ndarray) -> np.ndarray:
        """RGB uint8 → 灰度 uint8（加权平均）。"""
        if rgb.dtype != np.uint8:
            rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        # 标准灰度公式
        return (
            0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]
        ).astype(np.uint8)

    def _sobel_edges(self, gray: np.ndarray) -> np.ndarray:
        """简化 Sobel 边缘检测（纯 numpy）。返回二值 uint8 边缘图。"""
        # 转 float 避免 overflow
        g = gray.astype(np.float32)
        # Sobel kernels
        kx = np.array([[-1, 0, 1], [-2, 0, 2], [-1, 0, 1]], dtype=np.float32)
        ky = kx.T

        # 卷积（手写，不依赖 scipy）
        gx = self._convolve(g, kx)
        gy = self._convolve(g, ky)
        mag = np.sqrt(gx * gx + gy * gy)

        # 归一化 + 阈值
        mag_max = float(mag.max()) if mag.size > 0 else 0.0
        if mag_max > 0:
            mag_norm = mag / mag_max
        else:
            mag_norm = mag
        edges = (mag_norm > self.edge_threshold).astype(np.uint8) * 255
        return edges

    @staticmethod
    def _convolve(image: np.ndarray, kernel: np.ndarray) -> np.ndarray:
        """3x3 卷积（无 padding，输出尺寸 -2）。"""
        h, w = image.shape
        kh, kw = kernel.shape
        out = np.zeros((h - kh + 1, w - kw + 1), dtype=np.float32)
        for i in range(kh):
            for j in range(kw):
                out += kernel[i, j] * image[i : i + out.shape[0], j : j + out.shape[1]]
        return out


# ───────── 比对 ─────────


def attributes_distance(a: DressAttributes, b: DressAttributes) -> float:
    """两个属性集合的归一化欧氏距离，返回 ∈ [0, 1]。"""
    v_a = a.to_vector()
    v_b = b.to_vector()
    # 4 维向量，最大距离 = sqrt(4) = 2
    dist = float(np.linalg.norm(v_a - v_b))
    return float(np.clip(dist / 2.0, 0.0, 1.0))


def attributes_match_score(a: DressAttributes, b: DressAttributes) -> float:
    """属性匹配分数 ∈ [0, 1]，1 = 完全一致。"""
    return 1.0 - attributes_distance(a, b)


__all__ = [
    "DressAttributes",
    "HeuristicAttributeClassifier",
    "attributes_distance",
    "attributes_match_score",
]
