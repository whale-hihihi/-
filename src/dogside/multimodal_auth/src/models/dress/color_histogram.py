"""HSV 颜色直方图（任务 B2.1）。

把 RGB 人体裁剪区域编码为 HSV 空间 8×8×8=512 bin 直方图，作为
装束颜色的指纹。与白名单模板比对用余弦相似度。

不依赖 cv2：RGB → HSV 用纯 numpy 实现（精度足够装束识别用途）。
若调用方已有 cv2，可走 `extract_with_cv2` 路径（性能更好）。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np


# ───────── 默认参数 ─────────

DEFAULT_BINS: tuple[int, int, int] = (8, 8, 8)  # H, S, V
DEFAULT_BIN_RANGES: tuple[tuple[float, float], ...] = (
    (0.0, 360.0),  # H ∈ [0, 360)
    (0.0, 1.0),    # S ∈ [0, 1]
    (0.0, 1.0),    # V ∈ [0, 1]
)


# ───────── RGB → HSV（纯 numpy）─────────


def rgb_to_hsv(rgb: np.ndarray) -> np.ndarray:
    """RGB uint8 图 → HSV float 图（H ∈ [0,360), S/V ∈ [0,1]）。

    输入 shape (H, W, 3) uint8；输出同 shape float32。
    与 cv2.cvtColor(BGR2HSV) 略有差异（cv2 H ∈ [0,180)），但
    用于装束识别无影响。
    """
    if rgb.ndim != 3 or rgb.shape[2] != 3:
        raise ValueError(f"输入必须是 (H,W,3) uint8，实际 shape={rgb.shape}")
    if rgb.dtype != np.uint8:
        rgb = rgb.astype(np.uint8)

    rgb_f = rgb.astype(np.float32) / 255.0
    r, g, b = rgb_f[..., 0], rgb_f[..., 1], rgb_f[..., 2]

    cmax = rgb_f.max(axis=-1)
    cmin = rgb_f.min(axis=-1)
    delta = cmax - cmin

    # Hue
    h = np.zeros_like(cmax)
    # cmax == r
    mask_r = (cmax == r) & (delta > 0)
    h[mask_r] = 60.0 * (((g - b) / np.where(delta == 0, 1, delta))[mask_r] % 6.0)
    # cmax == g
    mask_g = (cmax == g) & (delta > 0)
    h[mask_g] = 60.0 * (((b - r) / np.where(delta == 0, 1, delta))[mask_g] + 2.0)
    # cmax == b
    mask_b = (cmax == b) & (delta > 0)
    h[mask_b] = 60.0 * (((r - g) / np.where(delta == 0, 1, delta))[mask_b] + 4.0)

    # Saturation
    s = np.where(cmax > 0, delta / np.where(cmax == 0, 1, cmax), 0.0)

    # Value
    v = cmax

    return np.stack([h, s, v], axis=-1).astype(np.float32)


# ───────── 直方图提取 ─────────


def extract_histogram(
    image: np.ndarray,
    bins: tuple[int, int, int] = DEFAULT_BINS,
    ranges: tuple[tuple[float, float], ...] = DEFAULT_BIN_RANGES,
    *,
    use_cv2: bool = False,
) -> np.ndarray:
    """从 RGB 图像提取 HSV 直方图，返回 L2 归一化后的 1D 向量。

    Args:
        image: (H, W, 3) uint8 RGB 或 BGR 图像。
        bins: (H_bins, S_bins, V_bins) 三通道分桶数。
        ranges: 各通道的取值范围。
        use_cv2: True 时优先用 cv2.calcHist（若可用）。

    Returns:
        shape (bins[0]*bins[1]*bins[2],) 的 float32 向量，L2 归一化。
    """
    if image is None or image.size == 0:
        return np.zeros(bins[0] * bins[1] * bins[2], dtype=np.float32)

    if use_cv2:
        hist = _extract_with_cv2(image, bins, ranges)
        if hist is not None:
            return _l2_normalize(hist)

    hsv = rgb_to_hsv(image)
    hist = _histogram_nd(hsv, bins, ranges)
    return _l2_normalize(hist)


def _histogram_nd(
    hsv: np.ndarray,
    bins: tuple[int, int, int],
    ranges: tuple[tuple[float, float], ...],
) -> np.ndarray:
    """纯 numpy 多维直方图（不依赖 cv2）。"""
    h, s, v = hsv[..., 0], hsv[..., 1], hsv[..., 2]

    # 把每个通道的值映射到 bin index
    h_idx = _value_to_bin(h, ranges[0][0], ranges[0][1], bins[0])
    s_idx = _value_to_bin(s, ranges[1][0], ranges[1][1], bins[1])
    v_idx = _value_to_bin(v, ranges[2][0], ranges[2][1], bins[2])

    # 越界值（数值 NaN 或 inf）clip 到合法范围
    h_idx = np.clip(h_idx, 0, bins[0] - 1)
    s_idx = np.clip(s_idx, 0, bins[1] - 1)
    v_idx = np.clip(v_idx, 0, bins[2] - 1)

    # 扁平化索引：idx = h * (S*V) + s * V + v
    flat_idx = (h_idx * bins[1] + s_idx) * bins[2] + v_idx
    hist = np.bincount(flat_idx.ravel(), minlength=bins[0] * bins[1] * bins[2])
    return hist.astype(np.float32)


def _value_to_bin(
    values: np.ndarray, low: float, high: float, n_bins: int,
) -> np.ndarray:
    """把 [low, high] 区间的值映射到 [0, n_bins-1] 的 bin index。"""
    if high <= low:
        return np.zeros_like(values, dtype=np.int32)
    normalized = (values - low) / (high - low)
    return np.floor(normalized * n_bins).astype(np.int32)


def _l2_normalize(hist: np.ndarray) -> np.ndarray:
    """L2 归一化：x / ||x||₂。零向量保持零。"""
    norm = float(np.linalg.norm(hist))
    if norm < 1e-12:
        return hist.astype(np.float32)
    return (hist / norm).astype(np.float32)


def _extract_with_cv2(
    image: np.ndarray,
    bins: tuple[int, int, int],
    ranges: tuple[tuple[float, float], ...],
) -> np.ndarray | None:
    """用 cv2 提取 HSV 直方图。失败返回 None。"""
    try:
        import cv2
    except ImportError:
        return None

    try:
        # cv2 期望 BGR；如果调用方传 RGB，转换一下
        bgr = image[..., ::-1] if image.dtype == np.uint8 else image.astype(np.uint8)
        hsv_cv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
        # cv2 的 H 范围是 [0, 180)，S/V 是 [0, 255]
        # 为了与我们的 [0,360)/[0,1]/[0,1] 对齐，先转回我们的范围
        hsv_cv = hsv_cv.astype(np.float32)
        hsv_cv[..., 0] = hsv_cv[..., 0] * 2.0  # [0,180) → [0,360)
        hsv_cv[..., 1] = hsv_cv[..., 1] / 255.0  # [0,255] → [0,1]
        hsv_cv[..., 2] = hsv_cv[..., 2] / 255.0  # [0,255] → [0,1]
        return _histogram_nd(hsv_cv, bins, ranges)
    except Exception:
        return None


# ───────── 比对 ─────────


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """两个直方图向量的余弦相似度，返回 [-1, 1]。"""
    a = np.asarray(a, dtype=np.float32)
    b = np.asarray(b, dtype=np.float32)
    if a.shape != b.shape:
        raise ValueError(f"shape 不匹配: {a.shape} vs {b.shape}")
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-12:
        return 0.0
    return float(np.dot(a, b) / denom)


def histogram_match_score(
    query: np.ndarray,
    template: np.ndarray,
) -> float:
    """把 cosine similarity 映射到 [0, 1]：score = (sim + 1) / 2。"""
    sim = cosine_similarity(query, template)
    return (sim + 1.0) / 2.0


__all__ = [
    "DEFAULT_BINS",
    "DEFAULT_BIN_RANGES",
    "rgb_to_hsv",
    "extract_histogram",
    "cosine_similarity",
    "histogram_match_score",
]
