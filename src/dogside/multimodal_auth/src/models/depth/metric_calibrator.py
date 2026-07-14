"""度量深度校准器 — 将相对深度转换为度量深度 (米)。

原理:
    Depth Anything V2 输出的是相对深度 d_rel，与真实度量深度 d_metric 之间存在
    全局的 scale 和 shift 关系:
        d_metric = scale × d_rel + shift

    通过 LiDAR 稀疏点对来估计 scale 和 shift:
        1. 收集 N 对 (LiDAR 投影深度, 相对深度) 对应点
        2. 用最小二乘法求解 scale 和 shift
        3. 在线运行时用 RLS（递归最小二乘）持续更新

    在线更新使用指数遗忘因子(forgetting factor)来适应缓慢的场景变化。
"""
from __future__ import annotations

import math
from collections import deque
from typing import Tuple

import numpy as np


class MetricCalibrator:
    """度量深度校准器 — 相对深度 → 度量深度。

    使用 LiDAR 稀疏点估计 scale 和 shift：
        d_metric = scale × d_rel + shift

    Usage:
        cal = MetricCalibrator(buffer_size=100, forgetting_factor=0.99)

        # 离线收集对应点
        cal.add_correspondence(d_rel=0.35, d_lidar=4.2)
        cal.add_correspondence(d_rel=0.42, d_lidar=5.1)
        # ...

        # 离线校准
        scale, shift = cal.calibrate()
        # scale ≈ 12.0, shift ≈ 0.0

        # 在线应用
        depth_metric = cal.apply(depth_rel_map)

        # 在线更新 (收到新的 LiDAR 点时)
        cal.online_update(d_rel=0.33, d_lidar=3.9, forgetting_factor=0.99)
    """

    def __init__(
        self,
        buffer_size: int = 100,
        forgetting_factor: float = 0.99,
        min_correspondences: int = 10,
        scale_init: float = 10.0,
        shift_init: float = 0.0,
    ):
        """初始化校准器。

        Args:
            buffer_size: 对应点对的环形缓冲大小。
            forgetting_factor: RLS 在线更新的遗忘因子 (0 < λ <= 1)。
                              越接近 1 表示历史数据权重保留越久。
            min_correspondences: 进行校准所需的最少对应点数。
            scale_init: 初始 scale 估计（用于在线更新，离线校准前）。
            shift_init: 初始 shift 估计。
        """
        self._buffer_size = buffer_size
        self._forgetting_factor = forgetting_factor
        self._min_correspondences = min_correspondences
        self._scale = scale_init
        self._shift = shift_init
        self._valid = False  # 是否已完成有效校准

        # 对应点缓冲 {(d_rel, d_lidar), ...}
        self._buffer: deque[tuple[float, float]] = deque(maxlen=buffer_size)

        # RLS 在线更新状态
        # 求解 θ = [scale, shift]^T 使得 ||y - X·θ||² 最小
        # y_i = d_lidar, x_i = [d_rel, 1]
        # RLS: P = (X^T X)^{-1} 的递推
        self._P: np.ndarray = np.eye(2, dtype=np.float64) * 1000.0  # 高初始不确定性
        self._theta: np.ndarray = np.array([scale_init, shift_init], dtype=np.float64)

    # ─────────────────────────────
    # 公共接口
    # ─────────────────────────────

    def add_correspondence(self, d_rel: float, d_lidar: float) -> None:
        """添加一对 (相对深度, LiDAR 深度) 对应点。

        Args:
            d_rel: 相对深度值（来自 Depth Anything V2 输出，在目标 pixel 处的值）。
            d_lidar: LiDAR 投影到该 pixel 的度量深度 (m)。
        """
        if d_rel <= 0 or d_lidar <= 0:
            return
        self._buffer.append((float(d_rel), float(d_lidar)))

    def calibrate(self) -> tuple[float, float]:
        """用收集的所有对应点做最小二乘校准。

        Returns:
            (scale, shift)：d_metric = scale × d_rel + shift。

        Raises:
            RuntimeError: 对应点不足 min_correspondences。
        """
        if len(self._buffer) < self._min_correspondences:
            raise RuntimeError(
                f"对应点不足: {len(self._buffer)}/{self._min_correspondences}"
            )

        # 构造线性系统: X · θ = y
        # X = [[d_rel_1, 1], [d_rel_2, 1], ...]
        # y = [d_lidar_1, d_lidar_2, ...]
        n = len(self._buffer)
        X = np.ones((n, 2), dtype=np.float64)
        y = np.zeros(n, dtype=np.float64)

        for i, (d_rel, d_lidar) in enumerate(self._buffer):
            X[i, 0] = d_rel
            y[i] = d_lidar

        # 最小二乘: θ = (X^T X)^{-1} X^T y
        try:
            XtX = X.T @ X
            Xty = X.T @ y
            theta = np.linalg.solve(XtX, Xty)
        except np.linalg.LinAlgError:
            # 用伪逆回退
            theta = np.linalg.pinv(X) @ y

        self._scale = float(theta[0])
        self._shift = float(theta[1])
        self._theta = theta.copy()

        # 更新 RLS 协方差（大重置，反映新校准）
        self._P = np.eye(2, dtype=np.float64) * 0.01

        self._valid = True
        return self._scale, self._shift

    def apply(self, d_rel_map: np.ndarray) -> np.ndarray:
        """将相对深度图转换为度量深度图。

        Args:
            d_rel_map: (H, W) 相对深度图。

        Returns:
            (H, W) 度量深度图 (m)。
        """
        return self._scale * d_rel_map + self._shift

    def online_update(
        self,
        d_rel: float,
        d_lidar: float,
        forgetting_factor: float | None = None,
    ) -> tuple[float, float]:
        """RLS 在线更新 — 收到新的 LiDAR 点时更新 scale/shift。

        使用带遗忘因子的递归最小二乘：
            P_{k+1} = (1/λ) · (P_k - (P_k·x)(P_k·x)^T / (λ + x^T·P_k·x))
            θ_{k+1} = θ_k + P_{k+1} · x · (y - x^T·θ_k)

        Args:
            d_rel: 新观察到的相对深度。
            d_lidar: 对应的 LiDAR 深度。
            forgetting_factor: 遗忘因子 λ。默认为构造时设置的值。

        Returns:
            (scale, shift) 更新后的值。
        """
        lam = forgetting_factor if forgetting_factor is not None else self._forgetting_factor
        lam = max(0.5, min(1.0, lam))

        x = np.array([float(d_rel), 1.0], dtype=np.float64)
        y = float(d_lidar)

        # RLS 更新
        Px = self._P @ x
        xTPx = float(x @ Px)
        gain = Px / (lam + xTPx)
        innovation = y - float(x @ self._theta)

        self._theta += gain * innovation
        self._P = (1.0 / lam) * (self._P - np.outer(gain, Px))
        # 保持对称性
        self._P = 0.5 * (self._P + self._P.T)

        self._scale = float(self._theta[0])
        self._shift = float(self._theta[1])
        self._valid = True

        return self._scale, self._shift

    # ─────────────────────────────
    # 状态查询
    # ─────────────────────────────

    @property
    def scale(self) -> float:
        """当前 scale 估计。"""
        return self._scale

    @property
    def shift(self) -> float:
        """当前 shift 估计。"""
        return self._shift

    @property
    def is_valid(self) -> bool:
        """是否已有有效的校准结果。"""
        return self._valid

    @property
    def n_correspondences(self) -> int:
        """当前缓冲的对应点数量。"""
        return len(self._buffer)

    def reset(self) -> None:
        """重置校准器状态。"""
        self._buffer.clear()
        self._P = np.eye(2, dtype=np.float64) * 1000.0
        self._theta = np.array([self._scale, self._shift], dtype=np.float64)
        self._valid = False

    # ─────────────────────────────
    # 便捷方法
    # ─────────────────────────────

    def extract_depth_at_bbox(
        self,
        depth_map: np.ndarray,
        bbox: tuple[int, int, int, int],
        percentile: float = 50.0,
    ) -> float | None:
        """从度量深度图中提取 bbox 区域的代表性深度值。

        Args:
            depth_map: (H, W) 度量深度图。
            bbox: (x1, y1, x2, y2) 边界框。
            percentile: 取区域深度分布的百分位数（默认 50 = 中位数）。

        Returns:
            代表性深度值 (m)，或 None（bbox 无效时）。
        """
        x1, y1, x2, y2 = bbox
        x1 = max(0, int(x1))
        y1 = max(0, int(y1))
        x2 = min(depth_map.shape[1], int(x2))
        y2 = min(depth_map.shape[0], int(y2))

        if x2 <= x1 or y2 <= y1:
            return None

        roi = depth_map[y1:y2, x1:x2]
        valid = roi[roi > 0]
        if len(valid) == 0:
            return None

        return float(np.percentile(valid, percentile))


__all__ = [
    "MetricCalibrator",
]
