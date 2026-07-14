"""四模态融合权重配置表与动态权重计算。

阶段A 默认权重表（来自 阶段A_任务与分工.md §1.3）：

    | 距离区间             | w_gait | w_thermal | w_body | w_face |
    | -------------------- | ------ | --------- | ------ | ------ |
    | 远 (d > 15m)         | 0.40   | 0.30      | 0.20   | 0.10   |
    | 中 (5m < d ≤ 15m)    | 0.25   | 0.25      | 0.15   | 0.35   |
    | 近 (d ≤ 5m)          | 0.10   | 0.10      | 0.10   | 0.70   |

近距离且 Q_face 偏低时，触发动权重回流：
    w_face_actual    = 0.70 × Q_face
    w_gait_actual    = 0.10 + (0.70 - w_face_actual) × 0.50
    w_thermal_actual = 0.10 + (0.70 - w_face_actual) × 0.35
    w_body_actual    = 0.10 + (0.70 - w_face_actual) × 0.15

阶段二 P2：sigmoid 连续门控替代三档硬切换（通过 fusion.continuous_gating 开关控制）。
    w_face(d)    = σ((d-5)/T_mid) · (1-σ((d-15)/T_far))    # 软带通
    w_gait(d)    = σ((d-15)/T_far)                            # 远场主导
    w_thermal(d) = mid_peak(d) · 0.5 + 0.1                    # 中场峰值
    w_body       = 0.1                                          # 常量小贡献
    归一化后权重和为 1，近场仍走 Q_face 回流。
"""
from __future__ import annotations

import math
from dataclasses import dataclass

from src.data.interfaces.config import (
    DISTANCE_MID_MAX,
    DISTANCE_NEAR_MAX,
    FACE_QUALITY_THRESHOLD,
    FUSION_CONTINUOUS_GATING,
    SIGMOID_T_FAR,
    SIGMOID_T_MID,
)


@dataclass(frozen=True)
class WeightSet:
    """归一化的四模态权重集合。"""

    gait: float
    thermal: float
    body: float
    face: float

    def as_dict(self) -> dict[str, float]:
        return {
            "gait": self.gait,
            "thermal": self.thermal,
            "body": self.body,
            "face": self.face,
        }

    @property
    def total(self) -> float:
        return self.gait + self.thermal + self.body + self.face


# ───────── 基础权重表（按距离区间）─────────
WEIGHTS_FAR = WeightSet(gait=0.40, thermal=0.30, body=0.20, face=0.10)
WEIGHTS_MID = WeightSet(gait=0.25, thermal=0.25, body=0.15, face=0.35)
WEIGHTS_NEAR = WeightSet(gait=0.10, thermal=0.10, body=0.10, face=0.70)

# 按上界从小到大顺序排列：第一个满足 distance ≤ upper_bound 的区间即为命中
_BASE_WEIGHT_TABLE: tuple[tuple[float, WeightSet], ...] = (
    (DISTANCE_NEAR_MAX, WEIGHTS_NEAR),   # d ≤ 5m
    (DISTANCE_MID_MAX, WEIGHTS_MID),     # 5m < d ≤ 15m
    (float("inf"), WEIGHTS_FAR),         # d > 15m
)

# 近距离人脸权重回流的分配比例（gait:thermal:body = 50:35:15）
_REFLOW_RATIOS = WeightSet(gait=0.50, thermal=0.35, body=0.15, face=0.0)


def get_base_weights(distance: float) -> WeightSet:
    """根据距离查询基础权重表（不做人脸质量动态调整）。

    Args:
        distance: 目标到相机的距离（米）。

    Returns:
        对应距离区间的归一化权重集合。距离为非正数或 None 视为远距离。
    """
    if distance is None or distance <= 0:
        return WEIGHTS_FAR
    for upper_bound, weights in _BASE_WEIGHT_TABLE:
        if distance <= upper_bound:
            return weights
    return WEIGHTS_FAR


def _apply_face_quality_reflow(
    base: WeightSet,
    q_face: float,
) -> WeightSet:
    """近距离专用：依据 Q_face 把人脸权重回流到其他三个模态。"""
    target_face = base.face * max(0.0, min(1.0, q_face))
    reflow = base.face - target_face  # 从 face 流出的权重总量
    return WeightSet(
        gait=base.gait + reflow * _REFLOW_RATIOS.gait,
        thermal=base.thermal + reflow * _REFLOW_RATIOS.thermal,
        body=base.body + reflow * _REFLOW_RATIOS.body,
        face=target_face,
    )


def compute_dynamic_weights(
    distance: float | None,
    q_face: float | None = None,
    use_continuous: bool | None = None,
) -> WeightSet:
    """计算动态权重。

    远/中距离直接返回基础权重表；近距离且 Q_face 缺失或低于阈值时，
    按 _REFLOW_RATIOS 把人脸权重回流到其他三个模态，保证权重和恒为 1。

    Args:
        distance: 目标距离（米），None 视为远距离。
        q_face: 人脸质量分数 [0,1]。
        use_continuous: None 时从配置读取 FUSION_CONTINUOUS_GATING。
    """
    if use_continuous is None:
        use_continuous = FUSION_CONTINUOUS_GATING

    if use_continuous:
        return compute_continuous_weights(distance, q_face,
                                          T_mid=SIGMOID_T_MID, T_far=SIGMOID_T_FAR)

    base = get_base_weights(distance if distance is not None else -1.0)

    # 仅近距离触发回流
    if distance is None or distance > DISTANCE_NEAR_MAX:
        return base

    if q_face is None or q_face < FACE_QUALITY_THRESHOLD:
        q_face_effective = 0.0 if q_face is None else q_face
    else:
        q_face_effective = q_face

    if q_face_effective >= 1.0:
        return base  # Q_face 满分，无需回流

    return _apply_face_quality_reflow(base, q_face_effective)


def _sigmoid(x: float) -> float:
    """数值稳定的 sigmoid 函数。"""
    if x >= 0:
        return 1.0 / (1.0 + math.exp(-x))
    else:
        exp_x = math.exp(x)
        return exp_x / (1.0 + exp_x)


def compute_continuous_weights(
    distance: float | None,
    q_face: float | None = None,
    T_mid: float = 2.0,
    T_far: float = 2.0,
) -> WeightSet:
    """Sigmoid 连续门控权重。

    w_face(d)    = σ((d-5)/T_mid) · (1-σ((d-15)/T_far))    # 近场主导 → 远场衰减
    w_gait(d)    = σ((d-15)/T_far)                            # 远场主导
    w_thermal(d) = mid_peak(d) · 0.5 + 0.1                    # 中场峰值（约 10m 处最大）
    w_body       = 0.1                                          # 常量小贡献

    所有原始权重经过归一化使总和为 1，近场仍走 Q_face 回流。

    Args:
        distance: 目标距离（米），None/≤0 视为远距离。
        q_face: 人脸质量分数，近场回流时生效。
        T_mid: 近→中过渡温度参数，越大越平缓。
        T_far: 中→远过渡温度参数，越大越平缓。

    Returns:
        归一化的 WeightSet。
    """
    if distance is None or distance <= 0:
        distance = 30.0  # 保守远场

    d_near = DISTANCE_NEAR_MAX   # 5m
    d_far = DISTANCE_MID_MAX     # 15m

    # 软带通：人脸权重在近场高、远场低
    w_face_raw = _sigmoid((distance - d_near) / T_mid) * (1.0 - _sigmoid((distance - d_far) / T_far))

    # 远场主导：步态
    w_gait_raw = _sigmoid((distance - d_far) / T_far)

    # 中场峰值：热成像在 ~10m 处权重最大
    mid_peak = _sigmoid((distance - d_near) / T_mid) * _sigmoid((d_far - distance) / T_far)
    w_thermal_raw = mid_peak * 0.5 + 0.1

    # 常量
    w_body_raw = 0.1

    # 归一化
    total = w_face_raw + w_gait_raw + w_thermal_raw + w_body_raw
    if total > 1e-9:
        weights = WeightSet(
            gait=w_gait_raw / total,
            thermal=w_thermal_raw / total,
            body=w_body_raw / total,
            face=w_face_raw / total,
        )
    else:
        return WEIGHTS_FAR

    # 近场 Q_face 回流（复用现有机制）
    if distance <= d_near and q_face is not None and q_face < 1.0:
        weights = _apply_face_quality_reflow(weights, q_face)

    return weights


__all__ = [
    "WeightSet",
    "WEIGHTS_FAR",
    "WEIGHTS_MID",
    "WEIGHTS_NEAR",
    "get_base_weights",
    "compute_dynamic_weights",
    "compute_continuous_weights",
    "_sigmoid",
]
