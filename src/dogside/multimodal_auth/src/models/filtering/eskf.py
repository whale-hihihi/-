"""Error-State Kalman Filter (ESKF) — 多源传感器 3D 目标追踪。

技术路线 §4/§13：融合三支路 — 视觉(YOLO bbox) + LiDAR(DBSCAN 3D 聚类) + 单目深度(Depth Anything V2)，
ESKF 自动在视觉投影和雷达点云间进行协方差交叉分配，抗遮挡/弱光解算高频稳定 3D 坐标。

与现有 Kalman 的关系：
    - `kalman_filter.py` 的 KalmanFilterBox（8 态 bbox 平滑）保持不变，用于逐帧 bbox 平滑。
    - 本 ESKF 工作在更高层：用 bbox 中心的相机重投影作为视觉观测，融合 LiDAR 3D + 深度。

设计原则：
    - 纯 numpy 实现，无 ROS/IO 依赖，可单测。
    - 遵循 YawController / TrafficLightDecider 的"纯逻辑核心"模式。
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

import numpy as np


# ─────────────────────────────
# 姿态工具函数
# ─────────────────────────────

def quaternion_to_rotation_matrix(q: np.ndarray) -> np.ndarray:
    """四元数 [w, x, y, z] → 3×3 旋转矩阵。"""
    w, x, y, z = q[0], q[1], q[2], q[3]
    R = np.array([
        [1 - 2*y*y - 2*z*z,     2*x*y - 2*w*z,     2*x*z + 2*w*y],
        [    2*x*y + 2*w*z, 1 - 2*x*x - 2*z*z,     2*y*z - 2*w*x],
        [    2*x*z - 2*w*y,     2*y*z + 2*w*x, 1 - 2*x*x - 2*y*y],
    ], dtype=np.float64)
    return R


def rotation_matrix_to_quaternion(R: np.ndarray) -> np.ndarray:
    """3×3 旋转矩阵 → 四元数 [w, x, y, z]."""
    trace = np.trace(R)
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w = 0.25 / s
        x = (R[2, 1] - R[1, 2]) * s
        y = (R[0, 2] - R[2, 0]) * s
        z = (R[1, 0] - R[0, 1]) * s
    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2])
        w = (R[2, 1] - R[1, 2]) / s
        x = 0.25 * s
        y = (R[0, 1] + R[1, 0]) / s
        z = (R[0, 2] + R[2, 0]) / s
    elif R[1, 1] > R[2, 2]:
        s = 2.0 * math.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2])
        w = (R[0, 2] - R[2, 0]) / s
        x = (R[0, 1] + R[1, 0]) / s
        y = 0.25 * s
        z = (R[1, 2] + R[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1])
        w = (R[1, 0] - R[0, 1]) / s
        x = (R[0, 2] + R[2, 0]) / s
        y = (R[1, 2] + R[2, 1]) / s
        z = 0.25 * s
    q = np.array([w, x, y, z], dtype=np.float64)
    return q / np.linalg.norm(q)


def skew_symmetric(v: np.ndarray) -> np.ndarray:
    """3 维向量 → 3×3 反对称矩阵。"""
    return np.array([
        [0,      -v[2],   v[1]],
        [v[2],    0,     -v[0]],
        [-v[1],  v[0],    0   ],
    ], dtype=np.float64)


# ─────────────────────────────
# 数据类
# ─────────────────────────────

@dataclass
class ESKFState:
    """ESKF 输出状态，供 MPC / FollowFSM 消费。"""
    position: np.ndarray          # [x, y, z] in odom frame
    velocity: np.ndarray          # [vx, vy, vz] m/s
    orientation: np.ndarray       # quaternion [w, x, y, z]
    covariance_trace: float       # trace(P)，位置不确定性指标
    is_tracking: bool             # 是否对目标有稳定锁定
    track_id: str | None          # 关联的 track_id
    last_update_time: float = 0.0
    distance: float = 0.0         # 水平距离 (m)
    azimuth: float = 0.0          # 相对方位角 (rad)


@dataclass
class MeasurementEntry:
    """带时间戳的传感器测量。"""
    sensor_type: str              # "vision" | "lidar" | "depth"
    data: dict[str, Any]          # 传感器特定数据
    timestamp: float


# ─────────────────────────────
# 测量缓冲区
# ─────────────────────────────

class MeasurementBuffer:
    """环形缓冲区，用于多速率传感器时间戳对齐。

    各传感器典型速率：
        LiDAR (go2_dynamic_detector):  ~10 Hz
        RGB camera (YOLO+ByteTrack):  ~15-30 Hz
        Depth (Depth Anything V2):    ~15 Hz
        ESKF 输出:                    ≥30 Hz

    缓冲在 ESKF 更新周期内取出 [t_last, t_now] 的所有测量，
    按时间戳排序后依次 predict → update。
    """

    def __init__(self, max_size: int = 200):
        self._buffer: deque[MeasurementEntry] = deque(maxlen=max_size)
        self._max_size = max_size

    def add(self, sensor_type: str, data: dict[str, Any], timestamp: float) -> None:
        """添加一次传感器测量。"""
        self._buffer.append(MeasurementEntry(
            sensor_type=sensor_type, data=data, timestamp=timestamp,
        ))

    def drain(self, t_start: float, t_end: float) -> list[MeasurementEntry]:
        """取出并移除 (t_start, t_end] 范围内的所有测量，按时间戳升序排列。

        Args:
            t_start: 上一帧的时间戳（不含）。
            t_end:   当前帧的时间戳（含）。

        Returns:
            排序后的测量列表。
        """
        drained: list[MeasurementEntry] = []
        remaining: deque[MeasurementEntry] = deque(maxlen=self._max_size)

        while self._buffer:
            entry = self._buffer.popleft()
            if t_start < entry.timestamp <= t_end:
                drained.append(entry)
            elif entry.timestamp > t_end:
                remaining.append(entry)
            # entry.timestamp <= t_start → 丢弃（过期）

        self._buffer = remaining
        drained.sort(key=lambda e: e.timestamp)
        return drained

    def clear(self) -> None:
        self._buffer.clear()

    def __len__(self) -> int:
        return len(self._buffer)


# ─────────────────────────────
# ESKF 核心
# ─────────────────────────────

class ErrorStateKalmanFilter:
    """误差状态卡尔曼滤波器 — 多源传感器 3D 目标位姿估计。

    Nominal State (15D):
        x_nom = [p(3), v(3), q(4), b_a(3), b_omega(2)]
        p:   位置 (odom 系)
        v:   速度
        q:   姿态四元数 (名义值)
        b_a: 加速度计偏置 (简化: 省去加速度计，仅预测位置)
        b_omega: 陀螺仪偏置 (简化: 无需 IMU)

    简化后 Nominal State (9D) — 针对非配合目标追踪:
        x_nom = [p_x, p_y, p_z, v_x, v_y, v_z, q_w, q_x, q_y, q_z]
        实际只追踪 3D 位置 + 速度 + 朝向，不追踪 IMU 偏置。

    Error State (9D):
        delta_x = [delta_p(3), delta_v(3), delta_theta(3)]
        delta_theta 为局部角向量 (angle-axis)，是 SO(3) 流形上的切向量。

    观测模型:
        A) LiDAR 3D 聚类中心 — 直接观测 [p_x, p_y, p_z]
        B) 视觉 2D bbox — 重投影观测 [u, v]
        C) 单目深度 — 距离观测 |p - p_cam|

    协方差交叉:
        多传感器同时段内到达 → 用 CI 融合，权重 ∝ trace(各传感器当前 P)
        P_fused⁻¹ = Σ ω_i · H_iᵀ · R_i⁻¹ · H_i

    Usage:
        eskf = ErrorStateKalmanFilter(
            init_position=np.array([2.0, 1.0, 0.0]),
            init_velocity=np.array([0.0, 0.0, 0.0]),
            camera_intrinsics=K,  # 3×3 matrix
        )
        # per frame:
        measurements = buffer.drain(t_last, t_now)
        for m in measurements:
            if m.sensor_type == "lidar":
                eskf.update_lidar(m.data["position"], m.timestamp)
            elif m.sensor_type == "vision":
                eskf.update_vision(m.data["bbox_center"], m.timestamp)
            elif m.sensor_type == "depth":
                eskf.update_depth(m.data["depth_value"], m.timestamp)
        state = eskf.get_state()
    """

    # ── 索引常量 ──
    IDX_P = slice(0, 3)       # position
    IDX_V = slice(3, 6)       # velocity
    IDX_THETA = slice(6, 9)   # orientation error (angle-axis)

    DIM_STATE = 9             # error state dimension
    DIM_POS = 3
    DIM_VEL = 3
    DIM_TH = 3

    def __init__(
        self,
        init_position: np.ndarray | None = None,
        init_velocity: np.ndarray | None = None,
        camera_intrinsics: np.ndarray | None = None,
        camera_extrinsics: np.ndarray | None = None,
        *,
        process_noise_pos: float = 0.01,
        process_noise_vel: float = 0.1,
        process_noise_theta: float = 0.001,
        obs_noise_lidar_pos: float = 0.05,
        obs_noise_vision_pixel: float = 10.0,
        obs_noise_depth_m: float = 0.1,
        use_covariance_intersection: bool = True,
    ):
        """初始化 ESKF。

        Args:
            init_position: 初始 3D 位置猜测 [x, y, z]。默认原点。
            init_velocity: 初始速度 [vx, vy, vz]。默认零速。
            camera_intrinsics: 3×3 相机内参矩阵 K。
            camera_extrinsics: 4×4 刚体变换 T_wc（世界→相机）。
        """
        # ── 名义状态 ──
        self._p: np.ndarray = np.asarray(init_position, dtype=np.float64).copy() if init_position is not None else np.zeros(3)
        self._v: np.ndarray = np.asarray(init_velocity, dtype=np.float64).copy() if init_velocity is not None else np.zeros(3)
        self._q: np.ndarray = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)  # identity

        # ── 相机内外参 ──
        self._K: np.ndarray | None = camera_intrinsics.astype(np.float64) if camera_intrinsics is not None else None
        self._T_wc: np.ndarray | None = camera_extrinsics.astype(np.float64) if camera_extrinsics is not None else None

        # ── 误差状态协方差 ──
        self.P: np.ndarray = np.eye(self.DIM_STATE, dtype=np.float64)
        self.P[0:3, 0:3] *= 1.0      # position uncertainty ~1m²
        self.P[3:6, 3:6] *= 0.5      # velocity uncertainty
        self.P[6:9, 6:9] *= 0.1      # orientation uncertainty ~0.1 rad²

        # ── 过程噪声 ──
        self._Q: np.ndarray = np.diag([
            process_noise_pos, process_noise_pos, process_noise_pos,
            process_noise_vel, process_noise_vel, process_noise_vel,
            process_noise_theta, process_noise_theta, process_noise_theta,
        ])

        # ── 观测噪声 ──
        self._R_lidar: np.ndarray = np.eye(3, dtype=np.float64) * (obs_noise_lidar_pos ** 2)
        self._R_vision: np.ndarray = np.eye(2, dtype=np.float64) * (obs_noise_vision_pixel ** 2)
        self._R_depth: np.ndarray = np.array([[obs_noise_depth_m ** 2]], dtype=np.float64)

        # ── 协方差交叉 ──
        self._use_ci: bool = use_covariance_intersection

        # ── 状态历史 ──
        self._t_last_update: float = 0.0
        self._track_id: str | None = None
        self._n_updates: int = 0
        self._n_consecutive_misses: int = 0

    # ─────────────────────────────
    # 公共接口
    # ─────────────────────────────

    @property
    def position(self) -> np.ndarray:
        """当前 3D 位置 (odom 系)。"""
        return self._p.copy()

    @property
    def velocity(self) -> np.ndarray:
        """当前 3D 速度。"""
        return self._v.copy()

    @property
    def orientation(self) -> np.ndarray:
        """当前姿态四元数。"""
        return self._q.copy()

    @property
    def covariance_trace(self) -> float:
        """位置协方差的 trace，衡量不确定性。越小越确定。"""
        return float(np.trace(self.P[0:3, 0:3]))

    def predict(self, dt: float) -> None:
        """预测步骤：由恒定速度模型传播名义状态和误差协方差。

        Args:
            dt: 距上一帧的时间间隔 (s)。
        """
        if dt <= 0.0:
            return

        # ── 名义状态传播（恒定速度）──
        self._p = self._p + self._v * dt
        # v, q 不变

        # ── 误差状态转移矩阵 F (9×9) ──
        # δp_{k+1} = δp_k + δv_k * dt
        # δv_{k+1} = δv_k
        # δθ_{k+1} = δθ_k
        F = np.eye(self.DIM_STATE, dtype=np.float64)
        F[0:3, 3:6] = np.eye(3) * dt  # δp += δv * dt

        # ── 过程噪声协方差传播 ──
        # Q_discrete ≈ F · Q · Fᵀ · dt  (简化：取对角元素线性缩放)
        # 更精确：用系统噪声增益矩阵 G
        G = np.zeros((self.DIM_STATE, self.DIM_STATE), dtype=np.float64)
        G[0:3, 0:3] = np.eye(3) * dt        # position from velocity noise
        G[3:6, 3:6] = np.eye(3) * math.sqrt(dt)  # velocity random walk
        G[6:9, 6:9] = np.eye(3) * math.sqrt(dt)

        Qd = G @ self._Q @ G.T

        # ── 协方差传播 ──
        self.P = F @ self.P @ F.T + Qd

        self._t_last_update += dt

    def update_lidar(self, position_3d: np.ndarray, timestamp: float) -> None:
        """LiDAR 3D 聚类中心观测更新。

        Args:
            position_3d: [x, y, z] 在 odom 系下的目标位置。
            timestamp: 测量时间戳 (s)。
        """
        dt = timestamp - self._t_last_update if self._t_last_update > 0 else 0.0
        if dt > 0:
            self.predict(dt)

        # 观测模型：h(x) = p
        z = np.asarray(position_3d, dtype=np.float64).ravel()[:3]
        z_pred = self._p.copy()

        # 雅可比 H (3×9)：∂h/∂δx — 只观测位置
        H = np.zeros((3, self.DIM_STATE), dtype=np.float64)
        H[0:3, 0:3] = np.eye(3)

        self._apply_update(z, z_pred, H, self._R_lidar)

        self._t_last_update = timestamp
        self._n_updates += 1
        self._n_consecutive_misses = 0
        self._track_id = self._track_id or "L-0"

    def update_vision(
        self,
        bbox_center: tuple[float, float],
        timestamp: float,
        bbox_size: tuple[float, float] | None = None,
    ) -> None:
        """视觉 2D bbox 重投影观测更新。

        Args:
            bbox_center: 图像平面上的 (u, v) 中心像素坐标。
            timestamp: 测量时间戳 (s)。
            bbox_size: (width, height) 可选，用于估计观测噪声缩放。
        """
        if self._K is None:
            return  # 无相机内参，跳过视觉更新

        dt = timestamp - self._t_last_update if self._t_last_update > 0 else 0.0
        if dt > 0:
            self.predict(dt)

        # ── 重投影观测模型 ──
        # 将 3D 点 p_w 投影到图像平面
        # p_c = R_wc @ p_w + t_wc  (世界→相机)
        # 若未提供外参，假设相机坐标系 ≈ odom 坐标系（狗头相机前向安装）
        if self._T_wc is not None:
            R_wc = self._T_wc[0:3, 0:3]
            t_wc = self._T_wc[0:3, 3]
            p_c = R_wc @ self._p + t_wc
        else:
            p_c = self._p.copy()

        # 针孔相机投影
        if p_c[2] <= 1e-6:
            return  # 点在相机后方，跳过

        fx, fy = self._K[0, 0], self._K[1, 1]
        cx, cy = self._K[0, 2], self._K[1, 2]

        u_pred = fx * p_c[0] / p_c[2] + cx
        v_pred = fy * p_c[1] / p_c[2] + cy

        z_pred = np.array([u_pred, v_pred], dtype=np.float64)
        z = np.array([float(bbox_center[0]), float(bbox_center[1])], dtype=np.float64)

        # ── 雅可比 H (2×9) ──
        # ∂(u,v) / ∂δp, ∂(u,v) / ∂δv, ∂(u,v) / ∂δθ
        # 使用链式法则：∂(u,v)/∂p_c · ∂p_c/∂p_w · ∂p_w/∂δx
        X, Y, Z = float(p_c[0]), float(p_c[1]), float(p_c[2])
        Z2 = Z * Z

        # ∂(u,v)/∂p_c (2×3)
        du_dpc = np.array([
            [fx / Z,     0,     -fx * X / Z2],
            [0,      fy / Z,     -fy * Y / Z2],
        ], dtype=np.float64)

        # ∂p_c/∂p_w (3×3) = R_wc
        if self._T_wc is not None:
            dpc_dpw = self._T_wc[0:3, 0:3]
        else:
            dpc_dpw = np.eye(3, dtype=np.float64)

        # ∂p_w/∂δp = I(3)
        # ∂p_w/∂δθ = -[p_w]× (but we simplify — position error doesn't depend on orientation error)
        H_p = du_dpc @ dpc_dpw  # (2×3)

        H = np.zeros((2, self.DIM_STATE), dtype=np.float64)
        H[0:2, 0:3] = H_p
        # velocity + orientation columns remain zero

        # 观测噪声按 bbox 大小适当缩放
        R = self._R_vision.copy()
        if bbox_size is not None:
            area_ratio = (bbox_size[0] * bbox_size[1]) / (640 * 480)
            scale = max(1.0, 1.0 / max(area_ratio, 0.01))
            R *= scale

        self._apply_update(z, z_pred, H, R)

        self._t_last_update = timestamp
        self._n_updates += 1
        self._n_consecutive_misses = 0

    def update_depth(self, depth_value: float, timestamp: float) -> None:
        """单目深度观测更新。

        Args:
            depth_value: 度量深度值 (m)，来自 Depth Anything V2 + MetricCalibrator。
            timestamp: 测量时间戳 (s)。
        """
        dt = timestamp - self._t_last_update if self._t_last_update > 0 else 0.0
        if dt > 0:
            self.predict(dt)

        # 观测模型：h(x) = |p_w - p_cam| ≈ |p_w|（假设相机在原点附近）
        if self._T_wc is not None:
            p_c = self._T_wc[0:3, 0:3] @ self._p + self._T_wc[0:3, 3]
        else:
            p_c = self._p.copy()

        z_pred_val = float(np.linalg.norm(p_c))
        if z_pred_val < 1e-6:
            return

        z_pred = np.array([z_pred_val], dtype=np.float64)
        z = np.array([float(depth_value)], dtype=np.float64)

        # 雅可比 H (1×9)：∂|p_c|/∂p_c · ∂p_c/∂p_w · ∂p_w/∂δx
        dh_dpc = (p_c / z_pred_val).reshape(1, 3)  # (1×3)

        if self._T_wc is not None:
            dpc_dpw = self._T_wc[0:3, 0:3]
        else:
            dpc_dpw = np.eye(3, dtype=np.float64)

        H_p = dh_dpc @ dpc_dpw  # (1×3)

        H = np.zeros((1, self.DIM_STATE), dtype=np.float64)
        H[0, 0:3] = H_p

        self._apply_update(z, z_pred, H, self._R_depth)

        self._t_last_update = timestamp
        self._n_updates += 1
        self._n_consecutive_misses = 0

    def mark_miss(self) -> None:
        """标记一帧未收到有效测量，用于检测目标丢失。"""
        self._n_consecutive_misses += 1

    # ─────────────────────────────
    # 状态输出
    # ─────────────────────────────

    def get_position(self) -> np.ndarray:
        """获取当前 3D 位置估计 (odom 系)。"""
        return self._p.copy()

    def get_velocity(self) -> np.ndarray:
        """获取当前 3D 速度估计。"""
        return self._v.copy()

    def get_state(self) -> ESKFState:
        """获取完整的 ESKFState 快照。"""
        p = self._p.copy()
        v = self._v.copy()
        # 计算水平距离
        dist = float(np.linalg.norm(p[:2]))
        azimuth = float(math.atan2(p[1], p[0]))
        return ESKFState(
            position=p,
            velocity=v,
            orientation=self._q.copy(),
            covariance_trace=self.covariance_trace,
            is_tracking=self.is_tracking,
            track_id=self._track_id,
            last_update_time=self._t_last_update,
            distance=dist,
            azimuth=azimuth,
        )

    @property
    def is_tracking(self) -> bool:
        """是否有稳定的目标锁定。

        判定条件：至少更新过 N 帧，且连续丢失帧数未超阈值。
        """
        return self._n_updates >= 3 and self._n_consecutive_misses < 5

    def reset(self, position: np.ndarray | None = None, velocity: np.ndarray | None = None) -> None:
        """重置 ESKF 状态（目标丢失或切换时调用）。"""
        if position is not None:
            self._p = np.asarray(position, dtype=np.float64).ravel()[:3].copy()
        if velocity is not None:
            self._v = np.asarray(velocity, dtype=np.float64).ravel()[:3].copy()
        self._q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self.P = np.eye(self.DIM_STATE, dtype=np.float64)
        self.P[0:3, 0:3] *= 1.0
        self.P[3:6, 3:6] *= 0.5
        self.P[6:9, 6:9] *= 0.1
        self._n_updates = 0
        self._n_consecutive_misses = 0
        self._track_id = None

    # ─────────────────────────────
    # 内部方法
    # ─────────────────────────────

    def _apply_update(
        self,
        z: np.ndarray,
        z_pred: np.ndarray,
        H: np.ndarray,
        R: np.ndarray,
    ) -> None:
        """标准 Kalman 更新 + 可选的协方差交叉。

        Args:
            z: 实际测量值。
            z_pred: 预测的测量值 h(x_nom)。
            H: 观测雅可比 ∂h/∂δx。
            R: 观测噪声协方差。
        """
        innovation = (z - z_pred).ravel()

        # Kalman 增益
        S = H @ self.P @ H.T + R
        try:
            S_inv = np.linalg.inv(S)
        except np.linalg.LinAlgError:
            # 数值不稳定，用伪逆回退
            S_inv = np.linalg.pinv(S)
        K = self.P @ H.T @ S_inv

        # 误差状态更新
        delta_x = K @ innovation

        # 注入名义状态
        self._inject_error_state(delta_x)

        # 协方差更新
        I_KH = np.eye(self.DIM_STATE) - K @ H

        if self._use_ci:
            # 协方差交叉 (Covariance Intersection)
            # 融合预测协方差 P 和观测协方差 R 的信息
            # 权重反比于不确定性: 更确定的传感器权重更高
            P_trace = max(np.trace(self.P), 1e-12)
            R_trace = max(np.trace(R), 1e-12)

            # 标准 Joseph 更新
            P_joseph = I_KH @ self.P @ I_KH.T + K @ R @ K.T

            # CI: P_fused = (ω·P^{-1} + (1-ω)·(H^T·R^{-1}·H))^{-1}
            # 简化: 用协方差加权平均近似
            # ω ∝ 1/trace(P): 预测更确定 → 更信任预测
            omega = (1.0 / P_trace) / ((1.0 / P_trace) + (1.0 / R_trace))
            omega = max(0.3, min(0.95, omega))

            # 用 ω 在 Joseph 和纯观测更新间插值
            self.P = omega * P_joseph + (1.0 - omega) * self.P
        else:
            # 标准 Joseph 形式（数值更稳定）
            self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T

        # 对称化保证数值稳定
        self.P = 0.5 * (self.P + self.P.T)

    def _inject_error_state(self, delta_x: np.ndarray) -> None:
        """将误差状态注入名义状态，然后重置误差状态为零。

        - δp → p += δp
        - δv → v += δv
        - δθ → q = exp(δθ) ⊗ q  (SO(3) 指数映射)
        """
        delta_x = delta_x.ravel()
        # 位置修正
        self._p += delta_x[self.IDX_P]
        # 速度修正
        self._v += delta_x[self.IDX_V]
        # 朝向修正 — SO(3) 指数映射
        delta_theta = delta_x[self.IDX_THETA]
        theta_norm = float(np.linalg.norm(delta_theta))
        if theta_norm > 1e-12:
            axis = delta_theta / theta_norm
            # exp(θ·a) → 四元数 (cos(θ/2), a·sin(θ/2))
            half = 0.5 * theta_norm
            delta_q = np.array([
                math.cos(half),
                axis[0] * math.sin(half),
                axis[1] * math.sin(half),
                axis[2] * math.sin(half),
            ])
            # q_new = delta_q ⊗ q_old
            self._q = _quaternion_multiply(delta_q, self._q)


def _quaternion_multiply(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    """四元数乘法 q1 ⊗ q2。"""
    w1, x1, y1, z1 = q1[0], q1[1], q1[2], q1[3]
    w2, x2, y2, z2 = q2[0], q2[1], q2[2], q2[3]
    return np.array([
        w1*w2 - x1*x2 - y1*y2 - z1*z2,
        w1*x2 + x1*w2 + y1*z2 - z1*y2,
        w1*y2 - x1*z2 + y1*w2 + z1*x2,
        w1*z2 + x1*y2 - y1*x2 + z1*w2,
    ], dtype=np.float64)


__all__ = [
    "ErrorStateKalmanFilter",
    "MeasurementBuffer",
    "ESKFState",
    "MeasurementEntry",
    "quaternion_to_rotation_matrix",
    "rotation_matrix_to_quaternion",
]
