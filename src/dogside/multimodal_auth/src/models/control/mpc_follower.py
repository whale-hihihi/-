"""MPC 模型预测控制跟随器 — 纯逻辑核心。

技术路线 §13：预测时域 N=10（前瞻 1s），min Σ(‖x_k - x_target‖²_Q + ‖u_k‖²_R)，
约束 v∈[0,1.5]m/s, ω∈[-1,1]rad/s, 安全距离 2~5m。

求解器：osqp（纯 C ADMM，适合 Jetson ARM），无 cvxpy 符号开销。

状态 (5D):   x = [p_x, p_y, θ, v, ω]
控制 (2D):   u = [a, α]

离散动力学 (Euler, dt=0.1s):
    p_{k+1}   = p_k + v_k · cos(θ_k) · dt
    p_{k+1}   = p_k + v_k · sin(θ_k) · dt
    θ_{k+1}   = θ_k + ω_k · dt
    v_{k+1}   = v_k + a_k · dt
    ω_{k+1} = ω_k + α_k · dt

用法:
    mpc = MPCFollower()
    v_cmd, omega_cmd = mpc.solve(
        current_state=np.array([px, py, theta, v, omega]),
        target_position=np.array([px_t, py_t]),
        target_velocity=np.array([vx_t, vy_t]),
    )
    # 将 (v_cmd, omega_cmd) 送入 dds_web_bridge 的 50Hz 速度回路
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

# osqp 是可选依赖（Jetson 上可通过 pip install osqp 安装）
# 不可用时用备选纯 Python QP 求解器或简单比例控制器
_OSQP_AVAILABLE = False
try:
    import osqp as _osqp
    from scipy import sparse as _sparse
    _OSQP_AVAILABLE = True
except ImportError:
    pass


# ─────────────────────────────
# 纯 Python 轻量 QP 求解器（osqp 不可用时的回退）
# ─────────────────────────────

def _simple_proportional_control(
    current_state: np.ndarray,
    target_pos: np.ndarray,
    safe_dist_min: float,
    safe_dist_max: float,
    v_max: float,
    omega_max: float,
) -> tuple[float, float]:
    """简单比例控制器 — osqp 不可用时的降级方案。

    策略:
        1. 计算机器人到目标的距离和方位
        2. 距离 > safe_dist_max → 加速靠近
        3. 距离 < safe_dist_min → 减速/后退
        4. 方位偏差 → 纯比例角速度
    """
    px, py, theta = float(current_state[0]), float(current_state[1]), float(current_state[2])
    tx, ty = float(target_pos[0]), float(target_pos[1])

    # 水平距离
    dx = tx - px
    dy = ty - py
    dist = math.hypot(dx, dy)

    # 目标相对于机器人的方位
    target_bearing = math.atan2(dy, dx)
    angle_error = _normalize_angle(target_bearing - theta)

    # 距离控制
    if dist > safe_dist_max:
        v_cmd = v_max * min(1.0, (dist - safe_dist_max) / 3.0)
    elif dist < safe_dist_min:
        # 太近，后退或停止
        v_cmd = -0.2 * (safe_dist_min - dist) / max(safe_dist_min, 0.1)
        v_cmd = max(-0.5, v_cmd)
    else:
        v_cmd = 0.0

    v_cmd = max(0.0, min(v_max, v_cmd))

    # 角速度控制 (P-control)
    K_omega = 1.5
    omega_cmd = K_omega * angle_error
    omega_cmd = max(-omega_max, min(omega_max, omega_cmd))

    return float(v_cmd), float(omega_cmd)


def _normalize_angle(a: float) -> float:
    """将角度归一化到 [-π, π]。"""
    while a > math.pi:
        a -= 2 * math.pi
    while a < -math.pi:
        a += 2 * math.pi
    return a


# ─────────────────────────────
# OSQP-based MPC
# ─────────────────────────────

class MPCFollower:
    """模型预测控制器 — 纯逻辑。

    使用 OSQP 求解以下 QP:

        min  Σ_{k=0}^{N-1} [
            (p_k - p_t)^T @ Q_pos @ (p_k - p_t)
            + Q_theta · (θ_k - θ_des)²
            + u_k^T @ R @ u_k
        ] + terminal_cost

        s.t.  x_{k+1} = f(x_k, u_k)     ← 线性化后变为 A_k x_k + B_k u_k + c_k
              v_k ∈ [0, v_max]
              ω_k ∈ [-ω_max, ω_max]
              a_k ∈ [-a_max, a_max]
              α_k ∈ [-α_max, α_max]
              d_k ∈ [safe_min, safe_max]   ← 软约束

    构造方法:
        将非线性动力学在当前工作点线性化，形成时变线性系统，
        然后转为标准 QP: min 0.5 z^T H z + f^T z  s.t. l ≤ A z ≤ u
    """

    def __init__(
        self,
        horizon: int = 10,
        dt: float = 0.1,
        Q_pos: tuple[float, float] = (1.0, 1.0),
        Q_theta: float = 0.5,
        R_accel: tuple[float, float] = (0.1, 0.05),
        v_max: float = 1.5,
        omega_max: float = 1.0,
        a_max: float = 8.0,
        alpha_max: float = 4.0,
        safe_distance_min: float = 2.0,
        safe_distance_max: float = 5.0,
        solver_warm_start: bool = True,
        solver_max_iter: int = 200,
    ):
        """初始化 MPC 控制器。

        Args:
            horizon: 预测时域 N（步数）。
            dt: 离散时间步长 (s)。
            Q_pos: 位置跟踪权重 [Q_x, Q_y]。
            Q_theta: 朝向跟踪权重。
            R_accel: 控制代价权重 [R_a, R_alpha]。
            v_max: 最大前进速度 (m/s)。
            omega_max: 最大角速度 (rad/s)。
            a_max: 最大线加速度 (m/s²)。
            alpha_max: 最大角加速度 (rad/s²)。
            safe_distance_min: 最小安全距离 (m)。
            safe_distance_max: 最大跟随距离 (m)。
            solver_warm_start: 是否用上一帧的解作为初值。
            solver_max_iter: OSQP 最大迭代次数。
        """
        self.N = horizon
        self.dt = dt
        self.Q_pos = np.diag([float(Q_pos[0]), float(Q_pos[1])])
        self.Q_theta = float(Q_theta)
        self.R = np.diag([float(R_accel[0]), float(R_accel[1])])

        self.v_max = v_max
        self.omega_max = omega_max
        self.a_max = a_max
        self.alpha_max = alpha_max
        self.safe_dist_min = safe_distance_min
        self.safe_dist_max = safe_distance_max

        self._solver_warm_start = solver_warm_start
        self._solver_max_iter = solver_max_iter

        # 上一帧的解（warm start）
        self._prev_u_seq: np.ndarray | None = None

        # OSQP solver 实例（按需构建，因为维度固定）
        self._solver = None
        self._solver_setup = False

    # ─────────────────────────────
    # 公共接口
    # ─────────────────────────────

    def solve(
        self,
        current_state: np.ndarray,
        target_position: np.ndarray,
        target_velocity: np.ndarray | None = None,
        target_heading: float | None = None,
    ) -> tuple[float, float]:
        """求解 MPC，返回当前帧应执行的速度指令。

        Args:
            current_state: 机器人当前状态 [px, py, θ, v, ω]。
            target_position: 目标位置 [px_t, py_t]（来自 ESKF）。
            target_velocity: 目标速度 [vx_t, vy_t]（可选，用于预测目标运动）。
            target_heading: 目标朝向 (rad)（可选）。

        Returns:
            (v_cmd, omega_cmd): 要执行的速度和角速度。
        """
        current_state = np.asarray(current_state, dtype=np.float64).ravel()
        target_position = np.asarray(target_position, dtype=np.float64).ravel()[:2]

        if _OSQP_AVAILABLE:
            return self._solve_osqp(current_state, target_position, target_velocity, target_heading)
        else:
            return _simple_proportional_control(
                current_state, target_position,
                self.safe_dist_min, self.safe_dist_max,
                self.v_max, self.omega_max,
            )

    # ─────────────────────────────
    # OSQP 求解
    # ─────────────────────────────

    def _solve_osqp(
        self,
        x0: np.ndarray,
        target_pos: np.ndarray,
        target_vel: np.ndarray | None,
        target_heading: float | None,
    ) -> tuple[float, float]:
        """构建并求解 OSQP QP 问题。"""
        N = self.N
        dt = self.dt

        # ── 构造 QP ──
        # 决策变量: z = [x_0, ..., x_N, u_0, ..., u_{N-1}]
        # x_k (5D), u_k (2D) → 总维度 = 5*(N+1) + 2*N
        nx = 5  # state dim
        nu = 2  # control dim
        nz = nx * (N + 1) + nu * N

        # H 矩阵: 状态代价 (Q) + 控制代价 (R)
        H_diag = np.zeros(nz)
        H_diag_val = np.zeros(nz)

        # 位置代价: Q_pos 作用在前 2 维
        for k in range(N + 1):
            idx = k * nx
            H_diag_val[idx] = self.Q_pos[0, 0]       # px
            H_diag_val[idx + 1] = self.Q_pos[1, 1]   # py
            H_diag_val[idx + 2] = self.Q_theta       # theta

        # 控制代价
        for k in range(N):
            idx = (N + 1) * nx + k * nu
            H_diag_val[idx] = self.R[0, 0]           # a
            H_diag_val[idx + 1] = self.R[1, 1]       # alpha

        H = _sparse.diags(H_diag_val, format="csc")

        # f 向量: 由目标位置偏差产生
        f = np.zeros(nz)
        # 预测目标轨迹（恒定速度模型）
        t_pred_pos = target_pos.copy()
        if target_vel is not None:
            tv = np.asarray(target_vel, dtype=np.float64).ravel()[:2]
        else:
            tv = np.zeros(2)

        for k in range(N + 1):
            idx = k * nx
            tpx = t_pred_pos[0] + tv[0] * k * dt
            tpy = t_pred_pos[1] + tv[1] * k * dt
            f[idx] = -2.0 * self.Q_pos[0, 0] * tpx
            f[idx + 1] = -2.0 * self.Q_pos[1, 1] * tpy
            if target_heading is not None:
                f[idx + 2] = -2.0 * self.Q_theta * target_heading

        # ── 等式约束: x_{k+1} = f(x_k, u_k) ──
        # 在线性化点 (当前状态 + 零控制轨迹) 展开
        # 简化: 使用恒定速度和恒定转向前向欧拉
        A_eq_rows = []
        A_eq_data = []
        b_eq = np.zeros(nx * N)

        # 线性化参考轨迹 (初始猜测)
        x_ref = np.zeros((N + 1, nx))
        x_ref[0] = x0
        for k in range(N):
            # 零控制传播
            vk, wk = x_ref[k, 3], x_ref[k, 4]
            thetak = x_ref[k, 2]
            x_ref[k + 1, 0] = x_ref[k, 0] + vk * math.cos(thetak) * dt
            x_ref[k + 1, 1] = x_ref[k, 1] + vk * math.sin(thetak) * dt
            x_ref[k + 1, 2] = x_ref[k, 2] + wk * dt
            x_ref[k + 1, 3] = x_ref[k, 3]
            x_ref[k + 1, 4] = x_ref[k, 4]

        for k in range(N):
            row_start = k * nx
            thetak = float(x_ref[k, 2])
            vk = float(x_ref[k, 3])
            ct, st = math.cos(thetak), math.sin(thetak)

            # x_{k+1} = A_k x_k + B_k u_k + c_k
            # A_k (5×5) = 线性化动力学
            A_k = np.eye(nx)
            A_k[0, 2] = -vk * st * dt
            A_k[0, 3] = ct * dt
            A_k[1, 2] = vk * ct * dt
            A_k[1, 3] = st * dt
            A_k[2, 4] = dt

            # B_k (5×2)
            B_k = np.zeros((nx, nu))
            B_k[3, 0] = dt   # v += a*dt
            B_k[4, 1] = dt   # ω += α*dt

            # c_k = x_ref[k+1] - A_k x_ref[k] - B_k u_ref[k]
            u_ref = np.zeros(nu)
            c_k = x_ref[k + 1] - A_k @ x_ref[k] - B_k @ u_ref

            # 第 k 行约束: -x_{k+1} + A_k x_k + B_k u_k = -c_k
            row_idx = row_start
            # x_{k+1} 列块系数
            for i in range(nx):
                A_eq_rows.append(row_idx + i)
                col = (k + 1) * nx + i
                A_eq_data.append(-1.0)
            # x_k 列块系数
            for i in range(nx):
                for j in range(nx):
                    if abs(A_k[i, j]) > 1e-12:
                        A_eq_rows.append(row_idx + i)
                        col = k * nx + j
                        A_eq_data.append(float(A_k[i, j]))
            # u_k 列块系数
            for i in range(nx):
                for j in range(nu):
                    if abs(B_k[i, j]) > 1e-12:
                        A_eq_rows.append(row_idx + i)
                        col = (N + 1) * nx + k * nu + j
                        A_eq_data.append(float(B_k[i, j]))

            b_eq[row_start:row_start + nx] = -c_k

        # 初始条件约束: x_0 = x0
        x0_rows = []
        x0_data = []
        for i in range(nx):
            x0_rows.append(i)
            col = i
            x0_data.append(1.0)

        # 合并等式约束
        n_eq = nx * N + nx  # dynamics + initial condition
        A_eq_cols = []
        A_eq_vals = []
        A_eq_rowptrs = [0]
        b_all = np.concatenate([b_eq, x0])

        # 简化: 用 COO 稀疏矩阵构建
        # 将初始条件附加到末尾
        all_rows = list(A_eq_rows) + list(range(nx * N, n_eq))
        all_cols = []
        all_vals = list(A_eq_data) + x0_data

        # 重建列索引
        ptr = 0
        for k in range(N):
            row_start = k * nx
            for i in range(nx):
                # -x_{k+1}
                all_cols.append((k + 1) * nx + i)
        # x0 constraint
        for i in range(nx):
            all_cols.append(i)

        # 实际上数据已在 A_eq_data 并列索引已在循环中...
        # 简化处理：直接构建等式约束矩阵
        row_indices = []
        col_indices = []
        values = []

        for k in range(N):
            r0 = k * nx
            thetak = float(x_ref[k, 2])
            vk = float(x_ref[k, 3])
            ct, st = math.cos(thetak), math.sin(thetak)

            for i in range(nx):
                # -x_{k+1}[i]
                row_indices.append(r0 + i)
                col_indices.append((k + 1) * nx + i)
                values.append(-1.0)

            # A_k · x_k
            row_indices.append(r0 + 0)
            col_indices.append(k * nx + 0)
            values.append(1.0)
            row_indices.append(r0 + 0)
            col_indices.append(k * nx + 2)
            values.append(-vk * st * dt)
            row_indices.append(r0 + 0)
            col_indices.append(k * nx + 3)
            values.append(ct * dt)

            row_indices.append(r0 + 1)
            col_indices.append(k * nx + 1)
            values.append(1.0)
            row_indices.append(r0 + 1)
            col_indices.append(k * nx + 2)
            values.append(vk * ct * dt)
            row_indices.append(r0 + 1)
            col_indices.append(k * nx + 3)
            values.append(st * dt)

            row_indices.append(r0 + 2)
            col_indices.append(k * nx + 2)
            values.append(1.0)
            row_indices.append(r0 + 2)
            col_indices.append(k * nx + 4)
            values.append(dt)

            row_indices.append(r0 + 3)
            col_indices.append(k * nx + 3)
            values.append(1.0)
            row_indices.append(r0 + 3)
            col_indices.append((N + 1) * nx + k * nu + 0)
            values.append(dt)

            row_indices.append(r0 + 4)
            col_indices.append(k * nx + 4)
            values.append(1.0)
            row_indices.append(r0 + 4)
            col_indices.append((N + 1) * nx + k * nu + 1)
            values.append(dt)

        # 初始条件: x_0[i] = x0[i]
        for i in range(nx):
            row_indices.append(nx * N + i)
            col_indices.append(i)
            values.append(1.0)

        A_eq = _sparse.csc_matrix(
            (values, (row_indices, col_indices)),
            shape=(n_eq, nz),
        )

        l_eq = np.concatenate([np.zeros(nx * N), x0])
        u_eq = np.concatenate([np.zeros(nx * N), x0])

        # ── 不等式约束 ──
        # 速度: 0 ≤ v_k ≤ v_max
        # 角速度: -ω_max ≤ ω_k ≤ ω_max
        # 加速度: -a_max ≤ a_k ≤ a_max
        # 角加速度: -α_max ≤ α_k ≤ α_max
        nineq = 2 * N + 2 * N + 2 * N + 2 * N  # = 8N
        A_ineq = _sparse.lil_matrix((nineq, nz))
        l_ineq = np.zeros(nineq)
        u_ineq = np.zeros(nineq)

        row = 0
        for k in range(N + 1):
            # v_k lower
            A_ineq[row, k * nx + 3] = 1.0
            l_ineq[row] = 0.0
            u_ineq[row] = self.v_max
            row += 1
            # omega_k
            A_ineq[row, k * nx + 4] = 1.0
            l_ineq[row] = -self.omega_max
            u_ineq[row] = self.omega_max
            row += 1

        for k in range(N):
            # a_k
            A_ineq[row, (N + 1) * nx + k * nu + 0] = 1.0
            l_ineq[row] = -self.a_max
            u_ineq[row] = self.a_max
            row += 1
            # alpha_k
            A_ineq[row, (N + 1) * nx + k * nu + 1] = 1.0
            l_ineq[row] = -self.alpha_max
            u_ineq[row] = self.alpha_max
            row += 1

        A_ineq = A_ineq.tocsc()

        # ── 求解 ──
        prob = _osqp.OSQP()
        prob.setup(
            P=H, q=f,
            A=_sparse.vstack([A_eq, A_ineq], format="csc"),
            l=np.concatenate([l_eq, l_ineq]),
            u=np.concatenate([u_eq, u_ineq]),
            verbose=False,
            max_iter=self._solver_max_iter,
            eps_abs=1e-4,
            eps_rel=1e-4,
            warm_start=self._solver_warm_start,
        )

        if self._prev_u_seq is not None and self._solver_warm_start:
            # warm start: 填充完整 z0
            z0 = np.zeros(nz)
            z0[:nx] = x0
            s_idx = (N + 1) * nx
            z0[s_idx:s_idx + nu * N] = self._prev_u_seq.ravel()
            prob.warm_start(x=z0)

        result = prob.solve()

        if result.info.status_val not in (1, 2):  # solved / solved inaccurate
            # 求解失败，退回简单比例控制
            return _simple_proportional_control(
                x0, target_pos,
                self.safe_dist_min, self.safe_dist_max,
                self.v_max, self.omega_max,
            )

        # 提取最优控制序列
        z_opt = result.x
        u_start = (N + 1) * nx
        u_seq = z_opt[u_start:u_start + nu * N].reshape(N, nu)

        # 保存 warm start
        self._prev_u_seq = u_seq.copy()

        # 提取第一个控制输入
        a_cmd = float(u_seq[0, 0])
        alpha_cmd = float(u_seq[0, 1])

        # 计算速度指令
        v_current = float(x0[3])
        omega_current = float(x0[4])

        v_cmd = v_current + a_cmd * dt
        omega_cmd = omega_current + alpha_cmd * dt

        # 钳制到合法区间
        v_cmd = max(0.0, min(self.v_max, v_cmd))
        omega_cmd = max(-self.omega_max, min(self.omega_max, omega_cmd))

        # 距离安全检查（软约束）
        dx = target_pos[0] - float(x0[0])
        dy = target_pos[1] - float(x0[1])
        dist = math.hypot(dx, dy)
        if dist < self.safe_dist_min:
            v_cmd = 0.0  # 太近，停止

        return v_cmd, omega_cmd

    def reset(self) -> None:
        """重置 warm start 缓存。"""
        self._prev_u_seq = None


__all__ = [
    "MPCFollower",
]
