"""全局配置常量。

被 blackboard_interface、fusion_engine、alert_management 等业务模块共享使用。
所有数值均为阶段A默认假设，可在汇合阶段通过对照实验调优。
"""
from __future__ import annotations

# ───────── 黑板与会话生命周期 ─────────
# 黑板条目自动过期秒数；与 ByteTrack max_age 对齐（默认 30 帧 ≈ 1s@30fps，留足缓冲）
BLACKBOARD_EXPIRY_SEC: float = 30.0


# ───────── 模态名称 ─────────
MODALITY_GAIT: str = "gait"
MODALITY_THERMAL: str = "thermal"
MODALITY_BODY: str = "body"
MODALITY_FACE: str = "face"

ALL_MODALITIES: tuple[str, ...] = (
    MODALITY_GAIT,
    MODALITY_THERMAL,
    MODALITY_BODY,
    MODALITY_FACE,
)


# ───────── 距离区间（米）─────────
# 远/中/近三档权重切换阈值，与 fusion_engine/weights.py 配套
DISTANCE_NEAR_MAX: float = 5.0     # d ≤ 5m 视为近距离
DISTANCE_MID_MAX: float = 15.0     # 5m < d ≤ 15m 视为中距离；d > 15m 视为远距离


# ───────── 三色灯阈值 ─────────
# S_Total ≥ θ_pass       → GREEN（已授权放行）
# θ_alarm < S_Total < θ_pass → YELLOW（接近再判断）
# S_Total ≤ θ_alarm      → RED（非法入侵告警）
THETA_PASS: float = 0.75
THETA_ALARM: float = 0.35

# 连续帧平滑窗口：要求连续 N 帧判定一致才输出最终决策，防止抖动
DECISION_SMOOTH_FRAMES: int = 30


# ───────── 人脸质量阈值 ─────────
# Q_face 低于此值时跳过 ArcFace 提取，且触发近场权重回流
FACE_QUALITY_THRESHOLD: float = 0.4


# ───────── 步态 / 共识 ─────────
# OpenGait GaitSet 30 帧时序窗口
GAIT_SEQ_LENGTH: int = 30
# 白名单 k-NN 共识投票的最低支持率
GAIT_MIN_CONSENSUS: float = 0.7


# ───────── 距离估算（bbox 通道）─────────
# 用人体 bbox 像素高度反推真实距离的经验参数
#   真实人高 ≈ 1.7m，相机焦距等效 fx（像素）
#   距离 d = (fx * 真实高) / bbox_pixel_height
# fx 由相机内参标定得到，默认 700（1280×720 普通广角近似）
DISTANCE_REF_PERSON_HEIGHT_M: float = 1.7
DISTANCE_CAMERA_FX_PX: float = 700.0
DISTANCE_BBOX_HEIGHT_FLOOR_PX: int = 20  # bbox 高度过小时返回 None，避免无穷大


# ───────── 热成像匹配 ─────────
# 卡方距离灵敏度参数（技术路线 §8）：S_thermal = 1/(1+χ²·λ_sens)
THERMAL_LAMBDA_SENS: float = 0.5
# 距离度量："chi2"（默认，符合技术路线）或 "cosine"（备选）
THERMAL_METRIC: str = "chi2"


# ───────── 剪影提取 ─────────
# 剪影提取方法："yolo_seg"（YOLOv8/v11-seg）或 "otsu"（传统二值化）
SILHOUETTE_METHOD: str = "otsu"
# YOLO 分割模型路径（method="yolo_seg" 时生效）
YOLO_SEG_MODEL_PATH: str = "models/yolov8n-seg.pt"
# YOLO 分割置信度阈值
YOLO_SEG_CONF_THRESHOLD: float = 0.5
# 步态剪影目标尺寸 (H, W)，与 GaitSet 输入对齐
SILHOUETTE_TARGET_H: int = 64
SILHOUETTE_TARGET_W: int = 44


# ───────── 遮挡检测 ─────────
# 下半脸梯度低于此值时判定为口罩/面罩遮挡
OCCLUSION_MASK_GRADIENT_THRESHOLD: float = 50.0
# 全脸遮挡梯度阈值
OCCLUSION_COVER_GRADIENT_THRESHOLD: float = 40.0
# 口罩置信度高于此值时写入 occlusion_type="mask"
OCCLUSION_MASK_CONFIDENCE_THRESHOLD: float = 0.6
# 遮挡时人脸权重下调倍率
OCCLUSION_FACE_WEIGHT_ADJUSTMENT: float = 0.3


# ───────── 连续门控（sigmoid 平滑过渡）─────────
# 是否启用连续门控（默认关闭，保持三档查表兼容）
FUSION_CONTINUOUS_GATING: bool = False
# sigmoid 温度参数（值越大过渡越平缓）
SIGMOID_T_MID: float = 2.0
SIGMOID_T_FAR: float = 2.0


# ───────── 白名单 HNSW 级联检索 ─────────
# 每人的原型数量（K-Means 聚类中心数）
WHITELIST_N_PROTOTYPES: int = 3
# HNSW 图连接数
HNSW_M: int = 16
# HNSW 建图时 ef 参数
HNSW_EF_CONSTRUCTION: int = 200
# HNSW 检索时 ef 参数
HNSW_EF_SEARCH: int = 50
# 各模态 HNSW 粗排取前 K 个
HNSW_TOP_K: int = 20
# 交叉剪枝后的短名单最大人数
WHITELIST_SHORTLIST_MAX: int = 20
# 共识精排阈值
WHITELIST_CONSENSUS_THRESHOLD: float = 0.90
# 共识精排 k-NN K 值
WHITELIST_CONSENSUS_K: int = 5
# 共识精排最小支持率
WHITELIST_MIN_CONSENSUS: float = 0.70
# HNSW 索引持久化目录
WHITELIST_DATA_DIR: str = "data/whitelist/hnsw"


# ───────── Phase 3: ESKF 多源时空融合 ─────────
ESKF_UPDATE_RATE_HZ: int = 30
ESKF_OBS_NOISE_LIDAR_POS: float = 0.05      # LiDAR 位置观测噪声标准差 (m)
ESKF_OBS_NOISE_VISION_PX: float = 10.0      # 视觉重投影观测噪声标准差 (px)
ESKF_OBS_NOISE_DEPTH_M: float = 0.1         # 单目深度观测噪声标准差 (m)
ESKF_USE_CI: bool = True                    # 是否启用协方差交叉

# ───────── Phase 3: Depth Anything V2 ─────────
DEPTH_MODEL_PATH: str = "models/depth_anything_v2_vits.onnx"
DEPTH_ENGINE_PATH: str = "models/depth_anything_v2_vits.trt"

# ───────── Phase 3: MPC 模型预测控制 ─────────
MPC_HORIZON: int = 10
MPC_DT: float = 0.1
MPC_V_MAX: float = 1.5
MPC_OMEGA_MAX: float = 1.0
MPC_SAFE_DIST_MIN: float = 2.0
MPC_SAFE_DIST_MAX: float = 5.0
MPC_SOLVER: str = "osqp"

# ───────── Phase 3: 主动跟随 FSM ─────────
FOLLOW_DETECT_TIMEOUT_S: float = 10.0
FOLLOW_VERIFY_TIMEOUT_S: float = 30.0
FOLLOW_TARGET_LOST_TIMEOUT_S: float = 3.0
FOLLOW_ALARM_DURATION_S: float = 15.0
FOLLOW_AUTO_RETURN_ENABLED: bool = True


__all__ = [
    "BLACKBOARD_EXPIRY_SEC",
    "MODALITY_GAIT",
    "MODALITY_THERMAL",
    "MODALITY_BODY",
    "MODALITY_FACE",
    "ALL_MODALITIES",
    "DISTANCE_NEAR_MAX",
    "DISTANCE_MID_MAX",
    "THETA_PASS",
    "THETA_ALARM",
    "DECISION_SMOOTH_FRAMES",
    "FACE_QUALITY_THRESHOLD",
    "GAIT_SEQ_LENGTH",
    "GAIT_MIN_CONSENSUS",
    "DISTANCE_REF_PERSON_HEIGHT_M",
    "DISTANCE_CAMERA_FX_PX",
    "DISTANCE_BBOX_HEIGHT_FLOOR_PX",
    # 热成像
    "THERMAL_LAMBDA_SENS",
    "THERMAL_METRIC",
    # 剪影提取
    "SILHOUETTE_METHOD",
    "YOLO_SEG_MODEL_PATH",
    "YOLO_SEG_CONF_THRESHOLD",
    "SILHOUETTE_TARGET_H",
    "SILHOUETTE_TARGET_W",
    # 遮挡检测
    "OCCLUSION_MASK_GRADIENT_THRESHOLD",
    "OCCLUSION_COVER_GRADIENT_THRESHOLD",
    "OCCLUSION_MASK_CONFIDENCE_THRESHOLD",
    "OCCLUSION_FACE_WEIGHT_ADJUSTMENT",
    # 连续门控
    "FUSION_CONTINUOUS_GATING",
    "SIGMOID_T_MID",
    "SIGMOID_T_FAR",
    # 白名单 HNSW
    "WHITELIST_N_PROTOTYPES",
    "HNSW_M",
    "HNSW_EF_CONSTRUCTION",
    "HNSW_EF_SEARCH",
    "HNSW_TOP_K",
    "WHITELIST_SHORTLIST_MAX",
    "WHITELIST_CONSENSUS_THRESHOLD",
    "WHITELIST_CONSENSUS_K",
    "WHITELIST_MIN_CONSENSUS",
    "WHITELIST_DATA_DIR",
    # Phase 3: ESKF
    "ESKF_UPDATE_RATE_HZ",
    "ESKF_OBS_NOISE_LIDAR_POS",
    "ESKF_OBS_NOISE_VISION_PX",
    "ESKF_OBS_NOISE_DEPTH_M",
    "ESKF_USE_CI",
    # Phase 3: Depth
    "DEPTH_MODEL_PATH",
    "DEPTH_ENGINE_PATH",
    # Phase 3: MPC
    "MPC_HORIZON",
    "MPC_DT",
    "MPC_V_MAX",
    "MPC_OMEGA_MAX",
    "MPC_SAFE_DIST_MIN",
    "MPC_SAFE_DIST_MAX",
    "MPC_SOLVER",
    # Phase 3: Follow FSM
    "FOLLOW_DETECT_TIMEOUT_S",
    "FOLLOW_VERIFY_TIMEOUT_S",
    "FOLLOW_TARGET_LOST_TIMEOUT_S",
    "FOLLOW_ALARM_DURATION_S",
    "FOLLOW_AUTO_RETURN_ENABLED",
]
