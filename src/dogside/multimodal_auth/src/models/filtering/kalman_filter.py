"""
Kalman滤波器模块
"""
import cv2
import numpy as np
from typing import Tuple, Optional

from ..utils.data_structures import BBox, Track, PipelineConfig


class KalmanFilterBox:
    """边界框的Kalman滤波器"""

    def __init__(self, initial_bbox: BBox, config: PipelineConfig):
        """
        初始化Kalman滤波器

        Args:
            initial_bbox: 初始边界框
            config: 流水线配置
        """
        # 状态向量: [cx, cy, vx, vy, w, h, vw, vh]
        # cx, cy: 中心坐标
        # vx, vy: 速度
        # w, h: 宽高
        # vw, vh: 宽高变化率

        self.kf = cv2.KalmanFilter(8, 4)

        # 状态转移矩阵 (假设匀速运动，宽高不变)
        self.kf.transitionMatrix = np.array([
            [1, 0, 1, 0, 0, 0, 0, 0],  # cx
            [0, 1, 0, 1, 0, 0, 0, 0],  # cy
            [0, 0, 1, 0, 0, 0, 0, 0],  # vx
            [0, 0, 0, 1, 0, 0, 0, 0],  # vy
            [0, 0, 0, 0, 1, 0, 1, 0],  # w
            [0, 0, 0, 0, 0, 1, 0, 1],  # h
            [0, 0, 0, 0, 0, 0, 1, 0],  # vw
            [0, 0, 0, 0, 0, 0, 0, 1]   # vh
        ], dtype=np.float32)

        # 测量矩阵 (只观测中心坐标和宽高)
        self.kf.measurementMatrix = np.array([
            [1, 0, 0, 0, 0, 0, 0, 0],  # cx
            [0, 1, 0, 0, 0, 0, 0, 0],  # cy
            [0, 0, 0, 0, 1, 0, 0, 0],  # w
            [0, 0, 0, 0, 0, 1, 0, 0]   # h
        ], dtype=np.float32)

        # 过程噪声协方差矩阵
        self.kf.processNoiseCov = np.eye(8, dtype=np.float32) * config.process_noise_cov

        # 测量噪声协方差矩阵
        self.kf.measurementNoiseCov = np.eye(4, dtype=np.float32) * config.measurement_noise_cov

        # 初始误差协方差矩阵
        self.kf.errorCovPost = np.eye(8, dtype=np.float32) * config.error_cov_post

        # 初始化状态
        self._initialize_state(initial_bbox)

    def _initialize_state(self, bbox: BBox):
        """
        初始化状态向量

        Args:
            bbox: 初始边界框
        """
        state = np.zeros(8, dtype=np.float32)
        state[0] = bbox.center[0]  # cx
        state[1] = bbox.center[1]  # cy
        state[2] = 0.0            # vx
        state[3] = 0.0            # vy
        state[4] = bbox.width     # w
        state[5] = bbox.height    # h
        state[6] = 0.0            # vw
        state[7] = 0.0            # vh

        self.kf.statePost = state

    def predict(self) -> BBox:
        """
        预测下一帧位置

        Returns:
            预测的边界框
        """
        prediction = self.kf.predict()
        return self._state_to_bbox(prediction)

    def update(self, measurement: BBox) -> BBox:
        """
        用测量值更新滤波器

        Args:
            measurement: 测量的边界框

        Returns:
            更新后的边界框
        """
        # 将边界框转换为测量向量
        measurement_vec = np.array([
            measurement.center[0],
            measurement.center[1],
            measurement.width,
            measurement.height
        ], dtype=np.float32).reshape(4, 1)

        # 更新滤波器
        self.kf.correct(measurement_vec)

        # 返回更新后的状态
        return self._state_to_bbox(self.kf.statePost)

    def get_smoothed_bbox(self) -> BBox:
        """
        获取平滑后的边界框

        Returns:
            平滑后的边界框
        """
        return self._state_to_bbox(self.kf.statePost)

    def get_velocity(self) -> Tuple[float, float]:
        """
        获取速度估计

        Returns:
            速度 (vx, vy)
        """
        state = self.kf.statePost
        vx = float(state[2])
        vy = float(state[3])
        return (vx, vy)

    def get_state(self) -> np.ndarray:
        """
        获取当前状态

        Returns:
            状态向量
        """
        return self.kf.statePost.copy()

    def _state_to_bbox(self, state: np.ndarray) -> BBox:
        """
        将状态向量转换为边界框

        Args:
            state: 状态向量

        Returns:
            边界框
        """
        cx, cy, w, h = state[0], state[1], state[4], state[5]

        x1 = max(0, int(cx - w / 2))
        y1 = max(0, int(cy - h / 2))
        x2 = max(x1 + 1, int(cx + w / 2))
        y2 = max(y1 + 1, int(cy + h / 2))

        return BBox(x1, y1, x2, y2)


def apply_kalman_filter_to_tracks(
    tracks: list,
    config: PipelineConfig
) -> list:
    """
    对轨迹列表应用Kalman滤波

    Args:
        tracks: 轨迹列表
        config: 流水线配置

    Returns:
    滤波后的轨迹列表
    """
    filtered_tracks = []

    for track in tracks:
        # 如果轨迹还没有滤波器，创建一个
        if not hasattr(track, 'kf_filter') or track.kf_filter is None:
            track.kf_filter = KalmanFilterBox(track.bbox, config)
        else:
            # 更新滤波器
            track.kf_filter.update(track.bbox)

        # 更新轨迹的边界框为滤波后的值
        track.bbox = track.kf_filter.get_smoothed_bbox()

        # 更新速度估计
        track.velocity = track.kf_filter.get_velocity()

        filtered_tracks.append(track)

    return filtered_tracks


def validate_track(track: Track, config: PipelineConfig, frame_area: int = 1) -> bool:
    """
    验证轨迹是否为有效活体目标

    Args:
        track: 轨迹对象
        config: 流水线配置
        frame_area: 当前帧的面积

    Returns:
        是否为有效轨迹
    """
    criteria = [
        track.frame_count >= config.min_track_frames,  # 至少连续存在N帧
        track.total_displacement >= config.min_displacement,  # 总位移超过阈值
        track.velocity_variance < config.max_velocity_variance,  # 速度变化稳定
    ]

    # 计算边界框占画面的比例
    if frame_area > 0:
        track.bbox_area_ratio = track.bbox.area / frame_area
        criteria.append(track.bbox_area_ratio < config.max_bbox_area_ratio)
    else:
        criteria.append(True)

    track.is_valid = all(criteria)
    return track.is_valid