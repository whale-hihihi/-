"""
RGB上游管道的数据结构定义
"""
from dataclasses import dataclass, field
from typing import Tuple, Optional, List
import numpy as np
from collections import deque


@dataclass
class BBox:
    """边界框数据结构"""
    x1: int
    y1: int
    x2: int
    y2: int

    @property
    def width(self) -> int:
        return self.x2 - self.x1

    @property
    def height(self) -> int:
        return self.y2 - self.y1

    @property
    def area(self) -> int:
        return self.width * self.height

    @property
    def center(self) -> Tuple[float, float]:
        return ((self.x1 + self.x2) / 2.0, (self.y1 + self.y2) / 2.0)

    def to_list(self) -> List[int]:
        return [self.x1, self.y1, self.x2, self.y2]

    @staticmethod
    def from_list(bbox_list: List[int]) -> 'BBox':
        return BBox(*bbox_list)


@dataclass
class Detection:
    """检测结果"""
    bbox: BBox
    score: float
    class_id: int
    class_name: str = "person"


@dataclass
class Track:
    """追踪轨迹"""
    track_id: str
    bbox: BBox
    score: float
    frame_count: int = 0
    start_frame: int = 0
    lost_frames: int = 0
    total_displacement: float = 0.0
    prev_center: Optional[Tuple[float, float]] = None
    velocity: Tuple[float, float] = (0.0, 0.0)
    velocity_variance: float = 0.0
    velocity_history: List[Tuple[float, float]] = field(default_factory=list)
    confidence: float = 0.0
    bbox_area_ratio: float = 0.0


@dataclass
class VerifiedTarget:
    """验证目标 - RGB上游管道的输出接口"""
    track_id: str
    bbox: Tuple[int, int, int, int]  # (x1, y1, x2, y2) 平滑后的人体框
    face_crop: np.ndarray  # bbox上半部30%裁剪的RGB人脸区域
    silhouette_seq: deque  # 最近30帧该track_id的bbox裁剪区域列表
    velocity: Tuple[float, float]  # (vx, vy) 像素/秒
    frame_count: int
    confidence: float
    is_valid: bool = False


@dataclass
class TrackBuffer:
    """轨迹缓冲区"""
    track_id: str
    silhouette_seq: deque = field(default_factory=lambda: deque(maxlen=30))
    frame_count: int = 0
    ttl: int = 30  # 生存计数器，与 ByteTrack max_age 对齐


@dataclass
class PipelineConfig:
    """流水线配置"""
    # YOLO配置
    yolo_model_path: str = "data/models/yolov8n.pt"
    conf_threshold: float = 0.5
    nms_threshold: float = 0.7
    input_size: Tuple[int, int] = (640, 640)

    # ByteTrack配置
    high_score_threshold: float = 0.5
    low_score_threshold: float = 0.1
    match_threshold: float = 0.7
    max_age: int = 30
    min_hits: int = 3

    # Kalman滤波配置
    process_noise_cov: float = 1e-3
    measurement_noise_cov: float = 1e-2
    error_cov_post: float = 1.0

    # 活体判定配置
    min_track_frames: int = 5
    min_displacement: float = 15.0
    max_velocity_variance: float = 30.0
    max_bbox_area_ratio: float = 0.8

    # 目标生成配置
    max_sequence_length: int = 30
    face_crop_height_ratio: float = 0.3
    face_crop_size: Tuple[int, int] = (112, 112)

    # 视频配置
    camera_device: str = "/dev/video0"
    camera_width: int = 1280
    camera_height: int = 720
    camera_fps: int = 30