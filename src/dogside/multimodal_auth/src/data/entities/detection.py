"""
检测实体类
定义目标检测相关的数据结构
"""

from dataclasses import dataclass, field
from typing import List, Tuple, Optional
import numpy as np


@dataclass
class BoundingBox:
    """边界框类"""
    x: float  # 左上角x坐标
    y: float  # 左上角y坐标
    width: float  # 宽度
    height: float  # 高度
    confidence: float = 1.0  # 置信度
    class_id: int = 0  # 类别ID
    class_name: str = "person"  # 类别名称

    @property
    def x1(self) -> float:
        """左上角x坐标"""
        return self.x

    @property
    def y1(self) -> float:
        """左上角y坐标"""
        return self.y

    @property
    def x2(self) -> float:
        """右下角x坐标"""
        return self.x + self.width

    @property
    def y2(self) -> float:
        """右下角y坐标"""
        return self.y + self.height

    @property
    def center(self) -> Tuple[float, float]:
        """中心点坐标"""
        return (self.x + self.width / 2, self.y + self.height / 2)

    @property
    def area(self) -> float:
        """面积"""
        return self.width * self.height

    def to_tuple(self) -> Tuple[float, float, float, float]:
        """转换为元组格式 (x1, y1, x2, y2)"""
        return (self.x1, self.y1, self.x2, self.y2)

    def to_numpy(self) -> np.ndarray:
        """转换为numpy数组"""
        return np.array([self.x1, self.y1, self.x2, self.y2])

    def iou(self, other: 'BoundingBox') -> float:
        """
        计算与另一个边界框的IoU

        Args:
            other: 另一个边界框

        Returns:
            IoU值
        """
        # 计算交集区域
        x_left = max(self.x1, other.x1)
        y_top = max(self.y1, other.y1)
        x_right = min(self.x2, other.x2)
        y_bottom = min(self.y2, other.y2)

        if x_right < x_left or y_bottom < y_top:
            return 0.0

        intersection_area = (x_right - x_left) * (y_bottom - y_top)

        # 计算并集区域
        union_area = self.area + other.area - intersection_area

        if union_area == 0:
            return 0.0

        return intersection_area / union_area


@dataclass
class Detection:
    """检测结果类"""
    bbox: BoundingBox  # 边界框
    features: dict = field(default_factory=dict)  # 特征字典
    timestamp: float = 0.0  # 时间戳
    frame_id: int = 0  # 帧ID
    detector_name: str = "unknown"  # 检测器名称

    def add_feature(self, key: str, value: any):
        """添加特征"""
        self.features[key] = value

    def get_feature(self, key: str, default: any = None) -> any:
        """获取特征"""
        return self.features.get(key, default)

    def has_feature(self, key: str) -> bool:
        """检查是否包含特征"""
        return key in self.features


@dataclass
class DetectionBatch:
    """检测结果批次类"""
    detections: List[Detection] = field(default_factory=list)
    batch_id: str = ""
    timestamp: float = 0.0
    frame_shape: Tuple[int, int, int] = (0, 0, 0)

    def add_detection(self, detection: Detection):
        """添加检测结果"""
        self.detections.append(detection)

    def get_detections_by_class(self, class_name: str) -> List[Detection]:
        """根据类别获取检测结果"""
        return [d for d in self.detections if d.bbox.class_name == class_name]

    def filter_by_confidence(self, threshold: float) -> 'DetectionBatch':
        """根据置信度过滤"""
        filtered = [d for d in self.detections if d.bbox.confidence >= threshold]
        return DetectionBatch(
            detections=filtered,
            batch_id=self.batch_id,
            timestamp=self.timestamp,
            frame_shape=self.frame_shape
        )

    def __len__(self) -> int:
        """获取检测结果数量"""
        return len(self.detections)

    def is_empty(self) -> bool:
        """是否为空"""
        return len(self.detections) == 0