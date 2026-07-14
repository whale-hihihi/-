"""
追踪实体类
定义目标追踪相关的数据结构
"""

from dataclasses import dataclass, field
from typing import List, Optional, Dict
from enum import Enum
import numpy as np
from .detection import Detection


class TrackState(Enum):
    """追踪状态枚举"""
    NEW = "new"  # 新目标
    TRACKING = "tracking"  # 追踪中
    LOST = "lost"  # 丢失
    DELETED = "deleted"  # 已删除


@dataclass
class Track:
    """追踪目标类"""
    track_id: int  # 追踪ID
    state: TrackState = TrackState.NEW  # 追踪状态
    age: int = 0  # 存在帧数
    hit_streak: int = 0  # 连续命中帧数
    time_since_update: int = 0  # 距离上次更新的帧数
    detections: List[Detection] = field(default_factory=list)  # 检测历史
    features: Dict[str, any] = field(default_factory=dict)  # 特征字典

    # 追踪参数
    max_age: int = 30  # 最大丢失帧数
    min_hits: int = 3  # 最小命中帧数

    def update(self, detection: Detection):
        """
        更新追踪目标

        Args:
            detection: 新的检测结果
        """
        self.detections.append(detection)
        self.time_since_update = 0
        self.hit_streak += 1
        self.age += 1

        # 更新特征
        for key, value in detection.features.items():
            if key not in self.features:
                self.features[key] = []
            self.features[key].append(value)

    def predict(self):
        """预测下一帧位置"""
        self.time_since_update += 1
        self.age += 1

        # 如果连续丢失超过最大帧数，标记为丢失
        if self.time_since_update > self.max_age:
            self.state = TrackState.LOST
        else:
            self.state = TrackState.TRACKING

    def mark_lost(self):
        """标记为丢失"""
        self.state = TrackState.LOST
        self.hit_streak = 0

    def mark_deleted(self):
        """标记为删除"""
        self.state = TrackState.DELETED

    def is_confirmed(self) -> bool:
        """是否确认为有效目标"""
        return self.hit_streak >= self.min_hits

    def is_deleted(self) -> bool:
        """是否已删除"""
        return self.state == TrackState.DELETED

    def is_lost(self) -> bool:
        """是否已丢失"""
        return self.state == TrackState.LOST

    def get_latest_detection(self) -> Optional[Detection]:
        """获取最新的检测结果"""
        if self.detections:
            return self.detections[-1]
        return None

    def get_feature_history(self, feature_key: str) -> List[any]:
        """获取特征历史"""
        return self.features.get(feature_key, [])

    def get_average_feature(self, feature_key: str) -> Optional[np.ndarray]:
        """
        获取特征平均值

        Args:
            feature_key: 特征键

        Returns:
            平均特征向量，如果特征不存在则返回None
        """
        history = self.get_feature_history(feature_key)
        if not history:
            return None

        # 假设特征是numpy数组
        try:
            return np.mean(history, axis=0)
        except (TypeError, ValueError):
            return None

    @property
    def trajectory(self) -> List[tuple]:
        """获取轨迹点列表"""
        trajectory = []
        for detection in self.detections:
            center = detection.bbox.center
            trajectory.append((center[0], center[1]))
        return trajectory