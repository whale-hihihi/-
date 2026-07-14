"""
通用工具模块
提供项目通用的工具函数和类
"""

import time
import hashlib
from typing import Any, List, Dict
from datetime import datetime


def generate_timestamp() -> str:
    """生成时间戳字符串"""
    return datetime.now().strftime("%Y%m%d_%H%M%S")


def generate_hash_id(data: str) -> str:
    """生成哈希ID"""
    return hashlib.md5(data.encode()).hexdigest()[:8]


def calculate_fps(frame_times: List[float]) -> float:
    """计算帧率"""
    if len(frame_times) < 2:
        return 0.0
    total_time = frame_times[-1] - frame_times[0]
    if total_time == 0:
        return 0.0
    return len(frame_times) / total_time


def format_time_duration(seconds: float) -> str:
    """格式化时间时长"""
    if seconds < 1:
        return f"{seconds*1000:.1f}ms"
    elif seconds < 60:
        return f"{seconds:.1f}s"
    else:
        minutes = int(seconds // 60)
        secs = seconds % 60
        return f"{minutes}m{secs:.1f}s"


class Timer:
    """计时器工具类"""

    def __init__(self):
        self.start_time = None
        self.end_time = None

    def start(self):
        """开始计时"""
        self.start_time = time.time()
        return self

    def stop(self):
        """停止计时"""
        self.end_time = time.time()
        return self

    def elapsed(self) -> float:
        """获取经过的时间（秒）"""
        if self.start_time is None:
            return 0.0
        end = self.end_time if self.end_time else time.time()
        return end - self.start_time

    def __enter__(self):
        """支持上下文管理器"""
        return self.start()

    def __exit__(self, *args):
        """支持上下文管理器"""
        self.stop()