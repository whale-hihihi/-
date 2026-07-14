"""
RGB管道协调器
负责协调RGB图像处理流程中的各个组件
"""

from typing import Any, List, Optional
import numpy as np
from src.core.logging.logging_config import get_safe_logger as get_logger
from src.data.entities.detection import Detection, DetectionBatch
from src.data.entities.track import Track
from src.models.detection.yolo_detector import YOLODetector
from src.models.tracking.bytetracker import ByteTracker
from src.models.filtering.kalman_filter import KalmanFilter


class PipelineCoordinator:
    """RGB管道协调器"""

    def __init__(self, config: dict):
        """
        初始化管道协调器

        Args:
            config: 配置字典
        """
        self.config = config
        self.logger = get_logger(__name__)

        # 初始化组件
        self.detector = YOLODetector(config)
        self.tracker = ByteTracker(config)
        self.kalman_filter = KalmanFilter()

        # 管道状态
        self.is_running = False
        self.frame_count = 0
        self.processing_times = []

        self.logger.info("RGB管道协调器初始化完成")

    def process_frame(self, frame: np.ndarray, frame_id: int = 0) -> DetectionBatch:
        """
        处理单帧图像

        Args:
            frame: 输入图像帧
            frame_id: 帧ID

        Returns:
            检测结果批次
        """
        import time
        start_time = time.time()

        try:
            # 1. 目标检测
            detections = self.detector.detect(frame)

            # 2. 目标追踪
            tracked_objects = self.tracker.update(detections, frame_id)

            # 3. 创建检测批次
            detection_batch = DetectionBatch(
                detections=detections,
                batch_id=f"batch_{frame_id}",
                timestamp=time.time(),
                frame_shape=frame.shape
            )

            # 记录处理时间
            processing_time = time.time() - start_time
            self.processing_times.append(processing_time)

            # 保持处理时间列表在合理范围内
            if len(self.processing_times) > 100:
                self.processing_times.pop(0)

            self.frame_count += 1

            self.logger.debug(
                f"帧 {frame_id} 处理完成: "
                f"检测到 {len(detections)} 个目标, "
                f"追踪 {len(tracked_objects)} 个目标, "
                f"耗时 {processing_time:.3f}s"
            )

            return detection_batch

        except Exception as e:
            self.logger.error(f"处理帧 {frame_id} 时出错: {str(e)}")
            return DetectionBatch()

    def get_processing_stats(self) -> dict:
        """
        获取处理统计信息

        Returns:
            统计信息字典
        """
        if not self.processing_times:
            return {
                "frame_count": 0,
                "avg_processing_time": 0.0,
                "max_processing_time": 0.0,
                "min_processing_time": 0.0,
                "fps": 0.0
            }

        avg_time = np.mean(self.processing_times)
        max_time = np.max(self.processing_times)
        min_time = np.min(self.processing_times)
        fps = 1.0 / avg_time if avg_time > 0 else 0.0

        return {
            "frame_count": self.frame_count,
            "avg_processing_time": float(avg_time),
            "max_processing_time": float(max_time),
            "min_processing_time": float(min_time),
            "fps": float(fps)
        }

    def reset(self):
        """重置管道状态"""
        self.frame_count = 0
        self.processing_times = []
        self.tracker.reset()
        self.logger.info("RGB管道状态已重置")

    def stop(self):
        """停止管道"""
        self.is_running = False
        self.logger.info(f"RGB管道已停止，共处理 {self.frame_count} 帧")


# 端到端帧协调器（任务2.3.4）—— 实现见 frame_orchestrator.py，
# 此处 re-export 保证任务文档约定的导入路径 `from coordinator import FrameOrchestrator` 仍可用
from src.business.rgb_pipeline.frame_orchestrator import FrameOrchestrator  # noqa: E402,F401
