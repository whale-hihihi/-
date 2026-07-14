"""
RGB上游管道主模块
"""
import time
from typing import Dict, List, Optional
import cv2
import numpy as np

from .utils.data_structures import PipelineConfig, VerifiedTarget
from .models.yolo_detector import YOLODetector, create_detector
from .trackers.bytetracker import ByteTracker, create_tracker
from .filters.kalman_filter import KalmanFilterBox
from .target_generator import TargetGenerator, create_target_generator


class RGBPipeline:
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        初始化RGB流水线

        Args:
            config: 流水线配置，如果为None则使用默认配置
        """
        self.config = config if config is not None else PipelineConfig()

        # 初始化各个模块
        self.detector = create_detector(self.config)
        self.tracker = create_tracker(self.config)
        self.target_generator = create_target_generator(self.config)

        # Kalman滤波器字典：按 track_id 持久化状态
        self.kalman_filters: Dict[str, KalmanFilterBox] = {}

        # 统计信息
        self.frame_count = 0
        self.total_inference_time = 0.0
        self.avg_inference_time = 0.0

    def process_frame(self, frame: np.ndarray) -> List[VerifiedTarget]:
        """
        处理单帧图像，返回验证目标列表

        Args:
            frame: 输入图像 (H, W, C) BGR格式

        Returns:
            验证目标列表
        """
        start_time = time.time()
        self.frame_count += 1

        try:
            # Step 1: 目标检测
            detections = self.detector.detect(frame)

            # Step 2: 多目标追踪
            tracks = self.tracker.update(detections)

            # Step 3: Kalman滤波和平滑（按 track_id 持久化滤波器状态）
            active_ids = set()
            for track in tracks:
                active_ids.add(track.track_id)
                if track.track_id in self.kalman_filters:
                    kf = self.kalman_filters[track.track_id]
                    kf.predict()
                    kf.update(track.bbox)
                else:
                    kf = KalmanFilterBox(track.bbox, self.config)
                    self.kalman_filters[track.track_id] = kf
                track.bbox = kf.get_smoothed_bbox()
                track.velocity = kf.get_velocity()

            # 清理已移除轨迹的 Kalman 滤波器
            stale_ids = [tid for tid in self.kalman_filters if tid not in active_ids]
            for tid in stale_ids:
                del self.kalman_filters[tid]

            # Step 4: 生成VerifiedTargets
            verified_targets = self.target_generator.generate_targets(tracks, frame)

            # 更新统计信息
            inference_time = time.time() - start_time
            self.total_inference_time += inference_time
            self.avg_inference_time = self.total_inference_time / self.frame_count

            return verified_targets

        except Exception as e:
            print(f"Pipeline processing error: {e}")
            return []

    def process_video_stream(self, video_source, max_frames: Optional[int] = None,
                            verbose: bool = False) -> List[List[VerifiedTarget]]:
        """
        处理视频流

        Args:
            video_source: 视频源（可以是文件路径或VideoCapture对象）
            max_frames: 最大处理帧数，None表示处理所有帧
            verbose: 是否打印详细信息

        Returns:
            每帧的验证目标列表
        """
        import cv2

        if isinstance(video_source, str):
            cap = cv2.VideoCapture(video_source)
        else:
            cap = video_source

        all_targets = []
        frame_count = 0

        try:
            while cap.isOpened():
                ret, frame = cap.read()
                if not ret:
                    break

                targets = self.process_frame(frame)
                all_targets.append(targets)
                frame_count += 1

                if verbose:
                    print(f"Frame {frame_count}: {len(targets)} targets")
                    for target in targets:
                        print(f"  - {target.track_id}: bbox={target.bbox}, "
                              f"valid={target.is_valid}")

                if max_frames is not None and frame_count >= max_frames:
                    break

        finally:
            if isinstance(video_source, str):
                cap.release()

        return all_targets

    def reset(self):
        """重置流水线状态"""
        self.tracker.reset()
        self.target_generator.reset()
        self.kalman_filters.clear()
        self.frame_count = 0
        self.total_inference_time = 0.0
        self.avg_inference_time = 0.0

    def get_stats(self) -> dict:
        """
        获取流水线统计信息

        Returns:
            统计信息字典
        """
        return {
            'frame_count': self.frame_count,
            'total_inference_time': self.total_inference_time,
            'avg_inference_time': self.avg_inference_time,
            'fps': 1.0 / self.avg_inference_time if self.avg_inference_time > 0 else 0.0,
            'active_track_buffers': len(self.target_generator.track_buffer)
        }

    def visualize_results(self, frame: np.ndarray, targets: List[VerifiedTarget],
                         show_silhouette: bool = False) -> np.ndarray:
        """
        可视化处理结果

        Args:
            frame: 原始帧
            targets: 验证目标列表
            show_silhouette: 是否显示步态序列

        Returns:
            可视化后的图像
        """
        vis_frame = frame.copy()

        for target in targets:
            x1, y1, x2, y2 = target.bbox

            # 根据有效性选择颜色
            color = (0, 255, 0) if target.is_valid else (0, 0, 255)
            thickness = 2 if target.is_valid else 1

            # 绘制边界框
            cv2.rectangle(vis_frame, (x1, y1), (x2, y2), color, thickness)

            # 绘制track_id和置信度
            label = f"{target.track_id} ({target.confidence:.2f})"
            cv2.putText(vis_frame, label, (x1, y1 - 10),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 2)

            # 绘制运动方向矢量（仅已验证目标）
            if target.is_valid:
                vx, vy = target.velocity
                speed = (vx**2 + vy**2) ** 0.5
                if speed > 1.0:  # 速度过小时不画箭头
                    center = ((x1 + x2) // 2, (y1 + y2) // 2)
                    scale = min(10, 30 / max(speed, 1))
                    end_point = (int(center[0] + vx * scale),
                                 int(center[1] + vy * scale))
                    cv2.arrowedLine(vis_frame, center, end_point, (255, 165, 0), 2)
                    cv2.putText(vis_frame, f"motion {speed:.1f}px/f",
                               (x1, y2 + 15),
                               cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 165, 0), 1)

            # 可选：显示步态序列
            if show_silhouette and len(target.silhouette_seq) > 0:
                silhouette = target.silhouette_seq[-1]
                # 在图像角落显示最新的剪影
                s_h, s_w = silhouette.shape[:2]
                vis_frame[10:10+s_h, 10:10+s_w] = silhouette
                cv2.putText(vis_frame, "Silhouette", (10, 10 + s_h + 15),
                           cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 0), 1)

        # 添加统计信息
        stats = self.get_stats()
        info_text = [
            f"Frame: {self.frame_count}",
            f"Targets: {len(targets)}",
            f"FPS: {stats['fps']:.1f}",
            f"Latency: {stats['avg_inference_time']*1000:.1f}ms"
        ]

        for i, text in enumerate(info_text):
            cv2.putText(vis_frame, text, (10, vis_frame.shape[0] - 10 - i*20),
                       cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

        return vis_frame


def create_pipeline(config: Optional[PipelineConfig] = None) -> RGBPipeline:
    """
    工厂函数：创建RGB流水线

    Args:
        config: 流水线配置

    Returns:
        RGBPipeline实例
    """
    return RGBPipeline(config)