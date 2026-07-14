"""
YOLOv8目标检测器模块
"""
import cv2
import numpy as np
from typing import List, Tuple
from ultralytics import YOLO

from ..utils.data_structures import BBox, Detection, PipelineConfig


class YOLODetector:
    def __init__(self, config: PipelineConfig):
        """
        初始化YOLO检测器

        Args:
            config: 流水线配置对象
        """
        self.config = config
        self.input_size = config.input_size
        self.conf_threshold = config.conf_threshold
        self.nms_threshold = config.nms_threshold
        self.device = self._get_device()

        # 加载YOLO模型
        try:
            self.model = YOLO(config.yolo_model_path)
            self.person_class_id = 0  # COCO数据集中person的类别ID
        except Exception as e:
            raise RuntimeError(f"Failed to load YOLO model from {config.yolo_model_path}: {e}")

    def preprocess(self, frame: np.ndarray) -> np.ndarray:
        """
        图像预处理：letterbox padding + 归一化

        Args:
            frame: 输入图像 (H, W, C) BGR格式

        Returns:
            处理后的图像
        """
        # 转换为RGB格式
        if frame.shape[2] == 3:
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        else:
            frame_rgb = frame.copy()

        return frame_rgb

    def postprocess(self, results) -> List[Detection]:
        """
        后处理：提取person类别的检测结果
        YOLO predict 已内置置信度过滤和 NMS，此处只做 person 类别过滤

        Args:
            results: YOLO推理结果

        Returns:
            检测结果列表
        """
        detections = []

        for result in results:
            boxes = result.boxes
            for box in boxes:
                cls = int(box.cls[0])
                conf = float(box.conf[0])

                # 只保留person类别
                if cls == self.person_class_id:
                    xyxy = box.xyxy[0].cpu().numpy().astype(int)
                    x1, y1, x2, y2 = xyxy

                    x1 = max(0, x1)
                    y1 = max(0, y1)
                    x2 = max(x1 + 1, x2)
                    y2 = max(y1 + 1, y2)

                    bbox = BBox(x1, y1, x2, y2)
                    detection = Detection(
                        bbox=bbox,
                        score=conf,
                        class_id=cls,
                        class_name="person"
                    )
                    detections.append(detection)

        return detections

    def _apply_nms(self, detections: List[Detection]) -> List[Detection]:
        """
        应用非极大值抑制

        Args:
            detections: 检测结果列表

        Returns:
            NMS后的检测结果
        """
        if len(detections) == 0:
            return detections

        # 提取边界框和置信度
        boxes = np.array([d.bbox.to_list() for d in detections])
        scores = np.array([d.score for d in detections])

        # OpenCV NMS
        indices = cv2.dnn.NMSBoxes(
            boxes.tolist(),
            scores.tolist(),
            self.conf_threshold,
            self.nms_threshold
        )

        if len(indices) == 0:
            return []

        # 提取NMS保留的检测结果
        indices = indices.flatten() if isinstance(indices, np.ndarray) else indices
        filtered_detections = [detections[i] for i in indices]

        return filtered_detections

    def detect(self, frame: np.ndarray) -> List[Detection]:
        """
        执行目标检测

        Args:
            frame: 输入图像 (H, W, C) BGR格式

        Returns:
            检测结果列表
        """
        # 预处理
        frame_processed = self.preprocess(frame)

        # YOLO推理
        try:
            results = self.model.predict(
                frame_processed,
                imgsz=self.input_size,
                conf=self.conf_threshold,
                iou=self.nms_threshold,
                verbose=False,
                device=self.device
            )
        except Exception as e:
            print(f"YOLO inference error: {e}")
            return []

        # 后处理
        detections = self.postprocess(results)

        return detections

    def get_model_info(self) -> dict:
        """
        获取模型信息

        Returns:
            模型信息字典
        """
        return {
            'model_path': self.config.yolo_model_path,
            'input_size': self.input_size,
            'conf_threshold': self.conf_threshold,
            'nms_threshold': self.nms_threshold,
            'person_class_id': self.person_class_id,
            'device': self.device
        }

    @staticmethod
    def _get_device() -> str:
        """自动检测可用计算设备"""
        try:
            import torch
            if torch.cuda.is_available():
                return 'cuda'
        except ImportError:
            pass
        return 'cpu'


def create_detector(config: PipelineConfig) -> YOLODetector:
    """
    工厂函数：创建YOLO检测器

    Args:
        config: 流水线配置

    Returns:
        YOLO检测器实例
    """
    return YOLODetector(config)