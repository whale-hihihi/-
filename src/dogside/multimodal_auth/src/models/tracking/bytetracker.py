"""
ByteTrack多目标追踪器模块
"""
import numpy as np
from typing import List, Tuple, Optional

from ..utils.data_structures import BBox, Detection, Track, PipelineConfig


class STrack:
    """单条追踪轨迹"""
    _count = 0  # 类变量，用于生成唯一ID

    def __init__(self, detection: Detection, frame_id: int = 0):
        self.track_id = f"T-{self._count:03d}"
        STrack._count += 1

        self.bbox = detection.bbox
        self.score = detection.score
        self.frame_id = frame_id
        self.start_frame = frame_id
        self.frame_count = 1
        self.lost_frames = 0

        # 运动信息
        self.total_displacement = 0.0
        self.prev_center = self.bbox.center
        self.velocity = (0.0, 0.0)
        self.velocity_variance = 0.0
        self.velocity_history = []
        self.confidence = self.score

        # 状态
        self.is_activated = False
        self.is_lost = False

    def update(self, detection: Detection, frame_id: int = 0):
        """更新轨迹"""
        prev_center = self.bbox.center
        self.bbox = detection.bbox
        self.score = detection.score
        self.frame_id = frame_id
        self.frame_count += 1
        self.lost_frames = 0

        # 更新运动信息
        curr_center = self.bbox.center
        displacement = np.sqrt((curr_center[0] - prev_center[0])**2 +
                             (curr_center[1] - prev_center[1])**2)
        self.total_displacement += displacement

        # 速度估计
        if self.prev_center is not None:
            vx = curr_center[0] - prev_center[0]
            vy = curr_center[1] - prev_center[1]
            self.velocity = (vx, vy)
            self.velocity_history.append(self.velocity)

            # 计算速度方差
            if len(self.velocity_history) > 5:
                vel_array = np.array(self.velocity_history)
                self.velocity_variance = np.var(vel_array, axis=0).mean()

        self.prev_center = curr_center
        self.confidence = self.score

    def mark_lost(self):
        """标记为丢失（不递增 lost_frames，计数由 ByteTracker._remove_lost_tracks 统一负责）"""
        self.is_lost = True

    def reactivate(self, detection: Detection, frame_id: int = 0):
        """重新激活轨迹"""
        self.bbox = detection.bbox
        self.score = detection.score
        self.frame_id = frame_id
        self.lost_frames = 0
        self.is_lost = False

    def activate(self, frame_id: int = 0):
        """激活轨迹"""
        self.is_activated = True
        self.frame_id = frame_id


class ByteTracker:
    def __init__(self, config: PipelineConfig):
        """
        初始化ByteTracker

        Args:
            config: 流水线配置
        """
        self.config = config
        self.high_threshold = config.high_score_threshold
        self.low_threshold = config.low_score_threshold
        self.match_threshold = config.match_threshold
        self.max_age = config.max_age
        self.min_hits = config.min_hits

        self.tracked_tracks: List[STrack] = []
        self.lost_tracks: List[STrack] = []
        self.removed_tracks: List[STrack] = []
        self.frame_id = 0

    def update(self, detections: List[Detection]) -> List[Track]:
        """
        更新追踪器

        Args:
            detections: 当前帧的检测结果

        Returns:
            活跃轨迹列表
        """
        self.frame_id += 1

        # 根据置信度分割检测结果
        high_conf_dets = [d for d in detections if d.score >= self.high_threshold]
        low_conf_dets = [d for d in detections if self.low_threshold <= d.score < self.high_threshold]

        # 获取所有活跃的追踪目标
        active_tracks = self.tracked_tracks + self.lost_tracks

        # 第一次匹配：高分检测框 vs 所有活跃轨迹
        matches, unmatched_tracks, unmatched_dets = self._match_tracks(
            high_conf_dets, active_tracks
        )

        # 更新匹配到的轨迹（通过对象引用，避免索引越界）
        matched_track_set = set()
        for track_idx, det_idx in matches:
            track = active_tracks[track_idx]
            track.update(high_conf_dets[det_idx], self.frame_id)
            matched_track_set.add(track_idx)
            # 如果是 lost track 被重新匹配，移回 tracked
            if track.is_lost:
                track.is_lost = False
                if track in self.lost_tracks:
                    self.lost_tracks.remove(track)
                if track not in self.tracked_tracks:
                    self.tracked_tracks.append(track)

        # 第一次未匹配的轨迹标记为 lost
        for idx in unmatched_tracks:
            track = active_tracks[idx]
            if not track.is_lost:
                track.mark_lost()
                if track in self.tracked_tracks and track not in self.lost_tracks:
                    self.tracked_tracks.remove(track)
                    self.lost_tracks.append(track)

        # 第二次匹配：低分检测框 vs 第一次未匹配的轨迹
        second_unmatched = set()
        if len(unmatched_tracks) > 0 and len(low_conf_dets) > 0:
            unmatched_track_objects = [active_tracks[i] for i in unmatched_tracks]
            matches_low, unmatched_low_indices, _ = self._match_tracks(
                low_conf_dets, unmatched_track_objects
            )

            matched_low_set = set()
            for local_idx, det_idx in matches_low:
                original_track = unmatched_track_objects[local_idx]
                original_track.reactivate(low_conf_dets[det_idx], self.frame_id)
                matched_low_set.add(local_idx)
                if original_track not in self.tracked_tracks:
                    self.tracked_tracks.append(original_track)
                if original_track in self.lost_tracks:
                    self.lost_tracks.remove(original_track)

            # 第二次仍未匹配的轨迹，增加 lost 计数
            for local_idx in unmatched_low_indices:
                track = unmatched_track_objects[local_idx]
                if not track.is_lost:
                    track.mark_lost()

        # 创建新轨迹（来自未匹配的高分检测）
        for det_idx in unmatched_dets:
            if det_idx < len(high_conf_dets):
                new_track = STrack(high_conf_dets[det_idx], self.frame_id)
                new_track.activate(self.frame_id)
                self.tracked_tracks.append(new_track)

        # 清理超龄丢失轨迹
        self._remove_lost_tracks()

        # 转换为Track格式输出
        return self._get_active_tracks()

    def _match_tracks(
        self,
        detections: List[Detection],
        tracks: List[STrack]
    ) -> Tuple[List[Tuple[int, int]], List[int], List[int]]:
        """
        匹配检测框和轨迹

        Args:
            detections: 检测结果列表
            tracks: 追踪轨迹列表

        Returns:
            matches: 匹配对 (track_idx, det_idx)
            unmatched_tracks: 未匹配的轨迹索引
            unmatched_dets: 未匹配的检测索引
        """
        if len(detections) == 0 or len(tracks) == 0:
            return [], list(range(len(tracks))), list(range(len(detections)))

        # 计算IoU矩阵
        iou_matrix = self._calculate_iou_matrix(detections, tracks)

        # 使用Hungarian算法进行匹配
        matched_indices = self._hungarian_match(iou_matrix)

        # 过滤低IoU匹配
        matches = []
        unmatched_tracks = []
        unmatched_dets = list(range(len(detections)))

        for track_idx, det_idx in matched_indices:
            if iou_matrix[track_idx, det_idx] >= self.match_threshold:
                matches.append((track_idx, det_idx))
                if det_idx in unmatched_dets:
                    unmatched_dets.remove(det_idx)
            else:
                unmatched_tracks.append(track_idx)

        # 添加未匹配的轨迹
        for track_idx in range(len(tracks)):
            if track_idx not in [m[0] for m in matches]:
                unmatched_tracks.append(track_idx)

        return matches, unmatched_tracks, unmatched_dets

    def _calculate_iou_matrix(
        self,
        detections: List[Detection],
        tracks: List[STrack]
    ) -> np.ndarray:
        """
        计算IoU矩阵

        Args:
            detections: 检测结果
            tracks: 追踪轨迹

        Returns:
            IoU矩阵 (n_tracks × n_detections)
        """
        iou_matrix = np.zeros((len(tracks), len(detections)))

        for i, track in enumerate(tracks):
            for j, det in enumerate(detections):
                iou = self._calculate_iou(track.bbox, det.bbox)
                iou_matrix[i, j] = iou

        return iou_matrix

    def _calculate_iou(self, bbox1: BBox, bbox2: BBox) -> float:
        """
        计算两个边界框的IoU

        Args:
            bbox1: 边界框1
            bbox2: 边界框2

        Returns:
            IoU值
        """
        # 计算交集
        x1_inter = max(bbox1.x1, bbox2.x1)
        y1_inter = max(bbox1.y1, bbox2.y1)
        x2_inter = min(bbox1.x2, bbox2.x2)
        y2_inter = min(bbox1.y2, bbox2.y2)

        if x2_inter <= x1_inter or y2_inter <= y1_inter:
            return 0.0

        inter_area = (x2_inter - x1_inter) * (y2_inter - y1_inter)

        # 计算并集
        area1 = bbox1.area
        area2 = bbox2.area
        union_area = area1 + area2 - inter_area

        if union_area <= 0:
            return 0.0

        return inter_area / union_area

    def _hungarian_match(self, cost_matrix: np.ndarray) -> List[Tuple[int, int]]:
        """
        使用Hungarian算法进行匹配

        Args:
            cost_matrix: 成本矩阵 (使用IoU，越大越好)

        Returns:
            匹配结果列表 [(track_idx, det_idx), ...]
        """
        try:
            # 将IoU矩阵转换为成本矩阵 (越大越好 -> 越小越好)
            cost_matrix_neg = 1.0 - cost_matrix

            # 使用scipy的linear_sum_assignment
            from scipy.optimize import linear_sum_assignment
            row_indices, col_indices = linear_sum_assignment(cost_matrix_neg)

            matches = list(zip(row_indices, col_indices))
            return matches

        except ImportError:
            # 如果scipy不可用，使用贪心匹配
            return self._greedy_match(cost_matrix)

    def _greedy_match(self, iou_matrix: np.ndarray) -> List[Tuple[int, int]]:
        """
        贪心匹配算法

        Args:
            iou_matrix: IoU矩阵

        Returns:
            匹配结果列表
        """
        matches = []
        matched_tracks = set()
        matched_dets = set()

        # 按IoU降序排序
        sorted_indices = np.argsort(iou_matrix.flatten())[::-1]

        for idx in sorted_indices:
            track_idx, det_idx = np.unravel_index(idx, iou_matrix.shape)

            if (track_idx not in matched_tracks and
                det_idx not in matched_dets and
                iou_matrix[track_idx, det_idx] >= self.match_threshold):

                matches.append((track_idx, det_idx))
                matched_tracks.add(track_idx)
                matched_dets.add(det_idx)

        return matches

    def _remove_lost_tracks(self):
        """移除超龄丢失轨迹，对仍在 lost 列表中的轨迹递增 lost_frames"""
        # 对 lost_tracks 中尚未超龄的递增 lost_frames
        still_lost = []
        for t in self.lost_tracks:
            t.lost_frames += 1
            if t.lost_frames > self.max_age:
                self.removed_tracks.append(t)
            else:
                still_lost.append(t)
        self.lost_tracks = still_lost

        # 清理 tracked_tracks 中残留的 lost 状态轨迹（防御性）
        self.tracked_tracks = [t for t in self.tracked_tracks if not t.is_lost]

    def _get_active_tracks(self) -> List[Track]:
        """
        获取活跃轨迹

        Returns:
            活跃轨迹列表
        """
        active_tracks = []

        for strack in self.tracked_tracks:
            # 只返回已激活且满足最小帧数的轨迹
            if (strack.is_activated and
                strack.frame_count >= self.min_hits and
                not strack.is_lost):

                track = Track(
                    track_id=strack.track_id,
                    bbox=strack.bbox,
                    score=strack.score,
                    frame_count=strack.frame_count,
                    start_frame=strack.start_frame,
                    lost_frames=strack.lost_frames,
                    total_displacement=strack.total_displacement,
                    velocity=strack.velocity,
                    velocity_variance=strack.velocity_variance,
                    confidence=strack.confidence
                )
                active_tracks.append(track)

        return active_tracks

    def reset(self):
        """重置追踪器"""
        self.tracked_tracks = []
        self.lost_tracks = []
        self.removed_tracks = []
        self.frame_id = 0


def create_tracker(config: PipelineConfig) -> ByteTracker:
    """
    工厂函数：创建ByteTracker

    Args:
        config: 流水线配置

    Returns:
        ByteTracker实例
    """
    return ByteTracker(config)