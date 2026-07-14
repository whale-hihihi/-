"""RGB 与 IR 双通道配准（任务 B1.2 + B1.6）。

负责把 RGB 坐标系下的 bbox 投影到 IR 坐标系，从而拿到 thermal_roi。
配准链路：

    外参标定结果（R, T, K_rgb, K_ir）
        → cv2.stereoRectify 计算左右校正映射（一次性，离线做）
        → 单应矩阵 H_rgb_to_ir（运行时缓存）
        → project_bbox_to_ir(bbox) 投影 bbox
        → crop_thermal_roi(ir_frame, projected_bbox) 裁剪 IR ROI

设计要点：
- cv2 懒加载：本机无 cv2 时，仍可使用预计算的 H 矩阵做投影（纯数学）
- fallback：H 缺失 / 投影越界 / IR 帧无效 → 返回 None，让 ThermalProcessor 写 0 分
- 线程安全：H 计算只在初始化时一次，运行时只读
"""
from __future__ import annotations

import json
import os
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np


# ───────── 数据结构 ─────────


@dataclass(frozen=True)
class CalibrationData:
    """双相机标定结果（B1.1 标定工具产出，运行时只读）。

    所有矩阵都是 numpy 数组：
        K_rgb / K_ir:   3x3 内参矩阵
        dist_rgb / dist_ir: 畸变系数（径向 + 切向）
        R:              3x3 旋转矩阵（RGB → IR）
        T:              3x1 平移向量（RGB → IR，单位：米）
        image_size_rgb / image_size_ir: (width, height)
    """

    K_rgb: np.ndarray
    K_ir: np.ndarray
    dist_rgb: np.ndarray
    dist_ir: np.ndarray
    R: np.ndarray
    T: np.ndarray
    image_size_rgb: tuple[int, int] = (1280, 720)
    image_size_ir: tuple[int, int] = (640, 480)

    def to_dict(self) -> dict:
        return {
            "K_rgb": self.K_rgb.tolist(),
            "K_ir": self.K_ir.tolist(),
            "dist_rgb": self.dist_rgb.tolist(),
            "dist_ir": self.dist_ir.tolist(),
            "R": self.R.tolist(),
            "T": self.T.tolist(),
            "image_size_rgb": list(self.image_size_rgb),
            "image_size_ir": list(self.image_size_ir),
        }

    @classmethod
    def from_dict(cls, d: dict) -> "CalibrationData":
        return cls(
            K_rgb=np.asarray(d["K_rgb"], dtype=np.float64),
            K_ir=np.asarray(d["K_ir"], dtype=np.float64),
            dist_rgb=np.asarray(d.get("dist_rgb", []), dtype=np.float64),
            dist_ir=np.asarray(d.get("dist_ir", []), dtype=np.float64),
            R=np.asarray(d["R"], dtype=np.float64),
            T=np.asarray(d["T"], dtype=np.float64).reshape(3, 1),
            image_size_rgb=tuple(d.get("image_size_rgb", [1280, 720])),
            image_size_ir=tuple(d.get("image_size_ir", [640, 480])),
        )

    @classmethod
    def from_json(cls, path: str | Path) -> "CalibrationData":
        with open(path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)


# ───────── 投影结果 ─────────


@dataclass
class ProjectionResult:
    """bbox 投影到 IR 后的结果。

    成功时 bbox_ir 为 (x1, y1, x2, y2) 整数元组；
    失败时 bbox_ir 为 None，reason 描述失败原因。
    """

    bbox_ir: tuple[int, int, int, int] | None
    reason: str = "ok"
    # 投影用的 4 个角点（IR 坐标系下），便于审计
    corners_ir: np.ndarray | None = None
    H_used: np.ndarray | None = None


# ───────── 配准器主类 ─────────


class RGBIRAligner:
    """RGB → IR 单应矩阵计算 + bbox 投影。

    用法：
        # 1. 从标定文件加载（推荐生产路径）
        aligner = RGBIRAligner.from_calibration("data/calibration/rgb_ir_extrinsics.json")

        # 2. 或直接给定 H 矩阵（测试 / 已有 H）
        aligner = RGBIRAligner.from_homography(H)

        # 3. 投影
        result = aligner.project_bbox((100, 50, 200, 400))
        if result.bbox_ir is not None:
            roi = aligner.crop_thermal_roi(ir_frame, result.bbox_ir)
    """

    def __init__(
        self,
        H_rgb_to_ir: np.ndarray | None = None,
        calibration: CalibrationData | None = None,
        ir_image_size: tuple[int, int] = (640, 480),
    ):
        """构造配准器。至少提供 H 或 calibration 之一。

        Args:
            H_rgb_to_ir: 3x3 单应矩阵（RGB 像素 → IR 像素）。若提供则忽略 calibration。
            calibration: 标定数据。提供后内部计算 H（需要 cv2）。
            ir_image_size: IR 帧尺寸（width, height），用于边界裁剪。
        """
        self._lock = threading.Lock()
        self._ir_image_size = tuple(ir_image_size)
        self._calibration = calibration
        self._H: np.ndarray | None = None

        if H_rgb_to_ir is not None:
            self._H = np.asarray(H_rgb_to_ir, dtype=np.float64)
        elif calibration is not None:
            # 懒计算：第一次 project_bbox 时若 cv2 可用才计算 H
            self._H = self._compute_homography_from_calibration(calibration)

        if self._H is not None and self._H.shape != (3, 3):
            raise ValueError(f"H 必须是 3x3 矩阵，实际 shape={self._H.shape}")

    # ───────── 工厂方法 ─────────
    @classmethod
    def from_calibration(
        cls, path: str | Path, ir_image_size: tuple[int, int] | None = None,
    ) -> "RGBIRAligner":
        cal = CalibrationData.from_json(path)
        size = ir_image_size or cal.image_size_ir
        return cls(calibration=cal, ir_image_size=size)

    @classmethod
    def from_homography(
        cls, H: np.ndarray, ir_image_size: tuple[int, int] = (640, 480),
    ) -> "RGBIRAligner":
        return cls(H_rgb_to_ir=H, ir_image_size=ir_image_size)

    @classmethod
    def identity(
        cls, image_size: tuple[int, int] = (640, 480),
    ) -> "RGBIRAligner":
        """单位矩阵配准器，主要用于测试（RGB 和 IR 同坐标系）。"""
        return cls(H_rgb_to_ir=np.eye(3), ir_image_size=image_size)

    # ───────── 属性 ─────────
    @property
    def H(self) -> np.ndarray | None:
        """当前使用的单应矩阵（3x3 或 None）。"""
        return self._H

    @property
    def is_available(self) -> bool:
        """配准器是否可用（H 已就绪）。"""
        return self._H is not None

    # ───────── 核心：H 计算（cv2 依赖）─────────
    @staticmethod
    def _compute_homography_from_calibration(
        cal: CalibrationData,
    ) -> np.ndarray | None:
        """从外参 + 内参计算 RGB→IR 单应矩阵。

        需要 cv2.stereoRectify + cv2.initUndistortRectifyMap。
        本机无 cv2 时返回 None（调用方应回退到 from_homography 路径）。

        数学背景：
            两个相机有相同平面场景（或远距离场景）时，对应像素可用
            3x3 单应矩阵 H 关联：p_ir = H · p_rgb。
            H 可由 K_ir · R · K_rgb^{-1} 近似（忽略 T 和畸变），
            或通过 stereoRectify +校正映射精确计算。
        """
        try:
            import cv2  # 懒加载
        except ImportError:
            return None

        try:
            # stereoRectify 计算 R1/R2/P1/P2
            R1, R2, P1, P2, _, _ = cv2.stereoRectify(
                cal.K_rgb, cal.dist_rgb,
                cal.K_ir, cal.dist_ir,
                cal.image_size_rgb,
                cal.R, cal.T,
                flags=cv2.CALIB_ZERO_DISPARITY,
            )
            # 校正后的单应矩阵：把 RGB 校正图坐标 → IR 校正图坐标
            # 严格说还要带上畸变去除，但近似下 H = P2 · R2 · K_rgb^{-1} 可用
            # 这里用更稳的做法：直接用 R2 把 RGB 校正坐标转到 IR 校正坐标
            # 然后通过 P2 投到 IR 像素坐标
            H = P2[:, :3] @ R2 @ np.linalg.inv(P1[:, :3])
            return H
        except Exception:
            return None

    # ───────── 核心：bbox 投影 ─────────
    def project_bbox(
        self,
        bbox_rgb: tuple[int, int, int, int] | list[int],
        *,
        clamp_to_ir: bool = True,
    ) -> ProjectionResult:
        """把 RGB bbox 投影到 IR 坐标系。

        Args:
            bbox_rgb: (x1, y1, x2, y2) RGB 像素坐标。
            clamp_to_ir: True 时把投影后的角点裁到 IR 图像边界内。

        Returns:
            ProjectionResult：成功 bbox_ir 为整数元组；失败为 None + reason。
        """
        if self._H is None:
            return ProjectionResult(bbox_ir=None, reason="no_homography")

        x1, y1, x2, y2 = bbox_rgb
        # 4 个角点（齐次坐标）
        corners = np.array([
            [x1, y1, 1],
            [x2, y1, 1],
            [x2, y2, 1],
            [x1, y2, 1],
        ], dtype=np.float64).T  # shape (3, 4)

        try:
            projected = self._H @ corners  # shape (3, 4)
        except ValueError as e:
            return ProjectionResult(bbox_ir=None, reason=f"matrix_error: {e}")

        # 齐次坐标 → 笛卡尔
        w = projected[2, :]
        if np.any(np.abs(w) < 1e-9):
            return ProjectionResult(
                bbox_ir=None, reason="degenerate_projection",
                corners_ir=None, H_used=self._H,
            )
        xy = projected[:2, :] / w  # shape (2, 4)

        if clamp_to_ir:
            xy = self._clamp_to_ir(xy)

        # 取投影后的 AABB
        xs = xy[0, :]
        ys = xy[1, :]
        if len(xs) == 0:
            return ProjectionResult(
                bbox_ir=None, reason="empty_projection",
                H_used=self._H,
            )

        ix1, iy1 = int(np.floor(xs.min())), int(np.floor(ys.min()))
        ix2, iy2 = int(np.ceil(xs.max())), int(np.ceil(ys.max()))

        # 校验非空
        if ix2 <= ix1 or iy2 <= iy1:
            return ProjectionResult(
                bbox_ir=None, reason="invalid_aabb_after_clamp",
                corners_ir=xy.T, H_used=self._H,
            )

        return ProjectionResult(
            bbox_ir=(ix1, iy1, ix2, iy2),
            corners_ir=xy.T,
            H_used=self._H,
        )

    def _clamp_to_ir(self, xy: np.ndarray) -> np.ndarray:
        """把投影坐标裁到 IR 图像边界内。"""
        w, h = self._ir_image_size
        xy = xy.copy()
        xy[0, :] = np.clip(xy[0, :], 0, w - 1)
        xy[1, :] = np.clip(xy[1, :], 0, h - 1)
        return xy

    # ───────── 核心：IR ROI 裁剪 ─────────
    def crop_thermal_roi(
        self,
        ir_frame: np.ndarray | None,
        bbox_ir: tuple[int, int, int, int] | None,
    ) -> np.ndarray | None:
        """从 IR 帧裁剪 thermal_roi。

        Args:
            ir_frame: IR 单通道帧（16-bit 温度 或 8-bit 灰度）。None → 返回 None。
            bbox_ir: project_bbox 返回的整数 bbox。None → 返回 None。

        Returns:
            ROI ndarray 或 None（帧无效 / bbox 越界全裁没）。
        """
        if ir_frame is None or bbox_ir is None:
            return None
        if not hasattr(ir_frame, "shape"):
            return None

        x1, y1, x2, y2 = bbox_ir
        h, w = ir_frame.shape[:2]
        # 再次 clamp，防止 bbox 比 IR 帧大
        x1 = max(0, min(x1, w - 1))
        y1 = max(0, min(y1, h - 1))
        x2 = max(0, min(x2, w))
        y2 = max(0, min(y2, h))
        if x2 <= x1 or y2 <= y1:
            return None
        return ir_frame[y1:y2, x1:x2]

    # ───────── 一站式：bbox → ROI ─────────
    def align_bbox_to_thermal_roi(
        self,
        bbox_rgb: tuple[int, int, int, int] | list[int],
        ir_frame: np.ndarray | None,
    ) -> tuple[np.ndarray | None, ProjectionResult]:
        """一站：bbox_rgb + ir_frame → (thermal_roi, projection_result)。

        失败时 roi 为 None，result.reason 解释原因。ThermalProcessor
        拿到 None 后会写 score=0 + meta={'reason': ...}，不阻塞融合。
        """
        result = self.project_bbox(bbox_rgb)
        if result.bbox_ir is None:
            return None, result
        roi = self.crop_thermal_roi(ir_frame, result.bbox_ir)
        if roi is None:
            # bbox 投影成功但 ROI 裁剪失败（帧无效 / clamp 后为空）
            result.bbox_ir = None
            result.reason = "roi_crop_empty"
        return roi, result


# ───────── 辅助：估计 H（无标定时用 SIFT/ORB）─────────


def estimate_homography_from_frames(
    rgb_frame: np.ndarray,
    ir_frame: np.ndarray,
    *,
    min_matches: int = 8,
) -> np.ndarray | None:
    """无标定数据时，用 SIFT 特征匹配 + RANSAC 估计 H。

    需要 cv2。失败返回 None。
    """
    try:
        import cv2
    except ImportError:
        return None

    if rgb_frame is None or ir_frame is None:
        return None

    # 转灰度
    if rgb_frame.ndim == 3:
        gray_rgb = cv2.cvtColor(rgb_frame, cv2.COLOR_BGR2GRAY)
    else:
        gray_rgb = rgb_frame
    if ir_frame.ndim == 3:
        gray_ir = cv2.cvtColor(ir_frame, cv2.COLOR_BGR2GRAY)
    else:
        gray_ir = ir_frame

    sift = cv2.SIFT_create()
    kp_rgb, des_rgb = sift.detectAndCompute(gray_rgb, None)
    kp_ir, des_ir = sift.detectAndCompute(gray_ir, None)

    if des_rgb is None or des_ir is None:
        return None
    if len(des_rgb) < min_matches or len(des_ir) < min_matches:
        return None

    # FLANN 匹配
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    matcher = cv2.FlannBasedMatcher(index_params, search_params)
    matches = matcher.knnMatch(des_rgb, des_ir, k=2)

    good = [m for m, n in matches if m.distance < 0.75 * n.distance]
    if len(good) < min_matches:
        return None

    src_pts = np.float32([kp_rgb[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kp_ir[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)

    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None or mask is None:
        return None
    inliers = int(np.sum(mask))
    if inliers < min_matches:
        return None
    return H


__all__ = [
    "CalibrationData",
    "ProjectionResult",
    "RGBIRAligner",
    "estimate_homography_from_frames",
]
