"""Depth Anything V2 模型包装器 — 纯逻辑核心。

技术路线 §4.2：单目 RGB → 相对深度图，作为 ESKF 融合的深度支路输入。

部署策略 (Jetson AGX Xavier):
    1. 开发机导出 PyTorch 模型为 ONNX
    2. Jetson 上用 trtexec 或 TensorRT Builder 编译为 FP16 引擎
    3. 序列化引擎缓存到磁盘，快速启动

ONNX 推理路径（nvRX 不支持时的备选）:
    - 使用 onnxruntime (CPU/CUDA)
    - 输入: (1, 3, 518, 518) tensor
    - 输出: (1, 518, 518) 相对深度图

度量校准由 MetricCalibrator 负责（见 metric_calibrator.py）。
"""
from __future__ import annotations

from typing import Tuple

import numpy as np

# 可选依赖：onnxruntime（用于 ONNX 推理路径）
_ORT_AVAILABLE = False
try:
    import onnxruntime as _ort
    _ORT_AVAILABLE = True
except ImportError:
    pass

# TensorRT Python API（仅 Jetson 上可用）
_TRT_AVAILABLE = False
try:
    import tensorrt as _trt
    _TRT_AVAILABLE = True
except ImportError:
    pass


class DepthAnythingV2:
    """Depth Anything V2 ViT-S 模型包装器。

    支持的推理后端:
        - "onnx": onnxruntime（通用，CPU/CUDA）
        - "tensorrt": TensorRT 引擎（Jetson 专用，FP16）

    Usage:
        da = DepthAnythingV2(model_path="depth_anything_v2_vits.onnx", backend="onnx")
        depth_map = da.infer(rgb_image)  # (H, W) float32 in meters (relative)
    """

    # ImageNet 标准化参数
    _MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    _STD  = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        model_path: str,
        backend: str = "onnx",
        input_size: tuple[int, int] = (518, 518),
        device: str = "cuda",
    ):
        """初始化模型包装器。

        Args:
            model_path: ONNX 模型文件路径 或 TensorRT 引擎文件路径 (.trt)。
            backend: 推理后端 — "onnx" | "tensorrt"。
            input_size: 模型输入尺寸 (H, W)。Depth Anything V2 默认为 518×518。
            device: 设备 — "cuda" | "cpu"。
        """
        self._model_path = model_path
        self._backend = backend
        self._input_size = input_size
        self._device = device
        self._session = None
        self._trt_engine = None
        self._trt_context = None

        if backend == "onnx" and _ORT_AVAILABLE:
            self._init_onnx()
        elif backend == "tensorrt" and _TRT_AVAILABLE:
            self._init_tensorrt()

    def _init_onnx(self) -> None:
        """初始化 ONNX Runtime 会话。"""
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self._device == "cuda"
            else ["CPUExecutionProvider"]
        )
        try:
            self._session = _ort.InferenceSession(
                self._model_path,
                providers=providers,
            )
        except Exception as e:
            raise RuntimeError(f"ONNX 模型加载失败: {self._model_path} — {e}") from e

    def _init_tensorrt(self) -> None:
        """初始化 TensorRT 引擎。"""
        if not _TRT_AVAILABLE:
            raise RuntimeError("TensorRT 不可用（非 Jetson 环境？）")
        try:
            logger = _trt.Logger(_trt.Logger.WARNING)
            runtime = _trt.Runtime(logger)
            with open(self._model_path, "rb") as f:
                engine_data = f.read()
            self._trt_engine = runtime.deserialize_cuda_engine(engine_data)
            if self._trt_engine is None:
                raise RuntimeError("TensorRT 引擎反序列化失败")
            self._trt_context = self._trt_engine.create_execution_context()
        except Exception as e:
            raise RuntimeError(f"TensorRT 引擎加载失败: {self._model_path} — {e}") from e

    # ─────────────────────────────
    # 公共接口
    # ─────────────────────────────

    def infer(self, rgb: np.ndarray) -> np.ndarray:
        """从单张 RGB 图像推断相对深度图。

        Args:
            rgb: (H, W, 3) BGR 或 RGB 图像，uint8 或 float32。

        Returns:
            (H, W) float32 相对深度图（值越大越远）。
            未校准 — 需要用 MetricCalibrator 转换为度量深度。

        Raises:
            RuntimeError: 模型未初始化或推理失败。
        """
        if self._session is None and self._trt_context is None:
            raise RuntimeError("Depth Anything V2 模型未初始化。请检查模型文件和后端可用性。")

        # 保存原始尺寸
        orig_h, orig_w = rgb.shape[:2]

        # 预处理
        input_tensor = self._preprocess(rgb)

        # 推理
        if self._backend == "onnx" and self._session is not None:
            output = self._session.run(None, {self._session.get_inputs()[0].name: input_tensor})
            disp = output[0]  # (1, 1, H_in, W_in) or (1, H_in, W_in)
        elif self._backend == "tensorrt" and self._trt_context is not None:
            output = self._trt_infer(input_tensor)
            disp = output.reshape(1, *self._input_size)
        else:
            raise RuntimeError(f"不支持的后端: {self._backend}")

        # 后处理
        depth_map = self._postprocess(disp, orig_h, orig_w)
        return depth_map

    def is_ready(self) -> bool:
        """模型是否已加载并可推理。"""
        return self._session is not None or self._trt_context is not None

    @property
    def input_size(self) -> tuple[int, int]:
        return self._input_size

    # ─────────────────────────────
    # 预处理/后处理
    # ─────────────────────────────

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        """RGB 图像 → 模型输入 tensor。

        Args:
            rgb: (H, W, 3) uint8 BGR 或 RGB。

        Returns:
            (1, 3, H, W) float32 tensor，归一化到 ImageNet 统计量。
        """
        # 统一转为 RGB float [0, 1]
        img = rgb.astype(np.float32) / 255.0
        if img.shape[-1] == 3 and np.mean(img[:, :, 0]) > np.mean(img[:, :, 2]):
            # 检测到 BGR (OpenCV 默认格式)
            img = img[:, :, ::-1]  # BGR → RGB

        # 缩放到输入尺寸
        import cv2
        img = cv2.resize(img, (self._input_size[1], self._input_size[0]))

        # ImageNet 标准化
        img = (img - self._MEAN.reshape(1, 1, 3)) / self._STD.reshape(1, 1, 3)

        # CHW
        tensor = np.transpose(img, (2, 0, 1)).astype(np.float32)
        # NCHW
        tensor = np.expand_dims(tensor, axis=0)
        return tensor

    def _postprocess(self, disparity: np.ndarray, orig_h: int, orig_w: int) -> np.ndarray:
        """模型输出 → 相对深度图。

        Args:
            disparity: 模型原始输出 (1, 1, H, W) 或 (1, H, W)。
            orig_h, orig_w: 原始图像尺寸。

        Returns:
            (orig_h, orig_w) float32 相对深度图。
        """
        import cv2

        # 取第一个 batch 和通道
        if disparity.ndim == 4:
            disp = disparity[0, 0]
        elif disparity.ndim == 3:
            disp = disparity[0]
        else:
            disp = disparity

        # disparity → depth: d = 1 / (disp + eps)
        depth = 1.0 / (disp + 1e-8)

        # 双线性缩放回原始尺寸
        depth = cv2.resize(depth, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        return depth.astype(np.float32)

    def _trt_infer(self, input_tensor: np.ndarray) -> np.ndarray:
        """TensorRT 推理（简化实现，真实使用需分配 CUDA 内存）。

        注意: 完整的 TensorRT Python 推理需要:
            1. 分配 device buffer (cuda.mem_alloc)
            2. 拷贝 host→device
            3. execute_async_v2 / execute_v2
            4. 拷贝 device→host

        这里提供骨架，实际部署时填充 CUDA 内存管理逻辑。
        """
        if not _TRT_AVAILABLE:
            raise RuntimeError("TensorRT 不可用")

        # 获取输入/输出绑定索引
        engine = self._trt_engine
        context = self._trt_context

        # 简化：只支持单输入单输出的 ONNX 模型
        # 实际部署时参考 TensorRT Python samples
        input_binding_idx = 0
        output_binding_idx = 1

        # 分配缓冲区
        import pycuda.driver as cuda  # type: ignore
        import pycuda.autoinit  # type: ignore

        input_volume = int(np.prod(input_tensor.shape))
        output_shape = (1, *self._input_size)
        output_volume = int(np.prod(output_shape))

        d_input = cuda.mem_alloc(input_volume * input_tensor.dtype.itemsize)
        d_output = cuda.mem_alloc(output_volume * np.float32().itemsize)

        cuda.memcpy_htod(d_input, input_tensor)

        context.execute_v2(bindings=[int(d_input), int(d_output)])

        output = np.empty(output_shape, dtype=np.float32)
        cuda.memcpy_dtoh(output, d_output)

        return output


__all__ = [
    "DepthAnythingV2",
]
