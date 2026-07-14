"""RGB+IR 双通道时间同步采集（任务 B1.4）。

设计：两个独立线程从各自视频源拉帧，写到共享时间戳队列；
主线程通过 get_synced_pair(max_dt) 取一对时间戳最近的帧。

约束：
- 最大时间偏差 max_dt（默认 33ms = 30fps 的一帧）
- 同步失败时返回 (rgb, None)，让 IR 走 fallback 路径
- 帧缓存有界（防内存增长）：每个通道 deque(maxlen=buffer_size)

使用方式：
    cap = SyncedCapture(rgb_source=camera_rgb, ir_source=camera_ir)
    cap.start()
    while running:
        rgb, ir, dt = cap.get_synced_pair(max_dt=0.033)
        if ir is None:
            # IR 帧缺失或时间偏差过大，跳过 thermal 模态
            ...
    cap.stop()
"""
from __future__ import annotations

import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Any, Callable, Deque, Tuple


@dataclass
class TimestampedFrame:
    """带时间戳的帧。"""
    frame: Any  # np.ndarray 或 None
    timestamp: float  # perf_counter 秒
    source: str  # "rgb" / "ir"

    def is_valid(self) -> bool:
        return self.frame is not None


class SyncedCapture:
    """双通道同步采集器。

    Args:
        rgb_source: 可调用对象，调用一次返回一帧（np.ndarray）或 None。
        ir_source: 同上，IR 源。
        buffer_size: 每通道缓存帧数（默认 4）。
        poll_interval: 拉帧失败时 sleep 时长（秒）。
    """

    def __init__(
        self,
        rgb_source: Callable[[], Any] | None = None,
        ir_source: Callable[[], Any] | None = None,
        buffer_size: int = 4,
        poll_interval: float = 0.005,
    ):
        self.rgb_source = rgb_source
        self.ir_source = ir_source
        self.buffer_size = max(2, int(buffer_size))
        self.poll_interval = float(poll_interval)

        self._rgb_buffer: Deque[TimestampedFrame] = deque(maxlen=self.buffer_size)
        self._ir_buffer: Deque[TimestampedFrame] = deque(maxlen=self.buffer_size)
        self._lock = threading.Lock()
        self._stop_event = threading.Event()
        self._rgb_thread: threading.Thread | None = None
        self._ir_thread: threading.Thread | None = None

        # 统计
        self.rgb_frame_count = 0
        self.ir_frame_count = 0
        self.rgb_failures = 0
        self.ir_failures = 0

    # ───────── 生命周期 ─────────
    def start(self) -> None:
        """启动两个采集线程。"""
        if self._rgb_thread is not None or self._ir_thread is not None:
            raise RuntimeError("SyncedCapture 已启动")
        self._stop_event.clear()
        if self.rgb_source is not None:
            self._rgb_thread = threading.Thread(
                target=self._capture_loop, args=("rgb", self.rgb_source),
                name="SyncedCapture-RGB", daemon=True,
            )
            self._rgb_thread.start()
        if self.ir_source is not None:
            self._ir_thread = threading.Thread(
                target=self._capture_loop, args=("ir", self.ir_source),
                name="SyncedCapture-IR", daemon=True,
            )
            self._ir_thread.start()

    def stop(self, timeout: float = 1.0) -> None:
        """停止采集线程。"""
        self._stop_event.set()
        for t in (self._rgb_thread, self._ir_thread):
            if t is not None:
                t.join(timeout=timeout)
        self._rgb_thread = None
        self._ir_thread = None

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.stop()

    # ───────── 采集循环 ─────────
    def _capture_loop(self, source_name: str, source: Callable[[], Any]) -> None:
        """单通道采集线程主循环。"""
        buffer = self._rgb_buffer if source_name == "rgb" else self._ir_buffer
        while not self._stop_event.is_set():
            try:
                frame = source()
            except Exception:  # noqa: BLE001
                if source_name == "rgb":
                    self.rgb_failures += 1
                else:
                    self.ir_failures += 1
                frame = None
            if frame is not None:
                ts = time.perf_counter()
                with self._lock:
                    buffer.append(TimestampedFrame(frame=frame, timestamp=ts, source=source_name))
                if source_name == "rgb":
                    self.rgb_frame_count += 1
                else:
                    self.ir_frame_count += 1
            else:
                # 拉不到帧时短睡，避免 busy loop
                if self._stop_event.wait(self.poll_interval):
                    break

    # ───────── 同步取帧 ─────────
    def get_synced_pair(
        self,
        max_dt: float = 0.033,
        timeout: float = 0.1,
    ) -> tuple[Any, Any, float]:
        """取一对时间戳最近的 RGB+IR 帧。

        Args:
            max_dt: 允许的最大时间偏差（秒）。默认 33ms（30fps 一帧）。
            timeout: 缓冲为空时等待总时长（秒）。

        Returns:
            (rgb_frame, ir_frame, dt_seconds)
            - dt 是实际时间偏差（绝对值，秒）
            - ir_frame 为 None 表示时间偏差超限或 IR 缓冲为空
        """
        deadline = time.perf_counter() + timeout
        while True:
            with self._lock:
                rgb_snap = list(self._rgb_buffer)
                ir_snap = list(self._ir_buffer)
            if rgb_snap and ir_snap:
                break
            if time.perf_counter() >= deadline:
                # 超时：尽力返回
                rgb = rgb_snap[-1].frame if rgb_snap else None
                ir = ir_snap[-1].frame if ir_snap else None
                return rgb, ir, float("inf")
            if self._stop_event.wait(self.poll_interval):
                return None, None, float("inf")

        # 找时间戳最接近的一对
        rgb_latest = rgb_snap[-1]
        ir_best = min(
            ir_snap,
            key=lambda f: abs(f.timestamp - rgb_latest.timestamp),
        )
        dt = abs(rgb_latest.timestamp - ir_best.timestamp)
        if dt > max_dt:
            return rgb_latest.frame, None, dt
        return rgb_latest.frame, ir_best.frame, dt

    # ───────── 状态查询 ─────────
    def get_stats(self) -> dict:
        with self._lock:
            return {
                "rgb_buffer_size": len(self._rgb_buffer),
                "ir_buffer_size": len(self._ir_buffer),
                "rgb_frame_count": self.rgb_frame_count,
                "ir_frame_count": self.ir_frame_count,
                "rgb_failures": self.rgb_failures,
                "ir_failures": self.ir_failures,
                "running": self._rgb_thread is not None or self._ir_thread is not None,
            }


__all__ = ["TimestampedFrame", "SyncedCapture"]
