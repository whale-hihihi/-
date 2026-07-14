"""
视频采集模块
"""
import cv2
import numpy as np
from typing import Optional, Callable

from .utils.data_structures import PipelineConfig


class VideoCapture:
    def __init__(self, config: Optional[PipelineConfig] = None):
        """
        初始化视频采集器

        Args:
            config: 流水线配置
        """
        self.config = config if config is not None else PipelineConfig()
        self.cap: Optional[cv2.VideoCapture] = None
        self.is_opened = False

    def open_camera(self, camera_id: int = 0):
        """
        打开摄像头

        Args:
            camera_id: 摄像头ID
        """
        self.cap = cv2.VideoCapture(camera_id)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open camera {camera_id}")

        # 设置摄像头参数
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.config.camera_width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.config.camera_height)
        self.cap.set(cv2.CAP_PROP_FPS, self.config.camera_fps)

        self.is_opened = True
        print(f"Camera opened: {self.config.camera_width}x{self.config.camera_height} "
              f"@ {self.config.camera_fps} FPS")

    def open_video(self, video_path: str):
        """
        打开视频文件

        Args:
            video_path: 视频文件路径
        """
        self.cap = cv2.VideoCapture(video_path)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open video file: {video_path}")

        self.is_opened = True
        fps = self.cap.get(cv2.CAP_PROP_FPS)
        width = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        print(f"Video opened: {video_path}")
        print(f"Resolution: {width}x{height}, FPS: {fps}")

    def open_gstreamer(self, gstreamer_pipeline: str):
        """
        打开GStreamer管道

        Args:
            gstreamer_pipeline: GStreamer管道字符串
        """
        self.cap = cv2.VideoCapture(gstreamer_pipeline, cv2.CAP_GSTREAMER)

        if not self.cap.isOpened():
            raise RuntimeError(f"Failed to open GStreamer pipeline: {gstreamer_pipeline}")

        self.is_opened = True
        print("GStreamer pipeline opened successfully")

    def read_frame(self) -> Optional[np.ndarray]:
        """
        读取一帧图像

        Returns:
            图像帧，如果读取失败返回None
        """
        if not self.is_opened or self.cap is None:
            return None

        ret, frame = self.cap.read()
        return frame if ret else None

    def get_frame_info(self) -> dict:
        """
        获取视频帧信息

        Returns:
            视频信息字典
        """
        if not self.is_opened or self.cap is None:
            return {}

        return {
            'width': int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            'height': int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            'fps': self.cap.get(cv2.CAP_PROP_FPS),
            'frame_count': int(self.cap.get(cv2.CAP_PROP_FRAME_COUNT)),
            'fourcc': int(self.cap.get(cv2.CAP_PROP_FOURCC))
        }

    def release(self):
        """释放资源"""
        if self.cap is not None:
            self.cap.release()
            self.cap = None
        self.is_opened = False

    def __del__(self):
        """析构函数"""
        self.release()


class VideoSaver:
    def __init__(self, output_path: str, fps: float = 30.0, frame_size: tuple = (1280, 720)):
        """
        初始化视频保存器

        Args:
            output_path: 输出视频路径
            fps: 帧率
            frame_size: 帧尺寸 (width, height)
        """
        self.output_path = output_path
        self.fps = fps
        self.frame_size = frame_size
        self.writer: Optional[cv2.VideoWriter] = None
        self.is_opened = False

    def open(self):
        """打开视频写入器"""
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')
        self.writer = cv2.VideoWriter(
            self.output_path, fourcc, self.fps, self.frame_size
        )

        if not self.writer.isOpened():
            raise RuntimeError(f"Failed to open video writer: {self.output_path}")

        self.is_opened = True
        print(f"Video writer opened: {self.output_path}")

    def write_frame(self, frame: np.ndarray):
        """
        写入一帧图像

        Args:
            frame: 图像帧
        """
        if not self.is_opened or self.writer is None:
            return

        # 调整帧大小
        if frame.shape[:2] != self.frame_size[::-1]:
            frame = cv2.resize(frame, self.frame_size)

        self.writer.write(frame)

    def release(self):
        """释放资源"""
        if self.writer is not None:
            self.writer.release()
            self.writer = None
        self.is_opened = False

    def __del__(self):
        """析构函数"""
        self.release()


def process_realtime(
    pipeline,
    video_source: Optional[str] = None,
    camera_id: int = 0,
    display: bool = True,
    save_video: bool = False,
    output_path: str = "output.mp4",
    verbose: bool = True,
    callback: Optional[Callable] = None
):
    """
    实时处理视频流

    Args:
        pipeline: RGBPipeline实例
        video_source: 视频文件路径，如果为None则使用摄像头
        camera_id: 摄像头ID
        display: 是否显示处理结果
        save_video: 是否保存视频
        output_path: 输出视频路径
        verbose: 是否打印详细信息
        callback: 回调函数，接收处理结果
    """
    capture = VideoCapture(pipeline.config)

    # 打开视频源
    if video_source is not None:
        capture.open_video(video_source)
    else:
        capture.open_camera(camera_id)

    # 视频保存器
    saver = None
    if save_video:
        frame_info = capture.get_frame_info()
        saver = VideoSaver(
            output_path,
            fps=frame_info.get('fps', 30.0),
            frame_size=(frame_info.get('width', 1280), frame_info.get('height', 720))
        )
        saver.open()

    frame_count = 0

    try:
        while True:
            frame = capture.read_frame()
            if frame is None:
                break

            # 处理帧
            targets = pipeline.process_frame(frame)

            # 可视化
            vis_frame = pipeline.visualize_results(frame, targets)

            # 显示
            if display:
                cv2.imshow("RGB Pipeline", vis_frame)
                if cv2.waitKey(1) & 0xFF == ord('q'):
                    break

            # 保存
            if save_video and saver is not None:
                saver.write_frame(vis_frame)

            # 回调
            if callback is not None:
                callback(frame_count, frame, targets)

            # 打印信息
            if verbose and frame_count % 30 == 0:
                stats = pipeline.get_stats()
                print(f"Frame {frame_count}: {len(targets)} targets, "
                      f"FPS: {stats['fps']:.1f}, "
                      f"Latency: {stats['avg_inference_time']*1000:.1f}ms")

            frame_count += 1

    except KeyboardInterrupt:
        print("\nProcessing interrupted by user")

    finally:
        capture.release()
        if saver is not None:
            saver.release()
        if display:
            cv2.destroyAllWindows()

        print(f"\nProcessing completed:")
        print(f"  - Total frames: {frame_count}")
        print(f"  - Average FPS: {pipeline.get_stats()['fps']:.1f}")


# 默认的GStreamer管道配置
DEFAULT_GSTREAMER_PIPELINES = {
    # USB摄像头
    'usb_camera': "v4l2src device=/dev/video0 ! "
                  "video/x-raw, width=1280, height=720, framerate=30/1 ! "
                  "videoconvert ! video/x-raw, format=BGR ! "
                  "appsink",

    # 网络摄像头
    'rtsp_camera': "rtspsrc location=rtsp://user:pass@ip:port/stream ! "
                   "rtph264depay ! h264parse ! avdec_h264 ! "
                   "videoconvert ! video/x-raw, format=BGR ! "
                   "appsink",

    # Go2机器人相机
    'go2_camera': "v4l2src device=/dev/video0 ! "
                  "video/x-raw, width=1280, height=720, framerate=30/1 ! "
                  "videoconvert ! video/x-raw, format=BGR ! "
                  "appsink"
}


def get_gstreamer_pipeline(camera_type: str = 'usb_camera',
                          device: str = '/dev/video0') -> str:
    """
    获取GStreamer管道字符串

    Args:
        camera_type: 摄像头类型
        device: 设备路径

    Returns:
        GStreamer管道字符串
    """
    if camera_type in DEFAULT_GSTREAMER_PIPELINES:
        pipeline = DEFAULT_GSTREAMER_PIPELINES[camera_type]
        if camera_type == 'usb_camera':
            pipeline = pipeline.replace('/dev/video0', device)
        return pipeline
    else:
        return DEFAULT_GSTREAMER_PIPELINES['usb_camera']