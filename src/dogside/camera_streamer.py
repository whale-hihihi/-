#!/usr/bin/env python3
"""
Camera Streamer — 接收 Go2 UDP 组播 H.264 视频，转换为 MJPEG HTTP 服务

Go2 在 230.1.1.1:1720 发送 RTP H.264 组播流（含 SPS/PPS）。
本程序用 GStreamer 接收+解码，再通过 aiohttp 提供 MJPEG HTTP 流。

用法:
  python3 camera_streamer.py [--port 8080] [--quality 75] [--fps 15]
"""
import argparse
import asyncio
import os
import sys
import threading
import time

# Ensure user-site packages are importable
_user_site = os.path.expanduser('~/.local/lib/python3.10/site-packages')
if _user_site not in sys.path:
    sys.path.insert(0, _user_site)

import cv2
import numpy as np

try:
    from aiohttp import web
except ImportError:
    print("ERROR: aiohttp not installed. Run: pip3 install aiohttp")
    sys.exit(1)

try:
    import gi
    gi.require_version('Gst', '1.0')
    from gi.repository import Gst, GLib
    Gst.init(None)
except ImportError:
    print("ERROR: PyGObject not installed. Run: sudo apt install python3-gi gstreamer1.0-tools")
    sys.exit(1)

# Global state
latest_frame = None
frame_lock = threading.Lock()
frame_count = 0
fps_counter = 0
last_fps_time = time.time()
current_fps = 0.0
video_width = 0
video_height = 0


class GstVideoReceiver:
    """用 GStreamer 接收 Go2 UDP 组播视频流并提取解码帧。"""

    def __init__(self, interface='ens33'):
        self.pipeline = None
        self.loop = None
        self._thread = None
        self.interface = interface
        self._build_pipeline()

    def _build_pipeline(self):
        pipeline_str = (
            f'udpsrc address=230.1.1.1 port=1720 multicast-iface={self.interface} '
            f'buffer-size=8388608 '
            f'! application/x-rtp,media=video,encoding-name=H264,clock-rate=90000 '
            f'! rtpjitterbuffer latency=100 max-dropout-time=5000 max-misorder-time=100 '
            f'! rtph264depay '
            f'! h264parse config-interval=-1 '
            f'! avdec_h264 discard-corrupted-frames=true '
            f'! videoconvert '
            f'! video/x-raw,format=BGR '
            f'! queue max-size-buffers=5 '
            f'! appsink name=sink emit-signals=true max-buffers=3 drop=true'
        )

        self.pipeline = Gst.parse_launch(pipeline_str)
        appsink = self.pipeline.get_by_name('sink')
        appsink.connect('new-sample', self._on_new_sample)

        bus = self.pipeline.get_bus()
        bus.add_signal_watch()
        bus.connect('message::error', self._on_error)
        bus.connect('message::warning', self._on_warning)
        bus.connect('message::eos', self._on_eos)

    def _on_new_sample(self, appsink):
        global latest_frame, frame_count, video_width, video_height

        sample = appsink.emit('pull-sample')
        if not sample:
            return Gst.FlowReturn.OK

        buf = sample.get_buffer()
        if buf.get_flags() & Gst.BufferFlags.CORRUPTED:
            return Gst.FlowReturn.OK

        success, info = buf.map(Gst.MapFlags.READ)
        if not success:
            return Gst.FlowReturn.OK

        caps = sample.get_caps()
        struct = caps.get_structure(0)
        w = struct.get_int('width')[1]
        h = struct.get_int('height')[1]

        data = bytes(info.data)
        buf.unmap(info)

        if len(data) == w * h * 3:
            frame = np.frombuffer(data, dtype=np.uint8).reshape((h, w, 3)).copy()
            # 丢弃损坏帧：全黑/全白/全绿（H264 解码失败的典型表现）
            mean_val = frame.mean()
            if mean_val < 5 or mean_val > 250:
                return Gst.FlowReturn.OK
            with frame_lock:
                latest_frame = frame
                frame_count += 1
                video_width = w
                video_height = h

        return Gst.FlowReturn.OK

    def _on_error(self, bus, msg):
        err, dbg = msg.parse_error()
        print(f'[GStreamer ERROR] {err.message}')
        if dbg:
            print(f'  Debug: {dbg}')
        # Auto-restart pipeline after error
        threading.Thread(target=self._restart, daemon=True).start()

    def _on_warning(self, bus, msg):
        warn, dbg = msg.parse_warning()
        print(f'[GStreamer WARN] {warn.message}')

    def _on_eos(self, bus, msg):
        print('[GStreamer] EOS received, restarting...')
        self._restart()

    def _restart(self):
        """Stop and recreate the pipeline, then restart."""
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
            time.sleep(1)
        self._build_pipeline()
        self.pipeline.set_state(Gst.State.PLAYING)
        print('[GStreamer] Pipeline restarted')

    def start(self):
        """Start GStreamer pipeline in background thread with GLib main loop."""
        ret = self.pipeline.set_state(Gst.State.PLAYING)
        if ret == Gst.StateChangeReturn.FAILURE:
            print('[GStreamer] Failed to start pipeline')
            return False

        self.loop = GLib.MainLoop()
        self._thread = threading.Thread(target=self.loop.run, daemon=True)
        self._thread.start()
        print('[GStreamer] Pipeline started — receiving Go2 video on 230.1.1.1:1720')
        return True

    def stop(self):
        if self.loop:
            self.loop.quit()
        if self.pipeline:
            self.pipeline.set_state(Gst.State.NULL)
        if self._thread:
            self._thread.join(timeout=3)


async def stream_handler(request):
    """MJPEG stream endpoint."""
    global current_fps, fps_counter, last_fps_time

    boundary = 'frame'
    response = web.StreamResponse(
        status=200,
        reason='OK',
        headers={
            'Content-Type': f'multipart/x-mixed-replace; boundary={boundary}',
            'Cache-Control': 'no-cache',
            'Access-Control-Allow-Origin': '*',
        },
    )
    await response.prepare(request)

    quality = request.app['quality']
    target_fps = request.app['fps']
    interval = 1.0 / target_fps
    last_sent = 0

    try:
        while True:
            now = time.time()
            if now - last_sent < interval:
                await asyncio.sleep(0.01)
                continue

            with frame_lock:
                frame = latest_frame.copy() if latest_frame is not None else None

            if frame is None:
                await asyncio.sleep(0.1)
                continue

            _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
            jpeg_bytes = jpeg.tobytes()

            part = (
                f'--{boundary}\r\n'
                f'Content-Type: image/jpeg\r\n'
                f'Content-Length: {len(jpeg_bytes)}\r\n\r\n'
            ).encode()

            await response.write(part + jpeg_bytes + b'\r\n')
            last_sent = now

            fps_counter += 1
            if now - last_fps_time >= 1.0:
                current_fps = fps_counter / (now - last_fps_time)
                fps_counter = 0
                last_fps_time = now

    except (ConnectionResetError, asyncio.CancelledError):
        pass
    return response


async def snapshot_handler(request):
    """Single JPEG snapshot endpoint."""
    with frame_lock:
        frame = latest_frame.copy() if latest_frame is not None else None

    if frame is None:
        return web.Response(status=503, text='No frame available')

    quality = request.app['quality']
    _, jpeg = cv2.imencode('.jpg', frame, [cv2.IMWRITE_JPEG_QUALITY, quality])
    return web.Response(
        body=jpeg.tobytes(),
        content_type='image/jpeg',
        headers={'Access-Control-Allow-Origin': '*'},
    )


async def status_handler(request):
    """Status endpoint."""
    return web.json_response({
        'fps': round(current_fps, 1),
        'frame_count': frame_count,
        'has_frame': latest_frame is not None,
        'resolution': f'{video_width}x{video_height}',
    })


def main():
    parser = argparse.ArgumentParser(description='Go2 Camera MJPEG Streamer (UDP Multicast)')
    parser.add_argument('--port', type=int, default=8080)
    parser.add_argument('--quality', type=int, default=75)
    parser.add_argument('--fps', type=int, default=15)
    parser.add_argument('--interface', default='ens33', help='Network interface for multicast')
    args = parser.parse_args()

    # 增大 Linux UDP 接收缓冲区（默认 212KB 太小，运动时 H264 码率飙升会溢出丢包）
    try:
        with open('/proc/sys/net/core/rmem_max', 'r') as f:
            cur = int(f.read().strip())
        if cur < 8388608:
            os.system('sysctl -w net.core.rmem_max=8388608 net.core.rmem_default=8388608 2>/dev/null')
            print(f'[System] UDP recv buffer: {cur//1024}KB → 8192KB')
    except PermissionError:
        print('[WARN] 需要 sudo 权限增大 UDP 缓冲区，当前使用系统默认值')
        print('       手动执行: sudo sysctl -w net.core.rmem_max=8388608 net.core.rmem_default=8388608')

    # Start GStreamer receiver
    receiver = GstVideoReceiver(interface=args.interface)
    if not receiver.start():
        print('Failed to start video receiver')
        sys.exit(1)

    # Create aiohttp app
    app = web.Application()
    app['quality'] = args.quality
    app['fps'] = args.fps
    app.router.add_get('/stream', stream_handler)
    app.router.add_get('/snapshot', snapshot_handler)
    app.router.add_get('/status', status_handler)

    print(f'[Camera] MJPEG server on http://0.0.0.0:{args.port}/stream')
    print(f'[Camera] Quality: {args.quality}, Target FPS: {args.fps}')

    try:
        web.run_app(app, host='0.0.0.0', port=args.port, print=None)
    except KeyboardInterrupt:
        print('\n[Camera] Shutting down...')
        receiver.stop()


if __name__ == '__main__':
    main()
