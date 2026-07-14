#!/usr/bin/env python3
"""
WebRTC Camera Streamer — 通过 WebRTC 连接 GO2 获取视频，转换为 MJPEG HTTP 服务

替代 camera_streamer.py（UDP 组播方案），使用 WebRTC 协议获取 GO2 的 H.264 视频流。
WebRTC 具有丢包恢复、自适应码率等优势，画面质量远优于 UDP 组播方式。

用法:
  python3 webrtc_streamer.py --ip 192.168.123.161 [--port 8080] [--quality 75] [--fps 15]
"""
import argparse
import asyncio
import os
import sys
import threading
import time
from unittest.mock import MagicMock

# Ensure user-site packages are importable
_user_site = os.path.expanduser('~/.local/lib/python3.10/site-packages')
if _user_site not in sys.path:
    sys.path.insert(0, _user_site)

# Mock audio dependencies — we only need video, not audio
# PortAudio/sounddevice may not be installed on headless systems
try:
    import sounddevice
except (ImportError, OSError):
    sys.modules['sounddevice'] = MagicMock()
try:
    import pyaudio
except ImportError:
    sys.modules['pyaudio'] = MagicMock()

import cv2
import numpy as np

try:
    from aiohttp import web
except ImportError:
    print("ERROR: aiohttp not installed. Run: pip3 install aiohttp")
    sys.exit(1)

try:
    from unitree_webrtc_connect.webrtc_driver import (
        UnitreeWebRTCConnection,
        WebRTCConnectionMethod,
    )
except ImportError:
    print("ERROR: unitree_webrtc_connect not installed.")
    print("       Run: pip install unitree_webrtc_connect")
    print("       System deps: sudo apt install portaudio19-dev")
    sys.exit(1)

# ── Global frame buffer state (same as camera_streamer.py) ──────────

latest_frame = None
frame_lock = threading.Lock()
frame_count = 0
fps_counter = 0
last_fps_time = time.time()
current_fps = 0.0
video_width = 0
video_height = 0
webrtc_connected = False


# ── WebRTC Video Receiver ───────────────────────────────────────────

class WebRTCVideoReceiver:
    """通过 WebRTC 连接 GO2 并接收视频帧。"""

    def __init__(self, ip: str):
        self.ip = ip
        self.loop = None
        self._thread = None
        self._conn = None
        self._stop_event = threading.Event()

    def start(self) -> bool:
        self.loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._run_loop, daemon=True)
        self._thread.start()
        print(f'[WebRTC] Connecting to GO2 at {self.ip} ...')
        time.sleep(3)
        return True

    def _run_loop(self):
        asyncio.set_event_loop(self.loop)
        try:
            self.loop.run_until_complete(self._connect_and_run())
        except Exception as e:
            print(f'[WebRTC] Fatal error in event loop: {e}')

    async def _connect_and_run(self):
        global webrtc_connected

        while not self._stop_event.is_set():
            try:
                self._conn = UnitreeWebRTCConnection(
                    WebRTCConnectionMethod.LocalSTA, ip=self.ip
                )
                await self._conn.connect()

                self._conn.video.add_track_callback(self._on_video_track)
                self._conn.video.switchVideoChannel(True)

                webrtc_connected = True
                print(f'[WebRTC] Connected to GO2 at {self.ip}, video channel active')

                # Keep the event loop alive — track callback runs inside it
                while not self._stop_event.is_set():
                    await asyncio.sleep(1)
                    # Connection health check
                    if self._conn and hasattr(self._conn, '_pc'):
                        state = self._conn._pc.connectionState
                        if state in ('failed', 'closed'):
                            print(f'[WebRTC] Connection state: {state}, reconnecting...')
                            break

            except Exception as e:
                webrtc_connected = False
                print(f'[WebRTC] Error: {e}')
                print(f'[WebRTC] Retrying in 3s...')
                await asyncio.sleep(3)

    async def _on_video_track(self, track):
        global latest_frame, frame_count, video_width, video_height

        try:
            while not self._stop_event.is_set():
                frame = await track.recv()
                img = frame.to_ndarray(format="bgr24")
                h, w = img.shape[:2]
                with frame_lock:
                    latest_frame = img
                    frame_count += 1
                    video_width = w
                    video_height = h
        except Exception as e:
            print(f'[WebRTC] Video track ended: {e}')

    def stop(self):
        self._stop_event.set()
        if self._conn and self.loop:
            asyncio.run_coroutine_threadsafe(self._disconnect(), self.loop)
        if self._thread:
            self._thread.join(timeout=5)

    async def _disconnect(self):
        try:
            if self._conn:
                self._conn.video.switchVideoChannel(False)
        except Exception:
            pass


# ── HTTP Handlers (same interface as camera_streamer.py) ────────────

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
        'source': 'webrtc',
        'connected': webrtc_connected,
        'robot_ip': request.app.get('robot_ip', 'unknown'),
    })


# ── Main ────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description='Go2 Camera MJPEG Streamer (WebRTC) — 替代 camera_streamer.py 的 WebRTC 版本'
    )
    parser.add_argument('--ip', required=True,
                        help='GO2 机器人 IP 地址（例: 192.168.123.161）')
    parser.add_argument('--port', type=int, default=8080,
                        help='MJPEG HTTP 服务端口 (default: 8080)')
    parser.add_argument('--quality', type=int, default=75,
                        help='JPEG 编码质量 1-100 (default: 75)')
    parser.add_argument('--fps', type=int, default=15,
                        help='MJPEG 输出帧率 (default: 15)')
    args = parser.parse_args()

    # Start WebRTC receiver
    receiver = WebRTCVideoReceiver(ip=args.ip)
    if not receiver.start():
        print('Failed to start WebRTC receiver')
        sys.exit(1)

    # Create aiohttp app (same interface as camera_streamer.py)
    app = web.Application()
    app['quality'] = args.quality
    app['fps'] = args.fps
    app['robot_ip'] = args.ip
    app.router.add_get('/stream', stream_handler)
    app.router.add_get('/snapshot', snapshot_handler)
    app.router.add_get('/status', status_handler)

    print(f'[Camera] MJPEG server on http://0.0.0.0:{args.port}/stream')
    print(f'[Camera] Source: WebRTC ({args.ip}), Quality: {args.quality}, FPS: {args.fps}')

    try:
        web.run_app(app, host='0.0.0.0', port=args.port, print=None)
    except KeyboardInterrupt:
        print('\n[Camera] Shutting down...')
        receiver.stop()


if __name__ == '__main__':
    main()
