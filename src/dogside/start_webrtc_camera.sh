#!/bin/bash
# 启动 WebRTC 版摄像头流服务
# 用法: ./start_webrtc_camera.sh --ip 192.168.123.161 [--port 8080] [--fps 15]
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
export PYTHONPATH="$HOME/.local/lib/python3.10/site-packages:${PYTHONPATH}"
exec python3 "$SCRIPT_DIR/webrtc_streamer.py" "$@"
