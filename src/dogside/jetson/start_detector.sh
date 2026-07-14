#!/bin/bash
# Jetson YOLOv8 检测器启动脚本
# 在 Jetson 上运行: bash start_detector.sh

cd "$(dirname "$0")"

ENGINE="${1:-yolov8n.engine}"
COMM_URL="${2:-ws://192.168.123.200:8001}"
DOG_ID="${3:-go2-001}"
FPS="${4:-10}"

if [ ! -f "$ENGINE" ]; then
    echo "ERROR: $ENGINE not found"
    echo "Run export_engine.py first on a machine with ultralytics installed"
    exit 1
fi

echo "Starting YOLOv8 detector..."
echo "  Engine: $ENGINE"
echo "  Server: $COMM_URL"
echo "  Dog ID: $DOG_ID"
echo "  FPS:    $FPS"

python3 yolo_detector.py --engine "$ENGINE" --comm-url "$COMM_URL" --dog-id "$DOG_ID" --fps "$FPS"
