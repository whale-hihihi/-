#!/usr/bin/env python3
"""
导出 YOLOv8n TensorRT FP16 引擎。

在 VM 上运行（需要 GPU）或在 Jetson 上运行：
  pip3 install ultralytics
  python3 export_engine.py

输出: yolov8n.engine
"""
import sys


def main():
    try:
        from ultralytics import YOLO
    except ImportError:
        print("ERROR: ultralytics not installed. Run: pip3 install ultralytics")
        print("  On Jetson without internet, export on a different machine.")
        sys.exit(1)

    model = YOLO("yolov8n.pt")
    model.export(format="engine", half=True, device=0, imgsz=640)
    print("Exported: yolov8n.engine")


if __name__ == "__main__":
    main()
