#!/usr/bin/env python3
"""
YOLOv8 TensorRT 检测器 — 运行在 Jetson 上。

从 Go2 摄像头 UDP 组播抓帧 → TensorRT FP16 推理 → WebSocket 发送检测结果到 VM comm_server。

用法:
  python3 yolo_detector.py --engine yolov8n.engine --comm-url ws://192.168.123.200:8001

依赖 (Jetson 预装): tensorrt, pycuda, opencv, numpy
额外安装: websockets
"""
import argparse
import asyncio
import json
import os
import sys
import threading
import time

import cv2
import numpy as np

try:
    import tensorrt as trt
except ImportError:
    print("ERROR: TensorRT not found. This script must run on Jetson.")
    sys.exit(1)

try:
    import pycuda.driver as cuda
    import pycuda.autoinit
except ImportError:
    print("ERROR: pycuda not found. Install: pip3 install pycuda")
    sys.exit(1)

try:
    import websockets
except ImportError:
    print("ERROR: websockets not found. pip3 install websockets")
    sys.exit(1)

COCO_CLASSES = {
    0: "person", 1: "bicycle", 2: "car", 3: "motorcycle",
    5: "bus", 7: "truck",
}

GST_PIPELINE = (
    "udpsrc address=230.1.1.1 port=1720 multicast-iface=eth0 ! "
    "application/x-rtp,media=video,encoding-name=H264,clock-rate=90000 ! "
    "rtpjitterbuffer ! rtph264depay ! h264parse ! avdec_h264 ! "
    "videoconvert ! appsink drop=true max-buffers=2 sync=false"
)

TRT_LOGGER = trt.Logger(trt.Logger.WARNING)


class HostDeviceMem:
    def __init__(self, host_mem, device_mem):
        self.host = host_mem
        self.device = device_mem


class TRTInference:
    def __init__(self, engine_path):
        trt.init_libnvinfer_plugins(TRT_LOGGER, "")
        with open(engine_path, "rb") as f:
            runtime = trt.Runtime(TRT_LOGGER)
            self.engine = runtime.deserialize_cuda_engine(f.read())
        self.context = self.engine.create_execution_context()

        self.inputs = []
        self.outputs = []
        self.bindings = []
        self.stream = cuda.Stream()

        for i in range(self.engine.num_bindings):
            shape = self.engine.get_binding_shape(i)
            dtype = trt.nptype(self.engine.get_binding_dtype(i))
            size = int(np.prod(shape))
            host = cuda.pagelocked_empty(size, dtype)
            device = cuda.mem_alloc(host.nbytes)
            self.bindings.append(int(device))
            if self.engine.binding_is_input(i):
                self.inputs.append(HostDeviceMem(host, device))
            else:
                self.outputs.append(HostDeviceMem(host, device))

        print(f"[TRT] Engine loaded: {engine_path}, inputs={len(self.inputs)}, outputs={len(self.outputs)}")

    def infer(self, img):
        blob = cv2.dnn.blobFromImage(img, 1.0 / 255.0, (640, 640), swapRB=False, crop=False)
        self.orig_shape = img.shape[:2]
        np.copyto(self.inputs[0].host, blob.ravel())
        cuda.memcpy_htod_async(self.inputs[0].device, self.inputs[0].host, self.stream)
        self.context.execute_async_v2(bindings=self.bindings, stream_handle=self.stream.handle)
        cuda.memcpy_dtoh_async(self.outputs[0].host, self.outputs[0].device, self.stream)
        self.stream.synchronize()
        return self.outputs[0].host


def _nms(boxes, scores, threshold=0.45):
    if len(boxes) == 0:
        return []
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = (x2 - x1) * (y2 - y1)
    order = scores.argsort()[::-1]
    keep = []
    while order.size > 0:
        i = order[0]
        keep.append(i)
        xx1 = np.maximum(x1[i], x1[order[1:]])
        yy1 = np.maximum(y1[i], y1[order[1:]])
        xx2 = np.minimum(x2[i], x2[order[1:]])
        yy2 = np.minimum(y2[i], y2[order[1:]])
        inter = np.maximum(0, xx2 - xx1) * np.maximum(0, yy2 - yy1)
        iou = inter / (areas[i] + areas[order[1:]] - inter + 1e-6)
        inds = np.where(iou <= threshold)[0]
        order = order[inds + 1]
    return keep


def postprocess(raw_output, conf_threshold=0.4, orig_shape=(720, 1280)):
    output = raw_output.reshape(-1, 8400).T
    class_scores = output[:, 4:]
    class_ids = np.argmax(class_scores, axis=1)
    max_scores = np.max(class_scores, axis=1)

    mask = max_scores > conf_threshold
    if not np.any(mask):
        return []

    boxes = output[mask, :4]
    scores = max_scores[mask]
    cids = class_ids[mask]

    boxes_xyxy = np.copy(boxes)
    boxes_xyxy[:, 0] = boxes[:, 0] - boxes[:, 2] / 2
    boxes_xyxy[:, 1] = boxes[:, 1] - boxes[:, 3] / 2
    boxes_xyxy[:, 2] = boxes[:, 0] + boxes[:, 2] / 2
    boxes_xyxy[:, 3] = boxes[:, 1] + boxes[:, 3] / 2

    orig_h, orig_w = orig_shape
    boxes_xyxy[:, [0, 2]] *= orig_w / 640.0
    boxes_xyxy[:, [1, 3]] *= orig_h / 640.0

    keep = _nms(boxes_xyxy, scores)
    results = []
    for i in keep:
        cid = int(cids[i])
        if cid not in COCO_CLASSES:
            continue
        xc = (boxes_xyxy[i, 0] + boxes_xyxy[i, 2]) / 2 / orig_w
        yc = (boxes_xyxy[i, 1] + boxes_xyxy[i, 3]) / 2 / orig_h
        w = (boxes_xyxy[i, 2] - boxes_xyxy[i, 0]) / orig_w
        h = (boxes_xyxy[i, 3] - boxes_xyxy[i, 1]) / orig_h
        results.append({
            "class_id": cid,
            "class_label": COCO_CLASSES[cid],
            "confidence": round(float(scores[i]), 3),
            "x_center": round(float(xc), 4),
            "y_center": round(float(yc), 4),
            "width": round(float(w), 4),
            "height": round(float(h), 4),
        })
    return results


class FrameGrabber:
    def __init__(self):
        self.cap = None
        self.frame = None
        self.lock = threading.Lock()
        self.running = False
        self._start_pipeline()

    def _start_pipeline(self):
        self.cap = cv2.VideoCapture(GST_PIPELINE, cv2.CAP_GSTREAMER)
        if not self.cap.isOpened():
            print("[GST] Pipeline failed, will retry...")
            self.cap = None
            return
        self.running = True
        threading.Thread(target=self._grab_loop, daemon=True).start()

    def _grab_loop(self):
        fail = 0
        while self.running:
            if self.cap is None or not self.cap.isOpened():
                time.sleep(1)
                self._start_pipeline()
                continue
            ret, frame = self.cap.read()
            if ret:
                fail = 0
                with self.lock:
                    self.frame = frame
            else:
                fail += 1
                if fail > 100:
                    self.cap.release()
                    self.cap = None
                time.sleep(0.01)

    def get_frame(self):
        with self.lock:
            return self.frame.copy() if self.frame is not None else None

    def stop(self):
        self.running = False
        if self.cap:
            self.cap.release()


async def ws_sender(comm_url, dog_id, target_fps, detector):
    grabber = FrameGrabber()
    for _ in range(30):
        frame = grabber.get_frame()
        if frame is not None:
            break
        await asyncio.sleep(1)
    if frame is None:
        print("[ERROR] No camera frame after 30s")
        return
    print(f"[CAM] First frame: {frame.shape}")
    count = 0

    while True:
        try:
            print(f"[WS] Connecting to {comm_url}...")
            async with websockets.connect(comm_url) as ws:
                await ws.send(json.dumps({"type": "register", "client_type": "dog", "client_id": dog_id + "-detector"}))
                resp = await ws.recv()
                print(f"[WS] Registered: {resp}")
                interval = 1.0 / target_fps

                while True:
                    frame = grabber.get_frame()
                    if frame is None:
                        await asyncio.sleep(0.1)
                        continue
                    t0 = time.time()
                    raw = detector.infer(frame)
                    detections = postprocess(raw, orig_shape=frame.shape[:2])
                    ms = (time.time() - t0) * 1000

                    await ws.send(json.dumps({
                        "type": "detection",
                        "dog_id": dog_id,
                        "data": {"inference_ms": round(ms, 1), "frame_timestamp": time.time(), "detections": detections},
                    }))
                    count += 1
                    if count % 30 == 0:
                        print(f"[DET] #{count}: {len(detections)} obj, {ms:.1f}ms")
                    elapsed = time.time() - t0
                    if elapsed < interval:
                        await asyncio.sleep(interval - elapsed)
        except (ConnectionRefusedError, websockets.ConnectionClosed, OSError) as e:
            print(f"[WS] Error: {e}, retry 3s...")
            await asyncio.sleep(3)


def main():
    parser = argparse.ArgumentParser(description="YOLOv8 TensorRT Detector on Jetson")
    parser.add_argument("--engine", default="yolov8n.engine", help="TensorRT engine file")
    parser.add_argument("--onnx", default=None, help="ONNX file (fallback if no engine)")
    parser.add_argument("--comm-url", default="ws://192.168.123.200:8001")
    parser.add_argument("--dog-id", default="go2-001")
    parser.add_argument("--fps", type=int, default=10)
    args = parser.parse_args()

    if not os.path.exists(args.engine):
        print(f"ERROR: {args.engine} not found")
        sys.exit(1)

    detector = TRTInference(args.engine)
    print(f"[START] dog_id={args.dog_id}, comm_url={args.comm_url}, fps={args.fps}")
    asyncio.run(ws_sender(args.comm_url, args.dog_id, args.fps, detector))


if __name__ == "__main__":
    main()
