#!/usr/bin/env python3
"""
Mock detection simulator — sends synthetic detection data to comm_server.
Useful for testing the detection pipeline without Jetson hardware.

Usage:
  python3 mock_detector.py --comm-url ws://127.0.0.1:8001 --dog-id go2-001
"""
import argparse
import asyncio
import json
import random
import time

try:
    import websockets
except ImportError:
    print("pip3 install websockets")
    exit(1)

COCO_CLASSES = {0: "person", 1: "bicycle", 2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}


def random_detection():
    cid = random.choice(list(COCO_CLASSES.keys()))
    return {
        "class_id": cid,
        "class_label": COCO_CLASSES[cid],
        "confidence": round(random.uniform(0.4, 0.95), 3),
        "x_center": round(random.uniform(0.1, 0.9), 4),
        "y_center": round(random.uniform(0.1, 0.9), 4),
        "width": round(random.uniform(0.05, 0.25), 4),
        "height": round(random.uniform(0.08, 0.35), 4),
    }


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--comm-url", default="ws://127.0.0.1:8001")
    parser.add_argument("--dog-id", default="go2-001")
    parser.add_argument("--fps", type=float, default=2)
    parser.add_argument("--max-objects", type=int, default=3)
    args = parser.parse_args()

    interval = 1.0 / args.fps
    count = 0

    while True:
        try:
            print(f"[MOCK] Connecting to {args.comm_url}...")
            async with websockets.connect(args.comm_url) as ws:
                await ws.send(json.dumps({
                    "type": "register",
                    "client_type": "dog",
                    "client_id": args.dog_id + "-detector",
                }))
                resp = await ws.recv()
                print(f"[MOCK] Registered: {resp}")

                while True:
                    n = random.randint(0, args.max_objects)
                    detections = [random_detection() for _ in range(n)]
                    msg = {
                        "type": "detection",
                        "dog_id": args.dog_id,
                        "data": {
                            "inference_ms": round(random.uniform(5, 35), 1),
                            "frame_timestamp": time.time(),
                            "detections": detections,
                        },
                    }
                    await ws.send(json.dumps(msg))
                    count += 1
                    if count % 20 == 0:
                        print(f"[MOCK] #{count}: {len(detections)} objects")
                    await asyncio.sleep(interval)
        except (ConnectionRefusedError, websockets.ConnectionClosed, OSError) as e:
            print(f"[MOCK] Error: {e}, retry 3s...")
            await asyncio.sleep(3)


if __name__ == "__main__":
    asyncio.run(main())
