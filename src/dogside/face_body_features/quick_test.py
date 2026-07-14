#!/usr/bin/env python3
"""
一键采集+注册+测试工具

用法:
  # 第一步：采集照片（打开摄像头，按空格拍照，q退出）
  python3 quick_test.py --capture --name 张三

  # 第二步：注册到白名单
  python3 quick_test.py --register --name 张三

  # 第三步：实时识别测试
  python3 quick_test.py --live

  # 或者全部自动：用LFW在线数据测试（不需要摄像头）
  python3 quick_test.py --auto
"""
import argparse
import os
import sys
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from face_embedding import FaceEmbeddingExtractor
from body_ratio import BodyRatioExtractor
from whitelist_db import WhitelistDB


PHOTOS_DIR = os.path.join(os.path.dirname(__file__), "photos")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "w600k_r50.onnx")


def capture_photos(name: str):
    """打开摄像头采集人脸照片。"""
    save_dir = os.path.join(PHOTOS_DIR, name)
    os.makedirs(save_dir, exist_ok=True)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: 无法打开摄像头")
        print("如果没有摄像头，可以手动把 jpg/png 照片放到以下目录:")
        print(f"  {save_dir}/")
        return

    print(f"\n=== 采集 '{name}' 的人脸照片 ===")
    print("操作: 按空格拍照 | q 退出")
    print("建议: 正面1张、左侧脸1张、右侧脸1张、戴口罩1张、不同距离2-3张")

    count = 0
    existing = [f for f in os.listdir(save_dir) if f.endswith('.jpg')]
    start_idx = len(existing)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # 显示提示
        display = frame.copy()
        cv2.putText(display, f"SPACE=capture({count} saved) Q=quit",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Capture", display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):
            fname = os.path.join(save_dir, f"{start_idx + count:03d}.jpg")
            cv2.imwrite(fname, frame)
            count += 1
            print(f"  Saved: {fname}")
        elif key == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\n共采集 {count} 张照片，保存在 {save_dir}/")
    if count > 0:
        print(f"下一步: python3 quick_test.py --register --name {name}")


def register_person(name: str):
    """注册到白名单。"""
    photos_dir = os.path.join(PHOTOS_DIR, name)
    if not os.path.exists(photos_dir):
        print(f"ERROR: 照片目录不存在 {photos_dir}")
        print(f"请先采集: python3 quick_test.py --capture --name {name}")
        return

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: 模型不存在 {MODEL_PATH}")
        return

    ext = FaceEmbeddingExtractor(MODEL_PATH, os.path.join(DATA_DIR, "face_whitelist.json"), use_gpu=False)

    embeddings = []
    for fname in sorted(os.listdir(photos_dir)):
        fpath = os.path.join(photos_dir, fname)
        if not fname.lower().endswith(('.jpg', '.jpeg', '.png')):
            continue

        img = cv2.imread(fpath)
        if img is None:
            continue

        q_face, landmarks = ext.assess_quality(img)
        if q_face < 0.3 or landmarks is None:
            print(f"  SKIP {fname}: Q_face={q_face:.2f}")
            continue

        aligned = ext.align_face(img, landmarks)
        emb = ext.get_embedding(aligned)
        embeddings.append(emb)

        # body ratio
        h, w = img.shape[:2]
        ratio = h / max(1, w)

        print(f"  OK {fname}: Q_face={q_face:.2f}")

    if not embeddings:
        print(f"ERROR: 没有从照片中检测到有效人脸")
        return

    # 保存白名单
    db = WhitelistDB(
        os.path.join(DATA_DIR, "face_whitelist.json"),
        os.path.join(DATA_DIR, "body_whitelist.json"),
    )
    db.load()
    db.register_face(name, embeddings)
    ratios = [h / max(1, w) for img_path in
              [os.path.join(photos_dir, f) for f in os.listdir(photos_dir)
               if f.lower().endswith(('.jpg', '.png'))]
              for h, w in [cv2.imread(img_path).shape[:2]]
              if cv2.imread(img_path) is not None]
    if ratios:
        db.register_body(name, ratios)
    db.save()

    print(f"\n注册成功: '{name}' ({len(embeddings)} 张人脸)")
    print("下一步: python3 quick_test.py --live")


def live_test():
    """实时识别测试。"""
    face_db = os.path.join(DATA_DIR, "face_whitelist.json")
    body_db = os.path.join(DATA_DIR, "body_whitelist.json")

    if not os.path.exists(MODEL_PATH):
        print(f"ERROR: 模型不存在 {MODEL_PATH}")
        return

    ext = FaceEmbeddingExtractor(MODEL_PATH, face_db, use_gpu=False)
    body = BodyRatioExtractor(body_db)

    db = WhitelistDB(face_db, body_db)
    db.load()
    names = db.list_names()
    print(f"\n白名单人员: {names if names else '空'}")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: 无法打开摄像头")
        return

    # 用 SCRFD 做人脸检测
    from face_embedding import SCRFDDetector
    det = SCRFDDetector(os.path.join(os.path.dirname(MODEL_PATH), "det_10g.onnx"))

    print("\n实时识别中... 按 q 退出")
    frame_count = 0
    fps_time = time.time()
    fps = 0.0

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        h, w = frame.shape[:2]
        faces = det.detect(frame, conf_thresh=0.4)

        for bbox, kps, score in faces:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            x1, y1 = max(0, x1), max(0, y1)
            x2, y2 = min(w, x2), min(h, y2)

            face_crop = frame[y1:y2, x1:x2]

            t0 = time.time()
            s_face, q_face = ext.process("live", face_crop)
            dt = (time.time() - t0) * 1000

            # body ratio
            bbox_int = (x1, y1, x2, y2)
            s_body = body.process("live", bbox_int)

            # 匹配身份
            _, best_name = ext.compute_similarity(
                ext.get_embedding(ext.align_face(face_crop, ext.assess_quality(face_crop)[1]))
                if q_face > 0.4 and ext.assess_quality(face_crop)[1] is not None
                else np.zeros(ext.embedding_dim)
            )

            # 绘制
            color = (0, 255, 0) if s_face > 0.7 else (0, 255, 255) if s_face > 0.5 else (0, 0, 255)
            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            label = f"{best_name} S_f={s_face:.2f} Q={q_face:.2f} S_b={s_body:.2f}"
            cv2.putText(frame, label, (x1, y1 - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1)

        # FPS
        now = time.time()
        if now - fps_time >= 1.0:
            fps = frame_count / (now - fps_time)
            frame_count = 0
            fps_time = now

        cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 200, 255), 2)
        cv2.imshow("Live Recognition", frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break

    cap.release()
    cv2.destroyAllWindows()


def auto_test():
    """用在线数据自动测试（下载几张名人头像）。"""
    print("\n=== 自动下载测试图片 ===")

    test_dir = os.path.join(PHOTOS_DIR, "_auto_test")
    os.makedirs(test_dir, exist_ok=True)

    # 用 OpenCV 内置的 Haar cascade 检测 + 手动测试
    # 先检查有没有摄像头
    cap = cv2.VideoCapture(0)
    has_cam = cap.isOpened()
    if has_cam:
        cap.release()

    if has_cam:
        print("检测到摄像头，用摄像头做实时测试更直观")
        print("运行: python3 quick_test.py --live")
    else:
        print("没有摄像头。请手动放入测试照片到 photos/_auto_test/ 目录")
        print("然后用: python3 standalone_test.py --test-dir photos/_auto_test/ --matrix")


def main():
    parser = argparse.ArgumentParser(description="一键采集+注册+测试")
    parser.add_argument("--capture", action="store_true", help="采集人脸照片")
    parser.add_argument("--register", action="store_true", help="注册到白名单")
    parser.add_argument("--live", action="store_true", help="实时识别测试")
    parser.add_argument("--auto", action="store_true", help="自动测试")
    parser.add_argument("--name", default="test_user", help="人员姓名")
    args = parser.parse_args()

    if args.capture:
        capture_photos(args.name)
    elif args.register:
        register_person(args.name)
    elif args.live:
        live_test()
    elif args.auto:
        auto_test()
    else:
        parser.print_help()
        print("\n推荐流程:")
        print("  1. python3 quick_test.py --capture --name 你的名字")
        print("  2. python3 quick_test.py --register --name 你的名字")
        print("  3. python3 quick_test.py --live")


if __name__ == "__main__":
    main()
