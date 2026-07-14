#!/usr/bin/env python3
"""
独立自测脚本 — 不依赖上游管道，用本地照片或摄像头验证人脸嵌入 + 身体比例。

用法:
  # 用照片目录测试（验证注册+识别）
  python standalone_test.py --test-dir ./data/test_photos/

  # 用摄像头实时测试
  python standalone_test.py --camera 0

  # 生成模拟数据测试 body ratio EMA
  python standalone_test.py --mock-body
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
from feature_writer import FeatureWriter


def test_face_from_photos(test_dir: str, extractor: FaceEmbeddingExtractor):
    """用照片目录测试人脸识别。"""
    print("\n=== Face Embedding Test (Photos) ===")

    for fname in sorted(os.listdir(test_dir)):
        fpath = os.path.join(test_dir, fname)
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue

        img = cv2.imread(fpath)
        if img is None:
            continue

        q_face, landmarks = extractor.assess_quality(img)
        if q_face < 0.3 or landmarks is None:
            print(f"  {fname}: Q_face={q_face:.2f} — SKIP (no face or too blurry)")
            continue

        t0 = time.time()
        aligned = extractor.align_face(img, landmarks)
        embedding = extractor.get_embedding(aligned)
        s_face, best_name = extractor.compute_similarity(embedding)
        dt = (time.time() - t0) * 1000

        print(f"  {fname}: Q_face={q_face:.2f} S_face={s_face:.3f} match={best_name} ({dt:.1f}ms)")


def test_body_ratio():
    """用模拟数据测试身体比例 EMA + 比对。"""
    print("\n=== Body Ratio Test (Mock) ===")

    # 创建一个临时白名单
    import tempfile, json, shutil
    tmpdir = tempfile.mkdtemp()
    try:
        db_path = os.path.join(tmpdir, "body_test.json")
        with open(db_path, "w") as f:
            json.dump({"person_A": 2.5, "person_B": 1.8, "person_C": 3.0}, f)

        extractor = BodyRatioExtractor(db_path, ema_alpha=0.1)

        # 模拟 person_A 的 bbox 序列 (height/width ≈ 2.5)
        print("  Simulating person_A (ratio ≈ 2.5):")
        track_id = "T-001"
        for i in range(20):
            # 加点噪声
            h = 250 + np.random.randint(-10, 10)
            w = 100 + np.random.randint(-5, 5)
            bbox = (0, 0, w, h)
            s_body = extractor.process(track_id, bbox)
            if i % 5 == 0:
                print(f"    Frame {i}: ratio={h/w:.2f} EMA→S_body={s_body:.3f}")

        # 模拟 person_B 的 bbox 序列 (height/width ≈ 1.8)
        print("  Simulating person_B (ratio ≈ 1.8):")
        extractor.reset_track(track_id)
        for i in range(20):
            h = 180 + np.random.randint(-10, 10)
            w = 100 + np.random.randint(-5, 5)
            bbox = (0, 0, w, h)
            s_body = extractor.process(track_id, bbox)
            if i % 5 == 0:
                print(f"    Frame {i}: ratio={h/w:.2f} EMA→S_body={s_body:.3f}")
    finally:
        # 临时目录用毕即删，避免遗留可写共享目录中的文件
        shutil.rmtree(tmpdir, ignore_errors=True)


def test_camera(camera_id: int, extractor: FaceEmbeddingExtractor,
                body_extractor: BodyRatioExtractor, writer: FeatureWriter):
    """用摄像头实时测试。"""
    print(f"\n=== Real-time Test (Camera {camera_id}) ===")
    cap = cv2.VideoCapture(camera_id)
    if not cap.isOpened():
        print("ERROR: cannot open camera")
        return

    # 用 MediaPipe 做简易人脸检测（替代上游管道）
    import mediapipe as mp
    face_det = mp.solutions.face_detection.FaceDetection(
        model_selection=0, min_detection_confidence=0.3,
    )

    track_id = "T-CAM-001"
    frame_count = 0
    fps_timer = time.time()
    fps = 0.0

    print("Press 'q' to quit...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        h, w = frame.shape[:2]

        # 简易人脸检测
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = face_det.process(rgb)

        s_face = 0.0
        q_face = 0.0
        s_body = 0.0

        if results.detections:
            det = results.detections[0]
            bbox_rc = det.location.data.relative_bounding_box
            x1 = int(bbox_rc.xmin * w)
            y1 = int(bbox_rc.ymin * h)
            bw = int(bbox_rc.width * w)
            bh = int(bbox_rc.height * h)
            x2 = min(w, x1 + bw)
            y2 = min(h, y1 + bh)

            # face_crop = 上半部分（与上游管道一致）
            face_crop = frame[y1:y2, x1:x2]

            t0 = time.time()
            s_face, q_face = extractor.process(track_id, face_crop)
            dt_face = (time.time() - t0) * 1000

            # body ratio 用整个画面的人体框
            # 这里简化为用画面宽高比
            bbox = (0, 0, w, h)
            s_body = body_extractor.process(track_id, bbox)

            # 绘制
            cv2.rectangle(frame, (x1, y1), (x2, y2), (0, 255, 0), 2)
            cv2.putText(frame, f"Q={q_face:.2f} S={s_face:.2f} B={s_body:.2f}",
                        (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
        else:
            dt_face = 0.0

        # 写黑板
        writer.write_feature(track_id, "face", s_face, {"Q_face": q_face})
        writer.write_feature(track_id, "body", s_body, None)

        # FPS
        now = time.time()
        if now - fps_timer >= 1.0:
            fps = frame_count / (now - fps_timer)
            frame_count = 0
            fps_timer = now

        cv2.putText(frame, f"FPS: {fps:.1f} face: {dt_face:.1f}ms",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)

        cv2.imshow("Face+Body Test", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def test_similarity_matrix(extractor: FaceEmbeddingExtractor, test_dir: str):
    """对照片目录中所有人做交叉相似度矩阵。"""
    print("\n=== Cross-Similarity Matrix ===")
    images = {}
    for fname in sorted(os.listdir(test_dir)):
        fpath = os.path.join(test_dir, fname)
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        img = cv2.imread(fpath)
        if img is None:
            continue
        q_face, landmarks = extractor.assess_quality(img)
        if q_face < 0.3 or landmarks is None:
            continue
        aligned = extractor.align_face(img, landmarks)
        emb = extractor.get_embedding(aligned)
        images[fname] = emb

    names = list(images.keys())
    if not names:
        print("No valid images found")
        return

    # 打印表头
    short = [n[:12] for n in names]
    print(f"{'':>14}", end="")
    for s in short:
        print(f"{s:>14}", end="")
    print()

    for i, n1 in enumerate(names):
        print(f"{short[i]:>14}", end="")
        for j, n2 in enumerate(names):
            sim = FaceEmbeddingExtractor.cosine_similarity(images[n1], images[n2])
            print(f"{sim:>14.3f}", end="")
        print()


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(base_dir, "models", "w600k_r50.onnx")
    default_face_db = os.path.join(base_dir, "data", "face_whitelist.json")
    default_body_db = os.path.join(base_dir, "data", "body_whitelist.json")

    parser = argparse.ArgumentParser(description="独立自测脚本")
    parser.add_argument("--model", default=default_model, help="ArcFace ONNX 模型路径")
    parser.add_argument("--face-db", default=default_face_db)
    parser.add_argument("--body-db", default=default_body_db)
    parser.add_argument("--test-dir", help="测试照片目录")
    parser.add_argument("--camera", type=int, help="摄像头 ID")
    parser.add_argument("--mock-body", action="store_true", help="模拟测试 body ratio")
    parser.add_argument("--matrix", action="store_true", help="交叉相似度矩阵")
    args = parser.parse_args()

    # 检查模型文件
    if not args.mock_body and not os.path.exists(args.model):
        print(f"ERROR: model not found at {args.model}")
        print("Download ArcFace ONNX model from:")
        print("  https://github.com/deepinsight/insightface/releases")
        print("  Place at: dogside/face_body_features/models/w600k_r50.onnx")
        return

    if args.mock_body:
        test_body_ratio()
        return

    # 初始化模块
    extractor = FaceEmbeddingExtractor(
        model_path=args.model,
        whitelist_path=args.face_db,
        use_gpu=False,
    )
    body_extractor = BodyRatioExtractor(whitelist_path=args.body_db)
    writer = FeatureWriter()

    if args.test_dir:
        test_face_from_photos(args.test_dir, extractor)
        if args.matrix:
            test_similarity_matrix(extractor, args.test_dir)
    elif args.camera is not None:
        test_camera(args.camera, extractor, body_extractor, writer)
    else:
        parser.error("--test-dir, --camera, or --mock-body is required")


if __name__ == "__main__":
    main()
