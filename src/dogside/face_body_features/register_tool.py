#!/usr/bin/env python3
"""
白名单注册工具：采集开发者人脸照片 + 身体比例 → 存入白名单 JSON。

用法:
  # 从照片目录注册
  python register_tool.py --name 张三 --photos-dir ./data/photos/张三/

  # 从视频注册（自动抽帧提取人脸）
  python register_tool.py --name 张三 --video ./data/registration/张三.mp4 --frames 30

  # 列出已注册人员
  python register_tool.py --list
"""
import argparse
import os
import sys

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))

from face_embedding import FaceEmbeddingExtractor
from whitelist_db import WhitelistDB


def register_from_photos(name: str, photos_dir: str, extractor: FaceEmbeddingExtractor, db: WhitelistDB):
    embeddings = []
    ratios = []

    for fname in sorted(os.listdir(photos_dir)):
        fpath = os.path.join(photos_dir, fname)
        if not fname.lower().endswith((".jpg", ".jpeg", ".png", ".bmp")):
            continue

        img = cv2.imread(fpath)
        if img is None:
            print(f"  SKIP: cannot read {fname}")
            continue

        h, w = img.shape[:2]
        # face_crop = 整张图（假设是头像照片）
        q_face, landmarks = extractor.assess_quality(img)
        if q_face < 0.3:
            print(f"  SKIP: {fname} Q_face={q_face:.2f} too low")
            continue

        aligned = extractor.align_face(img, landmarks)
        emb = extractor.get_embedding(aligned)
        embeddings.append(emb)

        # 身体比例 — 照片模式下用整张图的宽高比作为近似
        ratio = h / max(1, w)
        ratios.append(ratio)
        print(f"  OK: {fname} Q_face={q_face:.2f}")

    if not embeddings:
        print(f"ERROR: no valid face found for {name}")
        return

    db.register_face(name, embeddings)
    if ratios:
        db.register_body(name, ratios)
    db.save()
    print(f"Registered '{name}': {len(embeddings)} faces, body_ratio={np.mean(ratios):.2f}")


def register_from_video(name: str, video_path: str, max_frames: int,
                        extractor: FaceEmbeddingExtractor, db: WhitelistDB):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        print(f"ERROR: cannot open {video_path}")
        return

    embeddings = []
    ratios = []
    frame_idx = 0

    while len(embeddings) < max_frames:
        ret, frame = cap.read()
        if not ret:
            break
        frame_idx += 1
        # 每5帧取一帧
        if frame_idx % 5 != 0:
            continue

        h, w = frame.shape[:2]
        # face_crop = 上半部 30%（与上游管道一致）
        face_crop_h = int(h * 0.3)
        face_crop = frame[:face_crop_h, :]

        q_face, landmarks = extractor.assess_quality(face_crop)
        if q_face < 0.4 or landmarks is None:
            continue

        aligned = extractor.align_face(face_crop, landmarks)
        emb = extractor.get_embedding(aligned)
        embeddings.append(emb)

        # body ratio — 整帧的 bbox 宽高比
        ratio = h / max(1, w)
        ratios.append(ratio)
        print(f"  Frame {frame_idx}: Q_face={q_face:.2f}")

    cap.release()

    if not embeddings:
        print(f"ERROR: no valid face found in {video_path}")
        return

    db.register_face(name, embeddings)
    if ratios:
        db.register_body(name, ratios)
    db.save()
    print(f"Registered '{name}': {len(embeddings)} faces, body_ratio={np.mean(ratios):.2f}")


def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    default_model = os.path.join(base_dir, "models", "w600k_r50.onnx")
    default_face_db = os.path.join(base_dir, "data", "face_whitelist.json")
    default_body_db = os.path.join(base_dir, "data", "body_whitelist.json")

    parser = argparse.ArgumentParser(description="白名单注册工具")
    parser.add_argument("--name", help="注册人员姓名")
    parser.add_argument("--photos-dir", help="照片目录路径")
    parser.add_argument("--video", help="视频文件路径")
    parser.add_argument("--frames", type=int, default=30, help="从视频中提取的最大帧数")
    parser.add_argument("--model", default=default_model, help="ArcFace ONNX 模型路径")
    parser.add_argument("--face-db", default=default_face_db, help="人脸白名单 JSON 路径")
    parser.add_argument("--body-db", default=default_body_db, help="身体比例白名单 JSON 路径")
    parser.add_argument("--list", action="store_true", help="列出已注册人员")
    args = parser.parse_args()

    db = WhitelistDB(args.face_db, args.body_db)
    db.load()

    if args.list:
        names = db.list_names()
        if not names:
            print("白名单为空")
        for n in names:
            face_count = len(db.face_db.get(n, []))
            body_ratio = db.body_db.get(n, "N/A")
            print(f"  {n}: faces={face_count}, body_ratio={body_ratio}")
        return

    if not args.name:
        parser.error("--name is required for registration")

    if not os.path.exists(args.model):
        print(f"ERROR: model not found at {args.model}")
        print("Download from: https://github.com/deepinsight/insightface/releases")
        return

    extractor = FaceEmbeddingExtractor(
        model_path=args.model,
        whitelist_path=args.face_db,
        use_gpu=False,
    )

    if args.photos_dir:
        register_from_photos(args.name, args.photos_dir, extractor, db)
    elif args.video:
        register_from_video(args.name, args.video, args.frames, extractor, db)
    else:
        parser.error("--photos-dir or --video is required")


if __name__ == "__main__":
    main()
