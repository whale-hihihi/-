#!/usr/bin/env python3
"""
可视化测试：在图片上标注人脸框、关键点、质量分数、相似度，生成 HTML 报告。

用法:
  python3 visual_test.py                    # 测试注册照片
  python3 visual_test.py --test-dir PATH    # 测试指定目录的照片
  python3 visual_test.py --camera           # 摄像头实时识别
"""
import argparse
import base64
import os
import sys
import time
import webbrowser

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from face_embedding import FaceEmbeddingExtractor, SCRFDDetector
from body_ratio import BodyRatioExtractor

MODEL_PATH = os.path.join(os.path.dirname(__file__), "models", "w600k_r50.onnx")
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")


def draw_faces(img, faces, ext: FaceEmbeddingExtractor):
    """在图片上绘制检测结果：人脸框、关键点、身份、分数。"""
    annotated = img.copy()
    h, w = annotated.shape[:2]

    for bbox, kps, det_score in faces:
        x1, y1, x2, y2 = [int(v) for v in bbox]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2), min(h, y2)

        face_crop = img[y1:y2, x1:x2]
        if face_crop.size == 0:
            continue

        # 用上游检测的关键点（相对于整张图），转换为相对于 crop 的坐标
        crop_kps = None
        if kps is not None:
            crop_kps = kps.copy()
            crop_kps[:, 0] -= x1
            crop_kps[:, 1] -= y1

        # 评估 + 识别（传入预检测关键点，避免重复检测）
        s_face, q_face = ext.process("vis", face_crop, pre_detected_kps=crop_kps)
        best_name = "N/A"
        if s_face > 0:
            _, best_name = ext.compute_similarity(
                ext.get_embedding(ext.align_face(face_crop, None))
            ) if False else (0, "N/A")
            # 用 process 内部的结果
            if s_face > 0:
                emb_aligned = ext.align_face(face_crop,
                    [(float(crop_kps[i][0]), float(crop_kps[i][1])) for i in range(5)]
                    if crop_kps is not None else None)
                emb = ext.get_embedding(emb_aligned)
                s_face, best_name = ext.compute_similarity(emb)

        # 颜色
        if best_name != "N/A" and s_face > 0.75:
            color = (0, 220, 80)       # 绿: 授权人员
            label_color = "#22c55e"
        elif best_name != "N/A" and s_face > 0.6:
            color = (0, 200, 220)      # 黄: 不确定
            label_color = "#eab308"
        else:
            color = (60, 60, 220)      # 红: 陌生人
            label_color = "#ef4444"

        # 画框
        cv2.rectangle(annotated, (x1, y1), (x2, y2), color, 2)

        # 画关键点
        if kps is not None:
            labels_kp = ["L-eye", "R-eye", "Nose", "L-mouth", "R-mouth"]
            colors_kp = [(255, 200, 0), (255, 200, 0), (0, 200, 255), (200, 100, 255), (200, 100, 255)]
            for j in range(min(5, len(kps))):
                px, py = int(kps[j][0]), int(kps[j][1])
                cv2.circle(annotated, (px, py), 3, colors_kp[j], -1)

        # 信息条
        info_bg_h = 52
        overlay = annotated[y1 - info_bg_h:y1, x1:x2].copy()
        cv2.rectangle(annotated, (x1, y1 - info_bg_h), (x2, y1), color, -1)
        alpha = 0.75
        cv2.addWeighted(overlay, 1 - alpha, annotated[y1 - info_bg_h:y1, x1:x2], alpha, 0,
                        annotated[y1 - info_bg_h:y1, x1:x2])

        # 文字
        cv2.putText(annotated, f"{best_name}", (x1 + 4, y1 - 34),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2)
        cv2.putText(annotated, f"S_face={s_face:.2f} Q={q_face:.2f}", (x1 + 4, y1 - 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1)

    return annotated


def img_to_base64(img):
    _, buf = cv2.imencode('.jpg', img, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf).decode()


def generate_report(results: list[dict], output_path: str):
    """生成 HTML 可视化报告。"""
    rows = ""
    for r in results:
        img_b64 = img_to_base64(r["annotated"])
        rows += f"""
        <div class="card">
            <img src="data:image/jpeg;base64,{img_b64}" />
            <div class="info">
                <div class="filename">{r['filename']}</div>
                <div class="scores">
                    <span class="label">人脸数:</span> {r['num_faces']}
                    <span class="label">检测:</span> {r['faces_detail']}
                </div>
            </div>
        </div>"""

    html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>人脸识别测试报告</title>
<style>
* {{ margin: 0; padding: 0; box-sizing: border-box; }}
body {{ background: #0a0e17; color: #e2e8f0; font-family: 'Menlo', monospace; padding: 24px; }}
h1 {{ color: #38bdf8; font-size: 20px; margin-bottom: 8px; letter-spacing: 2px; }}
p.sub {{ color: #64748b; font-size: 12px; margin-bottom: 24px; }}
.grid {{ display: grid; grid-template-columns: repeat(auto-fill, minmax(420px, 1fr)); gap: 16px; }}
.card {{ background: #111827; border: 1px solid #1e293b; border-radius: 8px; overflow: hidden; }}
.card img {{ width: 100%; display: block; }}
.info {{ padding: 12px 16px; }}
.filename {{ color: #94a3b8; font-size: 12px; margin-bottom: 6px; }}
.scores {{ font-size: 13px; line-height: 1.8; }}
.label {{ color: #64748b; }}
.tag {{ display: inline-block; padding: 2px 8px; border-radius: 4px; font-size: 11px; margin: 2px; }}
.tag-green {{ background: #166534; color: #4ade80; }}
.tag-yellow {{ background: #713f12; color: #facc15; }}
.tag-red {{ background: #7f1d1d; color: #f87171; }}
.summary {{ background: #111827; border: 1px solid #1e293b; border-radius: 8px; padding: 16px; margin-bottom: 24px; }}
.summary h2 {{ color: #38bdf8; font-size: 14px; margin-bottom: 12px; }}
table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
th {{ text-align: left; color: #64748b; padding: 6px 12px; border-bottom: 1px solid #1e293b; }}
td {{ padding: 6px 12px; border-bottom: 1px solid #1e293b; }}
</style></head><body>
<h1>FACE RECOGNITION TEST REPORT</h1>
<p class="sub">Generated: {time.strftime('%Y-%m-%d %H:%M:%S')} | Model: ArcFace w600k_r50 | Detector: SCRFD det_10g</p>
<div class="grid">{rows}</div>
</body></html>"""

    with open(output_path, "w") as f:
        f.write(html)
    print(f"\n报告已生成: {output_path}")


def run_image_test(test_dir: str):
    """对指定目录的图片做可视化测试。"""
    ext = FaceEmbeddingExtractor(MODEL_PATH, os.path.join(DATA_DIR, "face_whitelist.json"), use_gpu=False)
    det = SCRFDDetector(os.path.join(os.path.dirname(MODEL_PATH), "det_10g.onnx"))

    whitelist_names = [n for n, _ in ext.gallery]
    print(f"白名单人员: {whitelist_names}")

    # 收集所有图片
    images = []
    for root, dirs, files in os.walk(test_dir):
        for f in sorted(files):
            if f.lower().endswith(('.jpg', '.jpeg', '.png', '.bmp')):
                images.append(os.path.join(root, f))

    if not images:
        print(f"ERROR: {test_dir} 中没有找到图片")
        return

    print(f"找到 {len(images)} 张图片，开始检测...\n")

    results = []
    total_faces = 0
    correct = 0
    for img_path in images:
        img = cv2.imread(img_path)
        if img is None:
            continue

        faces = det.detect(img, conf_thresh=0.3)
        annotated = draw_faces(img, faces, ext)

        # 详情
        face_details = []
        for bbox, kps, score in faces:
            x1, y1, x2, y2 = [int(v) for v in bbox]
            face_crop = img[y1:y2, x1:x2]
            if face_crop.size == 0:
                continue
            q, lm = ext.assess_quality(face_crop)
            if q >= 0.4 and lm is not None:
                aligned = ext.align_face(face_crop, lm)
                emb = ext.get_embedding(aligned)
                s, name = ext.compute_similarity(emb)
                tag = "green" if s > 0.75 else "yellow" if s > 0.6 else "red"
                face_details.append(f'<span class="tag tag-{tag}">{name} S={s:.2f} Q={q:.2f}</span>')
                total_faces += 1
                # 检查是否正确（根据文件路径中的文件夹名判断）
                parent_dir = os.path.basename(os.path.dirname(img_path))
                if parent_dir in whitelist_names:
                    if name == parent_dir and s > 0.6:
                        correct += 1
            else:
                face_details.append(f'<span class="tag tag-red">Q={q:.2f} 跳过</span>')

        results.append({
            "annotated": annotated,
            "filename": os.path.relpath(img_path, test_dir),
            "num_faces": len(faces),
            "faces_detail": " ".join(face_details),
        })

        status = "✓" if faces else "✗"
        print(f"  {status} {os.path.relpath(img_path, test_dir)}: {len(faces)} 张人脸")

    # 生成报告
    report_path = os.path.join(DATA_DIR, "test_report.html")
    generate_report(results, report_path)

    if total_faces > 0:
        print(f"\n统计: 共 {len(images)} 张图, 检测到 {total_faces} 张人脸")

    # 自动打开浏览器
    abs_path = os.path.abspath(report_path)
    webbrowser.open(f"file://{abs_path}")
    print(f"浏览器已打开: file://{abs_path}")


def run_camera_test():
    """摄像头实时识别。"""
    ext = FaceEmbeddingExtractor(MODEL_PATH, os.path.join(DATA_DIR, "face_whitelist.json"), use_gpu=False)
    det = SCRFDDetector(os.path.join(os.path.dirname(MODEL_PATH), "det_10g.onnx"))

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: 无法打开摄像头")
        return

    print("实时识别中... 按 q 退出, s 截图保存")
    frame_count = 0
    fps_time = time.time()
    fps = 0.0
    snapshots = []

    while True:
        ret, frame = cap.read()
        if not ret:
            break
        frame_count += 1

        faces = det.detect(frame, conf_thresh=0.4)
        annotated = draw_faces(frame, faces, ext)

        # FPS
        now = time.time()
        if now - fps_time >= 1.0:
            fps = frame_count / (now - fps_time)
            frame_count = 0
            fps_time = now

        # 状态栏
        cv2.putText(annotated, f"FPS: {fps:.1f} | Faces: {len(faces)} | Q=quit S=snapshot",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 180, 255), 2)

        # 白名单人员列表
        y = 60
        cv2.putText(annotated, "Whitelist:", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (100, 200, 255), 1)
        for i, (name, _) in enumerate(ext.gallery):
            cv2.putText(annotated, f"  {name}", (10, y + 20 + i * 18),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, (150, 255, 150), 1)

        cv2.imshow("Face Recognition - Press Q to quit", annotated)
        key = cv2.waitKey(1) & 0xFF

        if key == ord('q'):
            break
        elif key == ord('s'):
            snap_path = os.path.join(DATA_DIR, f"snapshot_{int(time.time())}.jpg")
            cv2.imwrite(snap_path, annotated)
            snapshots.append(snap_path)
            print(f"截图保存: {snap_path}")

    cap.release()
    cv2.destroyAllWindows()

    # 如果有截图，生成报告
    if snapshots:
        results = []
        for sp in snapshots:
            img = cv2.imread(sp)
            if img is not None:
                results.append({
                    "annotated": img,
                    "filename": os.path.basename(sp),
                    "num_faces": "?",
                    "faces_detail": "实时截图",
                })
        report_path = os.path.join(DATA_DIR, "camera_report.html")
        generate_report(results, report_path)
        webbrowser.open(f"file://{os.path.abspath(report_path)}")


def main():
    parser = argparse.ArgumentParser(description="人脸识别可视化测试")
    parser.add_argument("--test-dir", default=None, help="测试图片目录")
    parser.add_argument("--camera", action="store_true", help="摄像头实时测试")
    args = parser.parse_args()

    if args.camera:
        run_camera_test()
    else:
        test_dir = args.test_dir
        if test_dir is None:
            test_dir = os.path.join(DATA_DIR, "photos")
        if not os.path.exists(test_dir):
            print(f"ERROR: {test_dir} 不存在")
            print("请先放照片到 data/photos/某人名/ 目录，或指定 --test-dir")
            return
        run_image_test(test_dir)


if __name__ == "__main__":
    main()
