"""
人脸嵌入提取器：FQA质量评估 → ArcFace嵌入 → 余弦相似度 → S_face

使用 insightface 的 SCRFD 检测器(det_10g.onnx)做人脸检测+5点关键点，
ArcFace(w600k_r50.onnx)做嵌入提取，OpenCV做模糊度评估。
"""
import json
import os

import cv2
import numpy as np

try:
    import onnxruntime as ort
except ImportError:
    ort = None

try:
    import importlib
    _scrfd_mod = importlib.import_module('insightface.model_zoo.scrfd')
    _InsightSCRFD = _scrfd_mod.SCRFD
except Exception:
    _InsightSCRFD = None


# ArcFace 标准对齐模板 (112x112, 5点)
_ARCFACE_DST = np.array([
    [38.2946, 51.6963],
    [73.5318, 51.5014],
    [56.0252, 71.7366],
    [41.5493, 92.3655],
    [70.7299, 92.2041],
], dtype=np.float32)


class SCRFDDetector:
    """人脸检测器，使用 insightface 的 SCRFD。"""

    def __init__(self, model_path: str):
        if _InsightSCRFD is not None:
            self._det = _InsightSCRFD(model_path)
            self._det.prepare(ctx_id=-1)  # CPU
            self._det.input_size = (640, 640)  # 默认输入尺寸
        else:
            raise ImportError("insightface not installed: pip install insightface")

    def detect(self, img: np.ndarray, conf_thresh: float = 0.5):
        """返回 [(bbox_xyxy, kps_5x2, score), ...]"""
        bboxes, kpss = self._det.detect(img)
        results = []
        if bboxes is not None and len(bboxes) > 0:
            for i in range(len(bboxes)):
                bbox = bboxes[i]
                kps = kpss[i] if kpss is not None else None
                score = float(bbox[4])
                if score < conf_thresh:
                    continue
                xyxy = [float(bbox[0]), float(bbox[1]), float(bbox[2]), float(bbox[3])]
                results.append((xyxy, kps, score))
        results.sort(key=lambda f: f[2], reverse=True)
        return results[:10]


class FaceEmbeddingExtractor:
    def __init__(self, model_path: str, whitelist_path: str,
                 det_model_path: str | None = None, use_gpu: bool = True):
        if ort is None:
            raise ImportError("onnxruntime not installed: pip install onnxruntime")

        # SCRFD 人脸检测器
        if det_model_path is None:
            det_model_path = os.path.join(os.path.dirname(model_path), "det_10g.onnx")
        self.detector = SCRFDDetector(det_model_path)

        # ArcFace ONNX session
        providers = (
            [("CUDAExecutionProvider", {"device_id": 0}), "CPUExecutionProvider"]
            if use_gpu
            else ["CPUExecutionProvider"]
        )
        self.session = ort.InferenceSession(model_path, providers=providers)
        input_shape = self.session.get_inputs()[0].shape  # [1, 3, 112, 112]
        self.input_size = (input_shape[2], input_shape[3])
        self.embedding_dim = self.session.get_outputs()[0].shape[-1]

        # Whitelist gallery: [(name, mean_embedding), ...]
        self.gallery: list[tuple[str, np.ndarray]] = []
        self._load_whitelist(whitelist_path)

    def _load_whitelist(self, path: str):
        if not os.path.exists(path):
            return
        with open(path, "r") as f:
            data = json.load(f)
        for name, emb in data.items():
            arr = np.array(emb, dtype=np.float32)
            if arr.ndim == 2:
                mean_emb = arr.mean(axis=0)
                norm = np.linalg.norm(mean_emb)
                if norm > 0:
                    mean_emb /= norm
                self.gallery.append((name, mean_emb))
            else:
                self.gallery.append((name, arr))

    # ── Face Quality Assessment ──

    def assess_quality(self, face_crop: np.ndarray) -> tuple[float, list | None]:
        """返回 (Q_face, landmarks_5_or_None)。Q_face < 0.4 时建议跳过 ArcFace。"""
        if face_crop is None or face_crop.size == 0:
            return 0.0, None

        h, w = face_crop.shape[:2]
        if h < 20 or w < 20:
            return 0.0, None

        # 1) 模糊度 — 拉普拉斯方差
        gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
        lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
        if lap_var > 100:
            blur_score = 1.0
        elif lap_var < 30:
            blur_score = 0.0
        else:
            blur_score = (lap_var - 30) / 70.0

        # 2) 用 SCRFD 检测人脸 + 获取5点关键点
        faces = self.detector.detect(face_crop, conf_thresh=0.2)
        if not faces:
            return 0.3 * blur_score, None

        _, kps, det_score = faces[0]
        if kps is None:
            return 0.3 * blur_score, None

        landmarks_5 = [(float(kps[i][0]), float(kps[i][1])) for i in range(5)]

        # 偏航角估计
        left_eye = np.array(landmarks_5[0])
        right_eye = np.array(landmarks_5[1])
        nose = np.array(landmarks_5[2])
        eye_center = (left_eye + right_eye) / 2
        eye_dist = np.linalg.norm(right_eye - left_eye)
        if eye_dist < 1:
            return 0.3 * blur_score, landmarks_5

        yaw_offset = abs(nose[0] - eye_center[0]) / eye_dist
        if yaw_offset < 0.15:
            pose_score = 1.0
        elif yaw_offset > 0.5:
            pose_score = 0.0
        else:
            pose_score = 1.0 - (yaw_offset - 0.15) / 0.35

        det_q = min(1.0, det_score)
        q_face = 0.3 * blur_score + 0.5 * pose_score + 0.2 * det_q
        return q_face, landmarks_5

    # ── Occlusion Detection (Task 3.5) ──

    def detect_occlusion(
        self,
        face_crop: np.ndarray,
        landmarks_5: list[tuple[float, float]],
    ) -> dict:
        """基于 SCRFD 5 点关键点检测面罩/口罩遮挡。

        SCRFD 5 点：0=左眼, 1=右眼, 2=鼻尖, 3=左嘴角, 4=右嘴角。

        检测逻辑：
        - 口罩：嘴部关键点位于下半脸 + 下半脸 Laplacian 梯度异常低
          （口罩表面平滑，纹理弱）
        - 全面罩：鼻尖偏离眼中心过远 + 上下半脸梯度均异常低
          （面部被完全遮盖，关键点定位失效）

        Returns:
            {"occlusion_type": "none"|"mask"|"full_cover",
             "occlusion_level": float∈[0,1],
             "mask_confidence": float,
             "cover_confidence": float}
        """
        result = {
            "occlusion_type": "none",
            "occlusion_level": 0.0,
            "mask_confidence": 0.0,
            "cover_confidence": 0.0,
        }

        if len(landmarks_5) < 5:
            result["occlusion_type"] = "full_cover"
            result["occlusion_level"] = 1.0
            return result

        left_eye = np.array(landmarks_5[0])
        right_eye = np.array(landmarks_5[1])
        nose = np.array(landmarks_5[2])
        left_mouth = np.array(landmarks_5[3])
        right_mouth = np.array(landmarks_5[4])

        eye_dist = float(np.linalg.norm(right_eye - left_eye))
        if eye_dist < 1.0:
            return result

        h, w = face_crop.shape[:2]

        # ── 1) 口罩检测：下半脸梯度异常 ──
        nose_y_int = int(round(nose[1]))
        if 0 < nose_y_int < h:
            lower_face = face_crop[nose_y_int:, :]
            if lower_face.size > 0:
                lower_gray = (cv2.cvtColor(lower_face, cv2.COLOR_BGR2GRAY)
                              if lower_face.ndim == 3 else lower_face)
                lower_grad = float(cv2.Laplacian(lower_gray, cv2.CV_64F).var())

                from src.data.interfaces.config import OCCLUSION_MASK_GRADIENT_THRESHOLD
                grad_thresh = OCCLUSION_MASK_GRADIENT_THRESHOLD
                if lower_grad < grad_thresh:
                    mask_conf = 1.0 - (lower_grad / max(grad_thresh, 1.0))
                    result["mask_confidence"] = max(0.0, min(1.0, mask_conf))

                    from src.data.interfaces.config import OCCLUSION_MASK_CONFIDENCE_THRESHOLD
                    if result["mask_confidence"] > OCCLUSION_MASK_CONFIDENCE_THRESHOLD:
                        result["occlusion_type"] = "mask"
                        result["occlusion_level"] = result["mask_confidence"]
                        return result

        # ── 2) 全面罩检测：鼻尖异常 + 上半脸梯度异常 ──
        nose_to_eye_center = float(np.linalg.norm(nose - (left_eye + right_eye) / 2.0))
        rel_nose_offset = nose_to_eye_center / eye_dist

        if rel_nose_offset < 0.05:
            upper_face = face_crop[:h // 2, :]
            if upper_face.size > 0:
                upper_gray = (cv2.cvtColor(upper_face, cv2.COLOR_BGR2GRAY)
                              if upper_face.ndim == 3 else upper_face)
                upper_grad = float(cv2.Laplacian(upper_gray, cv2.CV_64F).var())

                from src.data.interfaces.config import OCCLUSION_COVER_GRADIENT_THRESHOLD
                if upper_grad < OCCLUSION_COVER_GRADIENT_THRESHOLD:
                    cover_conf = 1.0 - (upper_grad / max(OCCLUSION_COVER_GRADIENT_THRESHOLD, 1.0))
                    result["cover_confidence"] = max(0.0, min(1.0, cover_conf))
                    result["occlusion_type"] = "full_cover"
                    result["occlusion_level"] = result["cover_confidence"]

        return result

    def assess_quality_with_occlusion(
        self, face_crop: np.ndarray
    ) -> tuple[float, list | None, dict]:
        """assess_quality + occlusion detection → (Q_face, landmarks, occlusion)。

        Returns:
            Q_face: 人脸质量分数 [0,1]
            landmarks_5: 5 点关键点列表 or None
            occlusion: {"occlusion_type": str, "occlusion_level": float, ...}
        """
        q_face, landmarks_5 = self.assess_quality(face_crop)
        if landmarks_5 is not None:
            occlusion = self.detect_occlusion(face_crop, landmarks_5)
        else:
            occlusion = {
                "occlusion_type": "full_cover",
                "occlusion_level": 1.0,
                "mask_confidence": 0.0,
                "cover_confidence": 0.0,
            }
        return q_face, landmarks_5, occlusion

    # ── Face Alignment ──

    def align_face(self, face_crop: np.ndarray, landmarks_5: list) -> np.ndarray:
        """用 5 点做 Affine 对齐到 self.input_size (默认 112x112)。"""
        src = np.array(landmarks_5, dtype=np.float32)
        dst = _ARCFACE_DST.copy()
        if self.input_size != (112, 112):
            scale_x = self.input_size[1] / 112.0
            scale_y = self.input_size[0] / 112.0
            dst[:, 0] *= scale_x
            dst[:, 1] *= scale_y

        tform = cv2.estimateAffinePartial2D(src, dst)[0]
        aligned = cv2.warpAffine(
            face_crop, tform, (self.input_size[1], self.input_size[0]),
            borderValue=0.0,
        )
        return aligned

    # ── ArcFace Embedding ──

    def get_embedding(self, aligned_face: np.ndarray) -> np.ndarray:
        """112x112 BGR → ONNX → embedding → L2归一化。"""
        blob = cv2.dnn.blobFromImage(
            aligned_face, 1.0 / 127.5, self.input_size, (127.5, 127.5, 127.5), swapRB=True,
        )
        input_name = self.session.get_inputs()[0].name
        output = self.session.run(None, {input_name: blob})[0]
        embedding = output.flatten().astype(np.float32)
        norm = np.linalg.norm(embedding)
        if norm > 0:
            embedding /= norm
        return embedding

    # ── Similarity ──

    @staticmethod
    def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
        return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))

    def compute_similarity(self, embedding: np.ndarray) -> tuple[float, str]:
        """返回 (S_face, best_match_name)。"""
        if not self.gallery:
            return 0.0, "UNKNOWN"

        best_score = -1.0
        best_name = "UNKNOWN"
        for name, ref_emb in self.gallery:
            sim = self.cosine_similarity(embedding, ref_emb)
            if sim > best_score:
                best_score = sim
                best_name = name

        s_face = max(0.0, min(1.0, (best_score + 1.0) / 2.0))
        return s_face, best_name

    # ── Main Pipeline ──

    def process(self, track_id: str, face_crop: np.ndarray,
                pre_detected_kps: np.ndarray | None = None) -> tuple[float, float]:
        """完整流程 → (S_face, Q_face)。

        pre_detected_kps: 上游检测器给的 5 点关键点 (5,2)，如果提供则跳过重复检测。
        """
        if pre_detected_kps is not None:
            landmarks_5 = [(float(pre_detected_kps[i][0]), float(pre_detected_kps[i][1]))
                           for i in range(5)]
            # 简易质量评估（只用模糊度）
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_score = min(1.0, max(0.0, (lap_var - 30) / 70.0))
            q_face = max(0.4, blur_score)  # 有上游关键点，最低 0.4
        else:
            q_face, landmarks_5 = self.assess_quality(face_crop)

        if q_face < 0.4 or landmarks_5 is None:
            return 0.0, q_face

        aligned = self.align_face(face_crop, landmarks_5)
        embedding = self.get_embedding(aligned)
        s_face, _ = self.compute_similarity(embedding)
        return s_face, q_face

    def process_with_occlusion(
        self, track_id: str, face_crop: np.ndarray,
        pre_detected_kps: np.ndarray | None = None,
    ) -> tuple[float, float, dict, np.ndarray | None]:
        """完整流程 + 遮挡检测 → (S_face, Q_face, occlusion_dict, embedding)。

        比 process() 多返回遮挡信息和原始特征向量，
        供 FaceProcessor 写入 Blackboard meta 和 WhitelistMatcher 检索使用。

        Returns:
            S_face: 人脸相似度分数 [0,1]
            Q_face: 人脸质量分数 [0,1]
            occlusion: 遮挡信息 dict
            embedding: ArcFace 嵌入向量 (512,) 或 None
        """
        occlusion = {
            "occlusion_type": "none", "occlusion_level": 0.0,
            "mask_confidence": 0.0, "cover_confidence": 0.0,
        }
        embedding = None

        if face_crop is None or face_crop.size == 0:
            return 0.0, 0.0, occlusion, None

        if pre_detected_kps is not None:
            landmarks_5 = [(float(pre_detected_kps[i][0]), float(pre_detected_kps[i][1]))
                           for i in range(5)]
            gray = cv2.cvtColor(face_crop, cv2.COLOR_BGR2GRAY)
            lap_var = cv2.Laplacian(gray, cv2.CV_64F).var()
            blur_score = min(1.0, max(0.0, (lap_var - 30) / 70.0))
            q_face = max(0.4, blur_score)
            occlusion = self.detect_occlusion(face_crop, landmarks_5)
        else:
            q_face, landmarks_5, occlusion = self.assess_quality_with_occlusion(face_crop)

        if q_face < 0.4 or landmarks_5 is None:
            return 0.0, q_face, occlusion, None

        aligned = self.align_face(face_crop, landmarks_5)
        embedding = self.get_embedding(aligned)
        s_face, _ = self.compute_similarity(embedding)
        return s_face, q_face, occlusion, embedding
