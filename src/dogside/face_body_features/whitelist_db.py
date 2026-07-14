"""
白名单管理：人脸嵌入库 + 身体比例库
"""
import json
import os

import numpy as np


class WhitelistDB:
    def __init__(self, face_db_path: str, body_db_path: str):
        self.face_db_path = face_db_path
        self.body_db_path = body_db_path
        # {name: [[float, ...], ...]}  — 每人多个嵌入向量
        self.face_db: dict[str, list[list[float]]] = {}
        # {name: float}  — 每人注册的身体比例均值
        self.body_db: dict[str, float] = {}

    def load(self):
        if os.path.exists(self.face_db_path):
            with open(self.face_db_path, "r") as f:
                self.face_db = json.load(f)
        if os.path.exists(self.body_db_path):
            with open(self.body_db_path, "r") as f:
                self.body_db = json.load(f)

    def save(self):
        os.makedirs(os.path.dirname(self.face_db_path), exist_ok=True)
        with open(self.face_db_path, "w") as f:
            json.dump(self.face_db, f, indent=2, ensure_ascii=False)
        os.makedirs(os.path.dirname(self.body_db_path), exist_ok=True)
        with open(self.body_db_path, "w") as f:
            json.dump(self.body_db, f, indent=2, ensure_ascii=False)

    def register_face(self, name: str, embeddings: list[np.ndarray]):
        """注册人脸嵌入向量（多张），存为 list of lists。"""
        embs_list = [emb.tolist() for emb in embeddings]
        if name in self.face_db:
            self.face_db[name].extend(embs_list)
        else:
            self.face_db[name] = embs_list

    def register_body(self, name: str, ratios: list[float]):
        """注册身体比例（多帧取均值）。"""
        self.body_db[name] = float(np.mean(ratios))

    def get_face_gallery(self) -> list[tuple[str, np.ndarray]]:
        """返回白名单人脸 gallery: [(name, mean_embedding), ...]。"""
        gallery = []
        for name, emb_list in self.face_db.items():
            arr = np.array(emb_list, dtype=np.float32)
            mean_emb = arr.mean(axis=0)
            norm = np.linalg.norm(mean_emb)
            if norm > 0:
                mean_emb /= norm
            gallery.append((name, mean_emb))
        return gallery

    def get_body_gallery(self) -> list[tuple[str, float]]:
        """返回白名单身体比例: [(name, ratio), ...]。"""
        return [(name, ratio) for name, ratio in self.body_db.items()]

    def list_names(self) -> list[str]:
        """返回所有已注册人员名单。"""
        names = set(self.face_db.keys()) | set(self.body_db.keys())
        return sorted(names)
