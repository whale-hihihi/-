"""Pretrained GaitSet from OpenGait (CASIA-E).

Standalone implementation — no dependency on the OpenGait repo.
Architecture matches OpenGait's GaitSet exactly for weight compatibility.

Trained on CASIA-E dataset with triplet loss. Generalizes to unseen people.

Usage:
    from gait_extraction.opengait_model import OpenGaitEncoder, GaitWhitelist

    encoder = OpenGaitEncoder()
    whitelist = GaitWhitelist(encoder)

    # Register whitelist members
    whitelist.register("person_A", video_path)

    # Identify
    result = whitelist.identify(video_path)
    # result = {"match": "person_A", "score": 0.99} or {"match": None, "score": 0.82}
"""
from __future__ import annotations

import copy
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import SEQ_LENGTH

MODEL_DIR = Path(__file__).parent / "models"
CASIA_E_CHECKPOINT = MODEL_DIR / "GaitSet-CASIA-E.pt"
CASIA_E_HF_PATH = "CASIA-E/GaitSet/GaitSet/checkpoints/GaitSet-60000.pt"

MATCH_THRESHOLD = 0.90
KNN_K = 5
TARGET_W = 44
MIN_CONSENSUS = 0.7  # 70% of embeddings must individually pass threshold


# ---------------------------------------------------------------------------
# Architecture (exact match with OpenGait GaitSet)
# ---------------------------------------------------------------------------

class _BasicConv2d(nn.Module):
    def __init__(self, in_c, out_c, kernel_size, stride=1, padding=0):
        super().__init__()
        self.conv = nn.Conv2d(in_c, out_c, kernel_size,
                              stride=stride, padding=padding, bias=False)

    def forward(self, x):
        return self.conv(x)


class _SetBlockWrapper(nn.Module):
    def __init__(self, block):
        super().__init__()
        self.forward_block = block

    def forward(self, x):
        n, c, s, h, w = x.size()
        x = self.forward_block(x.transpose(1, 2).reshape(-1, c, h, w))
        out = x.size()
        return x.reshape(n, s, *out[1:]).transpose(1, 2).contiguous()


class _SeparateFCs(nn.Module):
    def __init__(self, parts_num, in_channels, out_channels):
        super().__init__()
        self.fc_bin = nn.Parameter(
            nn.init.xavier_uniform_(
                torch.zeros(parts_num, in_channels, out_channels)))

    def forward(self, x):
        x = x.permute(2, 0, 1).contiguous()
        out = x.matmul(self.fc_bin)
        return out.permute(1, 2, 0).contiguous()


class OpenGaitGaitSet(nn.Module):
    """Exact replica of OpenGait's GaitSet for loading pretrained weights."""

    def __init__(self, in_channels=(1, 64, 128, 256),
                 parts_num=62, hidden_dim=256):
        super().__init__()

        self.set_block1 = _SetBlockWrapper(nn.Sequential(
            _BasicConv2d(in_channels[0], in_channels[1], 5, 1, 2),
            nn.LeakyReLU(inplace=True),
            _BasicConv2d(in_channels[1], in_channels[1], 3, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        ))

        sb2 = nn.Sequential(
            _BasicConv2d(in_channels[1], in_channels[2], 3, 1, 1),
            nn.LeakyReLU(inplace=True),
            _BasicConv2d(in_channels[2], in_channels[2], 3, 1, 1),
            nn.LeakyReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        sb3 = nn.Sequential(
            _BasicConv2d(in_channels[2], in_channels[3], 3, 1, 1),
            nn.LeakyReLU(inplace=True),
            _BasicConv2d(in_channels[3], in_channels[3], 3, 1, 1),
            nn.LeakyReLU(inplace=True),
        )

        self.gl_block2 = copy.deepcopy(sb2)
        self.gl_block3 = copy.deepcopy(sb3)

        self.set_block2 = _SetBlockWrapper(sb2)
        self.set_block3 = _SetBlockWrapper(sb3)

        self.bin_num = [16, 8, 4, 2, 1]
        self.Head = _SeparateFCs(parts_num, in_channels[3], hidden_dim)

    def _hpp(self, x):
        n, c = x.size()[:2]
        features = []
        for b in self.bin_num:
            z = x.view(n, c, b, -1)
            z = z.mean(-1) + z.max(-1)[0]
            features.append(z)
        return torch.cat(features, -1)

    def forward(self, x):
        if len(x.size()) == 4:
            x = x.unsqueeze(1)

        outs = self.set_block1(x)
        gl = outs.max(dim=2)[0]
        gl = self.gl_block2(gl)

        outs = self.set_block2(outs)
        gl = gl + outs.max(dim=2)[0]
        gl = self.gl_block3(gl)

        outs = self.set_block3(outs)
        outs = outs.max(dim=2)[0]
        gl = gl + outs

        feature1 = self._hpp(outs)
        feature2 = self._hpp(gl)
        feature = torch.cat([feature1, feature2], -1)
        embs = self.Head(feature)

        return embs

    def encode(self, x):
        """(N, S, H, W) → (N, 256) L2-normalized embedding."""
        embs = self.forward(x)
        emb = embs.mean(dim=-1)
        return F.normalize(emb, p=2, dim=1)


# ---------------------------------------------------------------------------
# Download + loading
# ---------------------------------------------------------------------------

def download_checkpoint(path: Path = CASIA_E_CHECKPOINT):
    if path.exists():
        return path
    path.parent.mkdir(parents=True, exist_ok=True)
    print(f"  Downloading pretrained GaitSet from Hugging Face...")

    from huggingface_hub import hf_hub_download
    import os
    endpoint = os.environ.get("HF_ENDPOINT", "https://hf-mirror.com")
    downloaded = hf_hub_download(
        "opengait/OpenGait", CASIA_E_HF_PATH,
        local_dir=str(MODEL_DIR / "hf_cache"),
        endpoint=endpoint,
    )
    import shutil
    shutil.copy2(downloaded, str(path))

    size_mb = path.stat().st_size / 1e6
    print(f"  Downloaded: {path} ({size_mb:.1f} MB)")
    return path


def load_opengait_gaitset(checkpoint_path: str | Path | None = None,
                          hidden_dim: int = 256) -> OpenGaitGaitSet:
    if checkpoint_path is None:
        checkpoint_path = CASIA_E_CHECKPOINT
    checkpoint_path = Path(checkpoint_path)

    if not checkpoint_path.exists():
        download_checkpoint(path=checkpoint_path)

    model = OpenGaitGaitSet(hidden_dim=hidden_dim)
    raw = torch.load(str(checkpoint_path), map_location="cpu", weights_only=True)

    if isinstance(raw, dict) and 'model' in raw:
        state = raw['model']
    else:
        state = raw

    model.load_state_dict(state, strict=True)
    model.eval()
    print(f"  Loaded pretrained GaitSet from {checkpoint_path}")
    return model


# ---------------------------------------------------------------------------
# Encoder wrapper
# ---------------------------------------------------------------------------

class OpenGaitEncoder:
    """Pretrained GaitSet encoder producing 256-dim embeddings.

    Pipeline: silhouette → resize to 64×44 → OpenGait GaitSet → 256-dim.

    No projection head, no training needed. Use with GaitWhitelist for
    k-NN based identification.
    """

    def __init__(self, checkpoint_path: str | Path | None = None):
        self.model = load_opengait_gaitset(checkpoint_path)
        self.hidden_dim = 256

    def encode_single(self, silhouettes) -> np.ndarray:
        """Encode one silhouette sequence.

        Args:
            silhouettes: (S, H, W) uint8 array, or list of (H, W) arrays.

        Returns:
            (256,) float32 L2-normalized embedding.
        """
        if isinstance(silhouettes, list):
            silhouettes = np.stack(silhouettes)

        with torch.no_grad():
            x = torch.from_numpy(silhouettes.astype(np.float32)).unsqueeze(0) / 255.0
            x = self._resize_input(x)
            emb = self.model.encode(x)
        return emb.squeeze(0).numpy().astype(np.float32)

    def encode_batch(self, sequences) -> np.ndarray:
        """Encode multiple sequences.

        Args:
            sequences: list of (S, H, W) arrays.

        Returns:
            (N, 256) float32 array.
        """
        batch = np.stack(sequences).astype(np.float32) / 255.0
        with torch.no_grad():
            x = torch.from_numpy(batch)
            x = self._resize_input(x)
            emb = self.model.encode(x)
        return emb.numpy().astype(np.float32)

    def encode_from_video(self, video_path: str | Path,
                          stride: int = 5) -> np.ndarray:
        """Extract embeddings from a walking video using YOLO.

        Args:
            video_path: Path to video file.
            stride: Window stride (default 5).

        Returns:
            (N, 256) float32 array of embeddings.
        """
        from .silhouette_yolo import YOLOSilhouetteExtractor

        yolo = YOLOSilhouetteExtractor()
        sils = yolo.extract_from_video(video_path)
        valid = [s for s in sils if s.sum() > 100]

        if len(valid) < SEQ_LENGTH:
            return np.zeros((0, 256), dtype=np.float32)

        embs = []
        for start in range(0, len(valid) - SEQ_LENGTH + 1, stride):
            window = valid[start:start + SEQ_LENGTH]
            seq = np.stack(window).astype(np.float32) / 255.0
            emb = self.encode_single(seq)
            embs.append(emb)

        return np.array(embs) if embs else np.zeros((0, 256), dtype=np.float32)

    def _resize_input(self, x: torch.Tensor) -> torch.Tensor:
        if x.size(-1) != TARGET_W:
            n, s, h, w = x.size()
            x = x.view(-1, h, w).unsqueeze(1)
            x = F.interpolate(x, size=(h, TARGET_W),
                              mode='bilinear', align_corners=False)
            x = x.view(n, s, h, TARGET_W)
        return x


# ---------------------------------------------------------------------------
# Whitelist management (k-NN matching, no training)
# ---------------------------------------------------------------------------

def _cos_sim(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))


class GaitWhitelist:
    """Whitelist manager using k-NN + consensus voting.

    No training required. Adding/removing members is instant.

    Consensus mechanism: each sliding-window embedding votes independently.
    A match requires >= min_consensus fraction of embeddings to individually
    pass the threshold for the same person.
    """

    def __init__(self, encoder: OpenGaitEncoder,
                 threshold: float = MATCH_THRESHOLD,
                 k: int = KNN_K,
                 min_consensus: float = MIN_CONSENSUS):
        self.encoder = encoder
        self.threshold = threshold
        self.k = k
        self.min_consensus = min_consensus
        self.gallery: dict[str, np.ndarray] = {}

    def register(self, person_id: str, video_path: str | Path,
                 stride: int = 5) -> int:
        """Register a person from a walking video.

        Args:
            person_id: Unique identifier for this person.
            video_path: Path to walking video.
            stride: Window stride.

        Returns:
            Number of embeddings registered.
        """
        embs = self.encoder.encode_from_video(video_path, stride)
        if len(embs) == 0:
            return 0

        if person_id not in self.gallery:
            self.gallery[person_id] = embs
        else:
            self.gallery[person_id] = np.concatenate(
                [self.gallery[person_id], embs], axis=0)

        return len(embs)

    def unregister(self, person_id: str) -> bool:
        """Remove a person from the whitelist. Returns True if existed."""
        if person_id in self.gallery:
            del self.gallery[person_id]
            return True
        return False

    def identify(self, video_path: str | Path) -> dict:
        """Identify a person from a walking video.

        Returns:
            {"person_id": str|None, "score": float, "scores": dict,
             "consensus": float, "vote_detail": dict}
        """
        embs = self.encoder.encode_from_video(video_path)
        if len(embs) == 0:
            return {"person_id": None, "score": 0.0, "scores": {},
                    "consensus": 0.0, "vote_detail": {}}

        return self.match(embs)

    def match(self, embeddings: np.ndarray) -> dict:
        """Match embeddings against gallery using k-NN + consensus voting.

        Each embedding independently votes for the best-matching person.
        A match requires >= min_consensus fraction of votes for the same person,
        AND each voting embedding must individually exceed the threshold.

        Args:
            embeddings: (N, 256) array of embeddings.

        Returns:
            {"person_id": str|None, "score": float, "scores": dict,
             "consensus": float, "vote_detail": dict}
        """
        n = len(embeddings)

        # Per-embedding, per-person scores
        per_emb_scores: dict[str, list[float]] = {}
        for pid, gallery in self.gallery.items():
            per_emb_scores[pid] = []
            for emb in embeddings:
                sims = [_cos_sim(emb, g) for g in gallery]
                topk = sorted(sims)[-self.k:]
                per_emb_scores[pid].append(float(np.mean(topk)))

        # Each embedding votes for the person with highest score
        # (only if that score >= threshold)
        vote_counts: dict[str, int] = {}
        vote_detail: dict[str, dict] = {}
        for pid in self.gallery:
            vote_detail[pid] = {"votes": 0, "pass_rate": 0.0}
            vote_counts[pid] = 0

        for i in range(n):
            best_pid = max(per_emb_scores, key=lambda p: per_emb_scores[p][i])
            best_score = per_emb_scores[best_pid][i]
            if best_score >= self.threshold:
                vote_counts[best_pid] += 1

        # Average scores (for reporting)
        scores = {pid: float(np.mean(s)) for pid, s in per_emb_scores.items()}

        # Consensus: best person by vote count
        if not vote_counts:
            return {"person_id": None, "score": 0.0, "scores": {},
                    "consensus": 0.0, "vote_detail": {}}

        best_pid = max(vote_counts, key=vote_counts.get)
        best_votes = vote_counts[best_pid]
        consensus = best_votes / n if n > 0 else 0.0

        for pid in self.gallery:
            vote_detail[pid]["votes"] = vote_counts[pid]
            vote_detail[pid]["pass_rate"] = vote_counts[pid] / n if n > 0 else 0.0

        # Must pass both: consensus rate AND average score threshold
        matched = None
        if consensus >= self.min_consensus and scores.get(best_pid, 0) >= self.threshold:
            matched = best_pid

        return {
            "person_id": matched,
            "score": scores.get(best_pid, 0.0),
            "scores": scores,
            "consensus": consensus,
            "vote_detail": vote_detail,
        }

    def match_restricted(
        self,
        embeddings: np.ndarray,
        allowed_person_ids: list[str],
        threshold: float | None = None,
        k: int | None = None,
        min_consensus: float | None = None,
    ) -> dict:
        """在限定的候选人范围内做 k-NN 共识投票（供 ConsensusReranker 调用）。

        与 match() 逻辑一致，但仅评估 allowed_person_ids 中的人员，
        大幅减少短名单场景下的计算量。

        Args:
            embeddings: (N, 256) 步态嵌入向量。
            allowed_person_ids: 允许投票的候选人 ID 列表。
            threshold: 覆盖实例默认阈值。
            k: 覆盖实例默认 K 值。
            min_consensus: 覆盖实例默认最低共识率。

        Returns:
            同 match() 结构，含 method="restricted" 标记。
        """
        _threshold = threshold if threshold is not None else self.threshold
        _k = k if k is not None else self.k
        _min_consensus = min_consensus if min_consensus is not None else self.min_consensus

        n = len(embeddings)
        allowed_set = set(allowed_person_ids)

        # 仅评估允许范围内的人员
        per_emb_scores: dict[str, list[float]] = {}
        for pid in allowed_set:
            if pid not in self.gallery:
                continue
            gallery = self.gallery[pid]
            per_emb_scores[pid] = []
            for emb in embeddings:
                sims = [_cos_sim(emb, g) for g in gallery]
                topk = sorted(sims)[-_k:]
                per_emb_scores[pid].append(float(np.mean(topk)))

        if not per_emb_scores:
            return {"person_id": None, "score": 0.0, "scores": {},
                    "consensus": 0.0, "vote_detail": {}, "method": "restricted"}

        # 投票
        vote_counts: dict[str, int] = {pid: 0 for pid in per_emb_scores}
        for i in range(n):
            best_pid = max(per_emb_scores, key=lambda p: per_emb_scores[p][i])
            if per_emb_scores[best_pid][i] >= _threshold:
                vote_counts[best_pid] += 1

        scores = {pid: float(np.mean(s)) for pid, s in per_emb_scores.items()}

        if not vote_counts:
            return {"person_id": None, "score": 0.0, "scores": scores,
                    "consensus": 0.0, "vote_detail": {}, "method": "restricted"}

        best_pid = max(vote_counts, key=vote_counts.get)
        best_votes = vote_counts[best_pid]
        consensus = best_votes / n if n > 0 else 0.0

        vote_detail = {}
        for pid in per_emb_scores:
            vote_detail[pid] = {
                "votes": vote_counts.get(pid, 0),
                "pass_rate": vote_counts.get(pid, 0) / n if n > 0 else 0.0,
            }

        matched = None
        if consensus >= _min_consensus and scores.get(best_pid, 0) >= _threshold:
            matched = best_pid

        return {
            "person_id": matched,
            "score": float(scores.get(best_pid, 0.0)),
            "scores": scores,
            "consensus": float(consensus),
            "vote_detail": vote_detail,
            "method": "restricted",
        }

    def list_members(self) -> list[str]:
        return list(self.gallery.keys())

    def member_counts(self) -> dict[str, int]:
        return {pid: len(embs) for pid, embs in self.gallery.items()}


if __name__ == "__main__":
    print("Testing OpenGait encoder + GaitWhitelist...")
    encoder = OpenGaitEncoder()
    fake_sil = np.random.randint(0, 255, (30, 64, 64), dtype=np.uint8)
    emb = encoder.encode_single(fake_sil)
    print(f"  Embedding shape: {emb.shape}")
    print(f"  L2 norm: {np.linalg.norm(emb):.4f}")
    print("  Done!")
