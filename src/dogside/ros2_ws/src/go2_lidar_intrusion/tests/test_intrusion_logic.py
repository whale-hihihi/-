"""离线单测：围栏几何 / 跟踪 / 检测核心。纯 numpy，无需 ROS2。"""
import json

import numpy as np

from go2_lidar_intrusion.detector import LidarIntrusionDetector
from go2_lidar_intrusion.fence_geo import FenceSet, Fence, point_in_polygon, distance_to_polygon
from go2_lidar_intrusion.tracker import Tracker


SQUARE = np.array([[-3, -3], [3, -3], [3, 3], [-3, 3]], dtype=float)
L_SHAPE = np.array([[0, 0], [2, 0], [2, 1], [1, 1], [1, 2], [0, 2]], dtype=float)


def _blob(cx, cy, n=30, spread=0.25, z=1.0, seed=0):
    rng = np.random.default_rng(seed)
    xs = cx + rng.uniform(-spread, spread, n)
    ys = cy + rng.uniform(-spread, spread, n)
    zs = np.full(n, z)
    return np.column_stack([xs, ys, zs])


# ── 围栏几何 ──
def test_point_in_polygon_inside_outside():
    assert point_in_polygon((1, 1), SQUARE) is True
    assert point_in_polygon((5, 5), SQUARE) is False
    assert point_in_polygon((0, 0), SQUARE) is True


def test_point_in_polygon_boundary():
    # 右边界 x=3
    assert point_in_polygon((3, 0), SQUARE, include_boundary=True) is True
    assert point_in_polygon((3, 0), SQUARE, include_boundary=False) is False


def test_point_in_polygon_concave():
    # L 形凹多边形：缺口在右上
    assert point_in_polygon((0.5, 0.5), L_SHAPE) is True     # 主体内
    assert point_in_polygon((1.5, 0.5), L_SHAPE) is True     # 右下臂内
    assert point_in_polygon((1.5, 1.5), L_SHAPE) is False    # 缺口处（凹）外


def test_distance_to_polygon():
    # 方形最近边距：点 (4,0) 到 x=3 边距离 1
    assert abs(distance_to_polygon((4, 0), SQUARE) - 1.0) < 1e-6


# ── 围栏集合 ──
def test_fence_set_intrudes(tmp_path):
    f = tmp_path / "zone.json"
    f.write_text(json.dumps({"fences": [
        {"name": "forbidden-A", "level": "forbidden", "polygon": [[-3, -3], [3, -3], [3, 3], [-3, 3]]},
        {"name": "safe-B", "level": "safe", "polygon": [[10, 10], [12, 10], [12, 12], [10, 12]]},
    ]}), encoding="utf-8")
    fs = FenceSet.load(f)
    assert fs.intrudes(1, 1) == ("forbidden-A", "forbidden")
    assert fs.intrudes(11, 11) is None          # safe 区不算入侵
    assert fs.intrudes(20, 20) is None          # 围栏外


def test_fence_set_empty_no_intrusions():
    fs = FenceSet()  # 无围栏 → 永不判入侵（安全默认）
    assert fs.intrudes(0, 0) is None


# ── 跟踪确认 ──
def test_tracker_needs_min_hits():
    tr = Tracker(gate_m=0.6, min_hits=3, max_misses=2)
    assert tr.update([(1.0, 0.0)]) == []        # 第1帧未确认
    assert tr.update([(1.0, 0.0)]) == []        # 第2帧未确认
    out = tr.update([(1.0, 0.0)])               # 第3帧确认
    assert len(out) == 1 and abs(out[0].x - 1.0) < 0.1


def test_tracker_drops_after_max_misses():
    tr = Tracker(gate_m=0.6, min_hits=1, max_misses=1)
    tr.update([(1.0, 0.0)])                      # 确认（min_hits=1）
    tr.update([])                                # 丢1帧 → 仍保留（misses=1 ≤ max）
    assert tr._tracks  # 仍在
    tr.update([])                                # 再丢 → misses=2 > max → 删除
    assert tr._tracks == []


def test_tracker_tolerates_brief_gap():
    # 点云短暂空洞期间，已确认目标应继续输出（防告警闪烁）
    tr = Tracker(gate_m=0.6, min_hits=2, max_misses=2)
    tr.update([(1.0, 0.0)])
    tr.update([(1.0, 0.0)])                      # hits=2 → 确认
    assert len(tr.update([])) == 1               # 空1帧，仍在容忍窗内 → 仍输出
    assert len(tr.update([])) == 1               # 空2帧，misses=2 ≤ max → 仍输出
    assert tr.update([]) == []                   # 空3帧 → 超过 max_misses → 清除


# ── 检测核心 ──
def _detector(level="forbidden"):
    fs = FenceSet(fences=[Fence(name="zone", polygon=SQUARE, level=level)])
    tr = Tracker(gate_m=0.6, min_hits=3, max_misses=2)
    return LidarIntrusionDetector(fs, tr)


def test_detect_inside_forbidden_after_n_frames():
    d = _detector()
    blob = _blob(1.0, 0.0, seed=1)
    assert d.process(blob) == []                 # 帧1 未确认
    assert d.process(blob) == []                 # 帧2 未确认
    out = d.process(blob)                        # 帧3 确认 + 在 forbidden 区
    assert len(out) == 1
    assert out[0].fence_name == "zone"
    assert out[0].level == "forbidden"
    assert abs(out[0].x - 1.0) < 0.2 and abs(out[0].y) < 0.2
    assert out[0].size_m > 0 and out[0].n_pts > 0


def test_detect_outside_fence_no_intrusion():
    d = _detector()
    blob = _blob(5.0, 5.0, seed=2)               # 围栏外
    for _ in range(5):
        assert d.process(blob) == []


def test_detect_too_small_cluster_filtered():
    d = _detector()
    # 4 个点、极小聚集 → 被 min_pts(8) 与 size_min(0.3) 双重过滤
    blob = _blob(1.0, 0.0, n=4, spread=0.05, seed=3)
    for _ in range(5):
        assert d.process(blob) == []


def test_detect_brief_appearance_not_confirmed():
    d = _detector()
    blob = _blob(1.0, 0.0, seed=4)
    assert d.process(blob) == []                 # 仅出现 1 帧
    for _ in range(3):
        d.process(np.zeros((0, 3)))              # 随后消失
    assert d.process(np.zeros((0, 3))) == []     # 始终未达 min_hits


def test_detect_restricted_level_intrudes():
    d = _detector(level="restricted")
    blob = _blob(0.0, 1.0, seed=5)
    assert d.process(blob) == []
    assert d.process(blob) == []
    out = d.process(blob)
    assert len(out) == 1 and out[0].level == "restricted"


def test_detect_clears_when_target_leaves():
    d = _detector()
    blob = _blob(1.0, 0.0, seed=6)
    for _ in range(3):
        d.process(blob)
    assert d.process(blob) != []                 # 持续存在 → 入侵
    # 离开后（连续空帧超过 max_misses），跟踪器清除 → 无入侵
    for _ in range(5):
        out = d.process(np.zeros((0, 3)))
    assert out == []
