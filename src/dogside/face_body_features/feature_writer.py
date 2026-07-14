"""
黑板写入接口 — 阶段A先用线程安全的内存字典，汇合时替换为共享黑板。
"""
import threading
import time


class FeatureWriter:
    def __init__(self):
        self._blackboard: dict[str, dict] = {}
        self._lock = threading.Lock()

    def write_feature(
        self,
        track_id: str,
        modality: str,
        score: float,
        meta: dict | None = None,
    ):
        """写入黑板，线程安全。"""
        with self._lock:
            if track_id not in self._blackboard:
                self._blackboard[track_id] = {"created_at": time.time()}
            self._blackboard[track_id][modality] = score
            self._blackboard[track_id][f"{modality}_ts"] = time.time()
            if meta:
                self._blackboard[track_id].update(
                    {f"{modality}_{k}": v for k, v in meta.items()}
                )

    def read(self, track_id: str) -> dict | None:
        """读取某个 track 的全部特征数据。"""
        with self._lock:
            return self._blackboard.get(track_id)

    def read_all(self) -> dict[str, dict]:
        """读取全部黑板数据。"""
        with self._lock:
            return dict(self._blackboard)

    def remove_track(self, track_id: str):
        """清除某个 track 的数据。"""
        with self._lock:
            self._blackboard.pop(track_id, None)

    def cleanup_older_than(self, max_age_seconds: float):
        """清理超过 max_age_seconds 的过期 track。"""
        now = time.time()
        with self._lock:
            expired = [
                tid
                for tid, data in self._blackboard.items()
                if now - data.get("created_at", now) > max_age_seconds
            ]
            for tid in expired:
                del self._blackboard[tid]
