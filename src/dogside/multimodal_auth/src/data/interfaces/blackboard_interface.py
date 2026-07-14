"""Sub-task 1.5: Blackboard write interface + in-memory implementation.

For Phase A, this is a thread-safe in-memory Dict.
Later it will be replaced by the message bus integration.
"""
from __future__ import annotations

import threading
import time
from typing import Callable

from .config import BLACKBOARD_EXPIRY_SEC
from .types import TrackSession


class Blackboard:
    """In-memory blackboard for per-track multi-modal scores."""

    def __init__(self, expiry_sec: float = BLACKBOARD_EXPIRY_SEC):
        self._store: dict[str, TrackSession] = {}
        self._lock = threading.Lock()
        self._expiry = expiry_sec
        # Hook for future message-bus integration
        self._on_write: Callable | None = None

    def write_feature(
        self,
        track_id: str,
        modality: str,
        score: float,
        meta: dict | None = None,
    ) -> None:
        """Write a modality score to the blackboard.

        Args:
            track_id: Target track ID (e.g. "T-001").
            modality: "gait" / "thermal" / "body" / "face".
            score: Similarity score in [0, 1].
            meta: Optional metadata (e.g. {"Q_face": 0.8}).
        """
        now = time.time()
        with self._lock:
            if track_id not in self._store:
                self._store[track_id] = TrackSession(track_id=track_id)
            entry = self._store[track_id]
            entry.scores[modality] = score
            if meta:
                entry.meta[modality] = meta
            entry.last_update = now
            entry.frame_count += 1

        if self._on_write:
            self._on_write(track_id, modality, score, meta)

    def read(self, track_id: str) -> TrackSession | None:
        """Read the current state for a track."""
        with self._lock:
            self._cleanup()
            return self._store.get(track_id)

    def read_all(self) -> dict[str, TrackSession]:
        """Snapshot of all active tracks."""
        with self._lock:
            self._cleanup()
            return dict(self._store)

    def update_session(
        self,
        track_id: str,
        update_fn: Callable[[TrackSession], None] | None = None,
        *,
        create_if_missing: bool = False,
    ) -> bool:
        """Thread-safe in-place mutation of an existing TrackSession.

        Used by downstream modules (fusion scorer, traffic light, ...) to
        write extended fields like s_total / fusion_weights / decision that
        are not part of write_feature's (modality, score) protocol.

        Args:
            track_id: Target track ID.
            update_fn: Callback receiving the TrackSession; called under the lock.
                Returning any value from update_fn is ignored. If update_fn
                raises, the lock is released and the error propagates.
            create_if_missing: When True, creates an empty TrackSession for an
                unknown track_id before invoking update_fn.

        Returns:
            True if update_fn was invoked; False if the track was missing and
            create_if_missing=False.
        """
        with self._lock:
            self._cleanup()
            if track_id not in self._store:
                if not create_if_missing:
                    return False
                self._store[track_id] = TrackSession(track_id=track_id)
            entry = self._store[track_id]
            if update_fn is not None:
                update_fn(entry)
            entry.last_update = time.time()
            return True

    def _cleanup(self):
        """Remove stale entries. Must be called under lock."""
        now = time.time()
        stale = [
            tid for tid, entry in self._store.items()
            if now - entry.last_update > self._expiry
        ]
        for tid in stale:
            del self._store[tid]

    def set_on_write(self, callback: Callable):
        """Set a callback for future message-bus integration."""
        self._on_write = callback


# Module-level convenience (shared singleton)
_default_bb: Blackboard | None = None


def get_blackboard() -> Blackboard:
    global _default_bb
    if _default_bb is None:
        _default_bb = Blackboard()
    return _default_bb


def write_feature(
    track_id: str,
    modality: str,
    score: float,
    meta: dict | None = None,
) -> None:
    """Module-level shortcut matching the interface contract."""
    get_blackboard().write_feature(track_id, modality, score, meta)
