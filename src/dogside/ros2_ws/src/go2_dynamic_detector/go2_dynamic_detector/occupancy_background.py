# Copyright (c) 2024, RoboVerse community
# SPDX-License-Identifier: BSD-3-Clause

"""Voxel-occupancy static background model.

This module implements a lightweight static-background estimator based on
voxel-occupancy statistics. It is conceptually equivalent to a sparse
octree occupancy grid: the 3D world is discretised into voxels of edge
``voxel_size`` meters, and every frame we record which voxels contain at
least one LiDAR point. A voxel's accumulated occupancy count over time is
then used as a proxy for how "permanent" the structure inside it is:

* Walls, floor, furniture -> occupied almost every frame -> high count
  -> classified as static background.
* Walking people, moving objects -> occupied only briefly -> low count
  -> classified as dynamic candidate.

Compared to a full probabilistic octomap this is intentionally simple:
there is no probability of occupancy, no ray-casting for free-space, and
no persistence. It is fast (dict lookups), has no external dependency
beyond numpy, and is good enough to separate transient returns from the
stable structure of the scene.
"""

from typing import Dict, Tuple

import numpy as np

# A discrete voxel is identified by its integer lattice coordinates.
VoxelKey = Tuple[int, int, int]


class OccupancyBackground:
    """Accumulate per-voxel occupancy counts and flag dynamic points.

    Parameters
    ----------
    voxel_size:
        Edge length (m) of each cubic voxel. Smaller values give finer
        spatial resolution but more voxels to track.
    static_threshold:
        A voxel whose accumulated occupancy count reaches this value is
        considered part of the static background. Points falling into
        voxels below this threshold are reported as dynamic.
    warmup_frames:
        Number of initial frames used purely to build the background
        model. During warm-up every point is treated as background so the
        first ``static_threshold``-ish frames do not get mis-flagged as
        "dynamic" simply because the model is empty.
    """

    def __init__(
        self,
        voxel_size: float,
        static_threshold: int,
        warmup_frames: int,
    ) -> None:
        self.voxel_size: float = float(voxel_size)
        self.static_threshold: int = int(static_threshold)
        self.warmup_frames: int = int(warmup_frames)

        # Per-voxel accumulated occupancy count.
        self.counts: Dict[VoxelKey, int] = {}
        # Total number of frames observed so far.
        self.frame_count: int = 0

    def update(self, points_xyz: np.ndarray) -> None:
        """Incorporate one frame of points into the background model.

        Each frame increments the global frame counter; every voxel that
        contains at least one point this frame has its occupancy count
        incremented by one (a voxel hit in a frame is counted once,
        regardless of how many points landed inside it).
        """
        self.frame_count += 1
        if points_xyz.shape[0] == 0:
            return

        # Map every point to its containing voxel (integer lattice).
        keys = np.floor(points_xyz / self.voxel_size).astype(np.int64)
        # Unique voxels occupied in this frame -> one increment each.
        unique_keys = np.unique(keys, axis=0)
        for k in unique_keys:
            key = (int(k[0]), int(k[1]), int(k[2]))
            self.counts[key] = self.counts.get(key, 0) + 1

    def dynamic_point_mask(self, points_xyz: np.ndarray) -> np.ndarray:
        """Return a boolean mask, True where the point is dynamic.

        A point is dynamic when the voxel it falls into has been occupied
        in fewer than ``static_threshold`` frames. During the warm-up
        period the model is still being populated, so we return all-False
        (treat everything as background) to avoid false positives.
        """
        mask = np.zeros(points_xyz.shape[0], dtype=bool)

        # Warm-up: only build the background, never flag dynamics yet.
        if self.frame_count < self.warmup_frames:
            return mask

        keys = np.floor(points_xyz / self.voxel_size).astype(np.int64)
        # Per-point lookup against the occupancy dictionary. This is an
        # explicit Python loop for readability; it can be vectorised (e.g.
        # via a precomputed {key: count} ndarray lookup) if profiling ever
        # shows it as a bottleneck.
        for i, k in enumerate(keys):
            key = (int(k[0]), int(k[1]), int(k[2]))
            if self.counts.get(key, 0) < self.static_threshold:
                mask[i] = True
        return mask
