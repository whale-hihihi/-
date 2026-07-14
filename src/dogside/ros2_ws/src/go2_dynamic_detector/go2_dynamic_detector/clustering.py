# Copyright (c) 2024, RoboVerse community
# SPDX-License-Identifier: BSD-3-Clause

"""DBSCAN clustering of dynamic points into object candidates.

After the occupancy-background differencing step we are left with the
sparse set of points that moved between frames. These are noisy and not
yet grouped into discrete objects. We therefore:

1. Run DBSCAN (via Open3D) to group spatially connected dynamic returns
   into clusters. DBSCAN is a good fit here because it needs no prior on
   the number of objects and naturally rejects isolated noise (label -1).
2. Apply geometric filters on each cluster's axis-aligned bounding box
   (height, minimum/maximum diagonal extent, minimum point count) to drop
   ground splatter, ceiling noise, and over-large clusters that are
   unlikely to be a single moving target.

The function returns a list of dictionaries, one per accepted cluster,
each carrying the centroid, bounding box corners, point count and size
that downstream code needs to draw a marker.
"""

from typing import Dict, List

import numpy as np
import open3d as o3d


def cluster_dynamic_points(
    xyz: np.ndarray,
    eps: float,
    min_points: int,
    min_cluster_points: int,
    min_height: float,
    max_height: float,
    min_size: float,
    max_size: float,
) -> List[Dict]:
    """Cluster dynamic points with DBSCAN and keep plausible objects.

    Parameters
    ----------
    xyz:
        (N, 3) array of dynamic point coordinates in the world frame.
    eps:
        DBSCAN neighbourhood radius (m): two points within this distance
        are considered neighbours.
    min_points:
        DBSCAN ``min_points``: minimum neighbours for a point to be a
        core point (governs noise rejection).
    min_cluster_points:
        Minimum number of points a surviving cluster must have after the
        geometric filters.
    min_height / max_height:
        Lower/upper Z bounds (m) for a cluster's extent. Filters out
        ground returns (too low) and ceiling/fly noise (too high).
    min_size / max_size:
        Allowed range for the cluster bounding-box diagonal (m). Removes
        tiny specks as well as oversized regions that are unlikely to be
        one object.

    Returns
    -------
    list of dict
        Each dict has keys ``centroid`` (3,), ``min_corner`` (3,),
        ``max_corner`` (3,), ``size`` (3,) and ``n_points`` (int).
    """
    clusters: List[Dict] = []
    if xyz.shape[0] == 0:
        return clusters

    # Open3D DBSCAN expects an (N, 3) float64 point cloud.
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(np.asarray(xyz, dtype=np.float64))
    labels = pcd.cluster_dbscan(eps=eps, min_points=min_points)
    labels = np.asarray(labels, dtype=np.int64)
    # label == -1 marks noise; valid clusters have label >= 0.
    unique_labels = np.unique(labels)
    unique_labels = unique_labels[unique_labels >= 0]
    if unique_labels.size == 0:
        return clusters

    for label in unique_labels:
        pts = xyz[labels == label]
        n = int(pts.shape[0])
        if n < min_cluster_points:
            continue

        min_corner = pts.min(axis=0)
        max_corner = pts.max(axis=0)
        size = max_corner - min_corner
        height_min = float(min_corner[2])
        height_max = float(max_corner[2])
        diag = float(np.linalg.norm(size))
        centroid = pts.mean(axis=0)

        # Geometric acceptance: plausible height range and extent.
        if height_max < min_height:
            continue
        if height_min > max_height:
            continue
        if diag < min_size or diag > max_size:
            continue

        clusters.append({
            'centroid': centroid,
            'min_corner': min_corner,
            'max_corner': max_corner,
            'size': size,
            'n_points': n,
        })

    return clusters
