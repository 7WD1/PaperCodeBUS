"""Exact 3D multiobjective performance metrics (Hypervolume and IGD).

Implements exact 3D hypervolume (Eq. 36 search HV and Section 5.2 reporting HV)
via sweep-line decomposition over the 3rd objective with exact 2D Pareto staircase
integration, plus exact Inverted Generational Distance (IGD) and pooled normalization.
"""

from __future__ import annotations

from typing import Sequence, Tuple
import numpy as np


def nondominated_mask(points: np.ndarray) -> np.ndarray:
    """Return boolean mask of nondominated rows under minimization."""
    pts = np.asarray(points, dtype=float)
    n = len(pts)
    if n == 0:
        return np.zeros(0, dtype=bool)
    keep = np.ones(n, dtype=bool)
    for i in range(n):
        if not keep[i]:
            continue
        # Remove duplicates after first occurrence and any strictly dominated rows
        dom_by_i = np.all(pts >= pts[i] - 1e-12, axis=1) & np.any(pts > pts[i] + 1e-12, axis=1)
        keep[dom_by_i] = False
        eq_i = np.all(np.abs(pts - pts[i]) <= 1e-12, axis=1)
        eq_i[: i + 1] = False
        keep[eq_i] = False
    return keep


def _hv_2d(pts_2d: np.ndarray, ref_2d: Tuple[float, float]) -> float:
    """Exact 2D hypervolume under minimization for points strictly inside ref_2d."""
    if len(pts_2d) == 0:
        return 0.0
    order = np.argsort(pts_2d[:, 0], kind="mergesort")
    sorted_pts = pts_2d[order]
    area = 0.0
    best_y = float(ref_2d[1])
    rx = float(ref_2d[0])
    for x, y in sorted_pts:
        if x >= rx:
            break
        if y < best_y:
            area += (rx - float(x)) * (best_y - float(y))
            best_y = float(y)
    return float(area)


def hypervolume_3d(points: np.ndarray, ref_point: Sequence[float]) -> float:
    """Exact 3D hypervolume under minimization using z-sweep + exact 2D slices."""
    pts = np.asarray(points, dtype=float)
    if pts.ndim != 2 or pts.shape[0] == 0:
        return 0.0
    ref = np.asarray(ref_point, dtype=float)
    valid = np.all(pts < ref, axis=1)
    pts = pts[valid]
    if len(pts) == 0:
        return 0.0
    pts = pts[nondominated_mask(pts)]
    if len(pts) == 0:
        return 0.0

    # Sweep along z (column 2) ascending; at each slice [z_k, z_{k+1}], active set is pts[:k+1, :2]
    order = np.argsort(pts[:, 2], kind="mergesort")
    pts = pts[order]
    vol = 0.0
    ref_2d = (float(ref[0]), float(ref[1]))
    n = len(pts)
    for k in range(n):
        z_next = float(pts[k + 1, 2]) if k + 1 < n else float(ref[2])
        dz = z_next - float(pts[k, 2])
        if dz > 0.0:
            vol += dz * _hv_2d(pts[: k + 1, :2], ref_2d)
    return float(vol)


def pooled_normalize(
    front: np.ndarray, z_min: np.ndarray, z_max: np.ndarray
) -> np.ndarray:
    """Normalize objectives into [0, 1]^M against a pooled reference box."""
    pts = np.asarray(front, dtype=float)
    if pts.size == 0:
        return pts.reshape(0, len(z_min))
    span = np.maximum(np.asarray(z_max, dtype=float) - np.asarray(z_min, dtype=float), 1e-12)
    return (pts - np.asarray(z_min, dtype=float)) / span


def igd(front: np.ndarray, reference_front: np.ndarray) -> float:
    """Inverted Generational Distance from reference_front to candidate front."""
    cand = np.asarray(front, dtype=float)
    ref = np.asarray(reference_front, dtype=float)
    if len(ref) == 0:
        return 0.0
    if len(cand) == 0:
        return float("inf")
    dists = np.linalg.norm(ref[:, None, :] - cand[None, :, :], axis=2)
    return float(np.mean(np.min(dists, axis=1)))
