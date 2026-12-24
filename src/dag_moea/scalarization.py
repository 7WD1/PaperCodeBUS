"""Signed Tchebycheff scalarization and mixed-space decomposition (Section 4.2, Proposition 2).

Implements Section 4.2 of the revised manuscript:
- Pruned Das-Dennis lattice (M=3, H_DD=12 -> 91 vectors -> N=80 retained)
- Immutable raw-boundary class J_bd = {j: w_{j,1}^{(0)} >= theta_bd} (28/80 = 35%)
- Signed Tchebycheff scalarization d^s_{j,m}(x) = y_{j,m}(x) - z_{j,m} (Eqs. 25-26)
  satisfying Proposition 2 (dominance monotonicity)
- Archive-gap thin-SVD interior direction recentering (Eqs. 28-32)
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np


def das_dennis_directions(H: int = 12, M: int = 3, N: int = 80, theta_bd: float = 0.50) -> Tuple[np.ndarray, np.ndarray]:
    """Generate pruned Das-Dennis directions and immutable boundary mask J_bd."""
    if M != 3:
        raise ValueError("This implementation targets M=3 objectives.")
    vecs: List[List[float]] = []
    for i in range(H + 1):
        for j in range(H + 1 - i):
            k = H - i - j
            vecs.append([i / H, j / H, k / H])
    W_all = np.array(vecs, dtype=float)  # 91 x 3 for H=12

    bd_idx = np.where(W_all[:, 0] >= theta_bd - 1e-12)[0]
    in_idx = np.where(W_all[:, 0] < theta_bd - 1e-12)[0]
    if len(W_all) <= N:
        W = W_all
    else:
        n_bd_keep = len(bd_idx) if N >= 80 else max(1, min(len(bd_idx), int(round(0.35 * N))))
        if n_bd_keep < len(bd_idx):
            keep_bd_pos = np.linspace(0, len(bd_idx) - 1, n_bd_keep, dtype=int)
            bd_keep = bd_idx[keep_bd_pos]
        else:
            bd_keep = bd_idx
        n_in_keep = max(0, N - len(bd_keep))
        keep_in_pos = np.linspace(0, len(in_idx) - 1, n_in_keep, dtype=int) if n_in_keep > 0 else np.array([], dtype=int)
        sel = np.concatenate([bd_keep, in_idx[keep_in_pos]])
        W = W_all[sel]

    is_boundary = W[:, 0] >= theta_bd - 1e-12
    return W, is_boundary


def scalarize_tchebycheff(
    f: np.ndarray,
    w: np.ndarray,
    z_ideal: np.ndarray,
    spans: np.ndarray,
    is_boundary: bool,
    signed: bool = True,
    eps_w: float = 1e-12,
    delta_te: float = 1e-4,
    rho_te: float = 1e-5,
) -> float:
    """Mixed-space signed (default) or absolute Tchebycheff scalarization (Eqs. 25-26, Proposition 2)."""
    if is_boundary:
        y = f
        z_ref = z_ideal
    else:
        y = (f - z_ideal) / np.maximum(spans, 1e-9)
        z_ref = np.zeros_like(f)

    diff = (y - z_ref) if signed else np.abs(y - z_ref)
    w_bar = np.where(w > eps_w, w, delta_te)
    g_main = float(np.max(w_bar * diff))
    active = w > eps_w
    g_plus = float(np.max(w[active] * diff[active])) if np.any(active) else 0.0
    return g_main + rho_te * g_plus


def compute_neighborhoods(W: np.ndarray, T_n: int) -> np.ndarray:
    """Return (N, T_n) Euclidean nearest-neighbor indices in weight space."""
    diff = W[:, None, :] - W[None, :, :]
    dist = np.linalg.norm(diff, axis=2)
    order = np.argsort(dist, axis=1)
    return order[:, :min(T_n, len(W))]


def recenter_interior_directions(
    W: np.ndarray,
    is_boundary: np.ndarray,
    archive_objs: np.ndarray,
    eligible_indices: List[int],
    rng: np.random.Generator,
    n_anc: int = 24,
    beta_anc: float = 0.65,
    rho_rc: float = 0.35,
    alpha_dir: float = 18.0,
    w_comp: float = 0.40,
    n_seg_rc: int = 4,
) -> np.ndarray:
    """Archive-gap thin-SVD recentering for eligible interior subproblems (Eqs. 28-32)."""
    W_new = W.copy()
    if len(archive_objs) < 8 or not eligible_indices:
        return W_new

    z_rc = np.min(archive_objs, axis=0)
    s_rc = np.maximum(np.max(archive_objs, axis=0) - z_rc, 1e-9)
    F_hat = (archive_objs - z_rc) / s_rc

    # Thin SVD principal front direction on full normalized archive (Eqs. 29-30)
    C = F_hat - np.mean(F_hat, axis=0, keepdims=True)
    _, _, Vt = np.linalg.svd(C, full_matrices=False)
    v1 = Vt[0]
    proj = F_hat @ v1
    order = np.argsort(proj)
    mu = proj[order]
    n_pts = len(mu)
    gaps_by_orig = np.zeros(n_pts, dtype=float)
    for k in range(n_pts):
        left = (mu[k] - mu[k - 1]) if k > 0 else 0.0
        right = (mu[k + 1] - mu[k]) if k < n_pts - 1 else 0.0
        gaps_by_orig[order[k]] = max(left, right)

    # Compromise segment anchor prioritization (Eq. 31) with fallback to full archive
    seg_idx = np.where(F_hat[:, 0] >= (1.0 - w_comp))[0]
    cand_idx = seg_idx if len(seg_idx) >= n_seg_rc else np.arange(n_pts)
    cand_sorted = cand_idx[np.argsort(-gaps_by_orig[cand_idx])]
    top_k = cand_sorted[:min(n_anc, len(cand_sorted))]
    anchors = F_hat[top_k]
    d_u = anchors / np.maximum(np.sum(anchors, axis=1, keepdims=True), 1e-9)
    d_bar = np.mean(d_u, axis=0)
    d_bar = d_bar / max(float(np.sum(d_bar)), 1e-9)

    for j in eligible_indices:
        if is_boundary[j]:
            continue  # Boundary directions are immutable
        xi = rng.dirichlet(np.full(3, alpha_dir))
        v_j = beta_anc * d_bar + (1.0 - beta_anc) * xi
        v_j = v_j / max(float(np.sum(v_j)), 1e-9)
        w_upd = (1.0 - rho_rc) * W_new[j] + rho_rc * v_j
        W_new[j] = w_upd / max(float(np.sum(w_upd)), 1e-9)
    return W_new
