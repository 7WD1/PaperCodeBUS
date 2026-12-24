"""Mixed-space decomposition, signed Tchebycheff scalarization, and SVD recentering.

Implements Section 4.2 of the revised manuscript:
- Pruned Das-Dennis lattice (H_DD = 12, M = 3 -> 91 directions pruned to N = 80)
- Immutable raw-boundary class J_bd = {j: w_{j,1}^{(0)} >= theta_bd} (28/80 = 35%)
- Signed Tchebycheff scalarization d^s_{j,m}(x) = y_{j,m}(x) - z_{j,m} (Eqs. 25-26)
  satisfying Proposition 2 (dominance monotonicity)
- Archive-gap SVD recentering of interior directions (Eqs. 27-30)
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np


def das_dennis_directions(H: int = 12, M: int = 3, N: int = 80) -> np.ndarray:
    """Generate M-objective Das-Dennis lattice of resolution H and prune to N directions."""
    pts: List[List[float]] = []

    def _rec(rem: int, depth: int, curr: List[int]) -> None:
        if depth == M - 1:
            pts.append([(v / H) for v in curr + [rem]])
            return
        for i in range(rem + 1):
            _rec(rem - i, depth + 1, curr + [i])

    _rec(H, 0, [])
    W = np.asarray(pts, dtype=np.float64)
    if W.shape[0] <= N:
        return W
    # Retain raw-boundary directions (w_1 >= 0.5) plus evenly spread interior directions,
    # keeping exact total N (at N=80, H=12 this retains all 28 boundary + 52 interior = 80).
    bd_idx = np.where(W[:, 0] >= 0.50 - 1e-12)[0]
    in_idx = np.where(W[:, 0] < 0.50 - 1e-12)[0]
    n_bd_keep = min(bd_idx.size, max(1, int(round(0.35 * N))))
    if N >= 80 and bd_idx.size == 28:
        n_bd_keep = 28
    n_in_keep = max(0, N - n_bd_keep)
    pick_bd = bd_idx[np.linspace(0, bd_idx.size - 1, n_bd_keep, dtype=int)]
    pick_in = in_idx[np.linspace(0, in_idx.size - 1, n_in_keep, dtype=int)] if n_in_keep > 0 else np.empty(0, dtype=int)
    chosen = np.concatenate([pick_bd, pick_in])
    return W[chosen]


class SignedTchebycheff:
    """Mixed-coordinate signed Tchebycheff scalarization (Eqs. 23-24, Proposition 1)."""

    def __init__(
        self,
        weights: np.ndarray,
        theta_bd: float = 0.50,
        eps_w: float = 1e-12,
        delta_te: float = 1e-4,
        rho_te: float = 1e-5,
        eps_alg: float = 1e-9,
        signed: bool = True,
    ) -> None:
        self.weights = weights.astype(np.float64).copy()
        self.theta_bd = theta_bd
        self.eps_w = eps_w
        self.delta_te = delta_te
        self.rho_te = rho_te
        self.eps_alg = eps_alg
        self.signed = signed
        # Immutable class membership
        self.is_boundary = self.weights[:, 0] >= (theta_bd - 1e-12)

    def evaluate(
        self,
        f: np.ndarray,
        j: int,
        z_g: np.ndarray,
        s_g: np.ndarray,
    ) -> float:
        """Evaluate g_j^{te}(x) under generation-frozen ideal z_g and span s_g."""
        w = self.weights[j]
        if self.is_boundary[j]:
            y = f
            z = z_g
        else:
            y = (f - z_g) / np.maximum(s_g, self.eps_alg)
            z = np.zeros_like(f)

        diff = (y - z) if self.signed else np.abs(y - z)
        w_bar = np.where(w > self.eps_w, w, self.delta_te)
        pos_mask = w > self.eps_w
        g_plus = float(np.max(w[pos_mask] * diff[pos_mask])) if np.any(pos_mask) else 0.0
        return float(np.max(w_bar * diff) + self.rho_te * g_plus)


def _normalize_simplex(v: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    s = float(np.sum(v))
    if s <= eps:
        return np.zeros_like(v)
    return v / max(s, eps)


def recenter_interior_directions(
    weights: np.ndarray,
    is_boundary: np.ndarray,
    archive_f: np.ndarray,
    stagnation: np.ndarray,
    rng: np.random.Generator,
    S_rc: int = 15,
    q_dir: float = 0.10,
    n_anc: int = 24,
    beta_anc: float = 0.65,
    rho_rc: float = 0.35,
    alpha_Dir: float = 18.0,
    w_comp: float = 0.40,
    n_seg_rc: int = 4,
    n_arc_rc: int = 8,
    eps_arch: float = 1e-12,
    eps_alg: float = 1e-9,
) -> List[int]:
    """Update stagnated interior directions via archive-gap SVD (Eqs. 27-30)."""
    if archive_f.shape[0] < n_arc_rc:
        return []

    in_idx = np.where(~is_boundary)[0]
    if in_idx.size == 0:
        return []

    # Quota selected by descending |w_{j,1} - w_{j,2}|
    quota_n = max(1, int(round(q_dir * weights.shape[0])))
    order = in_idx[np.argsort(-np.abs(weights[in_idx, 0] - weights[in_idx, 1]))]
    quota_idx = order[:quota_n]
    eligible = [int(j) for j in quota_idx if stagnation[j] >= S_rc]
    if not eligible:
        return []

    # Normalize live archive
    z_rc = np.min(archive_f, axis=0)
    s_rc = np.maximum(np.max(archive_f, axis=0) - z_rc, eps_arch)
    f_hat = (archive_f - z_rc) / s_rc
    centered = f_hat - np.mean(f_hat, axis=0, keepdims=True)

    try:
        _, _, vt = np.linalg.svd(centered, full_matrices=False)
        v1 = vt[0]
    except np.linalg.LinAlgError:
        v1 = np.array([1.0, 0.0, 0.0], dtype=np.float64)

    mu = centered @ v1
    sort_idx = np.argsort(mu)
    mu_s = mu[sort_idx]
    gaps = np.zeros_like(mu_s)
    if mu_s.size > 1:
        gaps[0] = mu_s[1] - mu_s[0]
        gaps[-1] = mu_s[-1] - mu_s[-2]
        for k in range(1, mu_s.size - 1):
            gaps[k] = max(mu_s[k] - mu_s[k - 1], mu_s[k + 1] - mu_s[k])
    gap_scores = np.zeros_like(mu)
    gap_scores[sort_idx] = gaps

    seg_mask = f_hat[:, 0] >= (1.0 - w_comp)
    seg_indices = np.where(seg_mask)[0]
    pool = seg_indices if seg_indices.size >= n_seg_rc else np.arange(archive_f.shape[0])
    anc_order = pool[np.argsort(-gap_scores[pool])]
    anchors = anc_order[:n_anc]
    if anchors.size < n_anc:
        rest = [u for u in np.argsort(-gap_scores) if u not in set(anchors.tolist())]
        anchors = np.concatenate([anchors, np.asarray(rest[: n_anc - anchors.size], dtype=int)])

    d_u = np.array([_normalize_simplex(f_hat[u], eps_alg) for u in anchors])
    d_bar = _normalize_simplex(np.mean(d_u, axis=0), eps_alg)

    for j in eligible:
        xi_j = rng.dirichlet(np.full(weights.shape[1], alpha_Dir))
        v_j = _normalize_simplex(beta_anc * d_bar + (1.0 - beta_anc) * xi_j, eps_alg)
        weights[j] = _normalize_simplex((1.0 - rho_rc) * weights[j] + rho_rc * v_j, eps_alg)

    return eligible
