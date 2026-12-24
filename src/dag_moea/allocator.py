"""Deterministic slot allocator with residual capacity redistribution (Algorithm 1).

Implements Section 3.3 of the manuscript:
- Priority key rho_k = (t_k^+, -zeta_k, k) (and sensitivity variants)
- Pass 1: proportional base share under site cap P^cap (Algorithm 1, Pass 1)
- Pass 2: iterative residual water-filling in priority order (Algorithm 1)
- Proposition 1 (work-conserving property)
- Alternative allocators compared in Table 11: one-pass proportional share,
  greedy priority, one-pass proportional + residual priority, two-pass WF,
  and max-min fair water-filling.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, Iterable, List, Sequence, Tuple
import numpy as np


EPS_CAP_KW = 1e-9


class AllocatorMode(str, Enum):
    TWO_PASS_WF = "two_pass_wf"
    PROP_SHARE_LEGACY = "prop_share_legacy"
    GREEDY_PRIORITY = "greedy_priority"
    PROP_RESIDUAL_SINGLE = "prop_residual_single"
    MAX_MIN_FAIR = "max_min_fair"


class PriorityMode(str, Enum):
    DEADLINE_FIRST = "deadline_first"   # rho_k = (t_k^+, -zeta_k, k)
    DEMAND_FIRST = "demand_first"       # (-zeta_k, t_k^+, k)
    INDEX_FIRST = "index_first"         # (k,)


@dataclass(frozen=True)
class SlotClaim:
    """One admitted anchored request claim at a physical site u in slot t."""
    k: int
    t_plus: int
    zeta: float
    xi: float          # outstanding demand at start of slot t (kWh)
    power_kW: float    # offered dispensing power P(p_k) (kW)


def priority_key(
    k: int,
    t_plus: int,
    zeta: float,
    mode: PriorityMode = PriorityMode.DEADLINE_FIRST,
) -> Tuple:
    """Deterministic lexicographic priority key rho_k (Section 3.3, Eq. 3)."""
    if mode == PriorityMode.DEADLINE_FIRST:
        return (int(t_plus), -float(zeta), int(k))
    if mode == PriorityMode.DEMAND_FIRST:
        return (-float(zeta), int(t_plus), int(k))
    if mode == PriorityMode.INDEX_FIRST:
        return (int(k),)
    raise ValueError(f"Unknown priority mode: {mode}")


def allocate_slot_energy(
    claims: Sequence[SlotClaim],
    p_cap_kW: float,
    eta_v: float,
    delta_t_hr: float,
    mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    priority_mode: PriorityMode = PriorityMode.DEADLINE_FIRST,
    eps_cap: float = EPS_CAP_KW,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Allocate accepted request-side energy d_k (kWh) at site u in slot t.

    Parameters
    ----------
    claims : Sequence[SlotClaim]
        Admitted anchored requests competing at site u in slot t (A_{ut}).
    p_cap_kW : float
        Roadside V2V site power limit P^cap (kW).
    eta_v : float
        V2V link efficiency (default 0.92).
    delta_t_hr : float
        Slot duration delta_t = Delta_t / 60 in hours (5/60 h).
    mode : AllocatorMode
        Allocation rule (default: TWO_PASS_WF, Algorithm 1).
    priority_mode : PriorityMode
        Tie-free priority ordering key (default: DEADLINE_FIRST).
    eps_cap : float
        Residual capacity termination tolerance (default 1e-9 kW).

    Returns
    -------
    d_out : dict[int, float]
        Accepted request-side energy d_k (kWh) per request k.
    xi_out : dict[int, float]
        Updated remaining demand xi_{k,t+1} (kWh) per request k.
    """
    if not claims:
        return {}, {}

    # Line 1 of Algorithm 1: clamp remaining demand into [0, zeta_k]
    xi: Dict[int, float] = {
        c.k: min(max(float(c.xi), 0.0), float(c.zeta)) for c in claims
    }
    d: Dict[int, float] = {c.k: 0.0 for c in claims}
    ordered = sorted(
        claims,
        key=lambda c: priority_key(c.k, c.t_plus, c.zeta, priority_mode),
    )
    scale = eta_v * delta_t_hr

    if p_cap_kW <= eps_cap or scale <= 0.0:
        return d, xi

    if mode == AllocatorMode.GREEDY_PRIORITY:
        c_res = float(p_cap_kW)
        for c in ordered:
            if xi[c.k] <= eps_cap or c.power_kW <= 0.0 or c_res <= eps_cap:
                continue
            cap_k = c.power_kW * scale
            alloc = min(xi[c.k], cap_k, c_res * scale)
            d[c.k] = alloc
            xi[c.k] = max(0.0, xi[c.k] - alloc)
            c_res = max(0.0, c_res - alloc / scale)
        return d, xi

    if mode == AllocatorMode.MAX_MIN_FAIR:
        # Equalize satisfaction rate d_k / xi_k iteratively up to per-slot cap
        c_res = float(p_cap_kW)
        rem_h = {c.k: max(0.0, c.power_kW * scale) for c in claims}
        active = [c for c in ordered if xi[c.k] > eps_cap and rem_h[c.k] > eps_cap]
        while c_res > eps_cap and active:
            # Target equal incremental ratio delta_r = Delta_k / xi_k
            denom = sum(xi[c.k] for c in active)
            if denom <= eps_cap:
                break
            max_r = (c_res * scale) / denom
            # Find tightest constraint (either demand exhaustion or headroom)
            limiting_r = min(
                min((xi[c.k] - d[c.k]) / xi[c.k], rem_h[c.k] / xi[c.k])
                for c in active
            )
            step_r = min(max_r, limiting_r)
            if step_r <= 1e-15:
                break
            used_kW = 0.0
            next_active = []
            for c in active:
                inc = min(step_r * xi[c.k], xi[c.k] - d[c.k], rem_h[c.k])
                d[c.k] += inc
                rem_h[c.k] = max(0.0, rem_h[c.k] - inc)
                used_kW += inc / scale
                if (xi[c.k] - d[c.k]) > eps_cap and rem_h[c.k] > eps_cap:
                    next_active.append(c)
            c_res = max(0.0, c_res - used_kW)
            active = next_active
        for c in claims:
            xi[c.k] = max(0.0, xi[c.k] - d[c.k])
        return d, xi

    # Pass 1: proportional base share (Algorithm 1, Pass 1)
    total_p = sum(max(0.0, float(c.power_kW)) for c in claims)
    lam = min(1.0, float(p_cap_kW) / total_p) if total_p > 0.0 else 1.0

    headroom: Dict[int, float] = {}
    for c in claims:
        if c.power_kW > 0.0 and lam > 0.0:
            denom = scale * c.power_kW * lam
            phi_k = min(1.0, xi[c.k] / denom) if denom > 0.0 else 0.0
            d_k = scale * c.power_kW * lam * phi_k
        else:
            d_k = 0.0
        d[c.k] = d_k
        xi[c.k] = max(0.0, xi[c.k] - d_k)
        headroom[c.k] = max(0.0, scale * max(0.0, c.power_kW) - d_k)

    if mode == AllocatorMode.PROP_SHARE_LEGACY:
        return d, xi

    # Pass 2: residual redistribution in priority order (Algorithm 1, Pass 2)
    max_rounds = 1 if mode == AllocatorMode.PROP_RESIDUAL_SINGLE else 4
    for _ in range(max_rounds):
        used_kW = sum(d[c.k] for c in claims) / scale
        c_res = float(p_cap_kW) - used_kW
        if c_res <= eps_cap:
            break
        progress = False
        for c in ordered:
            if xi[c.k] <= eps_cap or c.power_kW <= 0.0 or headroom[c.k] <= eps_cap:
                continue
            delta = min(xi[c.k], headroom[c.k], scale * c_res)
            if delta > eps_cap:
                d[c.k] += delta
                xi[c.k] = max(0.0, xi[c.k] - delta)
                headroom[c.k] = max(0.0, headroom[c.k] - delta)
                c_res = max(0.0, c_res - delta / scale)
                progress = True
                if c_res <= eps_cap:
                    break
        if not progress:
            break

    return d, xi


def jain_fairness_index(ratios: Iterable[float]) -> float:
    """Compute Jain's fairness index (Jain et al., 1984) over satisfaction ratios."""
    arr = np.asarray(list(ratios), dtype=float)
    if arr.size == 0:
        return 1.0
    denom = arr.size * float(np.sum(arr ** 2))
    if denom <= 0.0:
        return 1.0
    return float((np.sum(arr) ** 2) / denom)
