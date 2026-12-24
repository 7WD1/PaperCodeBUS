"""Deterministic slot allocator with residual capacity redistribution (Algorithm 1).

Implements Section 3.4 of the manuscript:
- Deterministic lexicographic priority key rho_k = (t_k^+, -zeta_k, k) (Eq. 3)
- Pass 1: proportional base share under site cap P^cap (Algorithm 1, Pass 1)
- Pass 2: iterated proportional residual water-filling with priority tie-breaking (Algorithm 1, Pass 2)
- Dimensionally consistent energy tolerance eps_E = eta_v * delta_t * eps_cap
- Proposition 1 (work-conserving property)
- Alternative allocators compared in Table 11: one-pass proportional share,
  greedy priority, proportional + 1-pass proportional residual, and max-min fair water-filling.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Sequence, Tuple


class AllocatorMode(str, Enum):
    ONE_PASS_PROP = "one_pass_proportional"
    GREEDY_PRIORITY = "greedy_priority"
    PROP_RESIDUAL_SINGLE = "prop_residual_single"
    TWO_PASS_WF = "two_pass_wf"
    MAX_MIN_FAIR = "max_min_fair"


class PriorityKeyMode(str, Enum):
    DEADLINE_FIRST = "deadline_first"   # rho_k = (t_k^+, -zeta_k, k)  [default]
    DEMAND_FIRST = "demand_first"       # (-zeta_k, t_k^+, k)
    INDEX_FIRST = "index_first"         # (k,)


PriorityMode = PriorityKeyMode


@dataclass
class ActiveClaim:
    """Single bus-request claim admitted at physical site u in slot t."""
    req_id: int
    bus_id: int
    power_kW: float          # P(p_k) bounded by bus battery headroom
    remaining_kWh: float     # xi_{k,t}
    total_demand_kWh: float  # zeta_k
    deadline_slot: int       # t_k^+


def priority_key(claim: ActiveClaim, mode: PriorityKeyMode = PriorityKeyMode.DEADLINE_FIRST) -> Tuple:
    """Deterministic lexicographic priority key rho_k (Section 3.4, Eq. 3)."""
    if mode == PriorityKeyMode.DEADLINE_FIRST:
        return (claim.deadline_slot, -claim.total_demand_kWh, claim.req_id)
    if mode == PriorityKeyMode.DEMAND_FIRST:
        return (-claim.total_demand_kWh, claim.deadline_slot, claim.req_id)
    if mode == PriorityKeyMode.INDEX_FIRST:
        return (claim.req_id,)
    raise ValueError(f"Unknown priority mode: {mode}")


def allocate_site_slot(
    claims: Sequence[ActiveClaim],
    site_cap_kW: float,
    eta_v: float = 0.92,
    delta_t_h: float = 5.0 / 60.0,
    eps_cap: float = 1e-9,
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    priority_mode: PriorityKeyMode = PriorityKeyMode.DEADLINE_FIRST,
) -> Tuple[Dict[int, float], Dict[int, float]]:
    """Allocate slot energy d_{k,t} (request-side kWh) among active claims at one site.

    Parameters
    ----------
    claims : Sequence[ActiveClaim]
        Admitted claims at site u in slot t (already obeying Eq. 9: <= 1 claim per bus).
    site_cap_kW : float
        Shared V2V site power cap P^cap (kW).
    eta_v : float
        V2V link efficiency (0.92).
    delta_t_h : float
        Slot duration in hours (5/60).
    eps_cap : float
        Power tolerance in kW (1e-9); energy tolerance is eps_E = eta_v * delta_t_h * eps_cap (kWh).
    allocator_mode : AllocatorMode
        Allocation rule (default: TWO_PASS_WF, Algorithm 1).
    priority_mode : PriorityKeyMode
        Tie-breaking / priority rule (default: DEADLINE_FIRST, Eq. 3).

    Returns
    -------
    delivered : Dict[int, float]
        Request-side energy d_{k,t} (kWh) accepted by each request in this slot.
    updated_remaining : Dict[int, float]
        Updated remaining demand xi_{k,t+1} (kWh) after this slot.
    """
    if not claims or site_cap_kW <= 0.0:
        return (
            {c.req_id: 0.0 for c in claims},
            {c.req_id: max(0.0, min(c.remaining_kWh, c.total_demand_kWh)) for c in claims},
        )

    factor = eta_v * delta_t_h  # kWh per kW of giver-side power
    eps_E = factor * eps_cap    # dimensionally consistent energy tolerance (kWh)

    # Line 1 of Algorithm 1: clamp remaining demand into [0, zeta_k]
    xi: Dict[int, float] = {
        c.req_id: min(max(c.remaining_kWh, 0.0), c.total_demand_kWh) for c in claims
    }
    d: Dict[int, float] = {c.req_id: 0.0 for c in claims}
    ordered = sorted(claims, key=lambda c: priority_key(c, priority_mode))

    if allocator_mode == AllocatorMode.GREEDY_PRIORITY:
        c_res = site_cap_kW
        for c in ordered:
            if c_res <= eps_cap:
                break
            if xi[c.req_id] <= eps_E or c.power_kW <= 0.0:
                continue
            cap_e = min(c.power_kW, c_res) * factor
            delta = min(xi[c.req_id], cap_e)
            if delta > eps_E:
                d[c.req_id] = delta
                xi[c.req_id] = max(0.0, xi[c.req_id] - delta)
                c_res -= delta / factor
        return d, xi

    if allocator_mode == AllocatorMode.MAX_MIN_FAIR:
        active = [c for c in ordered if xi[c.req_id] > eps_E and c.power_kW > 0.0]
        c_res = site_cap_kW
        cap_rem = {c.req_id: c.power_kW for c in active}
        while active and c_res > eps_cap:
            equal_share = c_res / len(active)
            next_active: List[ActiveClaim] = []
            progressed = False
            for c in active:
                need_kw = xi[c.req_id] / factor
                grant_kw = min(equal_share, cap_rem[c.req_id], need_kw)
                grant_e = grant_kw * factor
                if grant_e > eps_E:
                    d[c.req_id] += grant_e
                    xi[c.req_id] = max(0.0, xi[c.req_id] - grant_e)
                    cap_rem[c.req_id] = max(0.0, cap_rem[c.req_id] - grant_kw)
                    c_res = max(0.0, c_res - grant_kw)
                    progressed = True
                if xi[c.req_id] > eps_E and cap_rem[c.req_id] > eps_cap:
                    next_active.append(c)
            if not progressed:
                break
            active = next_active
        return d, xi

    # Pass 1: proportional base share (Algorithm 1, Pass 1)
    total_p = sum(max(c.power_kW, 0.0) for c in claims)
    lam = min(1.0, site_cap_kW / total_p) if total_p > 0.0 else 1.0
    headroom: Dict[int, float] = {}
    for c in claims:
        if c.power_kW > 0.0 and xi[c.req_id] > eps_E:
            denom = factor * c.power_kW * lam
            phi = min(1.0, xi[c.req_id] / denom) if denom > 0.0 else 0.0
            d1 = denom * phi
        else:
            d1 = 0.0
        d[c.req_id] = d1
        xi[c.req_id] = max(0.0, xi[c.req_id] - d1)
        headroom[c.req_id] = max(0.0, factor * max(c.power_kW, 0.0) - d1)

    if allocator_mode == AllocatorMode.ONE_PASS_PROP:
        return d, xi

    # Pass 2: proportional residual water-filling (Algorithm 1, Pass 2)
    # PROP_RESIDUAL_SINGLE performs exactly 1 proportional residual sweep (may leave secondary
    # truncation residuals); TWO_PASS_WF iterates proportional residual sweeps until convergence
    # with priority key rho_k governing deterministic sweep order and final saturation.
    max_rounds = 1 if allocator_mode == AllocatorMode.PROP_RESIDUAL_SINGLE else len(ordered) + 1
    for _ in range(max_rounds):
        used_kw = sum(d.values()) / factor
        c_res = site_cap_kW - used_kw
        if c_res <= eps_cap:
            break
        eligible = [
            c for c in ordered
            if xi[c.req_id] > eps_E and c.power_kW > 0.0 and headroom[c.req_id] > eps_E
        ]
        if not eligible:
            break
        h_sum = sum(headroom[c.req_id] for c in eligible)
        if h_sum <= eps_E:
            break
        res_energy = c_res * factor
        progressed = False
        for c in eligible:
            if res_energy <= eps_E:
                break
            prop_share = res_energy * (headroom[c.req_id] / h_sum)
            delta = min(xi[c.req_id], headroom[c.req_id], prop_share, res_energy)
            if delta > eps_E:
                d[c.req_id] += delta
                xi[c.req_id] = max(0.0, xi[c.req_id] - delta)
                headroom[c.req_id] = max(0.0, headroom[c.req_id] - delta)
                res_energy = max(0.0, res_energy - delta)
                progressed = True
        if not progressed:
            break

    # Final numerical polish under TWO_PASS_WF guarantees exact Proposition 1 work-conservation
    # even against floating-point proportional rounding residuals.
    if allocator_mode == AllocatorMode.TWO_PASS_WF:
        used_kw = sum(d.values()) / factor
        c_res = site_cap_kW - used_kw
        if c_res > eps_cap:
            for c in ordered:
                if c_res <= eps_cap:
                    break
                if xi[c.req_id] <= eps_E or c.power_kW <= 0.0 or headroom[c.req_id] <= eps_E:
                    continue
                delta = min(xi[c.req_id], headroom[c.req_id], c_res * factor)
                if delta > eps_E:
                    d[c.req_id] += delta
                    xi[c.req_id] = max(0.0, xi[c.req_id] - delta)
                    headroom[c.req_id] = max(0.0, headroom[c.req_id] - delta)
                    c_res = max(0.0, c_res - delta / factor)

    return d, xi


def jain_fairness_index(satisfactions: Sequence[float]) -> float:
    """Jain's fairness index (Jain et al., 1984) over positive-demand requests."""
    vals = [max(0.0, float(v)) for v in satisfactions]
    n = len(vals)
    if n == 0:
        return 1.0
    s1 = sum(vals)
    s2 = sum(v * v for v in vals)
    if s2 <= 0.0:
        return 0.0
    return (s1 * s1) / (n * s2)
