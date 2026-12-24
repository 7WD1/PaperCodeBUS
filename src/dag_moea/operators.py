"""Initialization (S1), dwell-aware variation pool (S4: OP0-OP3), and final relocation (S6).

Implements Sections 4.1, 4.2, 4.4, and 4.5 (Algorithm 3) of the revised manuscript:
- S1 greedy, event-guided (Eq. 22), and proximity-biased initializers (Eqs. 20-21)
- OP0 (rounded SBX), OP1 (contiguous assignment-segment exchange + offset mutation),
  OP2 (dwell-contact guided insertion, Eqs. 33-35), OP3 (single-parent local bundle)
- Strength-scaled composite perturbation (Table 5: c=0.7 ordinary, c=1.2 restarts)
- S6 final-candidate relocation screen (Algorithm 3, Eqs. 46-47)
"""

from __future__ import annotations

from typing import Dict, List, Optional, Set, Tuple
import numpy as np

from .instances import ProblemInstance


def _eligible_slots(dwell: np.ndarray, inst: ProblemInstance, bus_i: int, req_id: int) -> np.ndarray:
    req = inst.requests[req_id]
    if not req.is_anchored:
        return np.empty(0, dtype=int)
    hits = np.where(dwell[bus_i, req.t_start:req.t_end + 1] == req.stop_id)[0]
    return hits + req.t_start


def init_greedy(inst: ProblemInstance, rng: np.random.Generator) -> np.ndarray:
    """S1 greedy constructor ordering requests by demand / window width (Section 4.1)."""
    n_b, K = inst.n_buses, inst.n_requests
    tau = np.zeros(n_b, dtype=int)
    dwell = inst.shifted_dwell_site(tau)
    a = np.full(K, -1, dtype=int)
    p = np.zeros(K, dtype=int)
    rem_allow = np.array([inst.heuristic_headroom(i) for i in range(n_b)], dtype=float)
    occ: Set[Tuple[int, int]] = set()

    anchored = [r for r in inst.requests if r.is_anchored]
    anchored.sort(key=lambda r: -(r.demand_kWh / max(r.t_end - r.t_start + 1, 1)))

    for r in anchored:
        best_i, best_rem, best_slots = -1, -1.0, None
        for i in range(n_b):
            slots = _eligible_slots(dwell, inst, i, r.req_id)
            free_slots = [int(t) for t in slots if (i, int(t)) not in occ]
            if not free_slots:
                continue
            need_g = r.demand_kWh / inst.eta_v
            if rem_allow[i] >= min(need_g, 105.0) and rem_allow[i] > best_rem:
                best_i, best_rem, best_slots = i, rem_allow[i], free_slots
        if best_i >= 0 and best_slots:
            a[r.req_id] = best_i
            m_ki = len(best_slots)
            # Section 4.1 preset power levels (w_g = 5 -> tight: 14, wide: 11)
            win_w = r.t_end - r.t_start + 1
            lvl = min(inst.L_max, 14 if win_w <= 5 else 11)
            p[r.req_id] = lvl
            rem_allow[best_i] = max(0.0, rem_allow[best_i] - min(r.demand_kWh / inst.eta_v, inst.power_from_level(lvl) * inst.delta_t_h * m_ki))
            for t in best_slots:
                occ.add((best_i, t))
    return np.concatenate([tau, a, p])


def init_event_guided(
    inst: ProblemInstance,
    rng: np.random.Generator,
    q_tau_init: float = 0.25,
    q_empty_init: float = 0.10,
    omega_contact: float = 100.0,
) -> np.ndarray:
    """S1 event-guided constructor (Section 4.1, Eq. 22)."""
    n_b, K = inst.n_buses, inst.n_requests
    tau = np.zeros(n_b, dtype=int)
    if inst.tau_max > 0:
        mask = rng.random(n_b) < q_tau_init
        tau[mask] = rng.integers(-inst.tau_max, inst.tau_max + 1, size=int(np.sum(mask)))
    tau = inst.project_offsets(tau)
    dwell = inst.shifted_dwell_site(tau)

    a = np.full(K, -1, dtype=int)
    p = np.zeros(K, dtype=int)
    occ: Set[Tuple[int, int]] = set()
    site_res: Dict[Tuple[int, int], float] = {}

    anchored = sorted([r for r in inst.requests if r.is_anchored], key=lambda r: (r.t_end, r.req_id))
    for r in anchored:
        if rng.random() < q_empty_init:
            continue
        cands = []
        width = max(r.t_end - r.t_start, 1)
        for i in range(n_b):
            slots = _eligible_slots(dwell, inst, i, r.req_id)
            if len(slots) == 0:
                continue
            pref = float(np.sum(1.0 + (r.t_end - slots) / width))
            score = omega_contact * len(slots) + pref
            cands.append((-score, i, slots))
        cands.sort()
        for _, i, slots in cands:
            if any((i, int(t)) in occ for t in slots):
                continue
            m_ki = len(slots)
            lvl = int(np.clip(
                np.ceil(r.demand_kWh / max(inst.delta_P_kW * max(inst.eta_v * inst.delta_t_h * m_ki, 1e-12), 1e-12)),
                1, inst.L_max,
            ))
            pk_kw = inst.power_from_level(lvl)
            if all(site_res.get((r.stop_id, int(t)), 0.0) + pk_kw <= inst.P_site_cap_kW + 1e-9 for t in slots):
                a[r.req_id] = i
                p[r.req_id] = lvl
                for t in slots:
                    occ.add((i, int(t)))
                    site_res[(r.stop_id, int(t))] = site_res.get((r.stop_id, int(t)), 0.0) + pk_kw
                break
    return np.concatenate([tau, a, p])


def init_proximity_random(
    inst: ProblemInstance,
    rng: np.random.Generator,
    q_b: float = 0.85,
    q_empty: float = 0.10,
) -> np.ndarray:
    """S1 proximity-biased random initializer (Section 4.1)."""
    n_b, K = inst.n_buses, inst.n_requests
    tau = rng.integers(-inst.tau_max, inst.tau_max + 1, size=n_b) if inst.tau_max > 0 else np.zeros(n_b, dtype=int)
    tau = inst.project_offsets(tau)
    a = np.full(K, -1, dtype=int)
    p = np.zeros(K, dtype=int)

    for r in inst.requests:
        if not r.is_anchored or rng.random() < q_empty:
            continue
        if rng.random() < q_b:
            row = inst.proximity_matrix[r.req_id]
            a[r.req_id] = int(rng.choice(n_b, p=row / row.sum()))
        else:
            a[r.req_id] = int(rng.integers(0, n_b))
        p[r.req_id] = int(rng.integers(1, inst.L_max + 1))
    return np.concatenate([tau, a, p])


def op0_sbx(p1: np.ndarray, p2: np.ndarray, inst: ProblemInstance, rng: np.random.Generator, eta_sbx: float = 10.0) -> np.ndarray:
    """OP0: rounded simulated binary crossover (Section 4.2.1)."""
    u = rng.random(len(p1))
    beta = np.where(u <= 0.5, (2.0 * u) ** (1.0 / (eta_sbx + 1.0)), (1.0 / np.maximum(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta_sbx + 1.0)))
    child = 0.5 * ((1.0 + beta) * p1 + (1.0 - beta) * p2)
    lo = np.minimum(p1, p2)
    hi = np.maximum(p1, p2)
    child = np.clip(np.rint(child).astype(int), lo, hi)
    n_b = inst.n_buses
    child[:n_b] = inst.project_offsets(child[:n_b])
    return child


def op1_segment_exchange(p1: np.ndarray, p2: np.ndarray, inst: ProblemInstance, rng: np.random.Generator, sigma_tau: float = 0.8) -> np.ndarray:
    """OP1: contiguous assignment-segment exchange + Gaussian offset mutation (Section 4.2.1)."""
    n_b, K = inst.n_buses, inst.n_requests
    child = p1.copy()
    if K >= 2:
        start = int(rng.integers(0, K))
        length = int(rng.integers(1, max(2, K // 3)))
        end = min(K, start + length)
        child[n_b + start:n_b + end] = p2[n_b + start:n_b + end]
        child[n_b + K + start:n_b + K + end] = p2[n_b + K + start:n_b + K + end]
    if inst.tau_max > 0 and rng.random() < 0.20:
        idx = int(rng.integers(0, n_b))
        child[idx] += int(np.rint(rng.normal(0.0, sigma_tau)))
        child[:n_b] = inst.project_offsets(child[:n_b])
    return child


def op2_dwell_guided_insertion(
    p1: np.ndarray,
    p2: np.ndarray,
    inst: ProblemInstance,
    rng: np.random.Generator,
    n_try: int = 40,
    e_tok: float = 30.0,
    l_min: int = 1,
    p_x: float = 0.20,
) -> np.ndarray:
    """OP2: dwell-contact guided insertion of unserved anchored requests (Eqs. 33-35)."""
    n_b, K = inst.n_buses, inst.n_requests
    child = p1.copy()
    child[:n_b] = inst.project_offsets(child[:n_b])
    dwell = inst.shifted_dwell_site(child[:n_b])

    occ: Set[Tuple[int, int]] = set()
    site_res: Dict[Tuple[int, int], float] = {}
    unserved = []
    for r in inst.requests:
        if not r.is_anchored:
            continue
        bi = int(child[n_b + r.req_id])
        if bi >= 0 and int(child[n_b + K + r.req_id]) > 0:
            slots = _eligible_slots(dwell, inst, bi, r.req_id)
            pk_kw = inst.power_from_level(int(child[n_b + K + r.req_id]))
            for t in slots:
                occ.add((bi, int(t)))
                site_res[(r.stop_id, int(t))] = site_res.get((r.stop_id, int(t)), 0.0) + pk_kw
        else:
            unserved.append(r)

    rng.shuffle(unserved)
    inserted = 0
    for r in unserved[:3 * n_try]:
        if inserted >= n_try:
            break
        cands = []
        for i in range(n_b):
            slots = _eligible_slots(dwell, inst, i, r.req_id)
            if len(slots) == 0:
                continue
            if any((i, int(t)) in occ for t in slots):
                continue
            l_cov = int(np.ceil(r.demand_kWh / max(inst.delta_P_kW * inst.eta_v * len(slots) * inst.delta_t_h, 1e-9)))
            l_tok = int(np.ceil(r.demand_kWh / max(e_tok, 1e-9)))
            lvl = int(min(inst.L_max, max(l_min, l_cov, l_tok)))
            pk_kw = inst.power_from_level(lvl)
            if all(site_res.get((r.stop_id, int(t)), 0.0) + pk_kw <= inst.P_site_cap_kW + 1e-9 for t in slots):
                cands.append((int(slots[0]), i, lvl, slots, pk_kw))
        if cands:
            cands.sort()
            _, bi, lvl, slots, pk_kw = cands[0]
            child[n_b + r.req_id] = bi
            child[n_b + K + r.req_id] = lvl
            for t in slots:
                occ.add((bi, int(t)))
                site_res[(r.stop_id, int(t))] = site_res.get((r.stop_id, int(t)), 0.0) + pk_kw
            inserted += 1

    if rng.random() < p_x and K >= 2:
        c1, c2 = sorted(rng.integers(0, K, size=2).tolist())
        child[n_b + c1:n_b + c2] = p2[n_b + c1:n_b + c2]
        child[n_b + K + c1:n_b + K + c2] = p2[n_b + K + c1:n_b + K + c2]
    return child


def op3_local_bundle(
    p1: np.ndarray,
    inst: ProblemInstance,
    rng: np.random.Generator,
    n_pol: int = 4,
) -> np.ndarray:
    """OP3: single-parent bundle of n_pol local moves (Section 4.2.1)."""
    n_b, K = inst.n_buses, inst.n_requests
    anchored = inst.anchored_indices
    child = p1.copy()
    for _ in range(n_pol):
        u = rng.random()
        if u < 0.45 and anchored:
            k = int(rng.choice(anchored))
            if child[n_b + k] >= 0:
                child[n_b + K + k] = int(np.clip(child[n_b + K + k] + int(rng.choice([-1, 1])), 1, inst.L_max))
        elif u < 0.80 and anchored:
            k = int(rng.choice(anchored))
            if rng.random() < 0.25:
                child[n_b + k] = -1
                child[n_b + K + k] = 0
            else:
                row = inst.proximity_matrix[k]
                child[n_b + k] = int(rng.choice(n_b, p=row / row.sum()))
                child[n_b + K + k] = max(1, int(child[n_b + K + k]) or int(rng.integers(4, 12)))
        elif inst.tau_max > 0:
            i = int(rng.integers(0, n_b))
            child[i] += int(np.rint(rng.normal(0.0, 0.8)))
            child[:n_b] = inst.project_offsets(child[:n_b])
    return child


def power_mutation(
    x: np.ndarray,
    inst: ProblemInstance,
    rng: np.random.Generator,
    p_gene: float = 0.18,
) -> np.ndarray:
    """Section 4.2.1 power mutation: nudge active anchored power levels by +/-1 with probability p_gene."""
    n_b, K = inst.n_buses, inst.n_requests
    child = x.copy()
    for k in inst.anchored_indices:
        if child[n_b + k] >= 0 and rng.random() < p_gene:
            child[n_b + K + k] = int(np.clip(child[n_b + K + k] + int(rng.choice([-1, 1])), 1, inst.L_max))
    return child


def deduplicate_proposal(
    x: np.ndarray,
    seen_keys: Set[bytes],
    inst: ProblemInstance,
    rng: np.random.Generator,
    strength: float = 0.7,
) -> np.ndarray:
    """Section 4.1: any post-greedy duplicate receives composite perturbation and offset repair."""
    cand = x.copy()
    key = cand.tobytes()
    attempts = 0
    while key in seen_keys and attempts < 8:
        cand = composite_perturbation(cand, inst, rng, strength=strength)
        cand[:inst.n_buses] = inst.project_offsets(cand[:inst.n_buses])
        key = cand.tobytes()
        attempts += 1
    seen_keys.add(key)
    return cand


def composite_perturbation(
    x: np.ndarray,
    inst: ProblemInstance,
    rng: np.random.Generator,
    strength: float = 0.7,
) -> np.ndarray:
    """Strength-scaled composite perturbation (Table 5: c=0.7 ordinary, c=1.2 restarts)."""
    n_b, K = inst.n_buses, inst.n_requests
    child = x.copy()
    p_tau = min(0.30, 0.10 * strength)
    p_a = min(0.15, 0.04 * strength)
    p_p = min(0.30, 0.08 * strength)

    if inst.tau_max > 0:
        m_tau = rng.random(n_b) < p_tau
        child[:n_b][m_tau] += rng.choice([-1, 1], size=int(np.sum(m_tau)))
        child[:n_b] = inst.project_offsets(child[:n_b])

    anchored = inst.anchored_indices
    if anchored:
        n_edit_a = max(1, int(round(p_a * len(anchored))))
        for k in rng.choice(anchored, size=min(n_edit_a, len(anchored)), replace=False):
            if rng.random() < 0.30:
                child[n_b + k] = -1
                child[n_b + K + k] = 0
            else:
                row = inst.proximity_matrix[k]
                child[n_b + k] = int(rng.choice(n_b, p=row / row.sum()))
                child[n_b + K + k] = max(1, int(child[n_b + K + k]) or int(rng.integers(4, 12)))

        n_edit_p = max(1, int(round(p_p * len(anchored))))
        for k in rng.choice(anchored, size=min(n_edit_p, len(anchored)), replace=False):
            if child[n_b + k] >= 0:
                child[n_b + K + k] = int(np.clip(child[n_b + K + k] + int(rng.choice([-1, 1])), 1, inst.L_max))
    return child


def s6_relocation_screen(
    x: np.ndarray,
    inst: ProblemInstance,
    rng: Optional[np.random.Generator] = None,
    headroom_band: float = 0.999,
    max_receivers: int = 4,
) -> np.ndarray:
    """Algorithm 3: Final-candidate S6 relocation screen (Section 4.5, Eqs. 46-47).

    Scans overloaded-bus requests in ascending demand order, gathers up to `max_receivers=4`
    eligible receiving buses satisfying `loads[j] + g <= 0.999 * caps[j]`, and samples one.
    """
    n_b, K = inst.n_buses, inst.n_requests
    out = x.copy()
    out[:n_b] = inst.project_offsets(out[:n_b])
    dwell = inst.shifted_dwell_site(out[:n_b])
    local_rng = rng if rng is not None else np.random.default_rng(inst.seed)

    caps = np.array([inst.heuristic_headroom(i) for i in range(n_b)], dtype=float)
    loads = np.zeros(n_b, dtype=float)
    bus_reqs: Dict[int, list] = {i: [] for i in range(n_b)}
    for r in inst.requests:
        if not r.is_anchored:
            continue
        bi = int(out[n_b + r.req_id])
        if bi >= 0 and int(out[n_b + K + r.req_id]) > 0:
            slots = _eligible_slots(dwell, inst, bi, r.req_id)
            g = min(inst.power_from_level(int(out[n_b + K + r.req_id])) * inst.delta_t_h * len(slots), r.demand_kWh / inst.eta_v)
            loads[bi] += g
            bus_reqs[bi].append((g, r))

    overloaded = [i for i in range(n_b) if loads[i] > caps[i]]
    for bi in overloaded:
        # Algorithm 3: scan requests in ascending demand order
        for g, r in sorted(bus_reqs[bi], key=lambda pair: (pair[1].demand_kWh, pair[1].req_id)):
            if loads[bi] <= caps[bi]:
                break
            receivers: List[Tuple[int, float]] = []
            pwr_kw = inst.power_from_level(int(out[n_b + K + r.req_id]))
            for j in range(n_b):
                if j == bi:
                    continue
                slots_j = _eligible_slots(dwell, inst, j, r.req_id)
                if len(slots_j) == 0:
                    continue
                # Recompute receiver-side energy load g_j using receiver j's eligible contact slots
                g_j = min(pwr_kw * inst.delta_t_h * len(slots_j), r.demand_kWh / inst.eta_v)
                if loads[j] + g_j <= headroom_band * caps[j]:
                    receivers.append((j, g_j))
                    if len(receivers) >= max_receivers:
                        break
            if receivers:
                pick = int(local_rng.integers(0, len(receivers)))
                chosen_j, chosen_g = receivers[pick]
                out[n_b + r.req_id] = chosen_j
                loads[bi] -= g
                loads[chosen_j] += chosen_g
    return out
