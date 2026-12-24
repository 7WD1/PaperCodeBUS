"""Initialization (S1), dwell-aware variation pool (S4: OP0-OP3), and final relocation (S6).

Implements Sections 4.1, 4.2, 4.4, and 4.5 (Algorithm 3) of the revised manuscript:
- Event-guided initialization (Eq. 21)
- Greedy & proximity-biased initializers (Eqs. 18-19)
- OP0 (rounded SBX), OP1 (segment exchange + offset mutation),
  OP2 (dwell-contact guided insertion, Eqs. 31-33), OP3 (single-parent local bundle)
- Composite perturbation with strength-scaled probabilities (Table 5)
- S6 final-candidate relocation screen (Algorithm 3, Eqs. 46-47)
"""

from __future__ import annotations

from typing import Dict, List, Set, Tuple
import numpy as np

from .evaluator import project_offsets, shift_dwell_schedule
from .instances import ScenarioInstance


def _eligible_slots(
    dwell: np.ndarray,
    inst: ScenarioInstance,
    i: int,
    k: int,
) -> np.ndarray:
    u = int(inst.req_site[k])
    if u < 0 or u >= inst.n_H:
        return np.empty(0, dtype=np.int32)
    t0, t1 = int(inst.req_t_minus[k]), int(inst.req_t_plus[k])
    hits = np.where(dwell[i, t0:t1 + 1] == u)[0]
    return hits + t0


def build_event_guided_solution(
    inst: ScenarioInstance,
    rng: np.random.Generator,
    q_tau_init: float = 0.25,
    q_empty_init: float = 0.10,
    omega_contact: float = 100.0,
    eps_arch: float = 1e-12,
) -> np.ndarray:
    """S1 event-guided constructor (Section 4.1, Eq. 21)."""
    tau = np.zeros(inst.n_I, dtype=np.int32)
    mask_t = rng.random(inst.n_I) < q_tau_init
    if np.any(mask_t):
        tau[mask_t] = rng.integers(-inst.tau_max, inst.tau_max + 1, size=int(np.sum(mask_t)))
    tau = project_offsets(tau, inst)
    dwell, _ = shift_dwell_schedule(inst, tau)

    a = np.full(inst.K, -1, dtype=np.int32)
    p = np.zeros(inst.K, dtype=np.int32)

    occupied: Set[Tuple[int, int]] = set()
    site_load: Dict[Tuple[int, int], float] = {}

    anchored_ids = np.where(inst.is_anchored)[0]
    order = anchored_ids[np.argsort(inst.req_t_plus[anchored_ids], kind="mergesort")]

    dt = inst.delta_t_hr
    for k in order:
        if rng.random() < q_empty_init:
            continue
        u = int(inst.req_site[k])
        if u < 0 or u >= inst.n_H:
            continue
        span = max(int(inst.req_t_plus[k]) - int(inst.req_t_minus[k]), 1)
        scores = []
        slots_by_bus: Dict[int, np.ndarray] = {}
        for i in range(inst.n_I):
            slots = _eligible_slots(dwell, inst, i, k)
            if slots.size == 0:
                continue
            pref = float(np.sum(1.0 + (inst.req_t_plus[k] - slots) / span))
            score = omega_contact * slots.size + pref
            scores.append((-score, i))
            slots_by_bus[i] = slots
        scores.sort()

        for _, i in scores:
            slots = slots_by_bus[i]
            m_ki = int(slots.size)
            denom = inst.delta_P_kW * max(inst.eta_v * dt * m_ki, eps_arch)
            p_prop = int(min(inst.L, max(1, int(np.ceil(inst.req_zeta[k] / denom)))))
            pwr = inst.delta_P_kW * p_prop
            ok = True
            for t in slots:
                t_int = int(t)
                if (i, t_int) in occupied:
                    ok = False
                    break
                if site_load.get((u, t_int), 0.0) + pwr > inst.P_cap_kW + 1e-12:
                    ok = False
                    break
            if ok:
                a[k] = i
                p[k] = p_prop
                for t in slots:
                    t_int = int(t)
                    occupied.add((i, t_int))
                    site_load[(u, t_int)] = site_load.get((u, t_int), 0.0) + pwr
                break

    return np.concatenate([tau, a, p]).astype(np.int32)


def build_greedy_solution(
    inst: ScenarioInstance,
    rng: np.random.Generator,
    discharge_limit_kWh: float = 105.0,
    w_g: int = 5,
    ell_tight: int = 14,
    ell_wide: int = 11,
) -> np.ndarray:
    """S1 greedy seed with 105 kWh (0.30 B) per-bus discharge screen (Section 5.1.2)."""
    tau = rng.integers(-inst.tau_max, inst.tau_max + 1, size=inst.n_I, dtype=np.int32)
    tau = project_offsets(tau, inst)
    dwell, _ = shift_dwell_schedule(inst, tau)

    a = np.full(inst.K, -1, dtype=np.int32)
    p = np.zeros(inst.K, dtype=np.int32)
    rem_allow = np.full(inst.n_I, discharge_limit_kWh, dtype=np.float64)

    anchored_ids = np.where(inst.is_anchored)[0]
    width = np.maximum(1, inst.req_t_plus[anchored_ids] - inst.req_t_minus[anchored_ids] + 1)
    density = inst.req_zeta[anchored_ids] / width
    order = anchored_ids[np.argsort(-density, kind="mergesort")]

    for k in order:
        u = int(inst.req_site[k])
        if u < 0 or u >= inst.n_H:
            continue
        best_i = -1
        best_rem = -1.0
        for i in range(inst.n_I):
            if rem_allow[i] > best_rem and _eligible_slots(dwell, inst, i, k).size > 0:
                best_rem = rem_allow[i]
                best_i = i
        if best_i >= 0 and best_rem >= inst.req_zeta[k] / inst.eta_v * 0.25:
            a[k] = best_i
            span = int(inst.req_t_plus[k]) - int(inst.req_t_minus[k])
            p[k] = ell_tight if span <= w_g else ell_wide
            rem_allow[best_i] = max(0.0, rem_allow[best_i] - inst.req_zeta[k] / inst.eta_v)

    return np.concatenate([tau, a, p]).astype(np.int32)


def build_proximity_solution(
    inst: ScenarioInstance,
    rng: np.random.Generator,
    q_B: float = 0.85,
    q_empty: float = 0.10,
) -> np.ndarray:
    """S1 proximity-biased random initializer (Section 4.1)."""
    tau = project_offsets(
        rng.integers(-inst.tau_max, inst.tau_max + 1, size=inst.n_I, dtype=np.int32),
        inst,
    )
    a = np.full(inst.K, -1, dtype=np.int32)
    p = np.zeros(inst.K, dtype=np.int32)
    for k in range(inst.K):
        if not inst.is_anchored[k]:
            continue
        if rng.random() < q_empty:
            continue
        if rng.random() < q_B:
            a[k] = int(rng.choice(inst.n_I, p=inst.pi_prox[k]))
        else:
            a[k] = int(rng.integers(0, inst.n_I))
        p[k] = int(rng.integers(1, inst.L + 1))
    return np.concatenate([tau, a, p]).astype(np.int32)


def op0_sbx(
    x1: np.ndarray,
    x2: np.ndarray,
    inst: ScenarioInstance,
    rng: np.random.Generator,
    eta_sbx: float = 10.0,
) -> np.ndarray:
    """OP0: rounded simulated binary crossover clipped to parental interval."""
    u = rng.random(x1.shape[0])
    beta = np.where(
        u <= 0.5,
        (2.0 * u) ** (1.0 / (eta_sbx + 1.0)),
        (1.0 / np.maximum(2.0 * (1.0 - u), 1e-12)) ** (1.0 / (eta_sbx + 1.0)),
    )
    child = 0.5 * ((1.0 + beta) * x1 + (1.0 - beta) * x2)
    lo = np.minimum(x1, x2)
    hi = np.maximum(x1, x2)
    return np.rint(np.clip(child, lo, hi)).astype(np.int32)


def op1_segment_exchange(
    x1: np.ndarray,
    x2: np.ndarray,
    inst: ScenarioInstance,
    rng: np.random.Generator,
    p_off: float = 0.20,
    sigma_tau: float = 0.8,
) -> np.ndarray:
    """OP1: contiguous assignment-segment exchange plus Gaussian offset mutation."""
    child = x1.copy()
    n_I, K = inst.n_I, inst.K
    if K > 1:
        start = int(rng.integers(0, K))
        length = int(rng.integers(1, K - start + 1))
        child[n_I + start:n_I + start + length] = x2[n_I + start:n_I + start + length]
    mut_mask = rng.random(n_I) < p_off
    if np.any(mut_mask):
        delta = np.rint(rng.normal(0.0, sigma_tau, size=int(np.sum(mut_mask)))).astype(np.int32)
        child[:n_I][mut_mask] = np.clip(child[:n_I][mut_mask] + delta, -inst.tau_max, inst.tau_max)
    child[:n_I] = project_offsets(child[:n_I], inst)
    return child


def op2_guided_insertion(
    x1: np.ndarray,
    x2: np.ndarray,
    inst: ScenarioInstance,
    rng: np.random.Generator,
    n_try: int = 40,
    e_tok: float = 30.0,
    ell_min: int = 1,
    p_x_op2: float = 0.20,
    guided: bool = True,
) -> np.ndarray:
    """OP2: dwell-contact guided insertion of unserved anchored requests (Eqs. 31-33)."""
    child = x1.copy()
    n_I, K = inst.n_I, inst.K
    tau = project_offsets(child[:n_I], inst)
    child[:n_I] = tau
    a = child[n_I:n_I + K]
    p = child[n_I + K:]

    dwell, _ = shift_dwell_schedule(inst, tau)
    unserved = np.where(inst.is_anchored & ((a < 0) | (p <= 0)))[0]
    rng.shuffle(unserved)

    occupied: Set[Tuple[int, int]] = set()
    site_load: Dict[Tuple[int, int], float] = {}
    for k in range(K):
        if inst.is_anchored[k] and a[k] >= 0 and p[k] > 0:
            u = int(inst.req_site[k])
            if 0 <= u < inst.n_H:
                slots = _eligible_slots(dwell, inst, int(a[k]), k)
                pwr = inst.delta_P_kW * int(p[k])
                for t in slots:
                    occupied.add((int(a[k]), int(t)))
                    site_load[(u, int(t))] = site_load.get((u, int(t)), 0.0) + pwr

    dt = inst.delta_t_hr
    inserted = 0
    max_scan = min(len(unserved), 3 * n_try)
    for k in unserved[:max_scan]:
        if inserted >= n_try:
            break
        u = int(inst.req_site[k])
        if u < 0 or u >= inst.n_H:
            continue
        if not guided:
            i_rand = int(rng.integers(0, n_I))
            a[k] = i_rand
            p[k] = int(rng.integers(ell_min, inst.L + 1))
            inserted += 1
            continue

        span = max(int(inst.req_t_plus[k]) - int(inst.req_t_minus[k]), 1)
        cands = []
        slots_map: Dict[int, np.ndarray] = {}
        for i in range(n_I):
            slots = _eligible_slots(dwell, inst, i, k)
            if slots.size == 0:
                continue
            pref = float(np.sum(1.0 + (inst.req_t_plus[k] - slots) / span))
            cands.append((-pref, i))
            slots_map[i] = slots
        cands.sort()

        for _, i in cands:
            slots = slots_map[i]
            m_ki = int(slots.size)
            ell_cov = int(np.ceil(inst.req_zeta[k] / max(inst.delta_P_kW * inst.eta_v * m_ki * dt, 1e-12)))
            ell_tok = int(np.ceil(inst.req_zeta[k] / e_tok))
            p_prop = int(min(inst.L, max(ell_min, ell_cov, ell_tok)))
            pwr = inst.delta_P_kW * p_prop
            ok = True
            for t in slots:
                t_int = int(t)
                if (i, t_int) in occupied or site_load.get((u, t_int), 0.0) + pwr > inst.P_cap_kW + 1e-12:
                    ok = False
                    break
            if ok:
                a[k] = i
                p[k] = p_prop
                for t in slots:
                    t_int = int(t)
                    occupied.add((i, t_int))
                    site_load[(u, t_int)] = site_load.get((u, t_int), 0.0) + pwr
                inserted += 1
                break

    if rng.random() < p_x_op2 and K > 2:
        pts = sorted(rng.integers(0, K, size=2).tolist())
        child[n_I + pts[0]:n_I + pts[1]] = x2[n_I + pts[0]:n_I + pts[1]]

    return child


def op3_local_bundle(
    x1: np.ndarray,
    inst: ScenarioInstance,
    rng: np.random.Generator,
    n_pol: int = 4,
    q_p: float = 0.45,
    q_a: float = 0.35,
    q_tau: float = 0.20,
    drop_prob: float = 0.25,
) -> np.ndarray:
    """OP3: single-parent bundle of n_pol local moves (Section 4.2)."""
    child = x1.copy()
    n_I, K = inst.n_I, inst.K
    anchored = np.where(inst.is_anchored)[0]
    for _ in range(n_pol):
        u = rng.random()
        if u < q_p and anchored.size > 0:
            k = int(rng.choice(anchored))
            step = int(rng.choice([-2, -1, 1, 2]))
            child[n_I + K + k] = int(np.clip(child[n_I + K + k] + step, 0, inst.L))
        elif u < q_p + q_a and anchored.size > 0:
            k = int(rng.choice(anchored))
            if rng.random() < drop_prob:
                child[n_I + k] = -1
                child[n_I + K + k] = 0
            else:
                child[n_I + k] = int(rng.choice(n_I, p=inst.pi_prox[k]))
                if child[n_I + K + k] == 0:
                    child[n_I + K + k] = int(rng.integers(1, inst.L + 1))
        else:
            i = int(rng.integers(0, n_I))
            step = int(np.rint(rng.normal(0.0, 1.0)))
            child[i] = int(np.clip(child[i] + step, -inst.tau_max, inst.tau_max))
    child[:n_I] = project_offsets(child[:n_I], inst)
    return child


def composite_perturbation(
    x: np.ndarray,
    inst: ScenarioInstance,
    rng: np.random.Generator,
    strength: float = 0.7,
    drop_prob: float = 0.30,
) -> np.ndarray:
    """Strength-scaled composite perturbation (Table 5: S4 strengths)."""
    out = x.copy()
    n_I, K = inst.n_I, inst.K
    p_off = min(0.30, 0.10 * strength)
    p_asg = min(0.15, 0.04 * strength)
    p_pwr = min(0.30, 0.08 * strength)

    m_off = rng.random(n_I) < p_off
    if np.any(m_off):
        out[:n_I][m_off] = np.clip(
            out[:n_I][m_off] + rng.choice([-1, 1], size=int(np.sum(m_off))),
            -inst.tau_max, inst.tau_max,
        )
    out[:n_I] = project_offsets(out[:n_I], inst)

    anchored = np.where(inst.is_anchored)[0]
    m_asg = rng.random(anchored.size) < p_asg
    for k in anchored[m_asg]:
        if rng.random() < drop_prob:
            out[n_I + k] = -1
            out[n_I + K + k] = 0
        else:
            out[n_I + k] = int(rng.choice(n_I, p=inst.pi_prox[k]))

    m_pwr = rng.random(anchored.size) < p_pwr
    for k in anchored[m_pwr]:
        if out[n_I + k] >= 0:
            out[n_I + K + k] = int(np.clip(out[n_I + K + k] + rng.choice([-1, 1]), 1, inst.L))

    return out


def s6_final_relocation(
    x: np.ndarray,
    inst: ScenarioInstance,
    rng: np.random.Generator,
    band_factor: float = 0.999,
    max_receivers: int = 4,
) -> np.ndarray:
    """Algorithm 3: Final-candidate S6 relocation screen (Section 4.5, Eqs. 46-47)."""
    out = x.copy()
    n_I, K = inst.n_I, inst.K
    tau = project_offsets(out[:n_I], inst)
    out[:n_I] = tau
    a = out[n_I:n_I + K]
    p = out[n_I + K:]
    dwell, _ = shift_dwell_schedule(inst, tau)
    dt = inst.delta_t_hr

    # Heuristic headroom cap C_i^heur (Eq. 15)
    W = (inst.s_max - inst.s_min) * inst.B_kWh
    c_heur = np.maximum(inst.chi_0 * W, W * (1.0 - inst.chi_r * inst.round_trips_J))

    # Estimate giver-side loads G_hat_i
    g_hat = np.zeros(n_I, dtype=np.float64)
    req_drain = np.zeros(K, dtype=np.float64)
    for k in range(K):
        if inst.is_anchored[k] and a[k] >= 0 and p[k] > 0:
            i = int(a[k])
            m_ki = int(_eligible_slots(dwell, inst, i, k).size)
            if m_ki > 0:
                est = min(inst.delta_P_kW * int(p[k]) * dt * m_ki, inst.req_zeta[k] / inst.eta_v)
                req_drain[k] = est
                g_hat[i] += est

    overloaded = np.where(g_hat > c_heur)[0]
    for i in overloaded:
        assigned_i = np.where(inst.is_anchored & (a == i) & (p > 0))[0]
        assigned_i = assigned_i[np.argsort(inst.req_zeta[assigned_i], kind="mergesort")]
        for k in assigned_i:
            if g_hat[i] <= c_heur[i]:
                break
            receivers = []
            for j in range(n_I):
                if j == i:
                    continue
                m_kj = int(_eligible_slots(dwell, inst, j, k).size)
                if m_kj == 0:
                    continue
                est_j = min(inst.delta_P_kW * int(p[k]) * dt * m_kj, inst.req_zeta[k] / inst.eta_v)
                if g_hat[j] + est_j <= band_factor * c_heur[j]:
                    receivers.append((j, est_j))
                    if len(receivers) >= max_receivers:
                        break
            if receivers:
                pick_idx = int(rng.integers(0, len(receivers)))
                j_new, est_j = receivers[pick_idx]
                a[k] = j_new
                g_hat[i] -= req_drain[k]
                g_hat[j_new] += est_j
                req_drain[k] = est_j

    return out
