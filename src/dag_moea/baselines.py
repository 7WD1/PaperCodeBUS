"""Faithful runnable implementations of the five matched published baselines (Section 5.1.3, Table 6).

Implements every core mechanism and tuned hyperparameter reported in Table 6:
1. C-NSGA-II (Zhang et al., 2026): fast nondominated sorting + crowding distance, objective-space
   k=5 k-means clustering with forced cross-cluster mating, 40% uniform / 60% two-point crossover,
   and late local search triggered at 30% remaining budget (+/-1, +/-2 power steps).
2. IMOPSO (Wang et al., 2026): k=6 k-means seeding, service prob 0.78, inertia 0.85 -> 0.30,
   c1 = c2 = 1.6, 200-point crowding archive with binary-tournament leaders, 25% max-coverage insertion.
3. VNS-ZP (Cen et al., 2025): four structured neighborhoods N1 (24-req reassignment), N2 (offset +/-2),
   N3 (40-req power +/-6), N4 (perturbation 1.2), 16-round local search with 0.20 drop prob.
4. DLS-TOU (Lu et al., 2025): deadline-ordered label setting (tariff 0.9, distance 0.8, occupancy
   0.02 + cumulative bus load), uniform draw among top-3 nondominated labels, 65% TOU valley retiming,
   and perturbation 0.8.
5. AttnDRL (Ding et al., 2025): lightweight NumPy attention encoder-decoder (d=16, hidden width 24),
   dwell-infeasible bus masking to -inf plus unserved token, genuine REINFORCE policy-gradient updates
   with median baseline (lr=1e-3, capped at 900 updates), infeasible reward -6, 10% greedy episodes.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .allocator import AllocatorMode
from .evaluator import ChronologicalEvaluator
from .instances import ProblemInstance
from .operators import (
    composite_perturbation,
    deduplicate_proposal,
    init_greedy,
    init_proximity_random,
    op2_dwell_guided_insertion,
)
from .solver import ArchiveEntry, dominates, select_operating_plan, update_nondominated


def _pack_result(evaluator: ChronologicalEvaluator, archive: List[ArchiveEntry], fallback: ArchiveEntry) -> Dict[str, object]:
    rep: List[ArchiveEntry] = []
    for e in archive:
        rep, _ = update_nondominated(rep, e, 200)
    op, elig = select_operating_plan(archive if archive else [fallback])
    return {
        "eval_count": evaluator.eval_count,
        "archive_size": len(archive),
        "reporting_front": np.array([e.res.objectives for e in rep], dtype=float) if rep else np.zeros((0, 3)),
        "operating_plan": op.res,
        "eligible": elig,
    }


def _simple_kmeans(points: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 8) -> np.ndarray:
    """Lightweight deterministic k-means in normalized objective or feature space."""
    n = len(points)
    if n <= k:
        return np.arange(n, dtype=int)
    zmin = np.min(points, axis=0)
    span = np.maximum(np.max(points, axis=0) - zmin, 1e-9)
    X = (points - zmin) / span
    centers = X[rng.choice(n, size=k, replace=False)].copy()
    labels = np.zeros(n, dtype=int)
    for _ in range(n_iter):
        dists = np.linalg.norm(X[:, None, :] - centers[None, :, :], axis=2)
        labels = np.argmin(dists, axis=1)
        for c in range(k):
            mask = labels == c
            if np.any(mask):
                centers[c] = np.mean(X[mask], axis=0)
    return labels


def _fast_nondominated_sort_crowding(pop: List[ArchiveEntry]) -> Tuple[np.ndarray, np.ndarray]:
    """Return Pareto rank (0 = best front) and crowding distance for NSGA-II survival."""
    n = len(pop)
    objs = np.array([e.res.objectives for e in pop], dtype=float)
    ranks = np.full(n, n, dtype=int)
    dom_counts = np.zeros(n, dtype=int)
    dom_sets: List[List[int]] = [[] for _ in range(n)]
    fronts: List[List[int]] = [[]]

    for p in range(n):
        for q in range(n):
            if p == q:
                continue
            if dominates(objs[p], objs[q]):
                dom_sets[p].append(q)
            elif dominates(objs[q], objs[p]):
                dom_counts[p] += 1
        if dom_counts[p] == 0:
            ranks[p] = 0
            fronts[0].append(p)

    f_idx = 0
    while f_idx < len(fronts) and fronts[f_idx]:
        nxt: List[int] = []
        for p in fronts[f_idx]:
            for q in dom_sets[p]:
                dom_counts[q] -= 1
                if dom_counts[q] == 0:
                    ranks[q] = f_idx + 1
                    nxt.append(q)
        if nxt:
            fronts.append(nxt)
        f_idx += 1

    cd = np.zeros(n, dtype=float)
    for front in fronts:
        m_len = len(front)
        if m_len <= 2:
            for idx in front:
                cd[idx] = np.inf
            continue
        sub = objs[front]
        for m in range(3):
            order = np.argsort(sub[:, m])
            cd[front[order[0]]] = np.inf
            cd[front[order[-1]]] = np.inf
            span = max(float(sub[order[-1], m] - sub[order[0], m]), 1e-9)
            for j in range(1, m_len - 1):
                cd[front[order[j]]] += (sub[order[j + 1], m] - sub[order[j - 1], m]) / span
    return ranks, cd


def run_c_nsga2(
    inst: ProblemInstance,
    budget: int = 6000,
    seed: int = 10201,
    pop_size: int = 100,
    k_clusters: int = 5,
    uniform_share: float = 0.40,
    late_trigger_rem: float = 0.30,
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
) -> Dict[str, object]:
    """C-NSGA-II (Zhang et al., 2026) — exact Table 6 configuration."""
    rng = np.random.default_rng(seed)
    ev = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)
    n_init = min(pop_size, max(6, budget // 3))
    pop: List[ArchiveEntry] = []
    archive: List[ArchiveEntry] = []

    seen_init: set = set()
    for i in range(n_init):
        raw_x = init_greedy(inst, rng) if i < max(2, n_init // 5) else init_proximity_random(inst, rng)
        x = deduplicate_proposal(raw_x, seen_init, inst, rng)
        e = ArchiveEntry(x, ev.evaluate(x))
        pop.append(e)
        if e.res.feasible:
            archive, _ = update_nondominated(archive, e, 200)

    n_b, K = inst.n_buses, inst.n_requests
    anchored = inst.anchored_indices

    while ev.eval_count < budget:
        objs = np.array([e.res.objectives for e in pop], dtype=float)
        clusters = _simple_kmeans(objs, min(k_clusters, max(2, len(pop) // 2)), rng)
        rem_frac = (budget - ev.eval_count) / max(budget, 1)
        offspring: List[ArchiveEntry] = []
        gen_batch = min(len(pop), budget - ev.eval_count)

        for _ in range(gen_batch):
            if ev.eval_count >= budget:
                break
            i1 = int(rng.integers(0, len(pop)))
            other_idx = np.where(clusters != clusters[i1])[0]
            i2 = int(rng.choice(other_idx)) if len(other_idx) > 0 else int(rng.integers(0, len(pop)))
            p1, p2 = pop[i1].x, pop[i2].x

            if rng.random() < uniform_share:
                mask = rng.random(len(p1)) < 0.5
                child = np.where(mask, p1, p2).copy()
            else:
                c1, c2 = sorted(rng.integers(0, len(p1), size=2).tolist())
                child = p1.copy()
                child[c1:c2 + 1] = p2[c1:c2 + 1]

            child = composite_perturbation(child, inst, rng, strength=0.7)

            e = ArchiveEntry(child, ev.evaluate(child))
            if e.res.feasible:
                archive, _ = update_nondominated(archive, e, 200)

            # Late improving local search triggered at 30% remaining budget (+/-1, +/-2 power steps)
            if rem_frac <= late_trigger_rem and anchored and ev.eval_count < budget:
                nbr = child.copy()
                sel = rng.choice(anchored, size=min(12, len(anchored)), replace=False)
                for k in sel:
                    if nbr[n_b + k] >= 0:
                        step = int(rng.choice([-2, -1, 1, 2]))
                        nbr[n_b + K + k] = int(np.clip(nbr[n_b + K + k] + step, 1, inst.L_max))
                e_nbr = ArchiveEntry(nbr, ev.evaluate(nbr))
                if e_nbr.res.feasible:
                    archive, _ = update_nondominated(archive, e_nbr, 200)
                    if (not e.res.feasible) or dominates(e_nbr.res.objectives, e.res.objectives) or (
                        not dominates(e.res.objectives, e_nbr.res.objectives)
                        and e_nbr.res.f2_unserved_kWh < e.res.f2_unserved_kWh
                    ):
                        e = e_nbr

            offspring.append(e)

        combined = pop + offspring
        ranks, cd = _fast_nondominated_sort_crowding(combined)
        order = sorted(range(len(combined)), key=lambda idx: (ranks[idx], -cd[idx]))
        pop = [combined[idx] for idx in order[:n_init]]

    return _pack_result(ev, archive, pop[0])


def run_imopso(
    inst: ProblemInstance,
    budget: int = 6000,
    seed: int = 10201,
    swarm_size: int = 100,
    k_clusters: int = 6,
    service_prob: float = 0.78,
    w_start: float = 0.85,
    w_end: float = 0.30,
    c1: float = 1.6,
    c2: float = 1.6,
    insertion_rate: float = 0.25,
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
) -> Dict[str, object]:
    """IMOPSO (Wang et al., 2026) — exact Table 6 configuration."""
    rng = np.random.default_rng(seed)
    ev = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)
    n_init = min(swarm_size, max(6, budget // 3))
    n_b, K = inst.n_buses, inst.n_requests

    # k=6 k-means seeding across oversampled proximity-biased pool (Table 6)
    pool_size = max(n_init * 2, k_clusters * 2)
    raw_pool = [init_proximity_random(inst, rng, q_empty=1.0 - service_prob) for _ in range(pool_size)]
    k_eff = min(k_clusters, max(2, pool_size // 2))
    labels = _simple_kmeans(np.array(raw_pool, dtype=float), k_eff, rng)
    cluster_buckets: List[List[int]] = []
    for cid in range(k_eff):
        idxs = np.where(labels == cid)[0].tolist()
        if idxs:
            rng.shuffle(idxs)
            cluster_buckets.append(idxs)
    selected_idx: List[int] = []
    ptr = 0
    while len(selected_idx) < n_init and cluster_buckets:
        b = cluster_buckets[ptr % len(cluster_buckets)]
        if b:
            selected_idx.append(b.pop())
            ptr += 1
        else:
            cluster_buckets.pop(ptr % len(cluster_buckets))
    seeded_pool = [raw_pool[idx] for idx in selected_idx]

    particles: List[np.ndarray] = []
    vel: List[np.ndarray] = []
    pbest: List[ArchiveEntry] = []
    archive: List[ArchiveEntry] = []

    for x in seeded_pool:
        e = ArchiveEntry(x.copy(), ev.evaluate(x))
        particles.append(x.astype(float))
        vel.append(np.zeros_like(x, dtype=float))
        pbest.append(e)
        if e.res.feasible:
            archive, _ = update_nondominated(archive, e, 200)

    while ev.eval_count < budget:
        frac = ev.eval_count / max(budget, 1)
        w = w_start + (w_end - w_start) * frac
        # Binary-tournament crowding-archive leader selection
        if len(archive) >= 2:
            _, cd = _fast_nondominated_sort_crowding(archive)
        else:
            cd = np.ones(len(archive), dtype=float)

        for i in range(n_init):
            if ev.eval_count >= budget:
                break
            if len(archive) >= 2 and len(cd) >= 2:
                m_cd = min(len(archive), len(cd))
                a1, a2 = rng.integers(0, m_cd, size=2)
                gbest = archive[int(a1 if cd[a1] >= cd[a2] else a2)].x
            elif archive:
                gbest = archive[0].x
            else:
                gbest = pbest[i].x

            r1, r2 = rng.random(len(particles[i])), rng.random(len(particles[i]))
            vel[i] = w * vel[i] + c1 * r1 * (pbest[i].x - particles[i]) + c2 * r2 * (gbest - particles[i])
            pos = np.rint(particles[i] + vel[i]).astype(int)
            pos[:n_b] = inst.project_offsets(pos[:n_b])
            pos[n_b:n_b + K] = np.clip(pos[n_b:n_b + K], -1, n_b - 1)
            pos[n_b + K:] = np.clip(pos[n_b + K:], 0, inst.L_max)

            if rng.random() < insertion_rate:
                pos = op2_dwell_guided_insertion(pos, gbest, inst, rng, n_try=20)
            particles[i] = pos.astype(float)
            e = ArchiveEntry(pos.copy(), ev.evaluate(pos))
            if e.res.feasible:
                archive, _ = update_nondominated(archive, e, 200)
                if dominates(e.res.objectives, pbest[i].res.objectives):
                    pbest[i] = e

    return _pack_result(ev, archive, pbest[0])


def run_vns_zp(
    inst: ProblemInstance,
    budget: int = 6000,
    seed: int = 10201,
    n1_reqs: int = 24,
    n2_offset: int = 2,
    n3_reqs: int = 40,
    n3_power_step: int = 6,
    n4_strength: float = 1.2,
    local_rounds: int = 16,
    drop_prob: float = 0.20,
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
) -> Dict[str, object]:
    """VNS-ZP (Cen et al., 2025) — exact Table 6 multi-neighborhood VNS."""
    rng = np.random.default_rng(seed)
    ev = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)
    n_b, K = inst.n_buses, inst.n_requests
    anchored = inst.anchored_indices

    cur_x = init_greedy(inst, rng)
    cur = ArchiveEntry(cur_x, ev.evaluate(cur_x))
    archive: List[ArchiveEntry] = [cur] if cur.res.feasible else []

    def _shake(x: np.ndarray, k_nbr: int) -> np.ndarray:
        cand = x.copy()
        if k_nbr == 0 and anchored:  # N1: 24-request reassignment
            sel = rng.choice(anchored, size=min(n1_reqs, len(anchored)), replace=False)
            for rid in sel:
                if rng.random() < drop_prob:
                    cand[n_b + rid] = -1
                    cand[n_b + K + rid] = 0
                else:
                    row = inst.proximity_matrix[rid]
                    cand[n_b + rid] = int(rng.choice(n_b, p=row / row.sum()))
                    cand[n_b + K + rid] = max(1, int(cand[n_b + K + rid]) or int(rng.integers(4, 12)))
        elif k_nbr == 1:  # N2: offset +/-2 slots
            b_sel = rng.choice(n_b, size=max(1, n_b // 5), replace=False)
            cand[b_sel] += rng.integers(-n2_offset, n2_offset + 1, size=len(b_sel))
            cand[:n_b] = inst.project_offsets(cand[:n_b])
        elif k_nbr == 2 and anchored:  # N3: 40-request power +/-6 levels
            sel = rng.choice(anchored, size=min(n3_reqs, len(anchored)), replace=False)
            for rid in sel:
                if cand[n_b + rid] >= 0:
                    step = int(rng.integers(-n3_power_step, n3_power_step + 1))
                    cand[n_b + K + rid] = int(np.clip(cand[n_b + K + rid] + step, 1, inst.L_max))
        else:  # N4: composite perturbation strength 1.2
            cand = composite_perturbation(cand, inst, rng, strength=n4_strength)
        return cand

    while ev.eval_count < budget:
        k_nbr = 0
        while k_nbr < 4 and ev.eval_count < budget:
            shaken = _shake(cur.x, k_nbr)
            best_local = ArchiveEntry(shaken, ev.evaluate(shaken))
            if best_local.res.feasible:
                archive, _ = update_nondominated(archive, best_local, 200)
            for _ in range(min(local_rounds, budget - ev.eval_count)):
                cand = _shake(best_local.x, int(rng.integers(0, 3)))
                e = ArchiveEntry(cand, ev.evaluate(cand))
                if e.res.feasible:
                    archive, _ = update_nondominated(archive, e, 200)
                    if dominates(e.res.objectives, best_local.res.objectives) or (
                        not dominates(best_local.res.objectives, e.res.objectives) and e.res.f2_unserved_kWh < best_local.res.f2_unserved_kWh
                    ):
                        best_local = e
            if best_local.res.feasible and (
                dominates(best_local.res.objectives, cur.res.objectives)
                or best_local.res.f2_unserved_kWh < cur.res.f2_unserved_kWh
            ):
                cur = best_local
                k_nbr = 0
            else:
                k_nbr += 1

    return _pack_result(ev, archive, cur)


def run_dls_tou(
    inst: ProblemInstance,
    budget: int = 6000,
    seed: int = 10201,
    w_tariff: float = 0.9,
    w_dist: float = 0.8,
    w_occ: float = 0.02,
    valley_retiming_share: float = 0.65,
    perturbation: float = 0.8,
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
) -> Dict[str, object]:
    """DLS-TOU (Lu et al., 2025) — deadline-ordered label setting with TOU valley retiming."""
    rng = np.random.default_rng(seed)
    ev = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)
    n_b, K = inst.n_buses, inst.n_requests
    anchored_sorted = sorted([r for r in inst.requests if r.is_anchored], key=lambda r: (r.t_end, -r.demand_kWh, r.req_id))
    valley_slots = inst.pi_bus <= float(np.percentile(inst.pi_bus, 35))
    archive: List[ArchiveEntry] = []
    best_entry: ArchiveEntry | None = None

    def _construct_label_setting() -> np.ndarray:
        tau = np.zeros(n_b, dtype=int)
        # 65% TOU valley retiming: bias bus offsets to maximize valley dwell alignment
        for i in range(n_b):
            if rng.random() < valley_retiming_share:
                best_sh, best_sc = 0, -1e9
                for sh in range(-inst.tau_max, inst.tau_max + 1):
                    t_test = tau.copy()
                    t_test[i] = sh
                    dw = inst.shifted_dwell_site(t_test)[i]
                    sc = float(np.sum((dw >= 0) & valley_slots)) - 0.001 * abs(inst.w_wait[i] * sh)
                    if sc > best_sc:
                        best_sc, best_sh = sc, sh
                tau[i] = best_sh
        tau = inst.project_offsets(tau)
        dwell = inst.shifted_dwell_site(tau)
        a = np.full(K, -1, dtype=int)
        p = np.zeros(K, dtype=int)
        bus_load = np.zeros(n_b, dtype=float)

        for r in anchored_sorted:
            labels: List[Tuple[float, float, int, int]] = []
            for i in range(n_b):
                slots = [t for t in range(r.t_start, r.t_end + 1) if dwell[i, t] == r.stop_id]
                if not slots:
                    continue
                avg_tariff = float(np.mean(inst.pi_bus[slots]))
                dist_pen = 1.0 - float(inst.proximity_matrix[r.req_id, i])
                score = w_tariff * avg_tariff + w_dist * dist_pen + w_occ * bus_load[i]
                lvl = int(np.clip(np.ceil(r.demand_kWh / max(inst.delta_P_kW * inst.eta_v * inst.delta_t_h * len(slots), 1e-6)), 1, inst.L_max))
                labels.append((score, float(len(slots)), i, lvl))
            if labels:
                # Extract 2D nondominated labels minimizing (score, -n_slots) per Table 6
                nd_labels = []
                for idx_a, (sc_a, sl_a, i_a, lvl_a) in enumerate(labels):
                    is_dom = False
                    for idx_b, (sc_b, sl_b, _, _) in enumerate(labels):
                        if idx_a != idx_b and sc_b <= sc_a + 1e-12 and sl_b >= sl_a - 1e-12 and (sc_b < sc_a - 1e-12 or sl_b > sl_a + 1e-12):
                            is_dom = True
                            break
                    if not is_dom:
                        nd_labels.append((sc_a, sl_a, i_a, lvl_a))
                nd_labels.sort(key=lambda t: (t[0], -t[1]))
                top = nd_labels[:min(3, len(nd_labels))]
                chosen = top[int(rng.integers(0, len(top)))]
                a[r.req_id] = chosen[2]
                p[r.req_id] = chosen[3]
                bus_load[chosen[2]] += r.demand_kWh
        return np.concatenate([tau, a, p])

    while ev.eval_count < budget:
        if best_entry is None or rng.random() < 0.35:
            cand = _construct_label_setting()
        else:
            cand = composite_perturbation(best_entry.x, inst, rng, strength=perturbation)
        e = ArchiveEntry(cand, ev.evaluate(cand))
        if best_entry is None:
            best_entry = e
        if e.res.feasible:
            archive, admitted = update_nondominated(archive, e, 200)
            if admitted or e.res.f2_unserved_kWh < best_entry.res.f2_unserved_kWh:
                best_entry = e

    return _pack_result(ev, archive, best_entry)


def run_attndrl(
    inst: ProblemInstance,
    budget: int = 6000,
    seed: int = 10201,
    lr: float = 1e-3,
    attn_dim: int = 16,
    hidden_dim: int = 24,
    gradient_updates: int = 900,
    greedy_share: float = 0.10,
    infeasible_reward: float = -6.0,
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
) -> Dict[str, object]:
    """AttnDRL (Ding et al., 2025) — exact Table 6 attention encoder-decoder + REINFORCE.

    - Uses attention width d = 16 and feed-forward hidden width = 24.
    - Masks dwell-infeasible buses to -inf while keeping an explicit unserved token (action index n_b).
    - Computes genuine REINFORCE policy gradients grad_theta log pi_theta(a_k | s_k) * (R - b_med)
      with learning rate lr = 1e-3, capped at gradient_updates = 900 updates.
    - Every episode consumes 1 simulator evaluation; gradient updates execute outside eval_count.
    """
    rng = np.random.default_rng(seed)
    ev = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)
    n_b, K = inst.n_buses, inst.n_requests
    anchored = [r for r in inst.requests if r.is_anchored]

    # Bus static encoder features (n_b x 4): route frac, round trips, waiting coeff, mean dwell density
    bus_raw = np.column_stack([
        inst.bus_route / max(inst.n_routes, 1),
        inst.bus_round_trips / max(float(np.max(inst.bus_round_trips)), 1.0),
        inst.w_wait / max(float(np.max(np.abs(inst.w_wait))), 1.0),
        np.mean(inst.base_dwell_site >= 0, axis=1),
    ])
    # Request query features (4 dims): demand, start frac, end frac, site frac
    W_enc1 = rng.normal(0.0, np.sqrt(2.0 / 4.0), size=(4, hidden_dim))
    b_enc1 = np.zeros(hidden_dim, dtype=float)
    W_key = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, attn_dim))
    W_q1 = rng.normal(0.0, np.sqrt(2.0 / 4.0), size=(4, hidden_dim))
    W_query = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, attn_dim))
    n_offsets = 2 * inst.tau_max + 1
    W_tau = rng.normal(0.0, np.sqrt(1.0 / hidden_dim), size=(hidden_dim, n_offsets))
    unserved_logit = np.array([-0.5], dtype=float)

    req_feats = np.zeros((len(anchored), 4), dtype=float)
    for idx, r in enumerate(anchored):
        req_feats[idx] = [
            r.demand_kWh / 50.0,
            r.t_start / max(inst.n_slots, 1),
            r.t_end / max(inst.n_slots, 1),
            r.stop_id / max(inst.n_sites, 1),
        ]

    rewards_hist: List[float] = []
    archive: List[ArchiveEntry] = []
    fallback: ArchiveEntry | None = None
    n_grad_updates = 0
    inv_sqrt_d = 1.0 / np.sqrt(max(attn_dim, 1))
    offset_vals = np.arange(-inst.tau_max, inst.tau_max + 1, dtype=int)

    while ev.eval_count < budget:
        is_greedy = rng.random() < greedy_share
        # Encoder forward: Bus features -> hidden_dim (ReLU) -> keys (n_b x attn_dim) & offset logits
        z_bus = bus_raw @ W_enc1 + b_enc1
        h_bus = np.maximum(0.0, z_bus)
        keys = h_bus @ W_key  # (n_b, attn_dim)
        tau_logits = h_bus @ W_tau  # (n_b, n_offsets)

        # Sample whole-duty offsets tau from learned bus policy head and project to headway bounds
        tau = np.zeros(n_b, dtype=int)
        tau_probs = np.zeros((n_b, n_offsets), dtype=float)
        tau_acts = np.zeros(n_b, dtype=int)
        if inst.tau_max > 0:
            shifted_l = tau_logits - np.max(tau_logits, axis=1, keepdims=True)
            exps_t = np.exp(np.clip(shifted_l, -30.0, 0.0))
            tau_probs = exps_t / np.maximum(np.sum(exps_t, axis=1, keepdims=True), 1e-12)
            for i in range(n_b):
                act_t = int(np.argmax(tau_probs[i])) if is_greedy else int(rng.choice(n_offsets, p=tau_probs[i]))
                tau_acts[i] = act_t
                tau[i] = int(offset_vals[act_t])
            tau = inst.project_offsets(tau)

        # Compute offset-dependent dwell contacts so infeasible masking reflects projected dwells
        dwell_tau = inst.shifted_dwell_site(tau)

        # Query forward for all anchored requests: (n_anch, hidden_dim) -> (n_anch, attn_dim)
        z_req = req_feats @ W_q1
        h_req = np.maximum(0.0, z_req)
        queries = h_req @ W_query  # (n_anch, attn_dim)
        raw_scores = (queries @ keys.T) * inv_sqrt_d  # (n_anch, n_b)

        a = np.full(K, -1, dtype=int)
        p = np.zeros(K, dtype=int)

        chosen_actions: List[Tuple[int, int, np.ndarray]] = []  # (idx, act, probs)
        for idx, r in enumerate(anchored):
            cnts = np.sum(dwell_tau[:, r.t_start:r.t_end + 1] == r.stop_id, axis=1)
            logits = np.full(n_b + 1, -np.inf, dtype=float)
            valid_buses = cnts > 0
            if np.any(valid_buses):
                logits[:n_b][valid_buses] = raw_scores[idx, valid_buses]
            logits[n_b] = float(unserved_logit[0])  # explicit unserved token

            finite_max = float(np.max(logits[np.isfinite(logits)]))
            exps = np.where(np.isfinite(logits), np.exp(np.clip(logits - finite_max, -30.0, 0.0)), 0.0)
            probs = exps / max(float(np.sum(exps)), 1e-12)

            if is_greedy:
                act = int(np.argmax(probs))
            else:
                act = int(rng.choice(n_b + 1, p=probs))

            if act < n_b:
                a[r.req_id] = act
                m_slots = max(1, int(cnts[act]))
                p[r.req_id] = int(np.clip(
                    np.ceil(r.demand_kWh / max(inst.delta_P_kW * inst.eta_v * inst.delta_t_h * m_slots, 1e-6)),
                    1, inst.L_max,
                ))
            if np.any(valid_buses):
                chosen_actions.append((idx, act, probs))

        x = np.concatenate([tau, a, p])
        res = ev.evaluate(x)
        entry = ArchiveEntry(x, res)
        if fallback is None:
            fallback = entry
        if res.feasible:
            archive, _ = update_nondominated(archive, entry, 200)
            reward = res.delivery_share - 0.5 * max(0.0, res.cost_ratio - 1.0) - 0.01 * max(0.0, res.delta_wait_s)
        else:
            reward = infeasible_reward

        rewards_hist.append(reward)
        # Full REINFORCE backprop through offset head, attention projections, and encoder/query MLPs
        if (not is_greedy) and n_grad_updates < gradient_updates and len(rewards_hist) >= 4 and (chosen_actions or inst.tau_max > 0):
            baseline = float(np.median(rewards_hist[-64:]))
            adv = float(np.clip(reward - baseline, -2.0, 2.0))
            if abs(adv) > 1e-9:
                gW_query = np.zeros_like(W_query)
                gW_key = np.zeros_like(W_key)
                gW_q1 = np.zeros_like(W_q1)
                gW_enc1 = np.zeros_like(W_enc1)
                gb_enc1 = np.zeros_like(b_enc1)
                gW_tau = np.zeros_like(W_tau)
                g_unserv = 0.0

                if chosen_actions:
                    sample_steps = chosen_actions if len(chosen_actions) <= 48 else [
                        chosen_actions[int(j)] for j in rng.choice(len(chosen_actions), size=48, replace=False)
                    ]
                    inv_steps = 1.0 / len(sample_steps)
                    for idx, act, probs in sample_steps:
                        d_logit = -probs.copy()
                        d_logit[act] += 1.0
                        d_bus = d_logit[:n_b] * inv_sqrt_d * inv_steps  # (n_b,)
                        d_q = d_bus @ keys                              # (attn_dim,)
                        gW_query += np.outer(h_req[idx], d_q)
                        d_h_req = (W_query @ d_q) * (z_req[idx] > 0.0)
                        gW_q1 += np.outer(req_feats[idx], d_h_req)

                        d_keys = np.outer(d_bus, queries[idx])          # (n_b, attn_dim)
                        gW_key += h_bus.T @ d_keys
                        d_h_bus = (d_keys @ W_key.T) * (z_bus > 0.0)    # (n_b, hidden_dim)
                        gW_enc1 += bus_raw.T @ d_h_bus
                        gb_enc1 += np.sum(d_h_bus, axis=0)
                        g_unserv += float(d_logit[n_b]) * inv_steps

                if inst.tau_max > 0:
                    d_tau = -tau_probs.copy()
                    for i in range(n_b):
                        d_tau[i, tau_acts[i]] += 1.0
                    d_tau /= max(n_b, 1)
                    gW_tau += h_bus.T @ d_tau
                    d_h_bus_t = (d_tau @ W_tau.T) * (z_bus > 0.0)
                    gW_enc1 += bus_raw.T @ d_h_bus_t
                    gb_enc1 += np.sum(d_h_bus_t, axis=0)

                step = lr * adv
                W_query += step * np.clip(gW_query, -5.0, 5.0)
                W_key += step * np.clip(gW_key, -5.0, 5.0)
                W_q1 += step * np.clip(gW_q1, -5.0, 5.0)
                W_enc1 += step * np.clip(gW_enc1, -5.0, 5.0)
                b_enc1 += step * np.clip(gb_enc1, -5.0, 5.0)
                W_tau += step * np.clip(gW_tau, -5.0, 5.0)
                unserved_logit[0] += step * float(np.clip(g_unserv, -5.0, 5.0))
            n_grad_updates += 1

    out = _pack_result(ev, archive, fallback)
    out["n_grad_updates"] = n_grad_updates
    out["final_W_enc1_norm"] = float(np.linalg.norm(W_enc1))
    return out
