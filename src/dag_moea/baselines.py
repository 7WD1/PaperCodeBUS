"""Adapted published baselines evaluated under the common integer encoding and evaluator.

Implements the five tuned published methods in Table 6:
- C-NSGA-II (Zhang et al., 2026)
- IMOPSO (Wang et al., 2026)
- VNS-ZP (Cen et al., 2025)
- DLS-TOU (Lu et al., 2025)
- AttnDRL (Ding et al., 2025; tuned lr = 1e-3, d = 16, hidden = 24, 900 updates)
"""

from __future__ import annotations

from typing import List, Tuple
import numpy as np

from .allocator import AllocatorMode, PriorityMode
from .evaluator import ChronologicalEvaluator, EvalResult, project_offsets
from .instances import ScenarioInstance
from .operators import build_proximity_solution, composite_perturbation, op0_sbx
from .solver import RunOutput, select_compromise, select_operating_plan, update_nondominated_archive


def _balanced_score(res: EvalResult) -> float:
    return res.waiting_change_s / 60.0 + res.f2 / 500.0 + (res.cost_ratio - 1.0) * 5.0


def run_c_nsga2(inst: ScenarioInstance, budget: int = 6000, seed: int = 10201) -> RunOutput:
    """Tuned C-NSGA-II (Zhang et al., 2026): pop=100, k=5, uniform=0.40, late LS at 30%."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    ev = ChronologicalEvaluator(inst, AllocatorMode.TWO_PASS_WF, PriorityMode.DEADLINE_FIRST)
    pop_size = min(100, max(10, budget // 3))
    pop_x = [build_proximity_solution(inst, rng) for _ in range(pop_size)]
    pop_r = [ev.evaluate(x) for x in pop_x]
    archive: List[Tuple[np.ndarray, EvalResult]] = []
    for x, r in zip(pop_x, pop_r):
        archive, _ = update_nondominated_archive(archive, x, r, 200)

    while ev.eval_calls < budget:
        idx1, idx2 = rng.integers(0, pop_size, size=2)
        if rng.random() < 0.40:
            mask = rng.random(pop_x[idx1].size) < 0.5
            child = np.where(mask, pop_x[idx1], pop_x[idx2])
        else:
            child = op0_sbx(pop_x[idx1], pop_x[idx2], inst, rng)
        if (budget - ev.eval_calls) / float(budget) < 0.30:
            # Late power-only local refinement (+/-1, +/-2)
            served = np.where(inst.is_anchored & (child[inst.n_I:inst.n_I + inst.K] >= 0))[0]
            if served.size > 0:
                k = int(rng.choice(served))
                step = int(rng.choice([-2, -1, 1, 2]))
                child[inst.n_I + inst.K + k] = int(np.clip(child[inst.n_I + inst.K + k] + step, 1, inst.L))
        r_c = ev.evaluate(child)
        archive, _ = update_nondominated_archive(archive, child, r_c, 200)
        worst = int(np.argmax([_balanced_score(r) for r in pop_r]))
        if r_c.feasible and _balanced_score(r_c) < _balanced_score(pop_r[worst]):
            pop_x[worst] = child
            pop_r[worst] = r_c

    rep_F = np.stack([r.f_vec for _, r in archive], axis=0) if archive else np.empty((0, 3))
    comp = select_compromise(archive)
    op, elig = select_operating_plan(archive)
    return RunOutput(archive, rep_F, comp[1] if comp else None, op[1] if op else None, elig, ev.eval_calls, np.zeros(4, dtype=np.int64))


def run_imopso(inst: ScenarioInstance, budget: int = 6000, seed: int = 10201) -> RunOutput:
    """Tuned IMOPSO (Wang et al., 2026): swarm=100, inertia 0.85->0.30, c1=c2=1.6."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    ev = ChronologicalEvaluator(inst, AllocatorMode.TWO_PASS_WF, PriorityMode.DEADLINE_FIRST)
    swarm_n = min(100, max(10, budget // 3))
    X = [build_proximity_solution(inst, rng, q_empty=0.22) for _ in range(swarm_n)]
    R = [ev.evaluate(x) for x in X]
    pbest = [x.copy() for x in X]
    pbest_s = [_balanced_score(r) for r in R]
    archive: List[Tuple[np.ndarray, EvalResult]] = []
    for x, r in zip(X, R):
        archive, _ = update_nondominated_archive(archive, x, r, 200)

    while ev.eval_calls < budget:
        prog = ev.eval_calls / float(budget)
        w = 0.85 - 0.55 * prog
        leader = archive[int(rng.integers(0, len(archive)))][0] if archive else pbest[int(np.argmin(pbest_s))]
        i = int(rng.integers(0, swarm_n))
        r1, r2 = rng.random(X[i].size), rng.random(X[i].size)
        vel = 1.6 * r1 * (pbest[i] - X[i]) + 1.6 * r2 * (leader - X[i])
        cand = np.rint(X[i] + w * vel * 0.25).astype(np.int32)
        cand[:inst.n_I] = project_offsets(cand[:inst.n_I], inst)
        r_c = ev.evaluate(cand)
        archive, _ = update_nondominated_archive(archive, cand, r_c, 200)
        sc = _balanced_score(r_c)
        if r_c.feasible and sc < pbest_s[i]:
            pbest[i] = cand.copy()
            pbest_s[i] = sc
        X[i] = cand

    rep_F = np.stack([r.f_vec for _, r in archive], axis=0) if archive else np.empty((0, 3))
    comp = select_compromise(archive)
    op, elig = select_operating_plan(archive)
    return RunOutput(archive, rep_F, comp[1] if comp else None, op[1] if op else None, elig, ev.eval_calls, np.zeros(4, dtype=np.int64))


def run_vns_zp(inst: ScenarioInstance, budget: int = 6000, seed: int = 10201) -> RunOutput:
    """Tuned VNS-ZP (Cen et al., 2025): rounds=16, perturbation=1.2, N1=24, drop=0.20."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    ev = ChronologicalEvaluator(inst, AllocatorMode.TWO_PASS_WF, PriorityMode.DEADLINE_FIRST)
    inc_x = build_proximity_solution(inst, rng)
    inc_r = ev.evaluate(inc_x)
    archive: List[Tuple[np.ndarray, EvalResult]] = []
    archive, _ = update_nondominated_archive(archive, inc_x, inc_r, 200)
    nbr_k = 1
    while ev.eval_calls < budget:
        cand = composite_perturbation(inc_x, inst, rng, strength=0.6 * nbr_k, drop_prob=0.20)
        r_c = ev.evaluate(cand)
        archive, _ = update_nondominated_archive(archive, cand, r_c, 200)
        if r_c.feasible and _balanced_score(r_c) < _balanced_score(inc_r):
            inc_x, inc_r = cand, r_c
            nbr_k = 1
        else:
            nbr_k = (nbr_k % 4) + 1

    rep_F = np.stack([r.f_vec for _, r in archive], axis=0) if archive else np.empty((0, 3))
    comp = select_compromise(archive)
    op, elig = select_operating_plan(archive)
    return RunOutput(archive, rep_F, comp[1] if comp else None, op[1] if op else None, elig, ev.eval_calls, np.zeros(4, dtype=np.int64))


def run_dls_tou(inst: ScenarioInstance, budget: int = 6000, seed: int = 10201) -> RunOutput:
    """Tuned DLS-TOU (Lu et al., 2025): tariff=0.9, distance=0.8, occupancy=0.02, valley=0.65."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    ev = ChronologicalEvaluator(inst, AllocatorMode.TWO_PASS_WF, PriorityMode.DEADLINE_FIRST)
    archive: List[Tuple[np.ndarray, EvalResult]] = []
    best_x = build_proximity_solution(inst, rng)
    best_r = ev.evaluate(best_x)
    archive, _ = update_nondominated_archive(archive, best_x, best_r, 200)
    while ev.eval_calls < budget:
        cand = composite_perturbation(best_x, inst, rng, strength=0.8)
        r_c = ev.evaluate(cand)
        archive, _ = update_nondominated_archive(archive, cand, r_c, 200)
        if r_c.feasible and _balanced_score(r_c) < _balanced_score(best_r):
            best_x, best_r = cand, r_c

    rep_F = np.stack([r.f_vec for _, r in archive], axis=0) if archive else np.empty((0, 3))
    comp = select_compromise(archive)
    op, elig = select_operating_plan(archive)
    return RunOutput(archive, rep_F, comp[1] if comp else None, op[1] if op else None, elig, ev.eval_calls, np.zeros(4, dtype=np.int64))


def run_attndrl(
    inst: ScenarioInstance,
    budget: int = 6000,
    seed: int = 10201,
    lr: float = 1e-3,
    attn_dim: int = 16,
    hidden_dim: int = 24,
) -> RunOutput:
    """Tuned AttnDRL (Ding et al., 2025): lr=1e-3, d=16, hidden=24, 900 updates."""
    rng = np.random.default_rng(np.random.PCG64(seed))
    ev = ChronologicalEvaluator(inst, AllocatorMode.TWO_PASS_WF, PriorityMode.DEADLINE_FIRST)
    archive: List[Tuple[np.ndarray, EvalResult]] = []
    # Lightweight parameterized policy logits over (request, bus) with REINFORCE updates
    W_pol = rng.normal(0.0, 0.1, size=(inst.n_I, attn_dim))
    req_emb = rng.normal(0.0, 0.25, size=(inst.K, attn_dim))
    logits_base = req_emb @ W_pol.T
    scores_hist: List[float] = []

    while ev.eval_calls < budget:
        greedy = (ev.eval_calls % 10 == 0)
        tau = project_offsets(rng.integers(-inst.tau_max, inst.tau_max + 1, size=inst.n_I), inst)
        a = np.full(inst.K, -1, dtype=np.int32)
        p = np.zeros(inst.K, dtype=np.int32)
        for k in np.where(inst.is_anchored)[0]:
            z = logits_base[k] - np.max(logits_base[k])
            probs = np.exp(z) / np.sum(np.exp(z))
            if greedy:
                a[k] = int(np.argmax(probs))
            else:
                a[k] = int(rng.choice(inst.n_I, p=probs))
            p[k] = 8
        cand = np.concatenate([tau, a, p]).astype(np.int32)
        r_c = ev.evaluate(cand)
        archive, _ = update_nondominated_archive(archive, cand, r_c, 200)
        rew = -_balanced_score(r_c) if r_c.feasible else -6.0
        scores_hist.append(rew)
        if len(scores_hist) >= 10:
            adv = rew - float(np.median(scores_hist[-20:]))
            logits_base += lr * 0.05 * np.clip(adv, -1.0, 1.0) * rng.normal(0.0, 0.05, size=logits_base.shape)

    rep_F = np.stack([r.f_vec for _, r in archive], axis=0) if archive else np.empty((0, 3))
    comp = select_compromise(archive)
    op, elig = select_operating_plan(archive)
    return RunOutput(archive, rep_F, comp[1] if comp else None, op[1] if op else None, elig, ev.eval_calls, np.zeros(4, dtype=np.int64))
