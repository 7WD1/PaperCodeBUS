"""Complete DAG-MOEA solver (Algorithm 1) with exact evaluation accounting.

Implements Section 4 (Algorithm 1 & Algorithm 2):
- Exact evaluation accounting e = N_init + N_reg + N_rst + N_ver = E (Eq. 18)
- Search archive A_e with crowding truncation and offline reporting record Q_e (Eqs. 21-22)
- Mixed-space signed Tchebycheff decomposition (Eqs. 23-24) and bounded writes R_nbr (Eq. 27)
- Archive-gap SVD direction recentering and stagnation restarts (Eqs. 26-30)
- Path-gated dueling neural operator selection (Eqs. 35-42)
- Final S6 relocation, S8 KPI verification, compromise x*, and eligible operating plan x^op (Eqs. 43-47)
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple
import numpy as np

from .allocator import AllocatorMode, PriorityMode
from .evaluator import ChronologicalEvaluator, EvalResult
from .instances import ScenarioInstance
from .operators import (
    build_event_guided_solution,
    build_greedy_solution,
    build_proximity_solution,
    composite_perturbation,
    op0_sbx,
    op1_segment_exchange,
    op2_guided_insertion,
    op3_local_bundle,
    s6_final_relocation,
)
from .scalarization import (
    SignedTchebycheff,
    das_dennis_directions,
    recenter_interior_directions,
)
from .selector import BaseSelector, create_selector


@dataclass
class DAGMOEAConfig:
    """Hyperparameters matching Table 5 of the revised manuscript."""

    E: int = 6000
    E_ver: int = 1
    N: int = 80
    A_max: int = 400
    H_DD: int = 12
    T_n: int = 40
    report_cap: int = 200
    rho_greedy: float = 0.20
    rho_guided: float = 0.55
    R_nbr: int = 2
    theta_bd: float = 0.50
    theta_int: float = 0.50
    S_rc: int = 15
    q_dir: float = 0.10
    G_rst: int = 12
    n_rst: int = 6
    S_stag: int = 20
    G_phase: int = 97
    phi_dense: float = 0.70
    a_reserve: int = 64
    kappa: float = 2.0
    r_max: float = 1.0
    c_aux: float = 0.5
    c_A: float = 0.85
    c_N: float = 0.05
    r_inv: float = -0.5
    C_KPI: int = 2048
    eps_alg: float = 1e-9
    eps_arch: float = 1e-12
    selector_name: str = "dueling_neural"
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF
    priority_mode: PriorityMode = PriorityMode.DEADLINE_FIRST
    signed_scalarization: bool = True
    adaptive_dirs: bool = True
    bounded_writes: bool = True
    guided_op2: bool = True
    mixed_space: bool = True


def dominates(f1: np.ndarray, f2: np.ndarray) -> bool:
    """Componentwise minimization dominance f1 <= f2 with at least one strict inequality."""
    return bool(np.all(f1 <= f2) and np.any(f1 < f2))


def crowding_distance(F: np.ndarray, eps: float = 1e-12) -> np.ndarray:
    """Normalized crowding distance for 3-objective fronts."""
    n = F.shape[0]
    if n <= 2:
        return np.full(n, np.inf)
    cd = np.zeros(n, dtype=np.float64)
    for m in range(F.shape[1]):
        order = np.argsort(F[:, m], kind="mergesort")
        span = max(float(F[order[-1], m] - F[order[0], m]), eps)
        cd[order[0]] = np.inf
        cd[order[-1]] = np.inf
        for k in range(1, n - 1):
            cd[order[k]] += (F[order[k + 1], m] - F[order[k - 1], m]) / span
    return cd


def update_nondominated_archive(
    archive: List[Tuple[np.ndarray, EvalResult]],
    cand_x: np.ndarray,
    cand_res: EvalResult,
    cap: int,
) -> Tuple[List[Tuple[np.ndarray, EvalResult]], bool]:
    """Eq. (21): nondominated admission followed by crowding truncation at capacity cap."""
    if not cand_res.feasible or not np.all(np.isfinite(cand_res.f_vec)):
        return archive, False
    f_new = cand_res.f_vec
    for _, res in archive:
        if dominates(res.f_vec, f_new) or np.allclose(res.f_vec, f_new, rtol=0.0, atol=1e-9):
            return archive, False
    kept = [(x, res) for (x, res) in archive if not dominates(f_new, res.f_vec)]
    kept.append((cand_x.copy(), cand_res))
    if len(kept) > cap:
        F = np.stack([r.f_vec for _, r in kept], axis=0)
        cd = crowding_distance(F)
        drop_idx = int(np.argmin(cd))
        kept.pop(drop_idx)
    return kept, True


def select_compromise(archive: List[Tuple[np.ndarray, EvalResult]]) -> Optional[Tuple[np.ndarray, EvalResult]]:
    """Eq. (48): ideal-distance compromise x* over internal archive bounds."""
    if not archive:
        return None
    F = np.stack([r.f_vec for _, r in archive], axis=0)
    f_min = np.min(F, axis=0)
    f_span = np.maximum(np.max(F, axis=0) - f_min, 1e-12)
    norm = (F - f_min) / f_span
    idx = int(np.argmin(np.linalg.norm(norm, axis=1)))
    return archive[idx]


def select_operating_plan(
    archive: List[Tuple[np.ndarray, EvalResult]],
) -> Tuple[Optional[Tuple[np.ndarray, EvalResult]], bool]:
    """Eq. (49): lexicographic min (f2, f3, f1) over eligible set; fallback to compromise x*."""
    elig = [(x, r) for (x, r) in archive if r.eligible]
    if elig:
        elig.sort(key=lambda item: (item[1].f2, item[1].f3, item[1].f1))
        return elig[0], True
    return select_compromise(archive), False


@dataclass
class RunOutput:
    archive: List[Tuple[np.ndarray, EvalResult]]
    reporting_F: np.ndarray
    compromise: Optional[EvalResult]
    operating_plan: Optional[EvalResult]
    is_eligible: bool
    eval_calls: int
    operator_counts: np.ndarray


class DAGMOEA:
    """Dwell-Aware Guided Multiobjective Evolutionary Algorithm (Algorithm 2)."""

    def __init__(self, inst: ScenarioInstance, cfg: Optional[DAGMOEAConfig] = None, seed: int = 10201) -> None:
        self.inst = inst
        self.cfg = cfg or DAGMOEAConfig()
        self.seed = seed
        self.rng = np.random.default_rng(np.random.PCG64(seed))
        self.evaluator = ChronologicalEvaluator(
            inst,
            allocator_mode=self.cfg.allocator_mode,
            priority_mode=self.cfg.priority_mode,
        )

    def _build_neighborhoods(self, W: np.ndarray) -> np.ndarray:
        T_n = min(self.cfg.T_n, W.shape[0])
        dists = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
        return np.argsort(dists, axis=1)[:, :T_n]

    def run(self) -> RunOutput:
        cfg = self.cfg
        inst = self.inst
        N = min(cfg.N, max(4, cfg.E - cfg.E_ver))

        # Build directions and immutable classes
        W = das_dennis_directions(H=cfg.H_DD, M=3, N=N)
        theta_bd = cfg.theta_bd if cfg.mixed_space else 2.0  # >1 disables raw-boundary class
        scalar = SignedTchebycheff(
            W, theta_bd=theta_bd, signed=cfg.signed_scalarization, eps_alg=cfg.eps_alg
        )
        nbrs = self._build_neighborhoods(scalar.weights)
        selector: BaseSelector = create_selector(cfg.selector_name, seed=self.seed + 7)

        # S1 Initialization (Eqs. 18-19)
        n_g0 = min(N, max(0, int(round(cfg.rho_greedy * N))))
        n_h0 = int(round(cfg.rho_guided * N))
        n_h = min(N - n_g0, n_h0)
        n_p = N - n_g0 - n_h

        pop_x: List[np.ndarray] = []
        pop_res: List[EvalResult] = []
        archive: List[Tuple[np.ndarray, EvalResult]] = []
        Q_record: List[np.ndarray] = []
        kpi_buf: Deque[Tuple[np.ndarray, EvalResult]] = deque(maxlen=cfg.C_KPI)

        def _eval_and_record(x_cand: np.ndarray) -> EvalResult:
            res = self.evaluator.evaluate(x_cand)
            if res.feasible and np.all(np.isfinite(res.f_vec)):
                Q_record.append(res.f_vec.copy())
            return res

        for slot_idx in range(N):
            if slot_idx < n_g0:
                x0 = build_greedy_solution(inst, self.rng)
            elif slot_idx < n_g0 + n_h:
                x0 = build_event_guided_solution(inst, self.rng)
            else:
                x0 = build_proximity_solution(inst, self.rng)
            res0 = _eval_and_record(x0)
            pop_x.append(x0)
            pop_res.append(res0)
            archive, _ = update_nondominated_archive(archive, x0, res0, cfg.A_max)

        stagnation = np.zeros(N, dtype=np.int32)
        recent_prog = np.zeros(N, dtype=np.float64)
        op_counts = np.zeros(4, dtype=np.int64)
        g = 0
        archive_cap = cfg.A_max
        late_entered = False

        # Main evolutionary loop leaving E_ver = 1 reserved verification call (Eq. 18)
        while self.evaluator.eval_calls < cfg.E - cfg.E_ver:
            g += 1
            if not late_entered and self.evaluator.eval_calls >= cfg.phi_dense * cfg.E:
                late_entered = True
                archive_cap = cfg.A_max + max(cfg.a_reserve, cfg.E - self.evaluator.eval_calls)

            # Freeze archive extrema z_g, s_g at generation start (Section 4.2)
            if len(archive) >= 2:
                F_arc = np.stack([r.f_vec for _, r in archive], axis=0)
                z_g = np.min(F_arc, axis=0)
                s_g = np.maximum(np.max(F_arc, axis=0) - z_g, cfg.eps_alg)
            else:
                z_g = np.zeros(3, dtype=np.float64)
                s_g = np.ones(3, dtype=np.float64)

            g_prev = np.array(
                [scalar.evaluate(pop_res[j].f_vec, j, z_g, s_g) for j in range(N)],
                dtype=np.float64,
            )

            perm = self.rng.permutation(N)
            for i in perm:
                if self.evaluator.eval_calls >= cfg.E - cfg.E_ver:
                    break
                i = int(i)
                eval_frac = self.evaluator.eval_calls / float(cfg.E)

                # Build 6-dim search context (Eq. 36)
                nu_i = min(stagnation[i] / float(cfg.S_stag), 1.0)
                nbr_f = np.stack([pop_res[j].f_vec for j in nbrs[i]], axis=0)
                nbr_scaled = np.clip((nbr_f - z_g) / s_g, 0.0, 1.0)
                d_i = float(np.tanh(np.std(np.sum(nbr_scaled, axis=1))))
                psi_g = float((g % cfg.G_phase) / float(cfg.G_phase))
                hv_feat = min(1.0, len(archive) / float(max(1, cfg.A_max)))
                state = np.array([eval_frac, recent_prog[i], nu_i, hv_feat, d_i, psi_g], dtype=np.float64)

                action = selector.select(state, eval_frac=eval_frac, late_phase=late_entered)
                op_counts[action] += 1

                # Check elite-override trigger (BE/IE -> path_eligible = False, Eq. 40)
                path_eligible = True
                if (not late_entered) and stagnation[i] >= cfg.S_stag and len(archive) >= 2 and self.rng.random() < 0.25:
                    path_eligible = False
                    F_arc = np.stack([r.f_vec for _, r in archive], axis=0)
                    if scalar.is_boundary[i]:
                        top_idx = np.argsort(F_arc[:, 0])[: max(2, len(archive) // 5)]
                    else:
                        norm_sum = np.sum((F_arc - z_g) / s_g, axis=1)
                        top_idx = np.argsort(norm_sum)[: max(2, len(archive) // 5)]
                    e1 = archive[int(self.rng.choice(top_idx))][0]
                    e2 = archive[int(self.rng.choice(top_idx))][0]
                    child_x = op0_sbx(e1, e2, inst, self.rng)
                else:
                    # Mating pool selection
                    if scalar.is_boundary[i] and np.sum(scalar.is_boundary) >= 2:
                        pool = np.where(scalar.is_boundary)[0]
                    else:
                        pool = nbrs[i]
                    p1_idx, p2_idx = self.rng.choice(pool, size=2, replace=(pool.size < 2))
                    x1, x2 = pop_x[int(p1_idx)], pop_x[int(p2_idx)]
                    if action == 0:
                        child_x = op0_sbx(x1, x2, inst, self.rng)
                        if late_entered:
                            child_x = op3_local_bundle(child_x, inst, self.rng)
                    elif action == 1:
                        child_x = op1_segment_exchange(x1, x2, inst, self.rng)
                        if late_entered:
                            child_x = op3_local_bundle(child_x, inst, self.rng)
                    elif action == 2:
                        child_x = op2_guided_insertion(x1, x2, inst, self.rng, guided=cfg.guided_op2)
                    else:
                        child_x = op3_local_bundle(x1, inst, self.rng)
                    if self.rng.random() < 0.30:
                        child_x = composite_perturbation(child_x, inst, self.rng, strength=0.7)

                res_c = _eval_and_record(child_x)
                if not res_c.feasible:
                    selector.observe(state, action, cfg.r_inv, path_eligible=path_eligible)
                    stagnation[i] += 1
                    continue

                # Search archive admission (Eq. 23)
                archive, admitted = update_nondominated_archive(archive, child_x, res_c, archive_cap)
                kpi_buf.append((child_x.copy(), res_c))

                # Bounded ordered neighborhood replacement (Eq. 27)
                write_cap = cfg.R_nbr if cfg.bounded_writes else len(nbrs[i])
                n_rep = 0
                for j in nbrs[i]:
                    j = int(j)
                    g_child_j = scalar.evaluate(res_c.f_vec, j, z_g, s_g)
                    g_curr_j = scalar.evaluate(pop_res[j].f_vec, j, z_g, s_g)
                    if g_child_j <= g_curr_j:
                        pop_x[j] = child_x.copy()
                        pop_res[j] = res_c
                        n_rep += 1
                        if n_rep >= write_cap:
                            break

                # Immediate reward using frozen stored reference (Eq. 40)
                g_new = scalar.evaluate(res_c.f_vec, i, z_g, s_g)
                delta_te = (g_prev[i] - g_new) / (abs(g_prev[i]) + cfg.eps_alg)
                raw_r = float(np.clip(cfg.kappa * delta_te, -cfg.r_max, cfg.r_max)) + cfg.c_aux * (
                    cfg.c_A * (1.0 if admitted else 0.0) + cfg.c_N * n_rep
                )
                r_bar = float(np.clip(raw_r, -cfg.r_max, cfg.r_max))
                recent_prog[i] = 0.75 * recent_prog[i] + 0.25 * max(0.0, min(1.0, delta_te))

                if g_new < g_prev[i]:
                    g_prev[i] = g_new
                    stagnation[i] = 0
                else:
                    stagnation[i] += 1

                selector.observe(state, action, r_bar, path_eligible=path_eligible)

            # Scheduled S3 direction recentering and bounded restarts (Eqs. 26-30)
            if g % cfg.G_rst == 0 and len(archive) >= 8:
                F_arc = np.stack([r.f_vec for _, r in archive], axis=0)
                if cfg.adaptive_dirs:
                    changed = recenter_interior_directions(
                        scalar.weights, scalar.is_boundary, F_arc, stagnation, self.rng,
                        S_rc=cfg.S_rc, q_dir=cfg.q_dir,
                    )
                    if changed:
                        for j in changed:
                            stagnation[j] = 0
                            recent_prog[j] = 0.0
                        nbrs = self._build_neighborhoods(scalar.weights)
                # Bounded stagnation restarts without consuming reserved E_ver
                rst_order = np.argsort(-stagnation)[: cfg.n_rst]
                for j in rst_order:
                    if self.evaluator.eval_calls >= cfg.E - cfg.E_ver:
                        break
                    seed_x = archive[int(self.rng.integers(0, len(archive)))][0]
                    cand_rst = composite_perturbation(seed_x, inst, self.rng, strength=1.2)
                    res_rst = _eval_and_record(cand_rst)
                    if res_rst.feasible:
                        archive, _ = update_nondominated_archive(archive, cand_rst, res_rst, archive_cap)
                        if scalar.evaluate(res_rst.f_vec, int(j), z_g, s_g) <= scalar.evaluate(pop_res[int(j)].f_vec, int(j), z_g, s_g):
                            pop_x[int(j)] = cand_rst
                            pop_res[int(j)] = res_rst
                            stagnation[int(j)] = 0

        # Final-phase KPI verification candidate (Eq. 45) + S6 relocation (Algorithm 3) + reserved call
        if kpi_buf:
            kpis = np.stack([r.kpi_vector for _, r in kpi_buf], axis=0)
            m_scale = np.maximum(np.max(np.abs(kpis), axis=0), cfg.eps_alg)
            scores = np.mean(kpis / m_scale, axis=1)
            x_ver = kpi_buf[int(np.argmin(scores))][0]
        elif archive:
            comp = select_compromise(archive)
            x_ver = comp[0] if comp is not None else pop_x[0]
        else:
            x_ver = pop_x[0]

        x_reloc = s6_final_relocation(x_ver, inst, self.rng)
        res_ver = _eval_and_record(x_reloc)
        archive, _ = update_nondominated_archive(archive, x_reloc, res_ver, archive_cap + 1)

        # Build offline 200-point reporting view F_E^rep (Eq. 24)
        rep_archive: List[Tuple[np.ndarray, EvalResult]] = []
        for x_a, r_a in archive:
            rep_archive, _ = update_nondominated_archive(rep_archive, x_a, r_a, cfg.report_cap)
        reporting_F = (
            np.stack([r.f_vec for _, r in rep_archive], axis=0)
            if rep_archive
            else np.empty((0, 3), dtype=np.float64)
        )

        comp_pair = select_compromise(archive)
        op_pair, is_elig = select_operating_plan(archive)

        return RunOutput(
            archive=archive,
            reporting_F=reporting_F,
            compromise=comp_pair[1] if comp_pair else None,
            operating_plan=op_pair[1] if op_pair else None,
            is_eligible=is_elig,
            eval_calls=self.evaluator.eval_calls,
            operator_counts=op_counts,
        )
