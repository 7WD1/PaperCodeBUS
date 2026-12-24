"""Complete DAG-MOEA solver (Algorithm 2) with exact evaluation accounting and post-search selection."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .allocator import AllocatorMode, PriorityKeyMode
from .evaluator import ChronologicalEvaluator, EvaluationResult
from .instances import ProblemInstance
from .metrics import hypervolume_3d
from .operators import (
    composite_perturbation,
    deduplicate_proposal,
    init_event_guided,
    init_greedy,
    init_proximity_random,
    op0_sbx,
    op1_segment_exchange,
    op2_dwell_guided_insertion,
    op3_local_bundle,
    power_mutation,
    s6_relocation_screen,
)
from .scalarization import (
    compute_neighborhoods,
    das_dennis_directions,
    recenter_interior_directions,
    scalarize_tchebycheff,
)
from .selector import BaseOperatorSelector, SelectorConfig, build_selector


@dataclass
class DAGMOEAConfig:
    budget: int = 6000
    e_ver: int = 1
    pop_size: int = 80
    archive_cap: int = 400
    h_dd: int = 12
    t_n: int = 40
    rho_greedy: float = 0.20
    rho_guided: float = 0.55
    r_nbr: int = 2
    theta_bd: float = 0.50
    s_rc: int = 15
    q_dir: float = 0.10
    g_rst: int = 12
    n_rst: int = 6
    signed_tcheb: bool = True
    ideal_update_per_gen: bool = True   # True -> A2 (default); False -> A1 (static z_0)
    use_mixed_space: bool = True
    use_adaptive_dirs: bool = True
    use_op2_guided: bool = True
    selector_name: str = "dueling_neural"
    use_path_gate: bool = True
    lr_selector: float = 2e-3
    phi_dense: float = 0.70
    q_steer: float = 0.80
    kappa: float = 2.0
    r_max: float = 1.0
    c_aux: float = 0.50
    c_a: float = 0.85
    c_n: float = 0.05
    r_inv: float = -0.50
    p_pow: float = 0.30
    p_pow_gene: float = 0.18
    allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF
    priority_mode: PriorityKeyMode = PriorityKeyMode.DEADLINE_FIRST
    seed: int = 10201


@dataclass
class ArchiveEntry:
    x: np.ndarray
    res: EvaluationResult


def dominates(a: np.ndarray, b: np.ndarray) -> bool:
    return bool(np.all(a <= b + 1e-12) and np.any(a < b - 1e-12))


def update_nondominated(archive: List[ArchiveEntry], cand: ArchiveEntry, cap: int) -> Tuple[List[ArchiveEntry], bool]:
    """Search archive admission (Eq. 23) with crowding-distance truncation."""
    c_obj = cand.res.objectives
    for e in archive:
        if dominates(e.res.objectives, c_obj) or np.allclose(e.res.objectives, c_obj, atol=1e-9):
            return archive, False
    kept = [e for e in archive if not dominates(c_obj, e.res.objectives)]
    kept.append(cand)
    if len(kept) > cap:
        kept = truncate_crowding(kept, cap)
    return kept, True


def truncate_crowding(entries: List[ArchiveEntry], cap: int) -> List[ArchiveEntry]:
    if len(entries) <= cap:
        return entries
    objs = np.array([e.res.objectives for e in entries], dtype=float)
    z_min = np.min(objs, axis=0)
    span = np.maximum(np.max(objs, axis=0) - z_min, 1e-9)
    norm = (objs - z_min) / span

    idx = list(range(len(entries)))
    while len(idx) > cap:
        sub = norm[idx]
        n = len(idx)
        cd = np.zeros(n, dtype=float)
        for m in range(3):
            order = np.argsort(sub[:, m])
            cd[order[0]] = np.inf
            cd[order[-1]] = np.inf
            for k in range(1, n - 1):
                cd[order[k]] += sub[order[k + 1], m] - sub[order[k - 1], m]
        drop = int(np.argmin(cd))
        idx.pop(drop)
    return [entries[i] for i in idx]


def select_compromise(archive: List[ArchiveEntry]) -> ArchiveEntry:
    """Eq. (48): ideal-distance compromise x* over internal archive bounds."""
    objs = np.array([e.res.objectives for e in archive], dtype=float)
    z_min = np.min(objs, axis=0)
    span = np.maximum(np.max(objs, axis=0) - z_min, 1e-9)
    norm = (objs - z_min) / span
    dists = np.linalg.norm(norm, axis=1)
    return archive[int(np.argmin(dists))]


def select_operating_plan(archive: List[ArchiveEntry]) -> Tuple[ArchiveEntry, bool]:
    """Eq. (49): lexicographic min (f2, f3, f1) over eligible set; fallback to compromise x*."""
    elig = [e for e in archive if e.res.eligible]
    if elig:
        best = min(elig, key=lambda e: (e.res.f2_unserved_kWh, e.res.f3_cost, e.res.f1_wait_paxs))
        return best, True
    return select_compromise(archive), False


class DAGMOEA:
    """Dwell-Aware Guided Multiobjective Evolutionary Algorithm (Algorithm 2)."""

    def __init__(self, instance: ProblemInstance, cfg: Optional[DAGMOEAConfig] = None) -> None:
        self.inst = instance
        self.cfg = cfg or DAGMOEAConfig()
        self.rng = np.random.default_rng(self.cfg.seed)
        self.evaluator = ChronologicalEvaluator(
            instance,
            allocator_mode=self.cfg.allocator_mode,
            priority_mode=self.cfg.priority_mode,
        )
        scfg = SelectorConfig(use_path_gate=self.cfg.use_path_gate, q_steer=self.cfg.q_steer, lr=self.cfg.lr_selector)
        self.selector: BaseOperatorSelector = build_selector(self.cfg.selector_name, seed=self.cfg.seed, cfg=scfg)

    def run(self) -> Dict[str, object]:
        cfg = self.cfg
        N = cfg.pop_size
        E = cfg.budget
        W, is_bd = das_dennis_directions(H=cfg.h_dd, M=3, N=N, theta_bd=cfg.theta_bd)
        if not cfg.use_mixed_space:
            is_bd = np.zeros(len(W), dtype=bool)
        N = len(W)
        nbrs = compute_neighborhoods(W, cfg.t_n)

        # S1 initialization: greedy + event-guided + proximity-random (Eqs. 20-22)
        n_g = min(N, max(0, int(round(cfg.rho_greedy * N))))
        n_h = min(N - n_g, max(0, int(round(cfg.rho_guided * N))))
        n_p = N - n_g - n_h

        pop_x: List[np.ndarray] = []
        seen_init: set = set()
        for _ in range(n_g):
            pop_x.append(deduplicate_proposal(init_greedy(self.inst, self.rng), seen_init, self.inst, self.rng))
        for _ in range(n_h):
            pop_x.append(deduplicate_proposal(init_event_guided(self.inst, self.rng), seen_init, self.inst, self.rng))
        for _ in range(n_p):
            pop_x.append(deduplicate_proposal(init_proximity_random(self.inst, self.rng), seen_init, self.inst, self.rng))

        pop_res: List[EvaluationResult] = []
        archive: List[ArchiveEntry] = []
        all_admissible: List[ArchiveEntry] = []
        kpi_buffer: List[ArchiveEntry] = []

        for x in pop_x:
            if self.evaluator.eval_count >= E - cfg.e_ver:
                break
            res = self.evaluator.evaluate(x)
            pop_res.append(res)
            entry = ArchiveEntry(x.copy(), res)
            if res.feasible:
                all_admissible.append(entry)
                kpi_buffer.append(entry)
                archive, _ = update_nondominated(archive, entry, cfg.archive_cap)

        while len(pop_res) < N:
            pop_res.append(pop_res[-1])

        stagnation = np.zeros(N, dtype=int)
        ema_gain = np.zeros(N, dtype=float)
        op_counts = np.zeros(4, dtype=int)
        base_op_probs_sum = np.zeros(4, dtype=float)
        gen = 0
        # Shift origin below negative f_1 values so search HV stays strictly in (0, 1) without clamping
        f_floor = np.array([-5.0e6, 0.0, 0.0], dtype=float)
        r_search = np.array([5.25e7, 5.25e7, 5.25e7], dtype=float) - f_floor
        v_search = float(np.prod(r_search))
        ema_hv = 0.0
        prev_ema_hv = 0.0

        # Freeze initial archive extrema z_0, s_0 for static-ideal variant A1
        init_objs = np.array([e.res.objectives for e in archive], dtype=float) if archive else np.array([r.objectives for r in pop_res])
        z_init = np.min(init_objs, axis=0)
        s_init = np.maximum(np.max(init_objs, axis=0) - z_init, 1e-9)

        # Main evolutionary loop leaving E_ver = 1 reserved verification call (Eq. 19)
        while self.evaluator.eval_count < E - cfg.e_ver:
            gen += 1
            late_phase = self.evaluator.eval_count >= int(cfg.phi_dense * E)
            arch_cap = cfg.archive_cap + (max(64, E - self.evaluator.eval_count) if late_phase else 0)

            arch_objs = np.array([e.res.objectives for e in archive], dtype=float) if archive else np.array([r.objectives for r in pop_res])
            if cfg.ideal_update_per_gen:
                z_g = np.min(arch_objs, axis=0)
                s_g = np.maximum(np.max(arch_objs, axis=0) - z_g, 1e-9)
            else:
                z_g, s_g = z_init, s_init

            # Normalized internal search HV (Eq. 36, Table 5: r^search = 5.25e7 * 1_3)
            raw_hv = hypervolume_3d(arch_objs - f_floor, r_search)
            hv_norm = float(np.clip(raw_hv / v_search, 0.0, 1.0))
            prev_ema_hv = ema_hv
            ema_hv = hv_norm if gen == 1 else (0.70 * ema_hv + 0.30 * hv_norm)
            hv_rel_gain = (ema_hv - prev_ema_hv) / max(prev_ema_hv, 1e-12) if gen > 1 else 1.0

            g_stored = np.array([
                scalarize_tchebycheff(pop_res[j].objectives, W[j], z_g, s_g, bool(is_bd[j]), signed=cfg.signed_tcheb)
                for j in range(N)
            ])

            # Algorithm 2 line 10: random permutation over subproblems each generation
            for i in self.rng.permutation(N):
                i = int(i)
                if self.evaluator.eval_count >= E - cfg.e_ver:
                    break

                eval_frac = self.evaluator.eval_count / max(E, 1)
                nbr_objs = np.array([pop_res[j].objectives for j in nbrs[i]], dtype=float)
                disp = float(np.tanh(np.std(np.sum((nbr_objs - z_g) / s_g, axis=1))))
                state = np.array([
                    eval_frac,
                    float(np.clip(ema_gain[i], -1.0, 1.0)),
                    min(stagnation[i] / 20.0, 1.0),
                    ema_hv,
                    disp,
                    (gen % 97) / 97.0,
                ], dtype=float)

                # Symmetric late-phase steering applied across all adaptive selectors (Eq. 39).
                # When use_op2_guided=False (ablation arm "w/o guided OP2 insertion"), OP2 is
                # cleanly masked from the active operator pool {OP0, OP1, OP3}.
                allowed_ops = None if cfg.use_op2_guided else (0, 1, 3)
                action = self.selector.select_with_steering(
                    state, eval_frac, late_phase=late_phase, q_steer=cfg.q_steer,
                    rng=self.rng, allowed_actions=allowed_ops,
                )

                # Elite-override trigger (BE/IE -> path_eligible = False, Eq. 42)
                path_eligible = True
                if (not late_phase) and stagnation[i] >= 18 and len(archive) >= 4 and self.rng.random() < 0.12:
                    path_eligible = False
                    if is_bd[i]:
                        elites = sorted(archive, key=lambda e: e.res.f1_wait_paxs)[:2]
                    else:
                        elites = sorted(archive, key=lambda e: float(np.sum((e.res.objectives - z_g) / s_g)))[:2]
                    p1, p2 = elites[0].x, elites[min(1, len(elites) - 1)].x
                    child = op0_sbx(p1, p2, self.inst, self.rng)
                else:
                    op_counts[action] += 1
                    base_op_probs_sum += self.selector._last_base_probs
                    pool_idx = np.where(is_bd)[0] if is_bd[i] and np.sum(is_bd) >= 2 else nbrs[i]
                    mate = int(self.rng.choice(pool_idx))
                    p1, p2 = pop_x[i], pop_x[mate]

                    if action == 0:
                        child = op0_sbx(p1, p2, self.inst, self.rng)
                        if late_phase:
                            child = op3_local_bundle(child, self.inst, self.rng)
                    elif action == 1:
                        child = op1_segment_exchange(p1, p2, self.inst, self.rng)
                        if late_phase:
                            child = op3_local_bundle(child, self.inst, self.rng)
                    elif action == 2 and cfg.use_op2_guided:
                        child = op2_dwell_guided_insertion(p1, p2, self.inst, self.rng)
                    else:
                        child = op3_local_bundle(p1, self.inst, self.rng)

                    # Section 4.2.1: power mutation (p_pow=0.30, p_gene=0.18) + composite perturbation (c=0.7)
                    if self.rng.random() < cfg.p_pow:
                        child = power_mutation(child, self.inst, self.rng, p_gene=cfg.p_pow_gene)
                    child = composite_perturbation(child, self.inst, self.rng, strength=0.7)

                res = self.evaluator.evaluate(child)
                entry = ArchiveEntry(child.copy(), res)
                admitted = False
                n_rep = 0
                # Snapshot pre-replacement scalar value for subproblem i (Algorithm 2 lines 20-23, Eq. 40)
                g_prev_i = float(g_stored[i])

                if res.feasible:
                    all_admissible.append(entry)
                    kpi_buffer.append(entry)
                    if len(kpi_buffer) > 2048:
                        kpi_buffer.pop(0)
                    archive, admitted = update_nondominated(archive, entry, arch_cap)

                    # Bounded ordered neighborhood replacement (Eq. 27)
                    for j in nbrs[i]:
                        g_old_j = float(g_stored[j])
                        g_new = scalarize_tchebycheff(res.objectives, W[j], z_g, s_g, bool(is_bd[j]), signed=cfg.signed_tcheb)
                        if g_new <= g_old_j:
                            pop_x[j] = child.copy()
                            pop_res[j] = res
                            g_stored[j] = g_new
                            # Section 4.2.1: only strict improvement resets stagnation (never ties; active i handled below)
                            if int(j) != i and g_new < g_old_j - 1e-12:
                                stagnation[j] = 0
                            n_rep += 1
                            if n_rep >= cfg.r_nbr:
                                break

                # Immediate reward using pre-replacement g_prev_i (Eqs. 40-41)
                if res.feasible:
                    g_child_i = scalarize_tchebycheff(res.objectives, W[i], z_g, s_g, bool(is_bd[i]), signed=cfg.signed_tcheb)
                    delta_te = (g_prev_i - g_child_i) / (abs(g_prev_i) + 1e-9)
                    if g_child_i < g_prev_i - 1e-12:
                        stagnation[i] = 0
                    else:
                        stagnation[i] += 1
                    ema_gain[i] = 0.75 * ema_gain[i] + 0.25 * float(np.clip(delta_te, -1.0, 1.0))
                    raw_r = float(np.clip(cfg.kappa * delta_te, -cfg.r_max, cfg.r_max)) + cfg.c_aux * (
                        cfg.c_a * (1.0 if admitted else 0.0) + cfg.c_n * n_rep
                    )
                    reward = float(np.clip(raw_r, -cfg.r_max, cfg.r_max))
                else:
                    stagnation[i] += 1
                    reward = cfg.r_inv

                self.selector.observe(state, action, reward, path_eligible=path_eligible)

            # Periodic SVD recentering (Eqs. 28-32) and archive-seeded restarts (redirected + most-stagnated)
            hv_gate = (gen == cfg.g_rst) or (hv_rel_gain <= 0.002)
            if (gen % cfg.g_rst == 0) and hv_gate and len(archive) >= 8:
                chosen_rc: List[int] = []
                if cfg.use_adaptive_dirs:
                    # Eq. (28): J_g^quota = top q_dir interior directions by |w_{j,1} - w_{j,2}|, then stag >= S_rc
                    all_interior = [j for j in range(N) if not is_bd[j]]
                    all_interior.sort(key=lambda j: abs(W[j, 0] - W[j, 1]), reverse=True)
                    quota = max(1, int(round(cfg.q_dir * len(all_interior)))) if all_interior else 0
                    j_quota = all_interior[:quota]
                    chosen_rc = [j for j in j_quota if stagnation[j] >= cfg.s_rc]
                    if chosen_rc:
                        arch_objs = np.array([e.res.objectives for e in archive], dtype=float)
                        W = recenter_interior_directions(W, is_bd, arch_objs, chosen_rc, self.rng)
                        nbrs = compute_neighborhoods(W, cfg.t_n)

                # Section 4.2.1: redirected AND most-stagnated indices receive up to n_rst restarts
                most_stag = [int(j) for j in np.argsort(-stagnation) if int(j) not in chosen_rc]
                rst_targets = (list(chosen_rc) + most_stag)[:cfg.n_rst]
                # Reset stagnation on redirected indices after forming restart priority list
                for j in chosen_rc:
                    stagnation[j] = 0

                for j in rst_targets:
                    if self.evaluator.eval_count >= E - cfg.e_ver:
                        break
                    seed_entry = archive[int(self.rng.integers(0, len(archive)))]
                    rst_x = composite_perturbation(seed_entry.x, self.inst, self.rng, strength=1.2)
                    rst_res = self.evaluator.evaluate(rst_x)
                    if rst_res.feasible:
                        e_rst = ArchiveEntry(rst_x.copy(), rst_res)
                        all_admissible.append(e_rst)
                        archive, _ = update_nondominated(archive, e_rst, arch_cap)
                        pop_x[int(j)] = rst_x
                        pop_res[int(j)] = rst_res
                        stagnation[int(j)] = 0

        # Final-phase KPI verification candidate (Eq. 45) + S6 relocation (Algorithm 3) + reserved call (Eq. 19)
        if self.evaluator.eval_count < E:
            if kpi_buffer:
                kpis = np.array([e.res.kpi_vector for e in kpi_buffer], dtype=float)
                scales = np.maximum(np.max(np.abs(kpis), axis=0), 1e-9)
                scores = np.mean(kpis / scales, axis=1)
                x_ver = kpi_buffer[int(np.argmin(scores))].x
            else:
                x_ver = pop_x[0]
            x_rel = s6_relocation_screen(x_ver, self.inst, rng=self.rng)
            ver_res = self.evaluator.evaluate(x_rel)
            if ver_res.feasible:
                e_ver = ArchiveEntry(x_rel.copy(), ver_res)
                all_admissible.append(e_ver)
                archive, _ = update_nondominated(archive, e_ver, cfg.archive_cap + 64)

        # Build offline 200-point reporting view F_E^rep (Eq. 24)
        rep_archive: List[ArchiveEntry] = []
        for e in all_admissible:
            rep_archive, _ = update_nondominated(rep_archive, e, 200)

        op_entry, is_eligible = select_operating_plan(archive if archive else [ArchiveEntry(pop_x[0], pop_res[0])])

        base_tot = float(np.sum(base_op_probs_sum))
        base_op_shares = (base_op_probs_sum / base_tot).tolist() if base_tot > 0 else [0.25, 0.25, 0.25, 0.25]

        return {
            "eval_count": self.evaluator.eval_count,
            "archive_size": len(archive),
            "reporting_front": np.array([e.res.objectives for e in rep_archive], dtype=float) if rep_archive else np.zeros((0, 3)),
            "operating_plan": op_entry.res,
            "eligible": is_eligible,
            "op_counts": op_counts.tolist(),
            "base_op_shares": base_op_shares,
        }
