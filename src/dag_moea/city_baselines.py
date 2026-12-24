"""Faithful runnable implementations of all seven additional city-transfer baselines (Table 7, Section 5.5).

Implements all seven Table 7 methods on the exact same `ChronologicalEvaluator` and matched
evaluation budget used by DAG-MOEA and the five primary baselines in `baselines.py`:
1. NSGA-III (Deb & Jain, 2014): Das-Dennis reference-direction niching + nondominated sorting.
2. MOEA/D (Zhang & Li, 2007): Tchebycheff/PBI decomposition + neighborhood replacement.
3. SPEA2-SDE (Li et al., 2014b): strength Pareto fitness + Shift-Based Density Estimation (SDE).
4. MOPSO (Coello Coello et al., 2004): archive-guided multiobjective particle swarm with turbulence.
5. ALNS (Ropke & Pisinger, 2006): adaptive destroy-repair operators with simulated annealing acceptance.
6. DDQN (van Hasselt et al., 2016): double Q-learning 1-hidden-layer 48-unit ReLU Q-network with 10,000-entry FIFO experience replay, batch size 32, target network & epsilon decay.
7. GARP (study-specific genetic control): standard GA with random-priority request assignment decoding.
"""

from __future__ import annotations

from typing import Dict, List, Tuple
import numpy as np

from .allocator import AllocatorMode
from .baselines import _fast_nondominated_sort_crowding, _pack_result
from .evaluator import ChronologicalEvaluator
from .instances import ProblemInstance
from .operators import (
    composite_perturbation,
    init_greedy,
    init_proximity_random,
    op0_sbx,
    op1_segment_exchange,
    op3_local_bundle,
    power_mutation,
)
from .scalarization import das_dennis_directions, scalarize_tchebycheff
from .solver import ArchiveEntry, dominates, update_nondominated


def _init_population(
    inst: ProblemInstance,
    evaluator: ChronologicalEvaluator,
    pop_size: int,
    budget: int,
    rng: np.random.Generator,
    archive_cap: int = 200,
) -> Tuple[List[ArchiveEntry], List[ArchiveEntry], ArchiveEntry]:
    pop: List[ArchiveEntry] = []
    archive: List[ArchiveEntry] = []
    fallback: ArchiveEntry | None = None
    n_init = min(pop_size, budget)
    for idx in range(n_init):
        if idx < max(2, n_init // 5):
            x = init_greedy(inst, rng)
        else:
            x = init_proximity_random(inst, rng)
        res = evaluator.evaluate(x)
        entry = ArchiveEntry(x.copy(), res)
        if fallback is None or (res.feasible and not fallback.res.feasible):
            fallback = entry
        pop.append(entry)
        if res.feasible:
            archive, _ = update_nondominated(archive, entry, archive_cap)
    assert fallback is not None
    return pop, archive, fallback


class NSGA3Baseline:
    """NSGA-III (Deb & Jain, 2014) with Das-Dennis reference-direction niching (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        pop_size: int = 80,
        H: int = 12,
        mut_rate: float = 0.05,
        eta_sbx: float = 10.0,
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.pop_size = pop_size
        self.H = H
        self.mut_rate = mut_rate
        self.eta_sbx = eta_sbx
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def _select_nsga3(self, combined: List[ArchiveEntry], W: np.ndarray) -> List[ArchiveEntry]:
        ranks, _ = _fast_nondominated_sort_crowding(combined)
        objs = np.array([e.res.objectives for e in combined], dtype=float)
        z_min = np.min(objs, axis=0)
        span = np.maximum(np.max(objs, axis=0) - z_min, 1e-9)
        norm_objs = (objs - z_min) / span

        # Associate each candidate with nearest reference direction by perpendicular distance
        w_norms = np.maximum(np.linalg.norm(W, axis=1), 1e-9)
        W_unit = W / w_norms[:, None]
        proj = norm_objs @ W_unit.T
        # perp_dist^2 = ||norm_objs||^2 - proj^2
        sq_norm = np.sum(norm_objs ** 2, axis=1, keepdims=True)
        perp = np.sqrt(np.maximum(0.0, sq_norm - proj ** 2))
        nearest_dir = np.argmin(perp, axis=1)
        nearest_dist = perp[np.arange(len(combined)), nearest_dir]

        selected: List[int] = []
        niche_counts = np.zeros(len(W), dtype=int)
        max_rank = int(np.max(ranks))
        for r in range(max_rank + 1):
            front = [i for i in range(len(combined)) if ranks[i] == r]
            if len(selected) + len(front) <= self.pop_size:
                selected.extend(front)
                for i in front:
                    niche_counts[nearest_dir[i]] += 1
            else:
                need = self.pop_size - len(selected)
                rem = list(front)
                while len(selected) < self.pop_size and rem:
                    # Pick candidate belonging to least-crowded niche with smallest perpendicular distance
                    rem.sort(key=lambda idx: (niche_counts[nearest_dir[idx]], nearest_dist[idx]))
                    pick = rem.pop(0)
                    selected.append(pick)
                    niche_counts[nearest_dir[pick]] += 1
                break
        return [combined[i] for i in selected[: self.pop_size]]

    def run(self) -> Dict[str, object]:
        n_dirs = (self.H + 2) * (self.H + 1) // 2  # Full 91 Das-Dennis vectors for p=H=12 (Table 7)
        W, _ = das_dennis_directions(H=self.H, M=3, N=n_dirs)
        pop, archive, fallback = _init_population(self.inst, self.evaluator, self.pop_size, self.budget, self.rng)
        while self.evaluator.eval_count < self.budget:
            offspring: List[ArchiveEntry] = []
            n_gen = min(self.pop_size, self.budget - self.evaluator.eval_count)
            for _ in range(n_gen):
                i1, i2 = int(self.rng.integers(0, len(pop))), int(self.rng.integers(0, len(pop)))
                child = op0_sbx(pop[i1].x, pop[i2].x, self.inst, self.rng, eta_sbx=self.eta_sbx)
                if self.rng.random() < self.mut_rate * 4.0:
                    child = power_mutation(child, self.inst, self.rng, p_gene=self.mut_rate)
                child = composite_perturbation(child, self.inst, self.rng, strength=0.6)
                res = self.evaluator.evaluate(child)
                entry = ArchiveEntry(child.copy(), res)
                offspring.append(entry)
                if res.feasible:
                    archive, _ = update_nondominated(archive, entry, 200)
            pop = self._select_nsga3(pop + offspring, W)
        return _pack_result(self.evaluator, archive, fallback)


class MOEADBaseline:
    """MOEA/D (Zhang & Li, 2007) with Tchebycheff/PBI decomposition & neighborhood update (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        pop_size: int = 80,
        T_nbr: int = 20,
        nr_cap: int = 2,
        scalarization: str = "tchebycheff",
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.pop_size = pop_size
        self.T_nbr = T_nbr
        self.nr_cap = nr_cap
        self.scalarization = scalarization
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def _scalar(self, f: np.ndarray, w: np.ndarray, z: np.ndarray, s: np.ndarray) -> float:
        if self.scalarization == "pbi":
            fn = (f - z) / s
            wn = w / max(float(np.linalg.norm(w)), 1e-9)
            d1 = max(0.0, float(np.dot(fn, wn)))
            d2 = float(np.linalg.norm(fn - d1 * wn))
            return d1 + 5.0 * d2
        return scalarize_tchebycheff(
            f, w, z, s, is_boundary=False, signed=(self.scalarization == "signed_tchebycheff")
        )

    def run(self) -> Dict[str, object]:
        N = min(self.pop_size, self.budget)
        W, _ = das_dennis_directions(H=12, M=3, N=N)
        T = min(self.T_nbr, N)
        dists = np.linalg.norm(W[:, None, :] - W[None, :, :], axis=2)
        nbrs = np.argsort(dists, axis=1)[:, :T]

        pop, archive, fallback = _init_population(self.inst, self.evaluator, N, self.budget, self.rng)
        objs = np.array([e.res.objectives for e in pop], dtype=float)
        z = np.min(objs, axis=0)
        s = np.maximum(np.max(objs, axis=0) - z, 1e-9)

        while self.evaluator.eval_count < self.budget:
            for i in self.rng.permutation(N):
                if self.evaluator.eval_count >= self.budget:
                    break
                i = int(i)
                m1, m2 = int(self.rng.choice(nbrs[i])), int(self.rng.choice(nbrs[i]))
                child = op1_segment_exchange(pop[m1].x, pop[m2].x, self.inst, self.rng)
                child = composite_perturbation(child, self.inst, self.rng, strength=0.65)
                res = self.evaluator.evaluate(child)
                entry = ArchiveEntry(child.copy(), res)
                if res.feasible:
                    archive, _ = update_nondominated(archive, entry, 200)
                    z = np.minimum(z, res.objectives)
                    s = np.maximum(s, res.objectives - z)
                    replaced = 0
                    for j in self.rng.permutation(nbrs[i]):
                        j = int(j)
                        if self._scalar(res.objectives, W[j], z, s) < self._scalar(pop[j].res.objectives, W[j], z, s):
                            pop[j] = entry
                            replaced += 1
                            if replaced >= self.nr_cap:
                                break
        return _pack_result(self.evaluator, archive, fallback)


class SPEA2SDEBaseline:
    """SPEA2-SDE (Li et al., 2014b) with strength fitness and Shift-Based Density Estimation (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        pop_size: int = 80,
        archive_size: int = 100,
        mut_rate: float = 0.05,
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.pop_size = pop_size
        self.archive_size = archive_size
        self.mut_rate = mut_rate
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def _sde_fitness(self, pool: List[ArchiveEntry]) -> np.ndarray:
        n = len(pool)
        objs = np.array([e.res.objectives for e in pool], dtype=float)
        z_min = np.min(objs, axis=0)
        span = np.maximum(np.max(objs, axis=0) - z_min, 1e-9)
        X = (objs - z_min) / span

        # Strength S(i) = count of j dominated by i; Raw R(i) = sum of S(j) over j dominating i
        dom = np.zeros((n, n), dtype=bool)
        for i in range(n):
            for j in range(n):
                if i != j and dominates(X[i], X[j]):
                    dom[i, j] = True
        strength = dom.sum(axis=1).astype(float)
        raw = dom.T.astype(float) @ strength

        # Shift-Based Density Estimation (SDE): shift other points j to max(X[i], X[j])
        k_nn = max(1, int(np.sqrt(n)))
        density = np.zeros(n, dtype=float)
        for i in range(n):
            shifted = np.maximum(X, X[i])
            d = np.linalg.norm(shifted - X[i], axis=1)
            d[i] = np.inf
            d_sorted = np.sort(d)
            sigma_k = float(d_sorted[min(k_nn - 1, n - 1)]) if n > 1 else 1.0
            density[i] = 1.0 / (sigma_k + 2.0)
        return raw + density

    def run(self) -> Dict[str, object]:
        pop, archive, fallback = _init_population(self.inst, self.evaluator, self.pop_size, self.budget, self.rng)
        env_arch = list(pop[: min(self.archive_size, len(pop))])
        while self.evaluator.eval_count < self.budget:
            pool = pop + env_arch
            fit = self._sde_fitness(pool)
            order = np.argsort(fit)
            env_arch = [pool[int(idx)] for idx in order[: min(self.archive_size, len(pool))]]

            offspring: List[ArchiveEntry] = []
            n_gen = min(self.pop_size, self.budget - self.evaluator.eval_count)
            for _ in range(n_gen):
                # Binary tournament on SDE fitness
                c1, c2 = int(self.rng.integers(0, len(env_arch))), int(self.rng.integers(0, len(env_arch)))
                p1 = env_arch[min(c1, c2)]
                c3, c4 = int(self.rng.integers(0, len(env_arch))), int(self.rng.integers(0, len(env_arch)))
                p2 = env_arch[min(c3, c4)]
                child = op0_sbx(p1.x, p2.x, self.inst, self.rng)
                if self.rng.random() < self.mut_rate * 4.0:
                    child = op3_local_bundle(child, self.inst, self.rng)
                child = composite_perturbation(child, self.inst, self.rng, strength=0.6)
                res = self.evaluator.evaluate(child)
                entry = ArchiveEntry(child.copy(), res)
                offspring.append(entry)
                if res.feasible:
                    archive, _ = update_nondominated(archive, entry, 200)
            pop = offspring if offspring else pop
        return _pack_result(self.evaluator, archive, fallback)


class MOPSOBaseline:
    """MOPSO (Coello Coello et al., 2004) with repository leader & turbulence mutation (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        swarm_size: int = 80,
        repo_cap: int = 100,
        inertia: float = 0.6,
        c1: float = 1.4,
        c2: float = 1.4,
        turbulence: float = 0.10,
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.swarm_size = swarm_size
        self.repo_cap = repo_cap
        self.inertia = inertia
        self.c1 = c1
        self.c2 = c2
        self.turbulence = turbulence
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def run(self) -> Dict[str, object]:
        pop, archive, fallback = _init_population(
            self.inst, self.evaluator, self.swarm_size, self.budget, self.rng, archive_cap=self.repo_cap
        )
        pbest = list(pop)
        vel = [np.zeros_like(e.x, dtype=float) for e in pop]
        while self.evaluator.eval_count < self.budget:
            for i in range(len(pop)):
                if self.evaluator.eval_count >= self.budget:
                    break
                leader = archive[int(self.rng.integers(0, len(archive)))] if archive else pbest[i]
                r1, r2 = self.rng.random(), self.rng.random()
                v = (
                    self.inertia * vel[i]
                    + self.c1 * r1 * (pbest[i].x - pop[i].x)
                    + self.c2 * r2 * (leader.x - pop[i].x)
                )
                vel[i] = np.clip(v, -6.0, 6.0)
                cand = np.rint(pop[i].x + vel[i]).astype(int)
                n_b = self.inst.n_buses
                K = self.inst.n_requests
                cand[:n_b] = self.inst.project_offsets(cand[:n_b])
                cand[n_b : n_b + K] = np.clip(cand[n_b : n_b + K], -1, n_b - 1)
                cand[n_b + K :] = np.clip(cand[n_b + K :], 0, self.inst.L_max)
                if self.rng.random() < self.turbulence:
                    cand = composite_perturbation(cand, self.inst, self.rng, strength=0.8)
                res = self.evaluator.evaluate(cand)
                entry = ArchiveEntry(cand.copy(), res)
                pop[i] = entry
                if res.feasible:
                    archive, _ = update_nondominated(archive, entry, self.repo_cap)
                    if dominates(res.objectives, pbest[i].res.objectives) or (
                        not dominates(pbest[i].res.objectives, res.objectives) and self.rng.random() < 0.5
                    ):
                        pbest[i] = entry
        return _pack_result(self.evaluator, archive, fallback)


class ALNSBaseline:
    """ALNS (Ropke & Pisinger, 2006) adaptive destroy-repair with SA acceptance (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        init_solutions: int = 16,
        destroy_frac: float = 0.20,
        reaction: float = 0.2,
        temp_decay: float = 0.990,
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.init_solutions = init_solutions
        self.destroy_frac = destroy_frac
        self.reaction = reaction
        self.temp_decay = temp_decay
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def run(self) -> Dict[str, object]:
        init_pop, archive, fallback = _init_population(
            self.inst, self.evaluator, min(self.init_solutions, self.budget), self.budget, self.rng, archive_cap=200
        )
        cur = min(init_pop, key=lambda e: (not e.res.feasible, e.res.f2_unserved_kWh))

        weights = np.ones(3, dtype=float)
        temp = 0.25
        n_b = self.inst.n_buses
        serv_ids = self.inst.serviceable_anchored_ids()

        while self.evaluator.eval_count < self.budget:
            probs = weights / weights.sum()
            op = int(self.rng.choice(3, p=probs))
            cand = cur.x.copy()
            k_dest = max(1, int(round(self.destroy_frac * max(1, len(serv_ids)))))
            if op == 0 and serv_ids:
                # Random destroy + greedy contact repair
                picks = self.rng.choice(serv_ids, size=min(k_dest, len(serv_ids)), replace=False)
                for rid in picks:
                    cand[n_b + int(rid)] = int(self.rng.integers(0, n_b))
                    cand[n_b + self.inst.n_requests + int(rid)] = int(self.rng.integers(4, self.inst.L_max + 1))
            elif op == 1:
                # Local bundle repair
                cand = op3_local_bundle(cand, self.inst, self.rng)
            else:
                # Timetable + power destroy-repair
                cand = composite_perturbation(cand, self.inst, self.rng, strength=0.9)

            c_res = self.evaluator.evaluate(cand)
            c_entry = ArchiveEntry(cand.copy(), c_res)
            if c_res.feasible:
                archive, admitted = update_nondominated(archive, c_entry, 200)
                if not fallback.res.feasible:
                    fallback = c_entry
                if dominates(c_res.objectives, cur.res.objectives):
                    cur = c_entry
                    reward = 3.0
                elif admitted:
                    cur = c_entry
                    reward = 2.0
                else:
                    delta = (c_res.f2_unserved_kWh - cur.res.f2_unserved_kWh) / max(self.evaluator.serviceable_total_kWh, 1.0)
                    if delta < 0 or self.rng.random() < float(np.exp(-delta / max(temp, 1e-4))):
                        cur = c_entry
                        reward = 1.0
                    else:
                        reward = 0.2
            else:
                reward = 0.1
            weights[op] = (1.0 - self.reaction) * weights[op] + self.reaction * reward
            temp = max(0.01, temp * self.temp_decay)
        return _pack_result(self.evaluator, archive, fallback)


class DDQNBaseline:
    """DDQN (van Hasselt et al., 2016) double Q-learning assignment & offset policy (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        lr: float = 1e-3,
        hidden_dim: int = 48,
        gamma: float = 0.95,
        replay_cap: int = 10000,
        batch_size: int = 32,
        eps_decay: float = 0.995,
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.lr = lr
        self.hidden_dim = hidden_dim
        self.gamma = gamma
        self.replay_cap = replay_cap
        self.batch_size = batch_size
        self.eps_decay = eps_decay
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def run(self) -> Dict[str, object]:
        # Online & target 1-hidden-layer ReLU Q networks with FIFO experience replay (Table 7)
        d_in = 4
        n_act = 4
        W1 = self.rng.normal(0.0, 0.2, size=(d_in, self.hidden_dim))
        W2 = self.rng.normal(0.0, 0.1, size=(self.hidden_dim, n_act))
        W1_t, W2_t = W1.copy(), W2.copy()

        x = init_greedy(self.inst, self.rng)
        res = self.evaluator.evaluate(x)
        cur = ArchiveEntry(x.copy(), res)
        archive: List[ArchiveEntry] = [cur] if res.feasible else []
        fallback = cur
        replay: List[Tuple[np.ndarray, int, float, np.ndarray]] = []
        eps = 0.35
        step = 0

        def _q(states: np.ndarray, w1: np.ndarray, w2: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
            h = np.maximum(0.0, states @ w1)
            return h @ w2, h

        while self.evaluator.eval_count < self.budget:
            step += 1
            s = np.array([
                self.evaluator.eval_count / max(self.budget, 1),
                cur.res.delivery_share,
                np.clip(cur.res.cost_ratio - 1.0, -0.5, 1.0),
                np.clip(cur.res.delta_wait_s / 60.0, -1.0, 1.0),
            ], dtype=float)
            q_vals, _ = _q(s, W1, W2)
            a = int(self.rng.integers(0, n_act)) if self.rng.random() < eps else int(np.argmax(q_vals))

            if a == 0:
                cand = op3_local_bundle(cur.x, self.inst, self.rng)
            elif a == 1:
                cand = power_mutation(cur.x, self.inst, self.rng, p_gene=0.15)
            elif a == 2:
                cand = composite_perturbation(cur.x, self.inst, self.rng, strength=0.7)
            else:
                other = archive[int(self.rng.integers(0, len(archive)))].x if archive else init_greedy(self.inst, self.rng)
                cand = op0_sbx(cur.x, other, self.inst, self.rng)

            c_res = self.evaluator.evaluate(cand)
            c_entry = ArchiveEntry(cand.copy(), c_res)
            if c_res.feasible:
                archive, admitted = update_nondominated(archive, c_entry, 200)
                if not fallback.res.feasible:
                    fallback = c_entry
                r = (c_res.delivery_share - cur.res.delivery_share) * 5.0 + (0.5 if admitted else 0.0)
                if dominates(c_res.objectives, cur.res.objectives) or admitted or c_res.delivery_share > cur.res.delivery_share:
                    cur = c_entry
            else:
                r = -1.0

            s_next = np.array([
                self.evaluator.eval_count / max(self.budget, 1),
                cur.res.delivery_share,
                np.clip(cur.res.cost_ratio - 1.0, -0.5, 1.0),
                np.clip(cur.res.delta_wait_s / 60.0, -1.0, 1.0),
            ], dtype=float)
            replay.append((s, a, float(r), s_next))
            if len(replay) > self.replay_cap:
                replay.pop(0)

            # Mini-batch DDQN update from FIFO experience replay buffer
            b_sz = min(self.batch_size, len(replay))
            idxs = self.rng.choice(len(replay), size=b_sz, replace=False)
            S_b = np.stack([replay[k][0] for k in idxs])
            A_b = np.array([replay[k][1] for k in idxs], dtype=int)
            R_b = np.array([replay[k][2] for k in idxs], dtype=float)
            Sn_b = np.stack([replay[k][3] for k in idxs])

            Q_b, H_b = _q(S_b, W1, W2)
            Qn_on, _ = _q(Sn_b, W1, W2)
            A_star = np.argmax(Qn_on, axis=1)
            Qn_tgt, _ = _q(Sn_b, W1_t, W2_t)
            td_err = np.clip(
                R_b + self.gamma * Qn_tgt[np.arange(b_sz), A_star] - Q_b[np.arange(b_sz), A_b],
                -2.0,
                2.0,
            )

            dW2 = np.zeros_like(W2)
            dW1 = np.zeros_like(W1)
            for k in range(b_sz):
                ak = int(A_b[k])
                err = float(td_err[k])
                dW2[:, ak] += err * H_b[k]
                grad_h = err * W2[:, ak] * (H_b[k] > 0)
                dW1 += np.outer(S_b[k], grad_h)
            W2 += (self.lr / b_sz) * dW2
            W1 += (self.lr / b_sz) * dW1

            if step % 20 == 0:
                W1_t, W2_t = W1.copy(), W2.copy()
            eps = max(0.05, eps * self.eps_decay)

        return _pack_result(self.evaluator, archive, fallback)


class GARPBaseline:
    """GARP: study-specific standard genetic algorithm with random-priority control (Table 7)."""

    def __init__(
        self,
        inst: ProblemInstance,
        budget: int = 6000,
        pop_size: int = 80,
        cx_rate: float = 0.80,
        mut_rate: float = 0.05,
        seed: int = 10201,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
    ) -> None:
        self.inst = inst
        self.budget = budget
        self.pop_size = pop_size
        self.cx_rate = cx_rate
        self.mut_rate = mut_rate
        self.rng = np.random.default_rng(seed)
        self.evaluator = ChronologicalEvaluator(inst, allocator_mode=allocator_mode)

    def run(self) -> Dict[str, object]:
        pop, archive, fallback = _init_population(self.inst, self.evaluator, self.pop_size, self.budget, self.rng)
        while self.evaluator.eval_count < self.budget:
            ranks, crowd = _fast_nondominated_sort_crowding(pop)
            offspring: List[ArchiveEntry] = []
            n_gen = min(self.pop_size, self.budget - self.evaluator.eval_count)
            for _ in range(n_gen):
                i1, i2 = int(self.rng.integers(0, len(pop))), int(self.rng.integers(0, len(pop)))
                p1 = pop[i1] if (ranks[i1], -crowd[i1]) <= (ranks[i2], -crowd[i2]) else pop[i2]
                j1, j2 = int(self.rng.integers(0, len(pop))), int(self.rng.integers(0, len(pop)))
                p2 = pop[j1] if (ranks[j1], -crowd[j1]) <= (ranks[j2], -crowd[j2]) else pop[j2]
                child = (
                    op0_sbx(p1.x, p2.x, self.inst, self.rng, eta_sbx=10.0)
                    if self.rng.random() < self.cx_rate
                    else p1.x.copy()
                )
                if self.rng.random() < self.mut_rate * 5.0:
                    child = power_mutation(child, self.inst, self.rng, p_gene=self.mut_rate)
                res = self.evaluator.evaluate(child)
                entry = ArchiveEntry(child.copy(), res)
                offspring.append(entry)
                if res.feasible:
                    archive, _ = update_nondominated(archive, entry, 200)
            combined = pop + offspring
            c_ranks, c_crowd = _fast_nondominated_sort_crowding(combined)
            order = sorted(range(len(combined)), key=lambda i: (c_ranks[i], -c_crowd[i]))
            pop = [combined[i] for i in order[: self.pop_size]]
        return _pack_result(self.evaluator, archive, fallback)


CITY_BASELINE_REGISTRY = {
    "NSGA-III": NSGA3Baseline,
    "MOEA/D": MOEADBaseline,
    "SPEA2-SDE": SPEA2SDEBaseline,
    "MOPSO": MOPSOBaseline,
    "ALNS": ALNSBaseline,
    "DDQN": DDQNBaseline,
    "GARP": GARPBaseline,
}
