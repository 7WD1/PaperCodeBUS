"""Deterministic chronological evaluator (Sections 3.4-3.5 and Algorithm 1).

Computes exact objective values (f_1, f_2, f_3) and physical feasibility v_e:
- f_1: passenger waiting-time change (passenger-seconds/day, Eq. 1; supports endogenous
  headway-elastic demand q_c(tau) = q_c^(0) * (h_c(tau)/h_c(0))^epsilon for scheme W7)
- f_2: unserved charging energy (kWh/day, Eq. 5)
- f_3: daily operating cost with two-tier TOU, throughput degradation, and peak demand (Eq. 6)
- physical SoC, collision arbitration, and independent cap constraints (Eqs. 7-12)
- operational eligibility under Delta w <= 1e-8 and f_3 <= 1.10 * f_3^base (Eq. 49)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .allocator import (
    ActiveClaim,
    AllocatorMode,
    PriorityKeyMode,
    allocate_site_slot,
    jain_fairness_index,
    priority_key,
)
from .instances import ProblemInstance


@dataclass
class EvaluationResult:
    f1_wait_paxs: float
    f2_unserved_kWh: float
    f3_cost: float
    feasible: bool
    delta_wait_s: float
    realized_P: float
    delivered_anchored_kWh: float
    delivered_serviceable_kWh: float
    serviceable_total_kWh: float
    delivery_share: float
    cost_ratio: float
    eligible: bool
    peak_kW: float
    degradation_cost: float
    site_utilization: float
    jain_index: float
    n_ge90_satisfied: int

    @property
    def objectives(self) -> np.ndarray:
        return np.array([self.f1_wait_paxs, self.f2_unserved_kWh, self.f3_cost], dtype=float)

    @property
    def kpi_vector(self) -> np.ndarray:
        """Five lower-is-better dimensions used by final-phase KPI verification (Section 4.4, Eq. 45)."""
        return np.array(
            [self.f1_wait_paxs, self.f2_unserved_kWh, self.f3_cost, self.degradation_cost, self.peak_kW],
            dtype=float,
        )


class ChronologicalEvaluator:
    """Shared deterministic evaluator used by DAG-MOEA and every baseline."""

    def __init__(
        self,
        instance: ProblemInstance,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
        priority_mode: PriorityKeyMode = PriorityKeyMode.DEADLINE_FIRST,
        eps_cap: float = 1e-9,
    ) -> None:
        self.inst = instance
        self.allocator_mode = allocator_mode
        self.priority_mode = priority_mode
        self.eps_cap = eps_cap
        self.eval_count = 0

        self.serviceable_ids = set(instance.serviceable_anchored_ids())
        self.serviceable_total_kWh = sum(
            r.demand_kWh for r in instance.requests if r.req_id in self.serviceable_ids
        )
        self._float_grid_kW, self._float_unserved_kWh = self._simulate_floating_lane()
        self.base_cost = self._compute_zero_v2v_baseline_cost()

    def _simulate_floating_lane(self) -> Tuple[np.ndarray, float]:
        """Simulate floating requests over the independent global grid lane (Eq. 12)."""
        inst = self.inst
        T = inst.n_slots
        factor = inst.delta_t_h
        rem = {r.req_id: r.demand_kWh for r in inst.requests if not r.is_anchored}
        float_grid_kW = np.zeros(T, dtype=float)
        if not rem:
            return float_grid_kW, 0.0

        float_reqs = sorted(
            [r for r in inst.requests if not r.is_anchored],
            key=lambda r: (r.t_end, -r.demand_kWh, r.req_id),
        )
        for t in range(T):
            active = [r for r in float_reqs if r.t_start <= t <= r.t_end and rem[r.req_id] > 1e-12]
            if not active:
                continue
            raw_tot = len(active) * inst.P_float_kW
            scale = min(1.0, inst.P_float_cap_kW / raw_tot) if raw_tot > 0 else 1.0
            used_kW = 0.0
            for r in active:
                give = min(rem[r.req_id], inst.P_float_kW * scale * factor)
                rem[r.req_id] = max(0.0, rem[r.req_id] - give)
                used_kW += give / factor
            float_grid_kW[t] = used_kW

        return float_grid_kW, float(sum(rem.values()))

    def _compute_zero_v2v_baseline_cost(self) -> float:
        K = self.inst.n_requests
        x0 = np.concatenate([
            np.zeros(self.inst.n_buses, dtype=int),
            np.full(K, -1, dtype=int),
            np.zeros(K, dtype=int),
        ])
        res = self._evaluate_raw(x0, base_cost_override=1.0)
        return max(res.f3_cost, 1e-6)

    def decode(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split and clip integer encoding x = (tau, a, p) (Table 1)."""
        n_b = self.inst.n_buses
        K = self.inst.n_requests
        tau = self.inst.project_offsets(x[:n_b])
        a = np.clip(np.rint(x[n_b:n_b + K]).astype(int), -1, n_b - 1)
        p = np.clip(np.rint(x[n_b + K:n_b + 2 * K]).astype(int), 0, self.inst.L_max)
        for req in self.inst.requests:
            if not req.is_anchored:
                a[req.req_id] = -1
                p[req.req_id] = 0
            elif a[req.req_id] == -1:
                p[req.req_id] = 0
        return tau, a, p

    def _compute_f1(self, tau: np.ndarray) -> Tuple[float, float]:
        """Compute f_1 (Eq. 1) and realized total passenger weight P.

        Under elastic_epsilon < 0 (scheme W7), applies endogenous headway-elastic demand:
        q_c(tau) = q_c^(0) * (h_c(tau) / h_c(0))^epsilon.
        """
        inst = self.inst
        if abs(inst.elastic_epsilon) < 1e-12 or inst.interval_bus_pairs is None:
            return float(np.dot(inst.w_wait, tau)), float(inst.P_total)

        slot_sec = inst.delta_t_min * 60.0
        early = inst.interval_bus_pairs[:, 0]
        late = inst.interval_bus_pairs[:, 1]
        dh = (tau[late] - tau[early]) * slot_sec
        h_new = np.maximum(60.0, inst.h0_sec + dh)
        dh_eff = h_new - inst.h0_sec
        q_real = inst.q_c * np.power(h_new / inst.h0_sec, inst.elastic_epsilon)
        f1 = float(np.sum(q_real * 0.5 * dh_eff))
        return f1, float(np.sum(q_real))

    def _evaluate_raw(self, x: np.ndarray, base_cost_override: Optional[float] = None) -> EvaluationResult:
        inst = self.inst
        tau, a, p = self.decode(x)
        dwell_site = inst.shifted_dwell_site(tau)
        travel_km = inst.shifted_travel_km(tau)

        # f_1: passenger waiting-time change (Eq. 1)
        f1, realized_P = self._compute_f1(tau)
        delta_w = f1 / max(realized_P, 1e-9)

        # Chronological battery and V2V simulation (Eqs. 5-12)
        T = inst.n_slots
        n_b = inst.n_buses
        dt_h = inst.delta_t_h
        soc = np.full(n_b, inst.s0 * inst.B_kWh, dtype=float)
        soc_min = inst.s_min * inst.B_kWh
        soc_max = inst.s_max * inst.B_kWh

        anchored = [r for r in inst.requests if r.is_anchored]
        rem_kWh: Dict[int, float] = {r.req_id: r.demand_kWh for r in anchored}
        delivered_kWh: Dict[int, float] = {r.req_id: 0.0 for r in anchored}

        bus_requests: List[List[int]] = [[] for _ in range(n_b)]
        for r in anchored:
            bi = int(a[r.req_id])
            if bi >= 0 and int(p[r.req_id]) > 0:
                bus_requests[bi].append(r.req_id)

        bus_grid_kW = np.zeros(T, dtype=float)
        feasible = True
        median_price = float(np.median(inst.pi_bus))
        site_util_samples: List[float] = []

        for t in range(T):
            # 1) Propulsion consumption
            soc -= inst.gamma_kWh_per_km * travel_km[:, t]
            if np.any(soc < soc_min - 1e-6):
                feasible = False
                soc = np.maximum(soc, soc_min)

            # 2) Terminal bus recharge (independent cap P_grid_bus^cap, Section 3.2, Eq. 11)
            site_rechargers: Dict[int, List[int]] = {}
            for i in range(n_b):
                u = int(dwell_site[i, t])
                if u >= 0 and soc[i] < soc_max - 1e-6 and (
                    inst.pi_bus[t] <= inst.chi_pi * median_price
                    or soc[i] < inst.chi_s * inst.B_kWh
                ):
                    site_rechargers.setdefault(u, []).append(i)

            slot_bus_grid_kW = 0.0
            for u, buses in site_rechargers.items():
                raw = len(buses) * inst.P_bus_kW
                scale = min(1.0, inst.P_grid_bus_cap_kW / raw) if raw > 0 else 1.0
                for i in buses:
                    need = max(0.0, soc_max - soc[i])
                    give = min(need, inst.P_bus_kW * scale * dt_h)
                    soc[i] += give
                    slot_bus_grid_kW += give / dt_h
            bus_grid_kW[t] = slot_bus_grid_kW

            # 3) Collision arbitration (Eq. 9): at most one active V2V delivery per bus-slot
            site_claims: Dict[int, List[ActiveClaim]] = {}
            for i in range(n_b):
                u = int(dwell_site[i, t])
                if u < 0 or not bus_requests[i]:
                    continue
                avail_energy = max(0.0, soc[i] - soc_min)
                if avail_energy <= 1e-9:
                    continue
                cand_claims: List[ActiveClaim] = []
                for rid in bus_requests[i]:
                    req = inst.requests[rid]
                    if req.stop_id == u and req.t_start <= t <= req.t_end and rem_kWh[rid] > 1e-9:
                        p_kw = min(inst.power_from_level(int(p[rid])), avail_energy / dt_h)
                        if p_kw > 1e-9:
                            cand_claims.append(
                                ActiveClaim(
                                    req_id=rid,
                                    bus_id=i,
                                    power_kW=p_kw,
                                    remaining_kWh=rem_kWh[rid],
                                    total_demand_kWh=req.demand_kWh,
                                    deadline_slot=req.t_end,
                                )
                            )
                if cand_claims:
                    cand_claims.sort(key=lambda c: priority_key(c, self.priority_mode))
                    chosen = cand_claims[0]  # Eq. (9): one active delivery per bus per slot
                    site_claims.setdefault(u, []).append(chosen)

            # 4) Site power sharing & residual redistribution (Algorithm 1, Eq. 10)
            for u, claims in site_claims.items():
                deliv_map, rem_map = allocate_site_slot(
                    claims=claims,
                    site_cap_kW=inst.P_site_cap_kW,
                    eta_v=inst.eta_v,
                    delta_t_h=dt_h,
                    eps_cap=self.eps_cap,
                    allocator_mode=self.allocator_mode,
                    priority_mode=self.priority_mode,
                )
                slot_v2v_kW = 0.0
                for c in claims:
                    dk = deliv_map[c.req_id]
                    if dk > 0.0:
                        giver_drain = dk / inst.eta_v
                        if soc[c.bus_id] - giver_drain < soc_min - 1e-6:
                            giver_drain = max(0.0, soc[c.bus_id] - soc_min)
                            dk = giver_drain * inst.eta_v
                        soc[c.bus_id] -= giver_drain
                        delivered_kWh[c.req_id] += dk
                        rem_kWh[c.req_id] = max(0.0, rem_kWh[c.req_id] - dk)
                        slot_v2v_kW += giver_drain / dt_h
                if len(claims) >= 1 and inst.P_site_cap_kW > 0:
                    site_util_samples.append(min(1.0, slot_v2v_kW / inst.P_site_cap_kW))

        # f_2: total unserved energy (Eq. 5)
        unserved_anchored = float(sum(rem_kWh.values()))
        f2 = unserved_anchored + self._float_unserved_kWh
        deliv_anchored = float(sum(delivered_kWh.values()))
        deliv_serv = float(sum(delivered_kWh[rid] for rid in self.serviceable_ids))
        share = deliv_serv / max(self.serviceable_total_kWh, 1e-9)

        # f_3: grid purchases + V2V throughput degradation + hourly peak demand (Eq. 6)
        grid_cost = float(np.sum(inst.pi_bus * bus_grid_kW * dt_h + inst.pi_float * self._float_grid_kW * dt_h))
        deg_cost = inst.c_deg * (deliv_anchored / inst.eta_v)
        total_grid_kW = bus_grid_kW + self._float_grid_kW
        slots_per_hr = max(1, int(round(60.0 / inst.delta_t_min)))
        hourly_means = [
            float(np.mean(total_grid_kW[h:h + slots_per_hr]))
            for h in range(0, T, slots_per_hr)
        ]
        peak_kW = max(hourly_means) if hourly_means else 0.0
        f3 = grid_cost + deg_cost + inst.c_pk * peak_kW

        denom_cost = base_cost_override if base_cost_override is not None else self.base_cost
        cost_ratio = f3 / max(denom_cost, 1e-9)
        eligible = bool(feasible and (delta_w <= 1e-8) and (cost_ratio <= 1.10))

        serv_sats = [
            delivered_kWh[rid] / max(inst.requests[rid].demand_kWh, 1e-9)
            for rid in self.serviceable_ids
        ]
        jain = jain_fairness_index(serv_sats)
        n_ge90 = sum(1 for s in serv_sats if s >= 0.90)
        site_util = float(np.mean(site_util_samples)) if site_util_samples else 0.0

        return EvaluationResult(
            f1_wait_paxs=f1,
            f2_unserved_kWh=f2,
            f3_cost=f3,
            feasible=feasible,
            delta_wait_s=delta_w,
            realized_P=realized_P,
            delivered_anchored_kWh=deliv_anchored,
            delivered_serviceable_kWh=deliv_serv,
            serviceable_total_kWh=self.serviceable_total_kWh,
            delivery_share=share,
            cost_ratio=cost_ratio,
            eligible=eligible,
            peak_kW=peak_kW,
            degradation_cost=deg_cost,
            site_utilization=site_util,
            jain_index=jain,
            n_ge90_satisfied=n_ge90,
        )

    def evaluate(self, x: np.ndarray) -> EvaluationResult:
        """Public evaluation entry point: every call consumes 1 unit of evaluation budget."""
        self.eval_count += 1
        return self._evaluate_raw(x)
