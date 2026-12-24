"""Deterministic chronological evaluator (Sections 3.3-3.4 and Algorithm 1).

Evaluates any integer encoding x = (tau, a, p) into:
- f_1: passenger waiting-time change (passenger-seconds/day, Eq. 1)
- f_2: unserved charging energy (kWh/day, Eq. 5)
- f_3: daily operating cost with two-tier TOU, throughput degradation, and peak demand (Eq. 6)
- physical feasibility flag v_e in {0, 1} checking Eqs. (5)-(12)
- operational eligibility under Delta w <= 1e-8 and f_3 <= 1.10 * f_3^base (Eq. 49)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple
import numpy as np

from .allocator import (
    AllocatorMode,
    EPS_CAP_KW,
    PriorityMode,
    SlotClaim,
    allocate_slot_energy,
    priority_key,
)
from .instances import ScenarioInstance


@dataclass
class EvalResult:
    """Output of a single deterministic chronological simulation."""

    f1: float
    f2: float
    f3: float
    feasible: bool
    delivered_anchored_kWh: float
    unserved_serviceable_kWh: float
    serviceable_demand_S_kWh: float
    waiting_change_s: float
    cost_ratio: float
    eligible: bool
    degradation_cost: float
    peak_power_kW: float
    site_utilization: float
    delivered_per_request: np.ndarray

    @property
    def f_vec(self) -> np.ndarray:
        return np.array([self.f1, self.f2, self.f3], dtype=np.float64)

    @property
    def delivery_share(self) -> float:
        if self.serviceable_demand_S_kWh <= 0.0:
            return 0.0
        return self.delivered_anchored_kWh / self.serviceable_demand_S_kWh

    @property
    def kpi_vector(self) -> np.ndarray:
        """Five lower-is-better dimensions used by final-phase KPI verification (Section 4.4, Eq. 45)."""
        return np.array(
            [self.f1, self.f2, self.f3, self.degradation_cost, self.peak_power_kW],
            dtype=np.float64,
        )


def project_offsets(tau: np.ndarray, inst: ScenarioInstance) -> np.ndarray:
    """Deterministic decoder projection preserving domain [-tau_max, tau_max] and positive headways."""
    proj = np.clip(np.rint(tau).astype(np.int32), -inst.tau_max, inst.tau_max)
    # Ensure route-level ordering does not invert consecutive departures
    for r in range(inst.n_R):
        buses_r = np.where(inst.bus_route == r)[0]
        for idx in range(1, buses_r.size):
            b_prev, b_curr = buses_r[idx - 1], buses_r[idx]
            # Keep relative shift bounded so positive headway is preserved
            if proj[b_curr] - proj[b_prev] < -inst.tau_max:
                proj[b_curr] = max(-inst.tau_max, proj[b_prev] - inst.tau_max)
    return proj


def shift_dwell_schedule(inst: ScenarioInstance, tau_proj: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Apply whole-duty offset tau_i to dwell site masks and propulsion distance."""
    n_I, T = inst.n_I, inst.T
    dwell = np.full((n_I, T), -1, dtype=np.int32)
    dist = np.zeros((n_I, T), dtype=np.float64)
    for i in range(n_I):
        sh = int(tau_proj[i])
        if sh == 0:
            dwell[i] = inst.base_dwell_site[i]
            dist[i] = inst.base_travel_dist[i]
        elif sh > 0:
            dwell[i, sh:] = inst.base_dwell_site[i, :T - sh]
            dist[i, sh:] = inst.base_travel_dist[i, :T - sh]
        else:
            s = -sh
            dwell[i, :T - s] = inst.base_dwell_site[i, s:]
            dist[i, :T - s] = inst.base_travel_dist[i, s:]
    return dwell, dist


class ChronologicalEvaluator:
    """Deterministic chronological evaluator for dual-duty electric buses."""

    def __init__(
        self,
        inst: ScenarioInstance,
        allocator_mode: AllocatorMode = AllocatorMode.TWO_PASS_WF,
        priority_mode: PriorityMode = PriorityMode.DEADLINE_FIRST,
    ) -> None:
        self.inst = inst
        self.allocator_mode = allocator_mode
        self.priority_mode = priority_mode
        self.serviceable_mask = inst.serviceable_anchored_mask()
        self.S_kWh = float(np.sum(inst.req_zeta[self.serviceable_mask]))
        self.median_pi_bus = float(np.median(inst.pi_bus))
        self.eval_calls = 0

        # Precompute floating lane deterministic trajectory (decision-independent)
        self._float_grid_t, self._float_delivered = self._simulate_floating_lane()

        # Precompute zero-V2V, zero-offset baseline cost f_3^base
        self.f3_base = self._compute_baseline_cost()

    def _simulate_floating_lane(self) -> Tuple[np.ndarray, np.ndarray]:
        """Simulate floating requests over the independent global grid lane (Eq. 12)."""
        inst = self.inst
        T = inst.T
        dt = inst.delta_t_hr
        g_float = np.zeros(T, dtype=np.float64)
        delivered = np.zeros(inst.K, dtype=np.float64)
        float_ids = np.where(~inst.is_anchored)[0]
        if float_ids.size == 0:
            return g_float, delivered

        rem = inst.req_zeta[float_ids].copy()
        for t in range(T):
            active_idx = [
                j for j, k in enumerate(float_ids)
                if rem[j] > EPS_CAP_KW and inst.req_t_minus[k] <= t <= inst.req_t_plus[k]
            ]
            if not active_idx:
                continue
            tot_p = len(active_idx) * inst.P_float_kW
            lam = min(1.0, inst.P_float_cap_kW / tot_p) if tot_p > 0.0 else 1.0
            for j in active_idx:
                k = int(float_ids[j])
                take = min(rem[j], inst.P_float_kW * lam * dt)
                rem[j] -= take
                delivered[k] += take
                g_float[t] += take
        return g_float, delivered

    def _compute_baseline_cost(self) -> float:
        """Compute f_3^base for the zero-V2V, zero-offset baseline."""
        inst = self.inst
        tau0 = np.zeros(inst.n_I, dtype=np.int32)
        a0 = np.full(inst.K, -1, dtype=np.int32)
        p0 = np.zeros(inst.K, dtype=np.int32)
        res = self._evaluate_core(tau0, a0, p0, f3_base_override=1.0)
        return max(res.f3, 1.0)

    def decode_vector(self, x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Split and clip integer encoding x = (tau, a, p) (Table 1)."""
        inst = self.inst
        tau = project_offsets(x[:inst.n_I], inst)
        a = np.clip(np.rint(x[inst.n_I:inst.n_I + inst.K]).astype(np.int32), -1, inst.n_I - 1)
        p = np.clip(np.rint(x[inst.n_I + inst.K:]).astype(np.int32), 0, inst.L)
        # Floating requests are reset to inert genes
        a[~inst.is_anchored] = -1
        p[~inst.is_anchored] = 0
        return tau, a, p

    def evaluate(self, x: np.ndarray) -> EvalResult:
        """Evaluate decision vector x and increment exact evaluation counter."""
        self.eval_calls += 1
        tau, a, p = self.decode_vector(x)
        return self._evaluate_core(tau, a, p, f3_base_override=self.f3_base)

    def _evaluate_core(
        self,
        tau: np.ndarray,
        a: np.ndarray,
        p: np.ndarray,
        f3_base_override: float,
    ) -> EvalResult:
        inst = self.inst
        n_I, T = inst.n_I, inst.T
        dt = inst.delta_t_hr
        dwell, dist = shift_dwell_schedule(inst, tau)

        # f_1: passenger waiting-time change (Eq. 1)
        f1 = float(np.dot(inst.w_wait, tau))
        waiting_change_s = f1 / max(inst.P_total, 1e-12)

        # Initialize battery SoC and remaining request demands
        soc = np.full(n_I, inst.s0 * inst.B_kWh, dtype=np.float64)
        soc_min_kWh = inst.s_min * inst.B_kWh
        soc_max_kWh = inst.s_max * inst.B_kWh

        xi = inst.req_zeta.copy()
        delivered = self._float_delivered.copy()
        g_bus_t = np.zeros(T, dtype=np.float64)
        feasible = True

        # Pre-index anchored requests assigned to each bus i, sorted by priority rho_k
        bus_requests: List[List[int]] = [[] for _ in range(n_I)]
        for k in range(inst.K):
            if inst.is_anchored[k] and a[k] >= 0 and p[k] > 0:
                bus_requests[int(a[k])].append(k)
        for i in range(n_I):
            bus_requests[i].sort(
                key=lambda k: priority_key(
                    k, int(inst.req_t_plus[k]), float(inst.req_zeta[k]), self.priority_mode
                )
            )

        active_site_slots = 0
        util_sum = 0.0

        # Chronological simulation over slots t = 0..T-1
        for t in range(T):
            # 1) Propulsion consumption
            prop_drain = inst.gamma_kWh_per_km * dist[:, t]

            # 2) Terminal bus recharge (independent cap P_grid_bus^cap, Eq. 11)
            recharge_req = np.zeros(n_I, dtype=np.float64)
            site_rechargers: Dict[int, List[int]] = {}
            price_trigger = inst.pi_bus[t] <= inst.chi_pi * self.median_pi_bus
            for i in range(n_I):
                u = int(dwell[i, t])
                if u >= 0 and inst.P_bus_kW > 0.0:
                    pre_soc = soc[i] - prop_drain[i]
                    if price_trigger or pre_soc < inst.chi_s * inst.B_kWh:
                        head = max(0.0, soc_max_kWh - pre_soc)
                        req_e = min(inst.P_bus_kW * dt, head)
                        if req_e > EPS_CAP_KW:
                            recharge_req[i] = req_e
                            site_rechargers.setdefault(u, []).append(i)

            admitted_recharge = np.zeros(n_I, dtype=np.float64)
            for u, buses_u in site_rechargers.items():
                tot_kw = sum(recharge_req[i] / dt for i in buses_u)
                scale_r = min(1.0, inst.P_grid_bus_cap_kW / tot_kw) if tot_kw > 0.0 else 1.0
                for i in buses_u:
                    admitted_recharge[i] = recharge_req[i] * scale_r
                    g_bus_t[t] += admitted_recharge[i]

            # 3) Collision arbitration (Eq. 9): at most one active V2V delivery per bus-slot
            site_claims: Dict[int, List[SlotClaim]] = {}
            claim_bus: Dict[int, int] = {}
            for i in range(n_I):
                u = int(dwell[i, t])
                if u < 0:
                    continue
                avail_energy = max(0.0, (soc[i] - prop_drain[i] + admitted_recharge[i]) - soc_min_kWh)
                if avail_energy <= EPS_CAP_KW:
                    continue
                for k in bus_requests[i]:
                    if xi[k] <= EPS_CAP_KW:
                        continue
                    if int(inst.req_site[k]) != u:
                        continue
                    if not (inst.req_t_minus[k] <= t <= inst.req_t_plus[k]):
                        continue
                    # Cap offered power by bus's available giver-side energy in this slot
                    offer_kW = min(
                        inst.delta_P_kW * float(p[k]),
                        avail_energy / dt,
                    )
                    if offer_kW <= EPS_CAP_KW:
                        continue
                    site_claims.setdefault(u, []).append(
                        SlotClaim(
                            k=k,
                            t_plus=int(inst.req_t_plus[k]),
                            zeta=float(inst.req_zeta[k]),
                            xi=float(xi[k]),
                            power_kW=offer_kW,
                        )
                    )
                    claim_bus[k] = i
                    break  # Eq. (9): one active delivery per bus per slot

            # 4) Site power sharing & residual redistribution (Algorithm 1, Eq. 10)
            v2v_drain = np.zeros(n_I, dtype=np.float64)
            for u, claims_u in site_claims.items():
                d_u, xi_u = allocate_slot_energy(
                    claims=claims_u,
                    p_cap_kW=inst.P_cap_kW,
                    eta_v=inst.eta_v,
                    delta_t_hr=dt,
                    mode=self.allocator_mode,
                    priority_mode=self.priority_mode,
                )
                slot_used_kW = 0.0
                for k, dk in d_u.items():
                    if dk > 0.0:
                        delivered[k] += dk
                        xi[k] = xi_u[k]
                        giver_drain = dk / inst.eta_v
                        v2v_drain[claim_bus[k]] += giver_drain
                        slot_used_kW += dk / (inst.eta_v * dt)
                if inst.P_cap_kW > 0.0:
                    active_site_slots += 1
                    util_sum += min(1.0, slot_used_kW / inst.P_cap_kW)

            # 5) Battery SoC update and physical bound check (Eqs. 5-6)
            soc = soc - prop_drain + admitted_recharge - v2v_drain
            if np.any(soc < soc_min_kWh - 1e-6) or np.any(soc > soc_max_kWh + 1e-6):
                feasible = False

        # f_2: total unserved energy (Eq. 5)
        unserved_all = np.maximum(0.0, inst.req_zeta - delivered)
        f2 = float(np.sum(unserved_all))
        delivered_anchored = float(np.sum(delivered[self.serviceable_mask]))
        unserved_serviceable = max(0.0, self.S_kWh - delivered_anchored)

        # f_3: grid purchases + V2V throughput degradation + hourly peak demand (Eq. 6)
        grid_cost = float(np.dot(inst.pi_bus, g_bus_t) + np.dot(inst.pi_float, self._float_grid_t))
        v2v_throughput = float(np.sum(delivered[inst.is_anchored])) / inst.eta_v
        deg_cost = inst.c_deg * v2v_throughput

        slots_per_hr = max(1, int(round(60 / inst.delta_t_min)))
        total_grid_t = g_bus_t + self._float_grid_t
        n_hours = T // slots_per_hr
        if n_hours > 0:
            hourly_power = total_grid_t[:n_hours * slots_per_hr].reshape(n_hours, slots_per_hr).sum(axis=1)
            peak_power = float(np.max(hourly_power))
        else:
            peak_power = float(np.sum(total_grid_t))
        f3 = grid_cost + deg_cost + inst.c_pk * peak_power

        cost_ratio = f3 / f3_base_override
        eligible = bool(feasible and waiting_change_s <= 1e-8 and cost_ratio <= 1.10)
        site_util = util_sum / active_site_slots if active_site_slots > 0 else 0.0

        return EvalResult(
            f1=f1,
            f2=f2,
            f3=f3,
            feasible=feasible,
            delivered_anchored_kWh=delivered_anchored,
            unserved_serviceable_kWh=unserved_serviceable,
            serviceable_demand_S_kWh=self.S_kWh,
            waiting_change_s=waiting_change_s,
            cost_ratio=cost_ratio,
            eligible=eligible,
            degradation_cost=deg_cost,
            peak_power_kW=peak_power,
            site_utilization=site_util,
            delivered_per_request=delivered,
        )
