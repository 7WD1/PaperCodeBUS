"""Exact CP-SAT benchmark model and Theorem 2 (3-PARTITION) reduction verifier.

Implements Section 3.5 (Theorem 2, Corollary 1), Section 5.6.2 (Table 22), and Appendix C (Table C.1).
Uses OR-Tools CP-SAT when installed, and includes a zero-dependency verifier for
the m = 2 worked 3-PARTITION reduction example in Appendix C.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple
import numpy as np

from .allocator import AllocatorMode
from .evaluator import ChronologicalEvaluator
from .instances import ScenarioInstance, generate_exact_instance


def verify_theorem2_m2_example() -> Dict[str, object]:
    """Verify the m = 2 3-PARTITION reduction example in Appendix C.

    Instance: m = 2 buses, B_avail = 100 kWh (B_bat = 125 kWh, s0 = 1.0, s_min = 0.2),
    6 anchored requests with demands a = [30, 34, 36, 26, 40, 34] (sum = 200)
    and disjoint single-slot windows [0,0]..[5,5].
    Group A = {0,1,2} -> 30+34+36 = 100; Group B = {3,4,5} -> 26+40+34 = 100.
    """
    a_demands = np.array([30.0, 34.0, 36.0, 26.0, 40.0, 34.0], dtype=np.float64)
    m, K, T = 2, 6, 6
    inst = ScenarioInstance(
        name="theorem2_m2_feasible",
        seed=0,
        n_I=m,
        n_S=1,
        n_H=1,
        n_R=m,
        T=T,
        delta_t_min=60,
        tau_max=0,
        B_kWh=125.0,
        s0=1.0,
        s_min=0.20,
        s_max=1.00,
        eta_v=1.0,
        delta_P_kW=100.0,
        L=1,
        P_cap_kW=100.0,
        P_bus_kW=0.0,
        c_deg=0.0,
        c_pk=0.0,
        base_dwell_site=np.zeros((m, T), dtype=np.int32),
        base_travel_dist=np.zeros((m, T), dtype=np.float64),
        round_trips_J=np.zeros(m, dtype=np.int32),
        bus_route=np.arange(m, dtype=np.int32),
        w_wait=np.zeros(m, dtype=np.float64),
        P_total=1.0,
        is_anchored=np.ones(K, dtype=bool),
        req_site=np.zeros(K, dtype=np.int32),
        req_t_minus=np.arange(K, dtype=np.int32),
        req_t_plus=np.arange(K, dtype=np.int32),
        req_zeta=a_demands,
        pi_bus=np.zeros(T, dtype=np.float64),
        pi_float=np.zeros(T, dtype=np.float64),
        pi_prox=np.full((K, m), 0.5, dtype=np.float64),
    )

    ev = ChronologicalEvaluator(inst, allocator_mode=AllocatorMode.TWO_PASS_WF)
    # Partition assignment: Group A -> bus 0, Group B -> bus 1
    x_part = np.concatenate([
        np.zeros(m, dtype=np.int32),
        np.array([0, 0, 0, 1, 1, 1], dtype=np.int32),
        np.ones(K, dtype=np.int32),
    ])
    res_feas = ev.evaluate(x_part)

    # Perturbed infeasible total (sum = 202 > 200): any assignment leaves f2 >= 2 kWh
    inst_infeas = ScenarioInstance(**{**inst.__dict__, "req_zeta": np.array([30.0, 35.0, 35.0, 26.0, 40.0, 36.0])})
    ev_infeas = ChronologicalEvaluator(inst_infeas, allocator_mode=AllocatorMode.TWO_PASS_WF)
    res_infeas = ev_infeas.evaluate(x_part)

    return {
        "feasible_f2": res_feas.f2,
        "feasible_ok": bool(res_feas.feasible and abs(res_feas.f2) < 1e-9),
        "infeasible_f2": res_infeas.f2,
        "infeasible_has_shortfall": bool(res_infeas.f2 >= 2.0 - 1e-9),
    }


def solve_f2_cpsat(inst: ScenarioInstance, time_limit_s: float = 60.0) -> Dict[str, object]:
    """Minimize unserved anchored energy f_2 on fixed-offset instance via OR-Tools CP-SAT."""
    try:
        from ortools.sat.python import cp_model
    except ImportError as exc:
        raise ImportError("Install `ortools>=9.10` to run the exact CP-SAT benchmark.") from exc

    model = cp_model.CpModel()
    m, K, T = inst.n_I, inst.K, inst.T
    scale = 10  # 0.1 kWh integer unit
    avail = int(round((inst.s0 - inst.s_min) * inst.B_kWh * scale))
    demands = [int(round(float(z) * scale)) for z in inst.req_zeta]

    # y[k, i] = 1 iff request k assigned to bus i
    y = {(k, i): model.NewBoolVar(f"y_{k}_{i}") for k in range(K) for i in range(m)}
    # z[k, i, t] = 1 iff bus i serves request k in slot t
    z = {}
    for k in range(K):
        model.Add(sum(y[k, i] for i in range(m)) <= 1)
        for i in range(m):
            slots = [t for t in range(int(inst.req_t_minus[k]), int(inst.req_t_plus[k]) + 1) if inst.base_dwell_site[i, t] == inst.req_site[k]]
            for t in slots:
                z[k, i, t] = model.NewBoolVar(f"z_{k}_{i}_{t}")
            model.Add(sum(z[k, i, t] for t in slots) == y[k, i])

    # Eq. (9): at most one active delivery per bus per slot
    for i in range(m):
        for t in range(T):
            vars_it = [z[k, i, t] for k in range(K) if (k, i, t) in z]
            if vars_it:
                model.Add(sum(vars_it) <= 1)
        # Battery energy capacity bound
        model.Add(sum(demands[k] * y[k, i] for k in range(K)) <= avail)

    total_d = sum(demands)
    served = sum(demands[k] * y[k, i] for k in range(K) for i in range(m))
    model.Minimize(total_d - served)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    status = solver.Solve(model)
    return {
        "status": solver.StatusName(status),
        "f2_kWh": solver.ObjectiveValue() / scale if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None,
        "best_bound_kWh": solver.BestObjectiveBound() / scale,
        "wall_time_s": solver.WallTime(),
    }
