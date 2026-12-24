"""Exact CP-SAT benchmark model and Theorem 2 (3-PARTITION) reduction verifier.

Implements Section 3.6 (Theorem 2, Corollary 1), Section 5.6.2 (Table 22), and Appendix C (Table C.1).
- Multi-slot V2V delivery formulation enforcing per-slot power cap P(L), V2V site cap P^cap (Eq. 10),
  one active delivery per bus per slot (Eq. 9), and chronological battery reserve (Eq. 7).
- Supports scalar f_2 minimization (K >= 30) and epsilon-constraint multiobjective frontier
  enumeration (K <= 24).
- Runs exact CP-SAT if `ortools` is installed, and always runs the self-contained
  Theorem 2 m=2 YES/NO verifier (equal-sum-200 NO-instance [27, 28, 31, 36, 38, 40]).
"""

from __future__ import annotations

from fractions import Fraction
from itertools import combinations
from typing import Dict, List, Optional, Tuple
import numpy as np

from .instances import ProblemInstance


def verify_theorem2_m2_example() -> Dict[str, object]:
    """Verify the Appendix C (Table C.1) worked m=2 3-PARTITION reduction (YES and equal-sum NO).

    YES instance: a = [30, 34, 36, 26, 40, 34], sum = 200, B_part = 100 -> Group A={1,2,3}, Group B={4,5,6}, f2=0.
    NO instance:  a = [27, 28, 31, 36, 38, 40], sum = 200, B_part = 100, all in (25, 50) ->
                  total demand equals exact total battery capacity (200 kWh), yet NO subset sums to 100,
                  forcing f2 >= 1 kWh across every possible assignment.
    """
    B_part = 100
    demands_yes = [30, 34, 36, 26, 40, 34]
    assert all(B_part / 4 < a < B_part / 2 for a in demands_yes)
    assert sum(demands_yes) == 2 * B_part

    valid_partitions: List[Tuple[Tuple[int, ...], Tuple[int, ...]]] = []
    for comb in combinations(range(len(demands_yes)), 3):
        other = tuple(i for i in range(len(demands_yes)) if i not in comb)
        if sum(demands_yes[i] for i in comb) == B_part and sum(demands_yes[i] for i in other) == B_part:
            valid_partitions.append((comb, other))
    assert len(valid_partitions) >= 2

    # Genuine equal-sum-200 NO-instance (all items in (25, 50), sum == 200, no valid 3-partition)
    demands_no = [27, 28, 31, 36, 38, 40]
    assert all(B_part / 4 < a < B_part / 2 for a in demands_no)
    assert sum(demands_no) == 2 * B_part

    min_unserved_no = float("inf")
    for mask in range(1 << len(demands_no)):
        g1 = sum(demands_no[i] for i in range(len(demands_no)) if (mask >> i) & 1)
        g2 = sum(demands_no[i] for i in range(len(demands_no)) if not ((mask >> i) & 1))
        delivered = min(g1, B_part) + min(g2, B_part)
        min_unserved_no = min(min_unserved_no, sum(demands_no) - delivered)
    assert min_unserved_no == 1

    return {
        "B_part_kWh": B_part,
        "yes_demands": demands_yes,
        "yes_partition_count": len(valid_partitions),
        "example_group_A_1indexed": [i + 1 for i in valid_partitions[0][0]],
        "example_group_B_1indexed": [i + 1 for i in valid_partitions[0][1]],
        "yes_f2_kWh": 0.0,
        "no_demands": demands_no,
        "no_total_demand_kWh": sum(demands_no),
        "no_min_f2_kWh": float(min_unserved_no),
    }


def solve_f2_cpsat(
    inst: ProblemInstance,
    time_limit_s: float = 60.0,
    scale_int: int = 1000,
    f3_upper_bound: Optional[float] = None,
) -> Dict[str, object]:
    """Multi-slot exact CP-SAT model minimizing unserved energy f_2 (Eqs. 5, 7, 9, 10).

    Models continuous-scaled per-slot delivery d_{k,i,t} bounded by per-slot V2V power cap
    eta_v * P(L) * delta_t * z_{k,i,t} and physical site cap P^cap (Eq. 10), enforcing at most
    one active delivery per bus per slot (Eq. 9) and usable battery energy per bus (Eq. 7).
    On disjoint-window instances (such as Theorem 2), this feasible set coincides identically with
    `ChronologicalEvaluator`; on overlapping-window instances, free per-slot power dispatch forms a
    valid lower-bound relaxation of Algorithm 1's deterministic rho_k arbitration, making DAG-MOEA's
    dual-bound gaps in Table 22 conservative upper bounds. Optional `f3_upper_bound` supports
    epsilon-constraint Pareto frontier enumeration for K <= 24.
    """
    try:
        from ortools.sat.python import cp_model
    except ImportError:
        return {
            "status": "ORTOOLS_NOT_INSTALLED",
            "message": "Install optional dependency `ortools>=9.10` to execute CP-SAT benchmarks.",
        }

    model = cp_model.CpModel()
    m = inst.n_buses
    T = inst.n_slots
    anchored = [r for r in inst.requests if r.is_anchored]
    usable_int = int(round((inst.s0 - inst.s_min) * inst.B_kWh * scale_int))
    # Exact integer power step at scale_int=1000 (0.92 * 7.5 * 5/60 * 1000 = 575 exact; 575*16 = 9200 = 9.20 kWh)
    step_deliv_int = int(round(inst.eta_v * inst.delta_P_kW * inst.delta_t_h * scale_int))
    max_slot_deliv_int = step_deliv_int * inst.L_max
    site_cap_deliv_int = int(round(inst.eta_v * inst.P_site_cap_kW * inst.delta_t_h * scale_int))

    y = {}      # request k assigned to bus i
    p_idx = {}  # request-level discrete dispensing power index p_k in {0, ..., L_max} (Table 1)
    z = {}      # bus i active on request k in slot t
    d = {}      # request-side energy delivered to k by bus i in slot t (scaled by scale_int)

    for r in anchored:
        k = r.req_id
        dem_int = int(round(r.demand_kWh * scale_int))
        p_idx[k] = model.NewIntVar(0, inst.L_max, f"p_{k}")
        for i in range(m):
            elig_slots = [t for t in range(r.t_start, r.t_end + 1) if inst.base_dwell_site[i, t] == r.stop_id]
            if not elig_slots:
                continue
            y[(k, i)] = model.NewBoolVar(f"y_{k}_{i}")
            for t in elig_slots:
                z[(k, i, t)] = model.NewBoolVar(f"z_{k}_{i}_{t}")
                d[(k, i, t)] = model.NewIntVar(0, min(dem_int, max_slot_deliv_int), f"d_{k}_{i}_{t}")
                model.Add(z[(k, i, t)] <= y[(k, i)])
                model.Add(d[(k, i, t)] <= max_slot_deliv_int * z[(k, i, t)])
                # Enforce request-level discrete power cap eta_v * (Delta_P * p_k) * delta_t
                model.Add(d[(k, i, t)] <= step_deliv_int * p_idx[k])
        # At most one assigned bus per request
        if any((k, i) in y for i in range(m)):
            model.Add(sum(y[(k, i)] for i in range(m) if (k, i) in y) <= 1)
            # Total delivered to k cannot exceed zeta_k
            model.Add(
                sum(d[(k, i, t)] for i in range(m) for t in range(r.t_start, r.t_end + 1) if (k, i, t) in d)
                <= dem_int
            )

    # Eq. (9): at most one active delivery per bus per slot
    for i in range(m):
        for t in range(T):
            terms = [z[(r.req_id, i, t)] for r in anchored if (r.req_id, i, t) in z]
            if terms:
                model.Add(sum(terms) <= 1)

    # Eq. (10): shared physical V2V site power cap P^cap per site-slot
    for u in range(inst.n_sites):
        for t in range(T):
            terms = [d[(r.req_id, i, t)] for r in anchored if r.stop_id == u for i in range(m) if (r.req_id, i, t) in d]
            if terms:
                model.Add(sum(terms) <= site_cap_deliv_int)

    # Eq. (7): exact rational giver-side bus energy drain <= usable battery energy (no rounding tightening)
    eta_frac = Fraction(inst.eta_v).limit_denominator(10000)
    for i in range(m):
        bus_d = [d[(r.req_id, i, t)] for r in anchored for t in range(r.t_start, r.t_end + 1) if (r.req_id, i, t) in d]
        if bus_d:
            model.Add(sum(bus_d) * eta_frac.denominator <= usable_int * eta_frac.numerator)

    total_deliv_expr = sum(d.values()) if d else 0
    if f3_upper_bound is not None and inst.c_deg > 0:
        # Approximate throughput degradation bound for epsilon-constraint frontier slices
        max_deliv_for_f3 = int(round((f3_upper_bound * inst.eta_v / inst.c_deg) * scale_int))
        model.Add(total_deliv_expr <= max(0, max_deliv_for_f3))

    total_dem_int = sum(int(round(r.demand_kWh * scale_int)) for r in anchored)
    model.Minimize(total_dem_int - total_deliv_expr)

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = float(time_limit_s)
    status = solver.Solve(model)
    obj = solver.ObjectiveValue() / scale_int if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    bound = solver.BestObjectiveBound() / scale_int if status in (cp_model.OPTIMAL, cp_model.FEASIBLE) else None
    gap = None
    if obj is not None and bound is not None and obj > 1e-9:
        gap = max(0.0, (obj - bound) / obj)

    return {
        "status": solver.StatusName(status),
        "f2_unserved_kWh": obj,
        "dual_bound_kWh": bound,
        "gap": gap,
        "wall_time_s": solver.WallTime(),
        "branches": solver.NumBranches(),
    }


def enumerate_cpsat_frontier(
    inst: ProblemInstance,
    max_points: int = 25,
    time_limit_s: float = 30.0,
    eps_step_kWh: Optional[float] = None,
) -> List[Dict[str, object]]:
    """Adaptive epsilon-constraint CP-SAT (f_2, f_3) Pareto frontier enumeration (K <= 24, Sec. 5.6.2).

    Starts from the minimum-unserved-energy (maximum-delivery) anchor point and iteratively
    tightens the f_3 upper bound strictly below each discovered solution's realized f_3 until
    zero delivery or infeasibility, returning only distinct nondominated (f_2, f_3) frontier points.
    """
    base = solve_f2_cpsat(inst, time_limit_s=time_limit_s)
    if base.get("status") == "ORTOOLS_NOT_INSTALLED" or base.get("f2_unserved_kWh") is None:
        return [base]
    total_dem = sum(r.demand_kWh for r in inst.requests if r.is_anchored)
    c_per_kwh = inst.c_deg / max(inst.eta_v, 1e-9)

    def _annotate(pt: Dict[str, object]) -> Dict[str, object]:
        deliv = max(0.0, total_dem - float(pt["f2_unserved_kWh"]))
        out = dict(pt)
        out["delivered_kWh"] = round(deliv, 6)
        out["f3_deg_cost"] = round(c_per_kwh * deliv, 6)
        return out

    first = _annotate(base)
    max_deliv = float(first["delivered_kWh"])
    step_kwh = eps_step_kWh if eps_step_kWh is not None else max(1.0, max_deliv / max(max_points - 1, 1))
    frontier: List[Dict[str, object]] = [first]
    cur_f3 = float(first["f3_deg_cost"])

    for _ in range(max_points - 1):
        next_ub = cur_f3 - c_per_kwh * step_kwh
        if next_ub < -1e-6:
            break
        pt = solve_f2_cpsat(inst, time_limit_s=time_limit_s, f3_upper_bound=max(0.0, next_ub))
        if pt.get("f2_unserved_kWh") is None:
            break
        ann = _annotate(pt)
        if abs(float(ann["f2_unserved_kWh"]) - float(frontier[-1]["f2_unserved_kWh"])) > 1e-6:
            frontier.append(ann)
        cur_f3 = min(next_ub, float(ann["f3_deg_cost"]))
        if cur_f3 <= 1e-6:
            break

    # Ensure zero-delivery extreme point (f_3 = 0, f_2 = total_dem) is included
    if float(frontier[-1]["f3_deg_cost"]) > 1e-6:
        zero_pt = solve_f2_cpsat(inst, time_limit_s=time_limit_s, f3_upper_bound=0.0)
        if zero_pt.get("f2_unserved_kWh") is not None:
            frontier.append(_annotate(zero_pt))

    # Filter strictly nondominated (f_2, f_3) points sorted by ascending f_2
    frontier.sort(key=lambda d: (float(d["f2_unserved_kWh"]), float(d["f3_deg_cost"])))
    nd: List[Dict[str, object]] = []
    best_f3 = float("inf")
    for pt in frontier:
        f3_val = float(pt["f3_deg_cost"])
        if f3_val < best_f3 - 1e-6:
            nd.append(pt)
            best_f3 = f3_val
    return nd
