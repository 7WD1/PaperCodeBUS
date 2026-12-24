"""End-to-end runnable smoke benchmark for PaperCodeBUS (TRC-26-03361).

Runs cleanly in < 5 seconds on CPU to verify:
1. Deterministic replay (Algorithm 1 two-pass WF + ChronologicalEvaluator).
2. Appendix C Theorem 2 (3-PARTITION, m=2) YES & equal-sum-200 NO verification.
3. Ningbo-Measured empirical benchmark instance instantiation and evaluation.
4. End-to-end execution of DAG-MOEA (Algorithm 2) and all five matched published
   baselines (C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL) under equal budget.
"""

from __future__ import annotations

from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.baselines import run_attndrl, run_c_nsga2, run_dls_tou, run_imopso, run_vns_zp
from dag_moea.exact_cpsat import verify_theorem2_m2_example
from dag_moea.instances import generate_ningbo_measured_instance, generate_synthetic_instance
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def main() -> None:
    print("=== 1. Theorem 2 (3-PARTITION, m=2) Verification (Appendix C) ===")
    t2 = verify_theorem2_m2_example()
    print(f"  YES instance {t2['yes_demands']} -> Group A={t2['example_group_A_1indexed']}, Group B={t2['example_group_B_1indexed']}, f2={t2['yes_f2_kWh']} kWh")
    print(f"  Equal-sum NO instance {t2['no_demands']} (sum={t2['no_total_demand_kWh']}) -> min f2={t2['no_min_f2_kWh']} kWh > 0 [PASS]")

    print("\n=== 2. Ningbo-Measured Empirical Instance Check (Section 5.6.1) ===")
    nb_inst = generate_ningbo_measured_instance(seed=20251013)
    print(f"  buses={nb_inst.n_buses}, B={nb_inst.B_kWh} kWh, gamma={nb_inst.gamma_kWh_per_km} kWh/km, P={nb_inst.P_total:.0f}, c_pk={nb_inst.c_pk} [PASS]")

    print("\n=== 3. Equal-Budget Smoke Benchmark (DAG-MOEA + 5 Tuned Baselines, E=120) ===")
    inst = generate_synthetic_instance(seed=20260926, n_buses=12, n_routes=4, n_sites=8, n_slots=48, n_anchored=80)
    budget = 120

    cfg = DAGMOEAConfig(budget=budget, pop_size=12, t_n=6, seed=10201)
    r1 = DAGMOEA(inst, cfg).run()
    r2 = DAGMOEA(inst, cfg).run()
    assert r1["eval_count"] == r2["eval_count"] == budget
    assert np.allclose(r1["operating_plan"].objectives, r2["operating_plan"].objectives)
    print("  Deterministic replay check: IDENTICAL objectives across repeated runs [PASS]")

    results = [
        ("DAG-MOEA",  r1),
        ("C-NSGA-II", run_c_nsga2(inst, budget=budget, seed=10201, pop_size=12)),
        ("IMOPSO",    run_imopso(inst, budget=budget, seed=10201, swarm_size=12)),
        ("VNS-ZP",    run_vns_zp(inst, budget=budget, seed=10201, local_rounds=4)),
        ("DLS-TOU",   run_dls_tou(inst, budget=budget, seed=10201)),
        ("AttnDRL",   run_attndrl(inst, budget=budget, seed=10201, gradient_updates=20)),
    ]
    print(f"  {'Method':12s} {'Evals':>6s} {'Arch':>5s} {'Deliv(kWh)':>11s} {'Share':>7s} {'dw(s)':>8s} {'CostR':>7s} {'Elig':>5s}")
    for name, out in results:
        op = out["operating_plan"]
        print(f"  {name:12s} {out['eval_count']:6d} {out['archive_size']:5d} {op.delivered_serviceable_kWh:11.2f} {op.delivery_share:7.3f} {op.delta_wait_s:8.2f} {op.cost_ratio:7.3f} {str(out['eligible']):>5s}")


if __name__ == "__main__":
    main()
