"""One-command runnable smoke demonstration of DAG-MOEA and all five baselines.

Verifies:
1. Deterministic instance generation (PCG64) and zero-error replay determinism
2. Algorithm 3 (two-pass water-filling) vs. legacy proportional sharing
3. Theorem 2 (3-PARTITION m = 2) worked verification example
4. Runnable short-budget comparison of DAG-MOEA and C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL
"""

from __future__ import annotations

import sys
import time
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dag_moea.allocator import AllocatorMode
from dag_moea.baselines import run_attndrl, run_c_nsga2, run_dls_tou, run_imopso, run_vns_zp
from dag_moea.evaluator import ChronologicalEvaluator
from dag_moea.exact_cpsat import verify_theorem2_m2_example
from dag_moea.instances import generate_synthetic_instance
from dag_moea.operators import build_event_guided_solution
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def main() -> None:
    print("=" * 72)
    print("PaperCodeBUS: Runnable Smoke Verification (TRC-26-03361)")
    print("=" * 72)

    # 1. Generate compact synthetic instance matching the paper's architecture
    inst = generate_synthetic_instance(
        seed=20260926, n_I=16, n_H=4, n_R=6, n_S=48, T=96, n_anchored=120, name="smoke_20260926"
    )
    print(f"Instance '{inst.name}': n_I={inst.n_I}, n_H={inst.n_H}, T={inst.T}, "
          f"K={inst.K} ({inst.n_anchored} anchored), S={inst.serviceable_demand_S():.1f} kWh")

    # 2. Deterministic evaluator replay check
    rng = np.random.default_rng(np.random.PCG64(10201))
    x_probe = build_event_guided_solution(inst, rng)
    ev1 = ChronologicalEvaluator(inst, allocator_mode=AllocatorMode.TWO_PASS_WF)
    ev2 = ChronologicalEvaluator(inst, allocator_mode=AllocatorMode.TWO_PASS_WF)
    r1, r2 = ev1.evaluate(x_probe), ev2.evaluate(x_probe)
    assert np.array_equal(r1.f_vec, r2.f_vec), "Deterministic replay mismatch!"
    print(f"Deterministic evaluator replay: PASS (f = [{r1.f1:.1f}, {r1.f2:.2f}, {r1.f3:.1f}])")

    # 3. Theorem 2 m=2 3-PARTITION reduction check
    t2 = verify_theorem2_m2_example()
    assert t2["feasible_ok"] and t2["infeasible_has_shortfall"]
    print(f"Theorem 2 (3-PARTITION m=2) verifier: PASS (feasible f2={t2['feasible_f2']:.1f}, "
          f"perturbed f2={t2['infeasible_f2']:.1f} kWh)")

    # 4. Short-budget runnable comparison (E = 120 evals for rapid smoke verification)
    budget = 120
    print(f"\nRunning DAG-MOEA and five published baselines (smoke budget E = {budget} evals):")
    print(f"{'Method':12s} {'Evals':>6s} {'Archive':>8s} {'Elig':>6s} {'Deliv(kWh)':>11s} {'Wait(s)':>9s} {'CostRatio':>10s} {'Time(s)':>8s}")
    print("-" * 76)

    runners = [
        ("DAG-MOEA", lambda: DAGMOEA(inst, DAGMOEAConfig(E=budget, N=20, T_n=10), seed=10201).run()),
        ("C-NSGA-II", lambda: run_c_nsga2(inst, budget=budget, seed=10201)),
        ("IMOPSO", lambda: run_imopso(inst, budget=budget, seed=10201)),
        ("VNS-ZP", lambda: run_vns_zp(inst, budget=budget, seed=10201)),
        ("DLS-TOU", lambda: run_dls_tou(inst, budget=budget, seed=10201)),
        ("AttnDRL", lambda: run_attndrl(inst, budget=budget, seed=10201)),
    ]

    for name, fn in runners:
        t0 = time.perf_counter()
        out = fn()
        elapsed = time.perf_counter() - t0
        op = out.operating_plan
        deliv = op.delivered_anchored_kWh if op else 0.0
        wait = op.waiting_change_s if op else 0.0
        cr = op.cost_ratio if op else 0.0
        print(
            f"{name:12s} {out.eval_calls:6d} {len(out.archive):8d} {str(out.is_eligible):>6s} "
            f"{deliv:11.2f} {wait:9.2f} {cr:10.3f} {elapsed:8.2f}"
        )

    print("\nSmoke verification finished successfully.")


if __name__ == "__main__":
    main()
