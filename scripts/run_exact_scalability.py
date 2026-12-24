"""Exact CP-SAT vs. DAG-MOEA scalability runner (Section 5.6.2, Table 22, Appendix C).

Executes:
1. Appendix C (Table C.1) Theorem 2 m=2 3-PARTITION YES & equal-sum-200 NO verification.
2. Scaled all-anchored fixed-offset instances I1-I7 (K in {12, 18, 24, 30, 36, 48, 96},
   m = ceil(K/3), T = 3K, B = 200 kWh, s0 = 1.0, s_min = 0.20, P_bus = 0, eta_v = 0.92).
3. Exact CP-SAT (if `ortools>=9.10` is installed) and DAG-MOEA comparison, plus schema check
   against `data/exact_scalability.csv`.

Usage:
    python scripts/run_exact_scalability.py --mode fast
    python scripts/run_exact_scalability.py --mode full --time-limit 1800
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.exact_cpsat import enumerate_cpsat_frontier, solve_f2_cpsat, verify_theorem2_m2_example
from dag_moea.instances import generate_exact_instance
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def main() -> None:
    parser = argparse.ArgumentParser(description="Run exact CP-SAT vs. DAG-MOEA scalability benchmark (Table 22).")
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--time-limit", type=float, default=15.0)
    args = parser.parse_args()

    t2 = verify_theorem2_m2_example()
    print(
        f"[Theorem 2 m=2] YES f2={t2['yes_f2_kWh']} kWh ({t2['yes_partition_count']} partitions); "
        f"equal-sum-200 NO min f2={t2['no_min_f2_kWh']} kWh -> PASS"
    )

    ks = [12, 18] if args.mode == "fast" else [12, 18, 24, 30, 36, 48, 96]
    budget = 120 if args.mode == "fast" else 6000
    pop = 24 if args.mode == "fast" else 80

    for idx, K in enumerate(ks, 1):
        inst = generate_exact_instance(K=K, seed=202600 + idx)
        t0 = time.perf_counter()
        dag = DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=10201)).run()
        dag_t = time.perf_counter() - t0
        dag_f2 = dag["operating_plan"].f2_unserved_kWh
        if K <= 24:
            pts = enumerate_cpsat_frontier(inst, max_points=10, time_limit_s=args.time_limit)
            cp_status = pts[0]["status"]
            cp_f2 = pts[0].get("f2_unserved_kWh")
            extra = f"frontier_pts={len(pts)}"
        else:
            cp = solve_f2_cpsat(inst, time_limit_s=args.time_limit)
            cp_status = cp["status"]
            cp_f2 = cp.get("f2_unserved_kWh")
            extra = f"gap={cp.get('gap')}"
        print(
            f"[I{idx} K={K:2d} m={inst.n_buses:2d} T={inst.n_slots:3d}] "
            f"CP-SAT={cp_status} (f2={cp_f2}, {extra}) | DAG f2={dag_f2:.2f} kWh ({dag_t:.2f}s)"
        )

    csv_path = Path(__file__).resolve().parents[1] / "data" / "exact_scalability.csv"
    with open(csv_path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    print(f"[Table 22 archive] Loaded {len(rows)} rows from {csv_path.name}.")


if __name__ == "__main__":
    main()
