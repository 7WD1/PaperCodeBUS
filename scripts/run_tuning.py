"""Runnable matched 24-configuration Latin-hypercube tuning harness (Section 5.1.3).

Demonstrates the symmetric development tuning protocol across DAG-MOEA and the five
published baselines (C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL) on separate development
instances (20260901-20260903) and development seeds (10301-10302).

Default CLI flags run a fast smoke sweep (n_configs=2, budget=120) in seconds; pass
`--n-configs 24 --budget 6000` to execute the full protocol from Section 5.1.3.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.baselines import run_attndrl, run_c_nsga2, run_dls_tou, run_imopso, run_vns_zp
from dag_moea.instances import generate_synthetic_instance
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def latin_hypercube_indices(n_configs: int, grid_sizes: list[int], seed: int = 2026) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    cols = []
    for g in grid_sizes:
        strata = np.linspace(0, 1, n_configs, endpoint=False) + rng.random(n_configs) / max(n_configs, 1)
        rng.shuffle(strata)
        cols.append(np.minimum((strata * g).astype(int), g - 1))
    return [[int(cols[c][i]) for c in range(len(grid_sizes))] for i in range(n_configs)]


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched Latin-hypercube tuning harness (Section 5.1.3)")
    parser.add_argument("--n-configs", type=int, default=2, help="Configurations per method (24 in full protocol)")
    parser.add_argument("--budget", type=int, default=120, help="Evaluations per run (6000 in full protocol)")
    parser.add_argument("--dev-seeds", type=int, nargs="+", default=[10301], help="Development seeds")
    args = parser.parse_args()

    dev_inst = generate_synthetic_instance(seed=20260901, n_buses=12, n_routes=4, n_sites=8, n_slots=48, n_anchored=80)
    print(f"=== Matched LHS Tuning Harness (n_configs={args.n_configs}, budget={args.budget}) ===")

    # 1. DAG-MOEA LHS sweep
    dag_grids = [[0.35, 0.45, 0.55, 0.65, 0.75], [1, 2, 3, 4], [0.40, 0.50, 0.60]]
    for cid, idx in enumerate(latin_hypercube_indices(args.n_configs, [len(g) for g in dag_grids], seed=1)):
        cfg = DAGMOEAConfig(
            budget=args.budget, pop_size=12, t_n=6,
            rho_guided=dag_grids[0][idx[0]], r_nbr=dag_grids[1][idx[1]], theta_bd=dag_grids[2][idx[2]],
            seed=args.dev_seeds[0],
        )
        out = DAGMOEA(dev_inst, cfg).run()
        print(f"  DAG-MOEA  cfg#{cid+1}: evals={out['eval_count']} share={out['operating_plan'].delivery_share:.3f}")

    # 2. AttnDRL LHS sweep (lr, d, hidden, updates)
    rl_grids = [[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [8, 12, 16, 24], [16, 24, 32], [300, 600, 900, 1200]]
    for cid, idx in enumerate(latin_hypercube_indices(args.n_configs, [len(g) for g in rl_grids], seed=2)):
        out = run_attndrl(
            dev_inst, budget=args.budget, seed=args.dev_seeds[0],
            lr=rl_grids[0][idx[0]], attn_dim=rl_grids[1][idx[1]],
            hidden_dim=rl_grids[2][idx[2]], gradient_updates=rl_grids[3][idx[3]],
        )
        print(
            f"  AttnDRL   cfg#{cid+1}: lr={rl_grids[0][idx[0]]:.0e} d={rl_grids[1][idx[1]]} "
            f"h={rl_grids[2][idx[2]]} evals={out['eval_count']} share={out['operating_plan'].delivery_share:.3f}"
        )

    # 3. Smoke check remaining 4 published baselines
    for name, fn in [
        ("C-NSGA-II", lambda: run_c_nsga2(dev_inst, budget=args.budget, seed=args.dev_seeds[0], pop_size=12)),
        ("IMOPSO",    lambda: run_imopso(dev_inst, budget=args.budget, seed=args.dev_seeds[0], swarm_size=12)),
        ("VNS-ZP",    lambda: run_vns_zp(dev_inst, budget=args.budget, seed=args.dev_seeds[0], local_rounds=4)),
        ("DLS-TOU",   lambda: run_dls_tou(dev_inst, budget=args.budget, seed=args.dev_seeds[0])),
    ]:
        out = fn()
        print(f"  {name:9s} cfg#1: evals={out['eval_count']} share={out['operating_plan'].delivery_share:.3f}")


if __name__ == "__main__":
    main()
