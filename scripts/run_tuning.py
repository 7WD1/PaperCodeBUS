"""Runnable matched 24-configuration Latin-hypercube tuning harness (Section 5.1.3).

Executes symmetric Latin-hypercube hyperparameter sweeps across DAG-MOEA and all five
published baselines (C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL) over separate development
instances (20260901-20260903) and development seeds (10301-10302), scoring each candidate
configuration with exact 3D pooled hypervolume (`hypervolume_3d`).

Default CLI flags run a fast smoke sweep (`--n-configs 2 --budget 120`) in seconds; pass
`--n-configs 24 --budget 6000 --dev-instances 20260901 20260902 20260903 --dev-seeds 10301 10302`
to execute the full 144-run-per-method (864-run total) protocol from Section 5.1.3.
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.baselines import run_attndrl, run_c_nsga2, run_dls_tou, run_imopso, run_vns_zp
from dag_moea.instances import generate_synthetic_instance
from dag_moea.metrics import hypervolume_3d, pooled_normalize
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def latin_hypercube_indices(n_configs: int, grid_sizes: list[int], seed: int = 2026) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    cols = []
    for g in grid_sizes:
        strata = np.linspace(0, 1, n_configs, endpoint=False) + rng.random(n_configs) / max(n_configs, 1)
        rng.shuffle(strata)
        cols.append(np.minimum((strata * g).astype(int), g - 1))
    return [[int(cols[c][i]) for c in range(len(grid_sizes))] for i in range(n_configs)]


def _score_runs_hv(fronts: list[np.ndarray]) -> list[float]:
    non_empty = [f for f in fronts if len(f) > 0]
    if not non_empty:
        return [0.0 for _ in fronts]
    all_pts = np.vstack(non_empty)
    z_min = np.min(all_pts, axis=0)
    z_max = np.max(all_pts, axis=0)
    ref = np.array([1.1, 1.1, 1.1], dtype=float)
    return [
        float(hypervolume_3d(pooled_normalize(f, z_min, z_max), ref)) if len(f) > 0 else 0.0
        for f in fronts
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched Latin-hypercube tuning harness (Section 5.1.3)")
    parser.add_argument("--n-configs", type=int, default=2, help="Configurations per method (24 in full protocol)")
    parser.add_argument("--budget", type=int, default=120, help="Evaluations per run (6000 in full protocol)")
    parser.add_argument("--dev-instances", type=int, nargs="+", default=[20260901], help="Development instance seeds")
    parser.add_argument("--dev-seeds", type=int, nargs="+", default=[10301], help="Development optimizer seeds")
    parser.add_argument("--full-scale", action="store_true", help="Use full 40-bus 800-request instances")
    args = parser.parse_args()

    if args.full_scale:
        dev_insts = [generate_synthetic_instance(seed=s) for s in args.dev_instances]
    else:
        dev_insts = [
            generate_synthetic_instance(seed=s, n_buses=12, n_routes=4, n_sites=8, n_hubs=4, n_slots=48, n_anchored=80)
            for s in args.dev_instances
        ]
    print(
        f"=== Matched LHS Tuning Harness (n_configs={args.n_configs}, budget={args.budget}, "
        f"dev_insts={args.dev_instances}, dev_seeds={args.dev_seeds}) ==="
    )

    # Full Section 5.1.3 parameter grids for all six primary methods
    dag_grids = [
        [0.35, 0.45, 0.55, 0.65, 0.75],
        [1, 2, 3, 4],
        [0.40, 0.50, 0.60],
        [1.0, 2.0, 3.0],
        [1e-3, 2e-3, 4e-3],
        [True, False],
    ]
    cnsga_grids = [[12, 16, 20] if not args.full_scale else [60, 80, 100], [3, 4, 5, 6], [0.25, 0.40, 0.55], [0.15, 0.25, 0.30, 0.35]]
    pso_grids = [
        [12, 16, 20] if not args.full_scale else [60, 80, 100],
        [(0.90, 0.35), (0.85, 0.30), (0.80, 0.25)],
        [1.4, 1.6, 1.8],
        [0.66, 0.72, 0.78],
        [0.15, 0.25],
    ]
    vns_grids = [[4, 6, 8] if not args.full_scale else [12, 16, 20], [1.2, 1.5, 1.8], [16, 20, 24], [0.10, 0.20]]
    dls_grids = [[0.8, 0.9, 1.0, 1.2], [0.8, 1.0, 1.2], [0.01, 0.02, 0.04], [0.50, 0.65, 0.80], [0.7, 0.8, 0.9]]
    rl_grids = [[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [8, 12, 16, 24], [16, 24, 32], [300, 600, 900, 1200]]

    def run_sweep(method_name: str, grids: list, seed_offset: int, runner) -> None:
        configs = latin_hypercube_indices(args.n_configs, [len(g) for g in grids], seed=2026 + seed_offset)
        cfg_fronts: list[np.ndarray] = []
        cfg_shares: list[float] = []
        for idx in configs:
            fronts_here = []
            shares_here = []
            for inst in dev_insts:
                for oseed in args.dev_seeds:
                    out = runner(inst, oseed, idx)
                    fronts_here.append(out["reporting_front"])
                    shares_here.append(out["operating_plan"].delivery_share)
            non_empty = [f for f in fronts_here if len(f) > 0]
            cfg_fronts.append(np.vstack(non_empty) if non_empty else np.zeros((0, 3)))
            cfg_shares.append(float(np.mean(shares_here)))
        hvs = _score_runs_hv(cfg_fronts)
        best = int(np.argmax(hvs))
        print(
            f"  {method_name:10s}: {args.n_configs} LHS configs evaluated | "
            f"best=cfg#{best + 1} (pooled HV={hvs[best]:.4f}, share={cfg_shares[best]:.3f})"
        )

    run_sweep(
        "DAG-MOEA", dag_grids, 1,
        lambda inst, oseed, idx: DAGMOEA(
            inst,
            DAGMOEAConfig(
                budget=args.budget,
                pop_size=80 if args.full_scale else 12,
                t_n=40 if args.full_scale else 6,
                rho_guided=dag_grids[0][idx[0]],
                r_nbr=dag_grids[1][idx[1]],
                theta_bd=dag_grids[2][idx[2]],
                kappa=dag_grids[3][idx[3]],
                lr_selector=dag_grids[4][idx[4]],
                use_path_gate=dag_grids[5][idx[5]],
                seed=oseed,
            ),
        ).run(),
    )
    run_sweep(
        "C-NSGA-II", cnsga_grids, 2,
        lambda inst, oseed, idx: run_c_nsga2(
            inst, budget=args.budget, seed=oseed,
            pop_size=cnsga_grids[0][idx[0]], k_clusters=cnsga_grids[1][idx[1]],
            uniform_share=cnsga_grids[2][idx[2]], late_trigger_rem=cnsga_grids[3][idx[3]],
        ),
    )
    run_sweep(
        "IMOPSO", pso_grids, 3,
        lambda inst, oseed, idx: run_imopso(
            inst, budget=args.budget, seed=oseed,
            swarm_size=pso_grids[0][idx[0]],
            w_start=pso_grids[1][idx[1]][0], w_end=pso_grids[1][idx[1]][1],
            c1=pso_grids[2][idx[2]], c2=pso_grids[2][idx[2]],
            service_prob=pso_grids[3][idx[3]], insertion_rate=pso_grids[4][idx[4]],
        ),
    )
    run_sweep(
        "VNS-ZP", vns_grids, 4,
        lambda inst, oseed, idx: run_vns_zp(
            inst, budget=args.budget, seed=oseed,
            local_rounds=vns_grids[0][idx[0]], n4_strength=vns_grids[1][idx[1]],
            n1_reqs=vns_grids[2][idx[2]], drop_prob=vns_grids[3][idx[3]],
        ),
    )
    run_sweep(
        "DLS-TOU", dls_grids, 5,
        lambda inst, oseed, idx: run_dls_tou(
            inst, budget=args.budget, seed=oseed,
            w_tariff=dls_grids[0][idx[0]], w_dist=dls_grids[1][idx[1]],
            w_occ=dls_grids[2][idx[2]], valley_retiming_share=dls_grids[3][idx[3]],
            perturbation=dls_grids[4][idx[4]],
        ),
    )
    run_sweep(
        "AttnDRL", rl_grids, 6,
        lambda inst, oseed, idx: run_attndrl(
            inst, budget=args.budget, seed=oseed,
            lr=rl_grids[0][idx[0]], attn_dim=rl_grids[1][idx[1]],
            hidden_dim=rl_grids[2][idx[2]], gradient_updates=rl_grids[3][idx[3]],
        ),
    )


if __name__ == "__main__":
    main()
