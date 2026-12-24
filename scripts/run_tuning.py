"""Runnable matched 24-configuration Latin-hypercube tuning harness (Section 5.1.3).

Executes symmetric Latin-hypercube hyperparameter sweeps across DAG-MOEA and all five
published baselines (C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL) over separate development
instances (20260901-20260903) and development seeds (10301-10302).

Scores every candidate configuration using Section 5.2's normalized 3D pooled hypervolume
(5% reference margin `r_c = [1.05, 1.05, 1.05]` divided by `1.05^3`, bounded in `[0, 1]`),
computed per development instance and averaged over `(dev_insts, dev_seeds)`. Supports both
`--allocator-mode one_pass` (screening stage, Tables B.2-B.3) and `--allocator-mode two_pass`
(verification stage).
"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.allocator import AllocatorMode
from dag_moea.baselines import run_attndrl, run_c_nsga2, run_dls_tou, run_imopso, run_vns_zp
from dag_moea.instances import generate_synthetic_instance
from dag_moea.metrics import hypervolume_3d, nondominated_mask, pooled_normalize
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def latin_hypercube_indices(n_configs: int, grid_sizes: list[int], seed: int = 2026) -> list[list[int]]:
    rng = np.random.default_rng(seed)
    cols = []
    for g in grid_sizes:
        strata = np.linspace(0, 1, n_configs, endpoint=False) + rng.random(n_configs) / max(n_configs, 1)
        rng.shuffle(strata)
        cols.append(np.minimum((strata * g).astype(int), g - 1))
    return [[int(cols[c][i]) for c in range(len(grid_sizes))] for i in range(n_configs)]


def score_normalized_pooled_hv(fronts: list[np.ndarray]) -> list[float]:
    """Section 5.2 normalized pooled HV in [0, 1] using nondominated union U_c and 1.05^3 box."""
    non_empty = [f for f in fronts if len(f) > 0]
    if not non_empty:
        return [0.0 for _ in fronts]
    all_pts = np.vstack(non_empty)
    u_c = all_pts[nondominated_mask(all_pts)]
    if len(u_c) == 0:
        u_c = all_pts
    z_min = np.min(u_c, axis=0)
    z_max = np.max(u_c, axis=0)
    ref = np.array([1.05, 1.05, 1.05], dtype=float)
    box_vol = float(np.prod(ref))
    return [
        float(np.clip(hypervolume_3d(pooled_normalize(f, z_min, z_max), ref) / box_vol, 0.0, 1.0))
        if len(f) > 0
        else 0.0
        for f in fronts
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description="Matched Latin-hypercube tuning harness (Section 5.1.3)")
    parser.add_argument("--n-configs", type=int, default=2, help="Configurations per method (24 in full protocol)")
    parser.add_argument("--budget", type=int, default=120, help="Evaluations per run (6000 in full protocol)")
    parser.add_argument("--dev-instances", type=int, nargs="+", default=[20260901], help="Development instance seeds")
    parser.add_argument("--dev-seeds", type=int, nargs="+", default=[10301], help="Development optimizer seeds")
    parser.add_argument(
        "--allocator-mode",
        choices=["one_pass", "two_pass"],
        default="one_pass",
        help="Allocator stage: one_pass screening (Tables B.2-B.3) or two_pass verification",
    )
    parser.add_argument("--full-scale", action="store_true", help="Use full 40-bus 800-request instances")
    args = parser.parse_args()

    alloc_mode = AllocatorMode.ONE_PASS_PROP if args.allocator_mode == "one_pass" else AllocatorMode.TWO_PASS_WF
    if args.full_scale:
        dev_insts = [generate_synthetic_instance(seed=s) for s in args.dev_instances]
    else:
        dev_insts = [
            generate_synthetic_instance(seed=s, n_buses=12, n_routes=4, n_sites=8, n_hubs=4, n_slots=48, n_anchored=80)
            for s in args.dev_instances
        ]
    print(
        f"=== Matched LHS Tuning Harness (n_configs={args.n_configs}, budget={args.budget}, "
        f"allocator={args.allocator_mode}, dev_insts={args.dev_instances}, dev_seeds={args.dev_seeds}) ==="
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
    cnsga_grids = [
        [60, 80, 100] if args.full_scale else [12, 16, 20],
        [3, 4, 5, 6],
        [0.25, 0.40, 0.55],
        [0.15, 0.25, 0.30, 0.35],
    ]
    pso_grids = [
        [60, 80, 100] if args.full_scale else [12, 16, 20],
        [(0.90, 0.35), (0.85, 0.30), (0.80, 0.25)],
        [1.4, 1.6, 1.8],
        [0.66, 0.72, 0.78],
        [0.15, 0.25],
    ]
    vns_grids = [
        [12, 16, 20] if args.full_scale else [4, 6, 8],
        [1.2, 1.5, 1.8],
        [20, 24, 30] if args.full_scale else [16, 20, 24],
        [0.10, 0.20],
    ]
    dls_grids = [[0.8, 0.9, 1.0, 1.2], [0.8, 1.0, 1.2], [0.01, 0.02, 0.04], [0.50, 0.65, 0.80], [0.7, 0.8, 0.9]]
    rl_grids = [[1e-4, 3e-4, 1e-3, 3e-3, 1e-2], [8, 12, 16, 24], [16, 24, 32], [300, 600, 900, 1200]]

    all_method_runs: list[tuple[str, int, list[list[list[np.ndarray]]], np.ndarray]] = []

    def collect_sweep(method_name: str, grids: list, seed_offset: int, runner) -> None:
        configs = latin_hypercube_indices(args.n_configs, [len(g) for g in grids], seed=2026 + seed_offset)
        n_inst = len(dev_insts)
        n_cfg = len(configs)
        per_inst_runs: list[list[list[np.ndarray]]] = [[[] for _ in range(n_cfg)] for _ in range(n_inst)]
        cfg_shares = np.zeros(n_cfg, dtype=float)
        n_runs_per_cfg = max(1, n_inst * len(args.dev_seeds))

        for c_idx, idx in enumerate(configs):
            for i_idx, inst in enumerate(dev_insts):
                for oseed in args.dev_seeds:
                    out = runner(inst, oseed, idx)
                    per_inst_runs[i_idx][c_idx].append(out["reporting_front"])
                    cfg_shares[c_idx] += out["operating_plan"].delivery_share / n_runs_per_cfg

        all_method_runs.append((method_name, n_cfg, per_inst_runs, cfg_shares))

    collect_sweep(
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
                allocator_mode=alloc_mode,
                seed=oseed,
            ),
        ).run(),
    )
    collect_sweep(
        "C-NSGA-II", cnsga_grids, 2,
        lambda inst, oseed, idx: run_c_nsga2(
            inst, budget=args.budget, seed=oseed,
            pop_size=cnsga_grids[0][idx[0]], k_clusters=cnsga_grids[1][idx[1]],
            uniform_share=cnsga_grids[2][idx[2]], late_trigger_rem=cnsga_grids[3][idx[3]],
            allocator_mode=alloc_mode,
        ),
    )
    collect_sweep(
        "IMOPSO", pso_grids, 3,
        lambda inst, oseed, idx: run_imopso(
            inst, budget=args.budget, seed=oseed,
            swarm_size=pso_grids[0][idx[0]],
            w_start=pso_grids[1][idx[1]][0], w_end=pso_grids[1][idx[1]][1],
            c1=pso_grids[2][idx[2]], c2=pso_grids[2][idx[2]],
            service_prob=pso_grids[3][idx[3]], insertion_rate=pso_grids[4][idx[4]],
            allocator_mode=alloc_mode,
        ),
    )
    collect_sweep(
        "VNS-ZP", vns_grids, 4,
        lambda inst, oseed, idx: run_vns_zp(
            inst, budget=args.budget, seed=oseed,
            local_rounds=vns_grids[0][idx[0]], n4_strength=vns_grids[1][idx[1]],
            n1_reqs=vns_grids[2][idx[2]], drop_prob=vns_grids[3][idx[3]],
            allocator_mode=alloc_mode,
        ),
    )
    collect_sweep(
        "DLS-TOU", dls_grids, 5,
        lambda inst, oseed, idx: run_dls_tou(
            inst, budget=args.budget, seed=oseed,
            w_tariff=dls_grids[0][idx[0]], w_dist=dls_grids[1][idx[1]],
            w_occ=dls_grids[2][idx[2]], valley_retiming_share=dls_grids[3][idx[3]],
            perturbation=dls_grids[4][idx[4]],
            allocator_mode=alloc_mode,
        ),
    )
    collect_sweep(
        "AttnDRL", rl_grids, 6,
        lambda inst, oseed, idx: run_attndrl(
            inst, budget=args.budget, seed=oseed,
            lr=rl_grids[0][idx[0]], attn_dim=rl_grids[1][idx[1]],
            hidden_dim=rl_grids[2][idx[2]], gradient_updates=rl_grids[3][idx[3]],
            allocator_mode=alloc_mode,
        ),
    )

    # Score all 6 methods against one shared nondominated union U_c per dev instance (Section 5.2)
    n_inst = len(dev_insts)
    n_s = len(args.dev_seeds)
    method_cfg_hvs = {m_name: np.zeros(n_cfg, dtype=float) for m_name, n_cfg, _, _ in all_method_runs}
    for i_idx in range(n_inst):
        flat_fronts: list[np.ndarray] = []
        slices: list[tuple[str, int, int, int]] = []
        cursor = 0
        for m_name, n_cfg, per_inst_runs, _ in all_method_runs:
            for c_idx in range(n_cfg):
                chunk = per_inst_runs[i_idx][c_idx]
                flat_fronts.extend(chunk)
                slices.append((m_name, c_idx, cursor, cursor + len(chunk)))
                cursor += len(chunk)
        flat_hvs = score_normalized_pooled_hv(flat_fronts)
        for m_name, c_idx, lo, hi in slices:
            method_cfg_hvs[m_name][c_idx] += float(np.mean(flat_hvs[lo:hi])) / n_inst

    for m_name, n_cfg, _, cfg_shares in all_method_runs:
        hvs = method_cfg_hvs[m_name]
        best = int(np.argmax(hvs))
        print(
            f"  {m_name:10s}: {n_cfg} LHS configs evaluated | "
            f"best=cfg#{best + 1} (pooled HV={hvs[best]:.4f}, share={cfg_shares[best]:.3f})"
        )


if __name__ == "__main__":
    main()
