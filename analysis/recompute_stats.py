"""Exact statistical verification from released block-level CSV tables (Tables 8-13 & A.1).

Recomputes from `data/block_means.csv`, `data/ablation_blocks.csv`, `data/allocator_blocks.csv`,
`data/scalar_blocks.csv`, and `data/selector_blocks.csv`:
- Block means and sample SDs (ddof=1)
- Paired differences, two-sided 95% t-confidence intervals (df=9), and block ranges
- Exact 2^10 = 1,024 permutation Wilcoxon-Pratt signed-rank statistic W+ and raw p-values
- Holm-Bonferroni adjusted p-values (main, ablation, allocator, scalarization & selector tables)
- Paired Cohen's d_z = mean(diff) / sd(diff)
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

T_CRIT_DF9_95 = 2.2621571627409915  # exact Student-t 0.975 quantile for df=9


def wilcoxon_pratt_exact(diffs: np.ndarray) -> Tuple[float, float, float]:
    """Exact 2^n permutation Wilcoxon-Pratt test (one-sided >0 and two-sided)."""
    n = len(diffs)
    abs_d = np.abs(diffs)
    order = np.argsort(abs_d)
    ranks = np.zeros(n, dtype=float)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) < 1e-12:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    nonzero = abs_d > 1e-12
    w_plus_obs = float(np.sum(ranks[diffs > 1e-12]))
    total_w = float(np.sum(ranks[nonzero]))
    r_nz = ranks[nonzero]
    m = len(r_nz)
    if m == 0:
        return 0.0, 1.0, 1.0

    ge_one = 0
    ge_two = 0
    obs_extreme = max(w_plus_obs, total_w - w_plus_obs)
    for mask in range(1 << m):
        w = 0.0
        for bit in range(m):
            if (mask >> bit) & 1:
                w += r_nz[bit]
        if w >= w_plus_obs - 1e-12:
            ge_one += 1
        if max(w, total_w - w) >= obs_extreme - 1e-12:
            ge_two += 1
    denom = float(1 << m)
    return w_plus_obs, ge_one / denom, min(1.0, ge_two / denom)


def holm_adjust(p_vals: List[float]) -> List[float]:
    m = len(p_vals)
    idx = np.argsort(p_vals)
    adj = np.zeros(m, dtype=float)
    running = 0.0
    for rank, orig_i in enumerate(idx):
        val = min(1.0, p_vals[orig_i] * (m - rank))
        running = max(running, val)
        adj[orig_i] = running
    return adj.tolist()


def load_block_csv(path: Path) -> Dict[str, np.ndarray]:
    cols: Dict[str, List[float]] = {}
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k in ("seed_block", "block_seed"):
                    continue
                cols.setdefault(k, []).append(float(v))
    return {k: np.array(v, dtype=float) for k, v in cols.items()}


def report_paired_table(title: str, ref_name: str, data: Dict[str, np.ndarray], comp_names: List[str]) -> None:
    print(f"\n=== {title} (n = {len(data[ref_name])} paired blocks, m = {len(comp_names)} comparisons) ===")
    ref = data[ref_name]
    raw_p1, raw_p2, rows = [], [], []
    for name in comp_names:
        diffs = ref - data[name]
        mu = float(np.mean(diffs))
        sd = float(np.std(diffs, ddof=1))
        half = T_CRIT_DF9_95 * sd / math.sqrt(len(diffs))
        w_plus, p1, p2 = wilcoxon_pratt_exact(diffs)
        dz = mu / max(sd, 1e-12)
        raw_p1.append(p1)
        raw_p2.append(p2)
        rows.append((name, float(np.mean(data[name])), float(np.std(data[name], ddof=1)), mu, mu - half, mu + half, float(np.min(diffs)), float(np.max(diffs)), w_plus, p1, p2, dz))
    h1 = holm_adjust(raw_p1)
    h2 = holm_adjust(raw_p2)
    print(f"{'Method':20s} {'HV(SD)':>15s} {'Diff':>8s} {'95% CI':>18s} {'W+':>4s} {'p(1s)':>8s} {'Holm1':>7s} {'Holm2':>7s} {'dz':>6s}")
    print("-" * 100)
    for (name, m_hv, s_hv, mu, lo, hi, rmin, rmax, wp, p1, p2, dz), hp1, hp2 in zip(rows, h1, h2):
        print(f"{name:20s} {m_hv:.4f} ({s_hv:.4f}) {mu:+.4f} [{lo:.4f}, {hi:.4f}] {wp:4.0f} {p1:8.5f} {hp1:7.4f} {hp2:7.4f} {dz:6.2f}")


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"

    main_blocks = load_block_csv(data_dir / "block_means.csv")
    print("=== Main Benchmark Block Summary (Table A.1 / Table 8) ===")
    for k, arr in main_blocks.items():
        print(f"  {k:12s}: mean = {arr.mean():.4f}   SD = {arr.std(ddof=1):.4f}")
    report_paired_table(
        "Main Comparison vs DAG-MOEA (Table 9)",
        "DAG-MOEA",
        main_blocks,
        ["C-NSGA-II", "IMOPSO", "VNS-ZP", "DLS-TOU", "AttnDRL"],
    )

    abl_blocks = load_block_csv(data_dir / "ablation_blocks.csv")
    report_paired_table(
        "Leave-One-Out Component Ablation vs Full DAG-MOEA (Table 10)",
        "Full_DAG_MOEA",
        abl_blocks,
        ["wo_event_guided", "wo_mixed_space", "wo_guided_OP2", "wo_bounded_writes", "wo_adaptive_dirs", "wo_neural_selector"],
    )

    sel_blocks = load_block_csv(data_dir / "selector_blocks.csv")
    report_paired_table(
        "Operator-Selector Benchmark vs Dueling Neural (Table 13)",
        "Dueling_neural",
        sel_blocks,
        ["Fixed_OP2", "Uniform", "Prob_matching", "EXP3", "Linear_contextual", "UCB1", "Shallow_MLP_16"],
    )

    scal_blocks = load_block_csv(data_dir / "scalar_blocks.csv")
    report_paired_table(
        "Signed vs. Absolute Tchebycheff Scalarization vs A2 (Table 12)",
        "A2_signed_pergen",
        scal_blocks,
        ["A0_abs_static", "A1_signed_static", "A3_abs_pergen"],
    )

    alloc_blocks = load_block_csv(data_dir / "allocator_blocks.csv")
    report_paired_table(
        "Slot Allocator Benchmark vs Two-Pass WF Deadline-First (Table 11)",
        "Two_pass_WF_deadline",
        alloc_blocks,
        ["One_pass_prop", "Greedy_priority", "Prop_1pass_res", "Max_min_fair", "Two_pass_WF_demand", "Two_pass_WF_index"],
    )

    op_path = data_dir / "per_run_operational.csv"
    if op_path.exists():
        print("\n=== Per-Run Raw Operational Summary Recomputed Directly from 30 Rows (Tables 14-16) ===")
        with open(op_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        print(f"{'Method':12s} {'Elig':>6s} {'Deliv (SD)':>16s} {'Wait (SD)':>14s} {'Cost (SD)':>16s}")
        print("-" * 70)
        for m in ["DAG-MOEA", "C-NSGA-II", "IMOPSO", "VNS-ZP", "DLS-TOU", "AttnDRL"]:
            sub = [r for r in rows if r["method"] == m]
            d = np.array([float(r["delivered_kWh"]) for r in sub])
            w = np.array([float(r["delta_wait_s"]) for r in sub])
            c = np.array([float(r["cost_ratio"]) for r in sub])
            e = sum(int(r["eligible"]) for r in sub)
            print(f"{m:12s} {e:2d}/30  {d.mean():7.1f} ({d.std(ddof=1):5.1f})  {w.mean():+5.1f} ({w.std(ddof=1):4.1f})  {c.mean():.3f} ({c.std(ddof=1):.3f})")


if __name__ == "__main__":
    main()
