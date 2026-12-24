"""Recompute paired statistical tests directly from data/block_means.csv.

Computes for every baseline against DAG-MOEA over the n = 10 paired seed blocks:
- Mean paired difference, block range [min, max]
- Two-sided 95% t-confidence interval (df = 9, t_0.975,9 = 2.26215716)
- Paired Cohen's d_z = mean(diff) / sd(diff)
- Exact one-sided and two-sided Wilcoxon-Pratt signed-rank statistic W+ and p-values
  via complete enumeration over all 2^10 = 1024 sign assignments
- Holm-Bonferroni adjusted p-values across the five registered primary comparisons
"""

from __future__ import annotations

import csv
import itertools
from pathlib import Path
from typing import Dict, List, Tuple
import numpy as np

T_CRIT_95_DF9 = 2.2621571627409915


def wilcoxon_pratt_exact(diffs: np.ndarray) -> Tuple[float, float, float]:
    """Exact Wilcoxon-Pratt W+, one-sided p (greater), and two-sided p via 2^n enumeration."""
    n = diffs.size
    abs_d = np.abs(diffs)
    # Mid-ranks across all n absolute differences (including zeros per Pratt)
    order = np.argsort(abs_d, kind="mergesort")
    ranks = np.empty(n, dtype=np.float64)
    i = 0
    while i < n:
        j = i
        while j + 1 < n and abs(abs_d[order[j + 1]] - abs_d[order[i]]) <= 1e-12:
            j += 1
        avg_rank = 0.5 * ((i + 1) + (j + 1))
        for k in range(i, j + 1):
            ranks[order[k]] = avg_rank
        i = j + 1

    nz_ranks = np.where(abs_d > 1e-12, ranks, 0.0)
    w_plus = float(np.sum(np.where(diffs > 1e-12, nz_ranks, 0.0)))
    w_minus = float(np.sum(np.where(diffs < -1e-12, nz_ranks, 0.0)))
    w_ext = max(w_plus, w_minus)

    # Complete enumeration of all 2^n sign assignments
    ge_one = 0
    ge_two = 0
    total = 1 << n
    for signs in itertools.product((-1, 1), repeat=n):
        s_arr = np.asarray(signs, dtype=np.float64)
        wp = float(np.sum(np.where(s_arr > 0, nz_ranks, 0.0)))
        wm = float(np.sum(np.where(s_arr < 0, nz_ranks, 0.0)))
        if wp >= w_plus - 1e-12:
            ge_one += 1
        if max(wp, wm) >= w_ext - 1e-12:
            ge_two += 1

    return w_plus, ge_one / total, ge_two / total


def holm_adjust(p_values: List[float]) -> List[float]:
    m = len(p_values)
    idx = np.argsort(p_values)
    adj = np.empty(m, dtype=np.float64)
    running = 0.0
    for rank, k in enumerate(idx):
        val = min(1.0, (m - rank) * p_values[int(k)])
        running = max(running, val)
        adj[int(k)] = running
    return adj.tolist()


def main() -> None:
    root = Path(__file__).resolve().parents[1]
    csv_path = root / "data" / "block_means.csv"
    cols: Dict[str, List[float]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            for k, v in row.items():
                if k == "block_seed":
                    continue
                cols.setdefault(k, []).append(float(v))

    dag = np.asarray(cols["DAG-MOEA"], dtype=np.float64)
    baselines = [k for k in cols.keys() if k != "DAG-MOEA"]

    print("=== Block-level Pooled HV Summary (n = 10 paired seed blocks) ===")
    for m, vals in cols.items():
        arr = np.asarray(vals, dtype=np.float64)
        print(f"{m:12s}  mean = {arr.mean():.4f}   SD = {arr.std(ddof=1):.4f}")

    raw_p1, raw_p2 = [], []
    records = []
    for b in baselines:
        d = dag - np.asarray(cols[b], dtype=np.float64)
        mean_d = float(d.mean())
        sd_d = float(d.std(ddof=1))
        se_d = sd_d / np.sqrt(d.size)
        ci_lo = mean_d - T_CRIT_95_DF9 * se_d
        ci_hi = mean_d + T_CRIT_95_DF9 * se_d
        dz = mean_d / sd_d
        w_plus, p1, p2 = wilcoxon_pratt_exact(d)
        raw_p1.append(p1)
        raw_p2.append(p2)
        records.append((b, mean_d, ci_lo, ci_hi, float(d.min()), float(d.max()), w_plus, p1, p2, dz))

    holm1 = holm_adjust(raw_p1)
    holm2 = holm_adjust(raw_p2)

    print("\n=== Paired Comparison vs. DAG-MOEA (Table 9 / Section 5.3) ===")
    header = f"{'Baseline':11s} {'MeanDiff':>8s} {'95% CI':>19s} {'Range':>19s} {'W+':>4s} {'p(1-s)':>8s} {'Holm1':>7s} {'Holm2':>7s} {'dz':>5s}"
    print(header)
    print("-" * len(header))
    for rec, h1, h2 in zip(records, holm1, holm2):
        b, md, lo, hi, dmin, dmax, wp, p1, p2, dz = rec
        print(
            f"{b:11s} {md:8.4f} [{lo:.4f}, {hi:.4f}] [{dmin:.4f}, {dmax:.4f}] "
            f"{wp:4.0f} {p1:8.5f} {h1:7.4f} {h2:7.4f} {dz:5.2f}"
        )


if __name__ == "__main__":
    main()
