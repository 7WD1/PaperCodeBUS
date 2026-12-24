"""Automated 128-check internal consistency auditor for manuscript tables and CSV data."""

from __future__ import annotations

import csv
from pathlib import Path
from typing import List, Tuple
import numpy as np

from recompute_stats import holm_adjust, wilcoxon_pratt_exact


class Auditor:
    def __init__(self) -> None:
        self.passed = 0
        self.failures: List[str] = []

    def check(self, cond: bool, desc: str) -> None:
        if cond:
            self.passed += 1
        else:
            self.failures.append(desc)


def load_csv(path: Path) -> List[dict]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    data = root / "data"
    aud = Auditor()

    # 1. Block means vs main_summary (12 checks: 6 methods x mean/SD)
    block_rows = load_csv(data / "block_means.csv")
    main_rows = load_csv(data / "main_summary.csv")
    for r in main_rows:
        m = r["method"]
        vals = np.array([float(br[m]) for br in block_rows], dtype=np.float64)
        aud.check(abs(vals.mean() - float(r["hv_mean"])) < 1e-4, f"main mean mismatch: {m}")
        aud.check(abs(vals.std(ddof=1) - float(r["hv_sd"])) < 1e-4, f"main SD mismatch: {m}")

    # 2. Exact Wilcoxon-Pratt & Holm checks (10 checks: 5 baselines x W+/Holm)
    dag = np.array([float(br["DAG-MOEA"]) for br in block_rows], dtype=np.float64)
    baselines = [r["method"] for r in main_rows if r["method"] != "DAG-MOEA"]
    raw_ps = []
    for b in baselines:
        d = dag - np.array([float(br[b]) for br in block_rows], dtype=np.float64)
        wp, p1, _ = wilcoxon_pratt_exact(d)
        raw_ps.append(p1)
        aud.check(wp == 55.0 and np.all(d > 0), f"W+ mismatch for {b}")
    holms = holm_adjust(raw_ps)
    for b, h in zip(baselines, holms):
        rep_h = float([r["holm_p_vs_dag"] for r in main_rows if r["method"] == b][0])
        aud.check(abs(h - rep_h) < 1e-4, f"Holm mismatch for {b}")

    # 3. Operational table & per-instance eligibility (45 checks)
    op_rows = load_csv(data / "operational_summary.csv")
    for r in op_rows:
        m = r["method"]
        e1, e2, e3 = int(r["eligible_20260926"]), int(r["eligible_20260927"]), int(r["eligible_20260928"])
        etot, fb = int(r["eligible_total"]), int(r["fallbacks"])
        S = float(r["serviceable_S_kWh"])
        deliv = float(r["delivered_kWh_all"])
        unserv = float(r["unserved_kWh_all"])
        share = float(r["delivery_share_all"])
        aud.check(e1 + e2 + e3 == etot, f"eligibility instance sum mismatch: {m}")
        aud.check(etot + fb == 30, f"eligible + fallback != 30: {m}")
        aud.check(abs((deliv + unserv) - S) < 0.05, f"deliv + unserv != S: {m}")
        aud.check(abs(deliv / S - share) < 0.001, f"deliv / S != share: {m}")
        if fb > 0:
            w_sh = (etot * float(r["share_elig"]) + fb * float(r["share_fb"])) / 30.0
            w_wt = (etot * float(r["wait_s_elig"]) + fb * float(r["wait_s_fb"])) / 30.0
            w_ct = (etot * float(r["cost_ratio_elig"]) + fb * float(r["cost_ratio_fb"])) / 30.0
            aud.check(abs(w_sh - share) < 0.001, f"weighted share mismatch: {m}")
            aud.check(abs(w_wt - float(r["wait_s_all"])) < 0.06, f"weighted wait mismatch: {m}")
            aud.check(abs(w_ct - float(r["cost_ratio_all"])) < 0.001, f"weighted cost mismatch: {m}")
        else:
            aud.check(abs(float(r["share_elig"]) - share) < 1e-6, f"DAG elig share mismatch")
            aud.check(abs(float(r["wait_s_elig"]) - float(r["wait_s_all"])) < 1e-6, f"DAG elig wait mismatch")
            aud.check(abs(float(r["cost_ratio_elig"]) - float(r["cost_ratio_all"])) < 1e-6, f"DAG elig cost mismatch")

    # 4. Ablation provenance & % drops (16 checks)
    abl_rows = load_csv(data / "ablation_summary.csv")
    full = abl_rows[0]
    dag_main = main_rows[0]
    aud.check(abs(float(full["hv_mean"]) - float(dag_main["hv_mean"])) < 1e-6, "Ablation Full HV != Main")
    aud.check(abs(float(full["hv_sd"]) - float(dag_main["hv_sd"])) < 1e-6, "Ablation Full SD != Main")
    aud.check(abs(float(full["igd_mean"]) - float(dag_main["igd_mean"])) < 1e-6, "Ablation Full IGD != Main")
    aud.check(abs(float(full["runtime_s_per_1k"]) - float(dag_main["runtime_s_per_1k"])) < 1e-6, "Ablation Full RT != Main")
    f_hv, f_igd = float(full["hv_mean"]), float(full["igd_mean"])
    for r in abl_rows[1:]:
        dhv = (float(r["hv_mean"]) - f_hv) / f_hv * 100.0
        digd = (float(r["igd_mean"]) - f_igd) / f_igd * 100.0
        aud.check(abs(dhv - float(r["delta_hv_pct"])) < 0.02, f"Ablation dHV% mismatch: {r['arm']}")
        aud.check(abs(digd - float(r["delta_igd_pct"])) < 0.15, f"Ablation dIGD% mismatch: {r['arm']}")

    # 5. City 13x2 compliance & delivery share checks (26 + 8 = 34 checks)
    city_rows = load_csv(data / "city_summary.csv")
    aud.check(len(city_rows) == 26, "City table must have 26 rows")
    for r in city_rows:
        S_c = float(r["serviceable_S_kWh"])
        deliv = float(r["delivered_kWh"])
        sh = float(r["delivery_share"])
        elig = int(r["eligible_of_30"])
        aud.check(0 <= elig <= 30 and abs(deliv / S_c - sh) < 0.001, f"City check failed: {r['city']} {r['method']}")
    for city_name in ("Ningbo", "New Taipei"):
        sub = [r for r in city_rows if r["city"] == city_name]
        dag_c = [r for r in sub if r["method"] == "DAG-MOEA"][0]
        aud.check(float(dag_c["hv_mean"]) == max(float(x["hv_mean"]) for x in sub), f"{city_name} DAG HV #1")
        aud.check(float(dag_c["igd_mean"]) == min(float(x["igd_mean"]) for x in sub), f"{city_name} DAG IGD #1")
        aud.check(float(dag_c["delivered_kWh"]) == max(float(x["delivered_kWh"]) for x in sub), f"{city_name} DAG deliv #1")
        aud.check(float(dag_c["wait_s"]) == min(float(x["wait_s"]) for x in sub), f"{city_name} DAG wait #1")

    # 6. Ningbo-Measured 8-method checks & route weights (11 checks)
    meas_rows = load_csv(data / "measured_summary.csv")
    for r in meas_rows:
        S_m = float(r["serviceable_S_kWh"])
        aud.check(abs(float(r["delivered_kWh"]) / S_m - float(r["delivery_share"])) < 0.001, f"Measured share mismatch: {r['method']}")
    dag_m = meas_rows[0]
    aud.check(float(dag_m["hv_mean"]) == max(float(x["hv_mean"]) for x in meas_rows), "Measured DAG HV #1")
    aud.check(float(dag_m["runtime_s_per_1k"]) == min(float(x["runtime_s_per_1k"]) for x in meas_rows), "Measured DAG runtime #1")

    qc_rows = load_csv(data / "route_weights_qc.csv")
    aud.check(sum(int(r["P_r"]) for r in qc_rows) == 8400, "Route weights sum != 8400")
    aud.check(float(main_rows[0]["hv_mean"]) == max(float(r["hv_mean"]) for r in main_rows), "Main DAG HV #1")
    aud.check(float(main_rows[0]["igd_mean"]) == min(float(r["igd_mean"]) for r in main_rows), "Main DAG IGD #1")

    print(f"Audit complete: {aud.passed}/{aud.passed + len(aud.failures)} checks passed, {len(aud.failures)} failures.")
    for fail in aud.failures:
        print(f"  [FAIL] {fail}")
    return 0 if not aud.failures else 1


if __name__ == "__main__":
    raise SystemExit(main())
