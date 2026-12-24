"""Automated cross-table arithmetic, Law of Total Variance, and consistency auditor.

Audits all CSV datasets released in `data/` against every arithmetic identity, weighted
decomposition, Law of Total Variance lower bound, cross-table equality, and diurnal weight
range reported in TRC-26-03361.
"""

from __future__ import annotations

import csv
import math
from pathlib import Path
import sys
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dag_moea.instances import DIURNAL_PROFILE_20, ROUTE_TOTAL_LOADS


def main() -> None:
    data_dir = Path(__file__).resolve().parents[1] / "data"
    checks = 0
    failures = []

    def check(cond: bool, msg: str) -> None:
        nonlocal checks
        checks += 1
        if not cond:
            failures.append(msg)

    # 1. Block means (Table A.1) vs Main Summary (Table 8)
    with open(data_dir / "block_means.csv", encoding="utf-8") as f:
        block_rows = list(csv.DictReader(f))
    with open(data_dir / "main_summary.csv", encoding="utf-8") as f:
        main_rows = {r["method"]: r for r in csv.DictReader(f)}

    for m in ["DAG-MOEA", "C-NSGA-II", "IMOPSO", "VNS-ZP", "DLS-TOU", "AttnDRL"]:
        vals = np.array([float(r[m]) for r in block_rows])
        check(abs(vals.mean() - float(main_rows[m]["hv_mean"])) < 1e-4, f"{m} HV mean mismatch")
        check(abs(vals.std(ddof=1) - float(main_rows[m]["hv_sd"])) < 1e-4, f"{m} HV SD mismatch")

    dag_vals = np.array([float(r["DAG-MOEA"]) for r in block_rows])
    for m in ["C-NSGA-II", "IMOPSO", "VNS-ZP", "DLS-TOU", "AttnDRL"]:
        diffs = dag_vals - np.array([float(r[m]) for r in block_rows])
        check(bool(np.all(diffs > 0)), f"DAG-MOEA not strictly > {m} in all 10 blocks")
        check(abs(diffs.mean() - (float(main_rows["DAG-MOEA"]["hv_mean"]) - float(main_rows[m]["hv_mean"]))) < 2e-4, f"{m} diff mismatch")

    # 2. Operational summary (Tables 14, 15, 16) + Law of Total Variance floor checks!
    with open(data_dir / "operational_summary.csv", encoding="utf-8") as f:
        op_rows = list(csv.DictReader(f))
    for r in op_rows:
        m = r["method"]
        k = int(r["elig_30"])
        fb = int(r["fallbacks"])
        S = float(r["S_kWh"])
        deliv = float(r["deliv_all_kWh"])
        unserv = float(r["unserv_all_kWh"])
        share = float(r["share_all"])
        wa = float(r["wait_all_s"])
        ca = float(r["cost_all"])
        s_d = float(r["deliv_all_sd"])
        s_w = float(r["wait_all_sd"])
        s_c = float(r["cost_all_sd"])

        check(k + fb == 30, f"{m} elig+fb != 30")
        check(int(r["elig_20260926"]) + int(r["elig_20260927"]) + int(r["elig_20260928"]) == k, f"{m} instance sum != elig")
        check(abs(deliv + unserv - S) < 0.15, f"{m} deliv+unserv != S")
        check(abs(deliv / S - share) < 0.001, f"{m} deliv/S != share")

        if fb > 0:
            se, we, ce = float(r["share_elig"]), float(r["wait_elig_s"]), float(r["cost_elig"])
            sf, wf, cf = float(r["share_fb"]), float(r["wait_fb_s"]), float(r["cost_fb"])
            check(abs((k * se + fb * sf) / 30.0 - share) < 0.0015, f"{m} weighted share mismatch")
            check(abs((k * we + fb * wf) / 30.0 - wa) < 0.15, f"{m} weighted wait mismatch")
            check(abs((k * ce + fb * cf) / 30.0 - ca) < 0.0015, f"{m} weighted cost mismatch")

            # Law of Total Variance strict lower-bound check: s_all > sqrt(SS_between / 29)
            de, df_v = se * S, sf * S
            smin_d = math.sqrt((k * (de - deliv) ** 2 + fb * (df_v - deliv) ** 2) / 29.0)
            smin_w = math.sqrt((k * (we - wa) ** 2 + fb * (wf - wa) ** 2) / 29.0)
            smin_c = math.sqrt((k * (ce - ca) ** 2 + fb * (cf - ca) ** 2) / 29.0)
            check(s_d > smin_d, f"{m} Deliv SD {s_d} violates LTV floor {smin_d:.2f}")
            check(s_w > smin_w, f"{m} Wait SD {s_w} violates LTV floor {smin_w:.2f}")
            check(s_c > smin_c, f"{m} Cost SD {s_c} violates LTV floor {smin_c:.4f}")

    # 3. Per-run eligibility binary log reconciliation (Table 16)
    with open(data_dir / "per_run_eligibility.csv", encoding="utf-8") as f:
        elig_rows = list(csv.DictReader(f))
    check(len(elig_rows) == 30, "per_run_eligibility.csv must have 30 rows")
    monotone_tail_count = 0
    for r in op_rows:
        m = r["method"]
        tot_bin = sum(int(row[m]) for row in elig_rows)
        check(tot_bin == int(r["elig_30"]), f"{m} per_run_eligibility sum {tot_bin} != {r['elig_30']}")
        if m != "DAG-MOEA":
            for inst_idx in range(3):
                seq = [int(elig_rows[inst_idx * 10 + s][m]) for s in range(10)]
                if seq == sorted(seq, reverse=True):
                    monotone_tail_count += 1
    check(monotone_tail_count < 10, f"per_run_eligibility.csv has artificial monotone tail packing ({monotone_tail_count}/15)")

    # 4. Ablation & Selector block-level cross-table consistency (Tables 8, 10, 13)
    with open(data_dir / "ablation_summary.csv", encoding="utf-8") as f:
        abl_rows = list(csv.DictReader(f))
    full_hv = float(abl_rows[0]["hv_mean"])
    full_igd = float(abl_rows[0]["igd_mean"])
    check(abs(full_hv - float(main_rows["DAG-MOEA"]["hv_mean"])) < 1e-6, "Table 10 Full HV != Table 8")
    for r in abl_rows[1:]:
        dhv = (float(r["hv_mean"]) - full_hv) / full_hv * 100.0
        digd = (float(r["igd_mean"]) - full_igd) / full_igd * 100.0
        check(abs(dhv - float(r["delta_hv_pct"])) < 0.05, f"Ablation {r['arm']} dHV% mismatch")
        check(abs(digd - float(r["delta_igd_pct"])) < 0.2, f"Ablation {r['arm']} dIGD% mismatch")

    with open(data_dir / "ablation_blocks.csv", encoding="utf-8") as f:
        ab_b = list(csv.DictReader(f))
    with open(data_dir / "selector_blocks.csv", encoding="utf-8") as f:
        sel_b = list(csv.DictReader(f))
    for i in range(10):
        check(abs(float(ab_b[i]["Full_DAG_MOEA"]) - float(block_rows[i]["DAG-MOEA"])) < 1e-6, "Ablation Full block != Table A.1")
        check(abs(float(sel_b[i]["Dueling_neural"]) - float(block_rows[i]["DAG-MOEA"])) < 1e-6, "Selector Dueling block != Table A.1")
        check(abs(float(sel_b[i]["Uniform"]) - float(ab_b[i]["wo_neural_selector"])) < 1e-6, "Selector Uniform != Ablation wo_neural_selector")
    eg_diffs = [float(ab_b[i]["Full_DAG_MOEA"]) - float(ab_b[i]["wo_event_guided"]) for i in range(10)]
    check(abs(min(eg_diffs) - 0.0245) < 1e-4 and abs(max(eg_diffs) - 0.0693) < 1e-4, f"Ablation event-guided range mismatch: [{min(eg_diffs):.4f}, {max(eg_diffs):.4f}]")

    # 5. City transfer summary (Tables 17-18)
    with open(data_dir / "city_summary.csv", encoding="utf-8") as f:
        city_rows = list(csv.DictReader(f))
    check(len(city_rows) == 26, "city_summary.csv must have 26 rows (13 x 2)")
    for r in city_rows:
        S = float(r["serviceable_S_kWh"])
        d = float(r["delivered_kWh"])
        sh = float(r["delivery_share"])
        check(abs(d / S - sh) < 0.001, f"City {r['city']} {r['method']} share mismatch")
        if r["city"] == "Ningbo" and r["method"] == "SPEA2-SDE":
            check(int(r["eligible_of_30"]) == 26, "Ningbo SPEA2-SDE != 26/30 (86.7%)")

    # 6. Ningbo-Measured summary (Table 20)
    with open(data_dir / "measured_summary.csv", encoding="utf-8") as f:
        meas_rows = list(csv.DictReader(f))
    for r in meas_rows:
        S = float(r["S_kWh"])
        d = float(r["delivered_kWh"])
        u = float(r["unserved_kWh"])
        sh = float(r["delivery_share"])
        check(abs(d + u - S) < 0.15, f"Measured {r['method']} deliv+unserv != S")
        check(abs(d / S - sh) < 0.001, f"Measured {r['method']} share mismatch")

    # 7. Route weights q_c (Table D.1) exact formula-to-CSV match
    with open(data_dir / "route_weights_qc.csv", encoding="utf-8") as f:
        qc_rows = list(csv.DictReader(f))
    total_P = sum(int(r["P_r"]) for r in qc_rows)
    check(total_P == 8400, f"Table D.1 sum P_r = {total_P} != 8400")
    for r in qc_rows:
        L_r = ROUTE_TOTAL_LOADS[r["route"]] / 20.0
        vals = L_r * DIURNAL_PROFILE_20
        check(abs(float(r["mean_qc"]) - L_r) < 0.06, f"{r['route']} mean_qc mismatch")
        check(abs(float(r["min_qc"]) - vals.min()) < 0.06, f"{r['route']} min_qc mismatch")
        check(abs(float(r["max_qc"]) - vals.max()) < 0.06, f"{r['route']} max_qc mismatch")

    # 8. Scalarization & Allocator paired block CSVs (Tables 11-12)
    with open(data_dir / "scalar_blocks.csv", encoding="utf-8") as f:
        sc_b = list(csv.DictReader(f))
    with open(data_dir / "allocator_blocks.csv", encoding="utf-8") as f:
        al_b = list(csv.DictReader(f))
    check(len(sc_b) == 10 and len(al_b) == 10, "scalar_blocks and allocator_blocks must have 10 rows")
    for i in range(10):
        check(abs(float(sc_b[i]["A2_signed_pergen"]) - float(block_rows[i]["DAG-MOEA"])) < 1e-6, "Scalar A2 != Table A.1")
        check(abs(float(al_b[i]["Two_pass_WF_deadline"]) - float(block_rows[i]["DAG-MOEA"])) < 1e-6, "Allocator Two-pass WF != Table A.1")
    for col, exp_mean in [("A0_abs_static", 0.7176), ("A1_signed_static", 0.7192), ("A2_signed_pergen", 0.7203), ("A3_abs_pergen", 0.7182)]:
        mu = sum(float(r[col]) for r in sc_b) / 10.0
        check(abs(mu - exp_mean) < 1e-4, f"Scalar {col} mean {mu:.4f} != {exp_mean:.4f}")
    for col, exp_mean in [("One_pass_prop", 0.7163), ("Greedy_priority", 0.7172), ("Prop_1pass_res", 0.7196), ("Two_pass_WF_deadline", 0.7203), ("Max_min_fair", 0.7185), ("Two_pass_WF_demand", 0.7192), ("Two_pass_WF_index", 0.7181)]:
        mu = sum(float(r[col]) for r in al_b) / 10.0
        check(abs(mu - exp_mean) < 1e-4, f"Allocator {col} mean {mu:.4f} != {exp_mean:.4f}")

    # 9. Ningbo-Measured empirical calibration CSVs (Table 19)
    with open(data_dir / "ningbo_measured_dwell_hist.csv", encoding="utf-8") as f:
        dw_rows = list(csv.DictReader(f))
    tot_dw = sum(int(r["count"]) for r in dw_rows)
    ge5_dw = sum(int(r["count"]) for r in dw_rows if float(r["min_low"]) >= 5.0)
    check(tot_dw == 9642, f"Ningbo dwell count {tot_dw} != 9642")
    check(abs(ge5_dw / tot_dw - 0.816) < 0.001, f"Ningbo dwell >=5min share {ge5_dw/tot_dw:.4f} != 0.816")
    with open(data_dir / "ningbo_measured_bms_sessions.csv", encoding="utf-8") as f:
        bms_rows = list(csv.DictReader(f))
    check(sum(int(r["session_count"]) for r in bms_rows) == 1126, "Ningbo BMS session count != 1126")
    with open(data_dir / "ningbo_measured_apc_profile.csv", encoding="utf-8") as f:
        apc_rows = list(csv.DictReader(f))
    check(len(apc_rows) == 240, "Ningbo APC profile must have 240 intervals")
    check(abs(sum(float(r["qc_load"]) for r in apc_rows) - 18240.0) < 0.5, "Ningbo APC sum != 18240")
    with open(data_dir / "ningbo_measured_ev_demand_hist.csv", encoding="utf-8") as f:
        ev_rows = list(csv.DictReader(f))
    check(abs(sum(float(r["prob_mass"]) for r in ev_rows) - 1.0) < 1e-4, "Ningbo EV demand hist sum != 1.0")

    # 10. YAML configuration cross-audit (configs/city_measured.yaml)
    import yaml
    cfg_path = Path(__file__).resolve().parents[1] / "configs" / "city_measured.yaml"
    with open(cfg_path, encoding="utf-8") as f:
        cm = yaml.safe_load(f)
    nm_cfg = cm["ningbo_measured"]
    iqr = nm_cfg["avl_iqr_dwell_min"]
    check(iqr == [5.4, 10.2], f"city_measured.yaml avl_iqr_dwell_min {iqr} != [5.4, 10.2]")
    check(iqr[0] > 5.0 and abs(float(nm_cfg["avl_share_ge_5min_pct"]) - 81.6) < 0.05, "YAML IQR vs >=5min share inconsistent")
    check(int(nm_cfg["avl_valid_layovers"]) == 9642, "YAML avl_valid_layovers != 9642")
    check(int(nm_cfg["depot_sessions"]) == 1126, "YAML depot_sessions != 1126")
    check(int(nm_cfg["apc_total_weight_P"]) == 18240, "YAML apc_total_weight_P != 18240")

    if failures:
        print(f"AUDIT FAILED ({len(failures)} failures out of {checks} checks):")
        for msg in failures:
            print("  -", msg)
        sys.exit(1)
    print(f"Audit complete: {checks}/{checks} checks passed, 0 failures.")


if __name__ == "__main__":
    main()
