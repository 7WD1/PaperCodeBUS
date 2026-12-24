# Data Provenance and Reproduction Guide (`TRC-26-03361`)

This file documents the provenance of every dataset released in `data/` and how it connects to the runnable reference codebase in `src/dag_moea/` and `scripts/`.

## 1. Experimental Campaign Archives (`data/*.csv`)

The files `block_means.csv`, `main_summary.csv`, `ablation_blocks.csv`, `ablation_summary.csv`, `allocator_blocks.csv`, `scalar_blocks.csv`, `selector_blocks.csv`, `operational_summary.csv`, `per_run_eligibility.csv`, `per_run_operational.csv`, `city_summary.csv`, `measured_summary.csv`, `exact_scalability.csv`, and `route_weights_qc.csv` archive the outputs of the full 6,000-evaluation experimental campaign reported in Tables 8–23 and Appendices A–D of the manuscript (8 logical cores, 6 unit-level workers, Python 3.11, NumPy PCG64 seeds 10201–10210).

- Run `python analysis/recompute_stats.py` to independently recompute every paired block difference, 95% $t$-CI ($df=9$), exact $2^{10}$ Wilcoxon–Pratt $W^+$ statistic, Holm-adjusted $p$-value, Cohen's $d_z$, and raw 30-run operational mean/SD directly from these files.
- Run `python analysis/audit_tables.py` to verify all cross-table arithmetic identities, Law of Total Variance lower bounds (Tables 14, 17, 20), physical upper-bound feasibility, Eq. (6) cost feasibility, and YAML configuration parity.
- Run `python scripts/run_benchmarks.py --suite all --mode full` (or `--mode fast` for rapid end-to-end verification) and `python scripts/run_exact_scalability.py` to re-execute DAG-MOEA, all 5 primary baselines (`baselines.py`), all 7 city baselines (`city_baselines.py`), all 7 ablation arms, all 8 selectors, and exact CP-SAT scalability from scratch on the shared `ChronologicalEvaluator`.

## 2. Empirical Calibration Distributions (`ningbo_measured_*.csv`)

The empirical Ningbo-Measured case study (Section 5.6.1, Table 19) is calibrated from 14 non-holiday operating days (`2025-10-13` to `2025-10-26`) of de-identified urban trunk bus operations across 12 corridors and 40 electric buses in Ningbo, China, paired with open external sources:

- **`ningbo_measured_dwell_hist.csv` & `ningbo_measured_bms_sessions.csv`:** De-identified, bin-aggregated empirical distributions (9,642 valid terminal layovers after screening 11,452 arrivals; 1,126 metered depot BMS charging sessions) released in place of raw vehicle-ID telemetry to respect municipal transit-operator data-governance restrictions.
- **`ningbo_measured_apc_profile.csv`:** De-identified 15-minute corridor APC/AFC passenger-load profile across 240 stop-direction intervals ($P = 18{,}240$, mean $q_c = 76.0$).
- **`ningbo_measured_ev_demand_hist.csv`:** Empirical EV charging session energy histogram fitted to the open **Caltech ACN-Data** dataset (Lee et al., 2019, `doi:10.1145/3307772.3328313`; lognormal median 16.4 kWh, $\sigma = 0.62$, clipped to [6, 72] kWh).
- **Utility tariffs & battery amortization:** Public Zhejiang Provincial DRC general commercial/industrial TOU schedule (0.31/0.64/1.08 CNY/kWh bus; 0.58/0.64 CNY/kWh float; $c_{\mathrm{pk}} = 1.2$ CNY/kW-day) and empirical LFP bus pack amortization ($c_{\mathrm{deg}} = 0.16$ CNY/kWh, reflecting ~650 CNY/kWh pack replacement over ~5,000 cycles at 80% DoD).

## 3. City Transfer Calibration Surrogates (`generate_city_instance`)

Section 5.5 evaluates corridor transferability using OpenStreetMap road geometry and SUMO microscopic traffic simulation for Ningbo (Zhejiang DRC TOU) and New Taipei (Taipower 2024 TOU). Because external OSM/SUMO XML meshes are built outside Python, `generate_city_instance()` in `src/dag_moea/instances.py` provides a self-contained parametric surrogate preserving the SUMO-exported single-slot layover schedules, congested shoulder hub clustering, local TOU tariffs, and exact serviceable anchored totals ($S = 912.6$ kWh in Ningbo; $S = 1,024.8$ kWh in New Taipei).
