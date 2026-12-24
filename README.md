# PaperCodeBUS — Dual-Duty Electric Bus Planning & DAG-MOEA

[![Python 3.11+](https://img.shields.io/badge/Python-3.11%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![Journal](https://img.shields.io/badge/Journal-Transportation%20Research%20Part%20C-005288?style=flat-square)](https://www.sciencedirect.com/journal/transportation-research-part-c-emerging-technologies)
[![Tests](https://img.shields.io/badge/Unit%20Tests-74%20Passing-2A8C7B?style=flat-square)](tests/test_allocator.py)
[![Audit](https://img.shields.io/badge/Consistency%20Audit-564%2F564%20Checks-1B3B6F?style=flat-square)](analysis/audit_tables.py)
[![License: MIT](https://img.shields.io/badge/License-MIT-D4912A?style=flat-square)](LICENSE)

Official reference implementation, configuration package, and statistical verification suite for:

> **Idle layovers, active chargers: Coordinating passenger service and mobile energy delivery with dual-duty electric buses**  
> Wen-Dong Jiang, Zijun Wu\*, Jiancheng Long  
> *Transportation Research Part C: Emerging Technologies* (Manuscript ID: `TRC-26-03361`)

---

## Overview

Electric buses parked during scheduled terminal layovers can supply vehicle-to-vehicle (V2V) charging energy to nearby external requests without deviating from fixed routes or extending dwell durations. This repository implements:

1. **Deterministic Chronological Evaluator & Two-Pass Water-Filling Allocator (`Algorithm 1`)**  
   Exact conflict arbitration under lexicographic priority $\rho_k = (t_k^+, -\zeta_k, k)$ (Eq. 3), iterated proportional residual water-filling with dimensionally consistent energy tolerance $\varepsilon_E = \eta_v \delta_t \varepsilon_{\mathrm{cap}}$ satisfying the work-conserving property (Proposition 1), independent V2V-site, terminal-grid, and floating-lane caps (Eqs. 10–12), chronological battery SoC enforcement (Eqs. 7–8), endogenous headway-elastic passenger demand (scheme W7), and two-tier time-of-use (TOU) tariff accounting (Eq. 6).
2. **DAG-MOEA (`Algorithms 2 & 3`)**  
   Dwell-aware guided initialization (`S1`), mixed-space decomposition with fixed raw-boundary passenger-impact subproblems (`28/80`) and adaptive SVD-recentered interior directions (`S2–S3`), **signed Tchebycheff scalarization** (Eqs. 25–26) satisfying dominance monotonicity (Proposition 2), dwell-contact variation pool (`OP0–OP3`, `S4`), path-gated dueling neural operator selection (`S5`, Eqs. 36–44) with symmetric late-phase steering across all adaptive selectors, and final-candidate KPI verification and relocation (`S6`, Eqs. 45–47, Algorithm 3).
3. **All 12 Matched Published Baselines, Benchmark Drivers, Ningbo-Measured Loader, and Exact CP-SAT Model**  
   Faithful runnable implementations of all five primary baselines (`baselines.py`: C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, and AttnDRL at $\eta = 1\times 10^{-3}$, $d=16$, hidden width 24, 900 updates; Table 6) and all seven city-transfer baselines (`city_baselines.py`: NSGA-III, MOEA/D, SPEA2-SDE, MOPSO, ALNS, DDQN, and GARP; Table 7), a matched Latin-hypercube tuning harness (`scripts/run_tuning.py`), end-to-end benchmark and exact-scalability drivers (`scripts/run_benchmarks.py`, `scripts/run_exact_scalability.py`), eight operator selectors (Table 13), five slot allocators (Table 11), eight passenger-weight schemes ($W_0$–$W_7$, Table 23), the calibrated `Ningbo-Measured` empirical loader (Table 19), and the multi-slot OR-Tools CP-SAT exact model (Table 22) plus the Appendix C Theorem 2 (`3-PARTITION`, $m=2$, YES and equal-sum-200 NO) verifier.
4. **Statistical Verification, Physical Feasibility & Consistency Audit**  
   Exact $2^{10}$ permutation Wilcoxon–Pratt tests, Holm–Bonferroni adjustments, 95% $t$-confidence intervals, Cohen's $d_z$ across all five block-level tables (`block_means.csv`, `ablation_blocks.csv`, `selector_blocks.csv`, `scalar_blocks.csv`, `allocator_blocks.csv`), exact 3D hypervolume and IGD scoring (`src/dag_moea/metrics.py`), empirical Ningbo-Measured calibration histograms (`ningbo_measured_*.csv`, documented in [`data/PROVENANCE.md`](data/PROVENANCE.md)), and 564 automated cross-table arithmetic, physical upper-bound, Eq. (6) cost-feasibility, Law-of-Total-Variance (Tables 14, 17, 20), raw per-run operational, eligibility, empirical-YAML, and diurnal-profile checks.

---

## Quick Start

```bash
git clone https://github.com/7WD1/PaperCodeBUS.git
cd PaperCodeBUS
pip install -r requirements.txt
```

Run the complete verification suite (74 unit tests, exact statistics recomputation, 564-check consistency audit, smoke benchmark, full-suite benchmark driver, exact-scalability runner, and matched 6-method LHS tuning harness):

```bash
# 1. Run all 74 unit tests (Algorithm 1, Propositions 1 & 2, Theorem 2, 3D HV, evaluator, all 12 baselines & DAG-MOEA)
python -m unittest discover -s tests -v

# 2. Recompute exact paired Wilcoxon-Pratt, Holm p-values, 95% CIs, Cohen's d_z & raw 30-run operational SDs
python analysis/recompute_stats.py

# 3. Verify 564 cross-table arithmetic, physical UB, Eq. (6), LTV, raw 30-run, empirical CSV, YAML & Table D.1 checks
python analysis/audit_tables.py

# 4. Run end-to-end smoke benchmark (Theorem 2, Ningbo-Measured, DAG-MOEA + all 5 Table 6 baselines)
python scripts/run_smoke.py

# 5. Run matched 6-method LHS tuning harness (--allocator-mode one_pass or two_pass; Section 5.1.3)
python scripts/run_tuning.py

# 6. Run end-to-end benchmark driver across all 8 suites & 13 methods (--mode fast or --mode full)
python scripts/run_benchmarks.py --suite all --mode fast

# 7. Run exact CP-SAT vs. DAG-MOEA scalability benchmark & Theorem 2 verifier (Table 22, Appendix C)
python scripts/run_exact_scalability.py --mode fast
```

---

## Paper-to-Code Correspondence

| Manuscript Component | Equation / Algorithm / Table | Code Location |
|---|---|---|
| Passenger waiting $f_1$, route weights $q_c$ ($W_0$–$W_7$) | Eqs. (1)–(2), Section 3.4, Section 5.6.3, Tables 23 & D.1 | [`src/dag_moea/instances.py`](src/dag_moea/instances.py), [`src/dag_moea/evaluator.py`](src/dag_moea/evaluator.py) |
| Priority $\rho_k=(t_k^+,-\zeta_k,k)$ & Two-pass WF allocator | Eqs. (3)–(4), (9)–(10), Section 3.4, Algorithm 1, Prop. 1, Table 11 | [`src/dag_moea/allocator.py`](src/dag_moea/allocator.py) |
| Chronological SoC, two-tier TOU, independent caps, eligibility | Eqs. (5)–(12), (49), Sections 3.4–3.5, Tables 1, 3–4 | [`src/dag_moea/evaluator.py`](src/dag_moea/evaluator.py), [`configs/scenario_synthetic.yaml`](configs/scenario_synthetic.yaml) |
| Strong NP-hardness (`3-PARTITION`) & multi-slot CP-SAT model | Theorem 2, Corollary 1, Section 3.6, Section 5.6.2, Table 22, Appendix C | [`src/dag_moea/exact_cpsat.py`](src/dag_moea/exact_cpsat.py) |
| Mixed-space decomposition, Signed Tchebycheff & SVD recentering | Eqs. (25)–(32), Section 4.2, Proposition 2, Table 12 | [`src/dag_moea/scalarization.py`](src/dag_moea/scalarization.py) |
| S1 initialization, S4 pool (`OP0–OP3`), S6 relocation | Eqs. (20)–(22), (33)–(35), (46)–(47), Algorithm 3 | [`src/dag_moea/operators.py`](src/dag_moea/operators.py) |
| Dueling neural selector, path gate, & 7 alternatives | Eqs. (36)–(44), Section 4.3, Table 13 | [`src/dag_moea/selector.py`](src/dag_moea/selector.py) |
| Complete DAG-MOEA & exact evaluation accounting | Algorithm 2, Eqs. (18)–(19), Table 5 | [`src/dag_moea/solver.py`](src/dag_moea/solver.py), [`configs/dag_moea.yaml`](configs/dag_moea.yaml) |
| Matched published baselines & LHS tuning harness | Section 5.1.3, Tables 6–7, B.2–B.3 | [`src/dag_moea/baselines.py`](src/dag_moea/baselines.py), [`src/dag_moea/city_baselines.py`](src/dag_moea/city_baselines.py), [`scripts/run_tuning.py`](scripts/run_tuning.py), [`configs/baselines_tuned.yaml`](configs/baselines_tuned.yaml) |
| Ningbo-Measured empirical loader & calibration | Section 5.6.1, Tables 19–21 | [`src/dag_moea/instances.py`](src/dag_moea/instances.py), [`configs/city_measured.yaml`](configs/city_measured.yaml), [`data/PROVENANCE.md`](data/PROVENANCE.md) |
| Block-level HV, raw 30-run logs, stats & 564-check auditor | Sections 5.2–5.6, Tables 8–23, Appendices A–D | [`data/`](data/), [`analysis/recompute_stats.py`](analysis/recompute_stats.py), [`analysis/audit_tables.py`](analysis/audit_tables.py), [`scripts/run_benchmarks.py`](scripts/run_benchmarks.py) |

---

## Repository Structure

```text
PaperCodeBUS/
├── configs/
│   ├── scenario_synthetic.yaml   # Tables 3 & 4 synthetic parameters and TOU tariff
│   ├── dag_moea.yaml             # Table 5 tuned DAG-MOEA parameters
│   ├── baselines_tuned.yaml      # Tables 6 & 7 matched baseline configurations & tuning grids
│   └── city_measured.yaml        # Ningbo, New Taipei, and Ningbo-Measured calibration
├── src/dag_moea/
│   ├── allocator.py              # Algorithm 1 two-pass WF (eps_E) + 4 alternative allocators
│   ├── evaluator.py              # Deterministic chronological evaluator + W7 elastic demand
│   ├── instances.py              # PCG64 synthetic (117 stops, 8 hubs, 2D proximity), city, Ningbo-Measured, exact
│   ├── metrics.py                # Exact 3D sweep-line hypervolume (Section 5.2) & IGD
│   ├── scalarization.py          # Signed Tchebycheff (Prop. 2) & SVD direction recentering
│   ├── selector.py               # Dueling neural selector (Eqs. 36-44) & 7 alternatives
│   ├── operators.py              # S1 init, OP0-OP3 variation pool, S6 relocation (Alg. 3)
│   ├── solver.py                 # Complete DAG-MOEA (Alg. 2) with exact budget & symmetric steering
│   ├── baselines.py              # Faithful Table 6 C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL
│   ├── city_baselines.py         # Faithful Table 7 NSGA-III, MOEA/D, SPEA2-SDE, MOPSO, ALNS, DDQN, GARP
│   └── exact_cpsat.py            # Multi-slot discrete-power CP-SAT model & Theorem 2 m=2 verifier
├── data/
│   ├── PROVENANCE.md             # Data provenance, privacy-governed histograms & city-surrogate guide
│   ├── block_means.csv           # 10 x 6 paired seed-block pooled HV values (Table A.1)
│   ├── ablation_blocks.csv       # 10 x 7 paired seed-block ablation HV values (Table 10)
│   ├── allocator_blocks.csv      # 10 x 7 paired seed-block allocator HV values (Table 11)
│   ├── scalar_blocks.csv         # 10 x 4 paired seed-block scalarization HV values (Table 12)
│   ├── selector_blocks.csv       # 10 x 8 paired seed-block selector HV values (Table 13)
│   ├── per_run_eligibility.csv   # 30 x 6 per-run binary eligibility log verifying Table 16 counts
│   ├── per_run_operational.csv   # 180-row (30 x 6) raw per-run operational log verifying Tables 14-16 & B.1
│   ├── main_summary.csv          # Main held-out comparison summary (Tables 8-9)
│   ├── operational_summary.csv   # All-run (LTV SDs), eligible-only, fallback & counts (Tables 14-16)
│   ├── ablation_summary.csv      # 7-arm leave-one-out ablation summary (Table 10)
│   ├── city_summary.csv          # 13 x 2 city transfer summary with S, LTV SDs & compliance (Tables 17-18)
│   ├── measured_summary.csv      # Ningbo-Measured 8-method benchmark with unserved & SDs (Table 20)
│   ├── exact_scalability.csv     # Exact CP-SAT vs. DAG-MOEA scalability archive (Table 22)
│   ├── ningbo_measured_*.csv     # Aggregated AVL dwell, BMS, APC, and ACN-Data calibration CSVs
│   └── route_weights_qc.csv      # 12-route passenger weights matching diurnal profile (Table D.1)
├── analysis/
│   ├── recompute_stats.py        # Exact 2^10 Wilcoxon-Pratt, Holm, 95% t-CI, Cohen's dz
│   └── audit_tables.py           # 564-check cross-table, physical UB, Eq. (6), LTV, raw 30-run & YAML auditor
├── scripts/
│   ├── run_smoke.py              # End-to-end runnable smoke test across all 6 methods + Ningbo-Measured
│   ├── run_tuning.py             # Runnable matched 6-method LHS tuning harness (one-pass & two-pass, exact 3D HV)
│   ├── run_benchmarks.py         # Full-suite benchmark driver across all 8 suites & 13 methods (--mode fast|full)
│   └── run_exact_scalability.py  # Exact CP-SAT vs. DAG-MOEA scalability & Theorem 2 runner (Table 22)
├── tests/
│   └── test_allocator.py         # 74 unit tests covering every theorem, proposition, allocator & all 12 baselines
├── Makefile
├── environment.yml
├── requirements.txt
└── LICENSE
```

---

## Headline Benchmark Summary (Matched Tuning, 6000 Evaluations)

| Method | Pooled HV (SD) | Pooled IGD | Delivered (kWh) | Share ($/S$) | $\Delta$wait (s) | Cost Ratio | Eligible | Runtime (s/1k) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **DAG-MOEA (ours)** | **0.7203 (0.0096)** | **0.0574** | **1,713.8** | **0.926** | **−15.2** | **1.060** | **30/30** | **23.3** |
| C-NSGA-II (Zhang et al., 2026) | 0.6758 (0.0129) | 0.0932 | 1,611.9 | 0.871 | +3.8 | 1.071 | 26/30 | 40.3 |
| IMOPSO (Wang et al., 2026) | 0.6634 (0.0144) | 0.1026 | 1,569.5 | 0.848 | +7.0 | 1.078 | 23/30 | 37.6 |
| VNS-ZP (Cen et al., 2025) | 0.6492 (0.0162) | 0.1167 | 1,534.3 | 0.829 | +13.6 | 1.087 | 20/30 | 30.1 |
| DLS-TOU (Lu et al., 2025) | 0.6376 (0.0181) | 0.1278 | 1,477.2 | 0.798 | +20.9 | 1.094 | 16/30 | 66.9 |
| AttnDRL (Ding et al., 2025) | 0.6210 (0.0227) | 0.1542 | 1,340.6 | 0.724 | +35.1 | 1.132 | 10/30 | 60.4 |

*Note: Serviceable anchored demand mean across the three held-out synthetic instances is $S = 1,850.8\text{ kWh}$ ($B_0 = S$). On the measured-data `Ningbo-Measured` case ($S = 2,318.6\text{ kWh}$), DAG-MOEA achieves HV `0.768`, delivered energy `1,965.4 kWh` (`0.848` share), waiting change `−11.6 s`, cost ratio `1.072`, and `29/30` eligible runs.*

---

## Citation

If you use this code or data in your research, please cite:

```bibtex
@article{jiang2026dualbus,
  title   = {Idle layovers, active chargers: Coordinating passenger service and mobile energy delivery with dual-duty electric buses},
  author  = {Jiang, Wen-Dong and Wu, Zijun and Long, Jiancheng},
  journal = {Transportation Research Part C: Emerging Technologies},
  year    = {2026},
  note    = {Manuscript TRC-26-03361}
}
```
