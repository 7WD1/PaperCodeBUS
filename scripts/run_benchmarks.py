"""End-to-end benchmark driver for TRC-26-03361 (Sections 5.3-5.6, Tables 8-23).

Drives every experimental suite on the shared `ChronologicalEvaluator`:
- `main`: DAG-MOEA + 5 primary baselines (C-NSGA-II, IMOPSO, VNS-ZP, DLS-TOU, AttnDRL)
- `ablation`: Full DAG-MOEA + 6 leave-one-out arms (Table 10)
- `allocator`: 5 slot allocators + 3 priority keys (Table 11)
- `scalar`: A0-A3 absolute vs. signed Tchebycheff scalarization (Table 12)
- `selector`: 8 operator selectors under symmetric late steering (Table 13)
- `city`: All 13 methods (DAG-MOEA + 5 primary + 7 Table 7 city baselines) on Ningbo & New Taipei
- `measured`: 8 methods on Ningbo-Measured (Tables 19-21)
- `sensitivity`: Passenger-weight schemes W0-W7 including endogenous elastic W7 (Table 23)

Usage:
    python scripts/run_benchmarks.py --suite all --mode fast
    python scripts/run_benchmarks.py --suite main --mode full --out results/main_run.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
import time
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.allocator import AllocatorMode, PriorityKeyMode
from dag_moea.baselines import (
    run_attndrl,
    run_c_nsga2,
    run_dls_tou,
    run_imopso,
    run_vns_zp,
)
from dag_moea.city_baselines import CITY_BASELINE_REGISTRY
from dag_moea.instances import (
    generate_city_instance,
    generate_ningbo_measured_instance,
    generate_synthetic_instance,
)
from dag_moea.metrics import hypervolume_3d, pooled_normalize
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


def _run_suite_main(budget: int, pop: int, pop_100: int, seeds: List[int], inst_seeds: List[int], fast_scale: bool) -> Dict[str, object]:
    out = {}
    for iseed in inst_seeds:
        inst = generate_synthetic_instance(
            seed=iseed,
            n_buses=12 if fast_scale else 40,
            n_routes=6 if fast_scale else 12,
            n_sites=24 if fast_scale else 117,
            n_hubs=4 if fast_scale else 8,
            n_slots=48 if fast_scale else 204,
            n_anchored=48 if fast_scale else 800,
        )
        runners = {
            "DAG-MOEA": lambda s: DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s)).run(),
            "C-NSGA-II": lambda s: run_c_nsga2(inst, budget=budget, pop_size=pop_100, seed=s),
            "IMOPSO": lambda s: run_imopso(inst, budget=budget, swarm_size=pop_100, seed=s),
            "VNS-ZP": lambda s: run_vns_zp(inst, budget=budget, seed=s),
            "DLS-TOU": lambda s: run_dls_tou(inst, budget=budget, seed=s),
            "AttnDRL": lambda s: run_attndrl(inst, budget=budget, seed=s),
        }
        inst_res = {}
        for name, fn in runners.items():
            runs = []
            for s in seeds:
                r = fn(s)
                op = r["operating_plan"]
                runs.append({
                    "seed": s,
                    "eval_count": r["eval_count"],
                    "delivered_kWh": round(op.delivered_serviceable_kWh, 3),
                    "delivery_share": round(op.delivery_share, 4),
                    "delta_wait_s": round(op.delta_wait_s, 3),
                    "cost_ratio": round(op.cost_ratio, 4),
                    "eligible": bool(r["eligible"]),
                })
            inst_res[name] = runs
        out[str(iseed)] = inst_res
    return out


def _run_suite_ablation(budget: int, pop: int, seeds: List[int], inst_seeds: List[int], fast_scale: bool) -> Dict[str, object]:
    out = {}
    for iseed in inst_seeds:
        inst = generate_synthetic_instance(
            seed=iseed,
            n_buses=12 if fast_scale else 40,
            n_routes=6 if fast_scale else 12,
            n_sites=24 if fast_scale else 117,
            n_hubs=4 if fast_scale else 8,
            n_slots=48 if fast_scale else 204,
            n_anchored=48 if fast_scale else 800,
        )
        arm_specs = {
            "Full DAG-MOEA": {},
            "w/o event-guided init.": {"rho_guided": 0.0},
            "w/o mixed-space decomp.": {"use_mixed_space": False},
            "w/o adaptive interior dirs": {"use_adaptive_dirs": False},
            "w/o bounded neighbor writes": {"r_nbr": pop},
            "w/o guided OP2 insertion": {"use_op2_guided": False},
            "w/o neural selector": {"selector_name": "uniform"},
        }
        inst_res = {}
        for arm, extra in arm_specs.items():
            runs = []
            for s in seeds:
                cfg = DAGMOEAConfig(budget=budget, pop_size=pop, seed=s, **extra)
                r = DAGMOEA(inst, cfg).run()
                op = r["operating_plan"]
                runs.append({
                    "seed": s,
                    "eval_count": r["eval_count"],
                    "delivery_share": round(op.delivery_share, 4),
                    "cost_ratio": round(op.cost_ratio, 4),
                    "eligible": bool(r["eligible"]),
                    "op_counts": r["op_counts"],
                })
            inst_res[arm] = runs
        out[str(iseed)] = inst_res
    return out


def _run_suite_allocator(budget: int, pop: int, seeds: List[int], inst_seeds: List[int], fast_scale: bool) -> Dict[str, object]:
    variants = [
        ("One-pass proportional", AllocatorMode.ONE_PASS_PROP, PriorityKeyMode.DEADLINE_FIRST),
        ("Greedy priority", AllocatorMode.GREEDY_PRIORITY, PriorityKeyMode.DEADLINE_FIRST),
        ("Prop + one-pass residual", AllocatorMode.PROP_RESIDUAL_SINGLE, PriorityKeyMode.DEADLINE_FIRST),
        ("Two-pass WF (deadline-first)", AllocatorMode.TWO_PASS_WF, PriorityKeyMode.DEADLINE_FIRST),
        ("Max-min fair", AllocatorMode.MAX_MIN_FAIR, PriorityKeyMode.DEADLINE_FIRST),
        ("Two-pass WF (demand-first)", AllocatorMode.TWO_PASS_WF, PriorityKeyMode.DEMAND_FIRST),
        ("Two-pass WF (index-first)", AllocatorMode.TWO_PASS_WF, PriorityKeyMode.INDEX_FIRST),
    ]
    out = {}
    for iseed in inst_seeds:
        inst = generate_synthetic_instance(
            seed=iseed,
            n_buses=12 if fast_scale else 40,
            n_routes=6 if fast_scale else 12,
            n_sites=24 if fast_scale else 117,
            n_hubs=4 if fast_scale else 8,
            n_slots=48 if fast_scale else 204,
            n_anchored=48 if fast_scale else 800,
        )
        inst_res = {}
        for label, amode, pmode in variants:
            runs = []
            for s in seeds:
                r = DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s, allocator_mode=amode, priority_mode=pmode)).run()
                op = r["operating_plan"]
                runs.append({"seed": s, "delivery_share": round(op.delivery_share, 4), "site_util": round(op.site_utilization, 4)})
            inst_res[label] = runs
        out[str(iseed)] = inst_res
    return out


def _run_suite_scalar(budget: int, pop: int, seeds: List[int], inst_seeds: List[int], fast_scale: bool) -> Dict[str, object]:
    variants = {
        "A0_abs_static": (False, False),
        "A1_signed_static": (True, False),
        "A2_signed_pergen": (True, True),
        "A3_abs_pergen": (False, True),
    }
    out = {}
    for iseed in inst_seeds:
        inst = generate_synthetic_instance(
            seed=iseed,
            n_buses=12 if fast_scale else 40,
            n_routes=6 if fast_scale else 12,
            n_sites=24 if fast_scale else 117,
            n_hubs=4 if fast_scale else 8,
            n_slots=48 if fast_scale else 204,
            n_anchored=48 if fast_scale else 800,
        )
        inst_res = {}
        for label, (signed, upd) in variants.items():
            runs = []
            for s in seeds:
                r = DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s, signed_tcheb=signed, ideal_update_per_gen=upd)).run()
                runs.append({"seed": s, "delivery_share": round(r["operating_plan"].delivery_share, 4), "archive_size": int(r["archive_size"])})
            inst_res[label] = runs
        out[str(iseed)] = inst_res
    return out


def _run_suite_selector(budget: int, pop: int, seeds: List[int], inst_seeds: List[int], fast_scale: bool) -> Dict[str, object]:
    kinds = ["fixed_op2", "uniform", "prob_matching", "exp3", "linear_contextual", "ucb1", "shallow_mlp", "dueling_neural"]
    out = {}
    for iseed in inst_seeds:
        inst = generate_synthetic_instance(
            seed=iseed,
            n_buses=12 if fast_scale else 40,
            n_routes=6 if fast_scale else 12,
            n_sites=24 if fast_scale else 117,
            n_hubs=4 if fast_scale else 8,
            n_slots=48 if fast_scale else 204,
            n_anchored=48 if fast_scale else 800,
        )
        inst_res = {}
        for k in kinds:
            runs = []
            for s in seeds:
                r = DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s, selector_name=k)).run()
                runs.append({"seed": s, "delivery_share": round(r["operating_plan"].delivery_share, 4), "base_op_shares": [round(v, 3) for v in r["base_op_shares"]]})
            inst_res[k] = runs
        out[str(iseed)] = inst_res
    return out


def _run_suite_city(budget: int, pop: int, pop_100: int, seeds: List[int], inst_seeds: List[int]) -> Dict[str, object]:
    res = {}
    for city in ("ningbo", "new_taipei"):
        city_out = {}
        for iseed in inst_seeds:
            inst = generate_city_instance(city, seed=iseed)
            inst_out = {}
            primary_runners = {
                "DAG-MOEA": lambda s: DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s)).run(),
                "C-NSGA-II": lambda s: run_c_nsga2(inst, budget=budget, pop_size=pop_100, seed=s),
                "IMOPSO": lambda s: run_imopso(inst, budget=budget, swarm_size=pop_100, seed=s),
                "VNS-ZP": lambda s: run_vns_zp(inst, budget=budget, seed=s),
                "DLS-TOU": lambda s: run_dls_tou(inst, budget=budget, seed=s),
                "AttnDRL": lambda s: run_attndrl(inst, budget=budget, seed=s),
            }
            for name, fn in primary_runners.items():
                inst_out[name] = []
                for s in seeds:
                    r = fn(s)
                    inst_out[name].append({
                        "seed": s,
                        "delivered_kWh": round(r["operating_plan"].delivered_serviceable_kWh, 2),
                        "delivery_share": round(r["operating_plan"].delivery_share, 4),
                        "eligible": bool(r["eligible"]),
                    })
            for name, cls in CITY_BASELINE_REGISTRY.items():
                inst_out[name] = []
                for s in seeds:
                    kwargs = {"budget": budget, "seed": s}
                    if name in ("NSGA-III", "MOEA/D", "SPEA2-SDE", "GARP"):
                        kwargs["pop_size"] = pop
                    elif name == "MOPSO":
                        kwargs["swarm_size"] = pop
                    r_b = cls(inst, **kwargs).run()
                    inst_out[name].append({
                        "seed": s,
                        "delivered_kWh": round(r_b["operating_plan"].delivered_serviceable_kWh, 2),
                        "delivery_share": round(r_b["operating_plan"].delivery_share, 4),
                        "eligible": bool(r_b["eligible"]),
                    })
            city_out[str(iseed)] = inst_out
        res[city] = city_out
    return res


def _run_suite_measured(budget: int, pop: int, pop_100: int, seeds: List[int]) -> Dict[str, object]:
    inst = generate_ningbo_measured_instance(20251013)
    runners = {
        "DAG-MOEA": lambda s: DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s)).run(),
        "C-NSGA-II": lambda s: run_c_nsga2(inst, budget=budget, pop_size=pop_100, seed=s),
        "IMOPSO": lambda s: run_imopso(inst, budget=budget, swarm_size=pop_100, seed=s),
        "SPEA2-SDE": lambda s: CITY_BASELINE_REGISTRY["SPEA2-SDE"](inst, budget=budget, pop_size=pop, seed=s).run(),
        "NSGA-III": lambda s: CITY_BASELINE_REGISTRY["NSGA-III"](inst, budget=budget, pop_size=pop, seed=s).run(),
        "VNS-ZP": lambda s: run_vns_zp(inst, budget=budget, seed=s),
        "DLS-TOU": lambda s: run_dls_tou(inst, budget=budget, seed=s),
        "AttnDRL": lambda s: run_attndrl(inst, budget=budget, seed=s),
    }
    res = {}
    for name, fn in runners.items():
        runs = []
        for s in seeds:
            r = fn(s)
            op = r["operating_plan"]
            runs.append({
                "seed": s,
                "delivered_kWh": round(op.delivered_serviceable_kWh, 2),
                "delivery_share": round(op.delivery_share, 4),
                "cost_ratio": round(op.cost_ratio, 4),
                "eligible": bool(r["eligible"]),
            })
        res[name] = runs
    return res


def _run_suite_sensitivity(budget: int, pop: int, seeds: List[int], inst_seeds: List[int], fast_scale: bool) -> Dict[str, object]:
    out = {}
    for w in ("W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"):
        scheme_out = {}
        for iseed in inst_seeds:
            inst = generate_synthetic_instance(
                seed=iseed,
                qc_scheme=w,
                n_buses=12 if fast_scale else 40,
                n_routes=6 if fast_scale else 12,
                n_sites=24 if fast_scale else 117,
                n_hubs=4 if fast_scale else 8,
                n_slots=48 if fast_scale else 204,
                n_anchored=48 if fast_scale else 800,
            )
            runs = []
            for s in seeds:
                r = DAGMOEA(inst, DAGMOEAConfig(budget=budget, pop_size=pop, seed=s)).run()
                op = r["operating_plan"]
                runs.append({
                    "seed": s,
                    "delta_wait_s": round(op.delta_wait_s, 3),
                    "realized_P": round(op.realized_P, 1),
                    "delivery_share": round(op.delivery_share, 4),
                })
            scheme_out[str(iseed)] = runs
        out[w] = scheme_out
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description="Run TRC-26-03361 experimental benchmark suites.")
    parser.add_argument(
        "--suite",
        choices=["all", "main", "ablation", "allocator", "scalar", "selector", "city", "measured", "sensitivity"],
        default="all",
    )
    parser.add_argument("--mode", choices=["fast", "full"], default="fast")
    parser.add_argument("--out", type=str, default=None, help="Optional JSON output path")
    args = parser.parse_args()

    t0 = time.perf_counter()
    fast = args.mode == "fast"
    budget = 80 if fast else 6000
    pop = 20 if fast else 80
    pop_100 = 20 if fast else 100  # Table 6 tuned population/swarm size for C-NSGA-II & IMOPSO
    seeds = [10201] if fast else list(range(10201, 10211))
    measured_seeds = [10201] if fast else list(range(10201, 10231))
    inst_seeds = [20260926] if fast else [20260926, 20260927, 20260928]

    suites = (
        ["main", "ablation", "allocator", "scalar", "selector", "city", "measured", "sensitivity"]
        if args.suite == "all"
        else [args.suite]
    )
    results: Dict[str, object] = {"mode": args.mode, "budget": budget}
    for s in suites:
        print(f"[run_benchmarks] Running suite '{s}' (mode={args.mode}, budget={budget})...")
        if s == "main":
            results[s] = _run_suite_main(budget, pop, pop_100, seeds, inst_seeds, fast_scale=fast)
        elif s == "ablation":
            results[s] = _run_suite_ablation(budget, pop, seeds, inst_seeds, fast_scale=fast)
        elif s == "allocator":
            results[s] = _run_suite_allocator(budget, pop, seeds, inst_seeds, fast_scale=fast)
        elif s == "scalar":
            results[s] = _run_suite_scalar(budget, pop, seeds, inst_seeds, fast_scale=fast)
        elif s == "selector":
            results[s] = _run_suite_selector(budget, pop, seeds, inst_seeds, fast_scale=fast)
        elif s == "city":
            results[s] = _run_suite_city(min(budget, 80) if fast else budget, pop, pop_100, seeds, inst_seeds)
        elif s == "measured":
            results[s] = _run_suite_measured(min(budget, 80) if fast else budget, pop, pop_100, measured_seeds)
        elif s == "sensitivity":
            results[s] = _run_suite_sensitivity(budget, pop, seeds, inst_seeds, fast_scale=fast)

    elapsed = time.perf_counter() - t0
    print(f"[run_benchmarks] Completed {len(suites)} suite(s) in {elapsed:.2f} s.")
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
        print(f"[run_benchmarks] Saved results to {out_path}")


if __name__ == "__main__":
    main()
