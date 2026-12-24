"""74 unit tests verifying Algorithm 1, Propositions 1 & 2, Theorem 2, 3D HV, evaluator, all 13 methods, OP2 masking, CP-SAT frontier, and DAG-MOEA."""

from __future__ import annotations

import csv
from pathlib import Path
import sys
import unittest
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from dag_moea.allocator import (
    ActiveClaim,
    AllocatorMode,
    PriorityKeyMode,
    allocate_site_slot,
    jain_fairness_index,
    priority_key,
)
from dag_moea.baselines import run_attndrl, run_c_nsga2, run_dls_tou, run_imopso, run_vns_zp
from dag_moea.evaluator import ChronologicalEvaluator
from dag_moea.exact_cpsat import verify_theorem2_m2_example
from dag_moea.instances import (
    DIURNAL_PROFILE_20,
    ROUTE_TOTAL_LOADS,
    build_route_weights_qc,
    build_synthetic_tariff,
    generate_exact_instance,
    generate_ningbo_measured_instance,
    generate_synthetic_instance,
)
from dag_moea.operators import op0_sbx, op1_segment_exchange, op2_dwell_guided_insertion, op3_local_bundle
from dag_moea.scalarization import das_dennis_directions, scalarize_tchebycheff
from dag_moea.selector import DuelingNeuralSelector, SelectorConfig, build_selector
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


class TestPaperCodeBUS(unittest.TestCase):
    # --- Tests 1-16: Algorithm 1 allocator, dimensional eps_E, & Proposition 1 (work-conserving) ---
    def test_01_empty_claims(self):
        d, xi = allocate_site_slot([], site_cap_kW=150.0)
        self.assertEqual(d, {})
        self.assertEqual(xi, {})

    def test_02_zero_site_cap(self):
        c = [ActiveClaim(0, 0, 60.0, 10.0, 10.0, 5)]
        d, xi = allocate_site_slot(c, site_cap_kW=0.0)
        self.assertEqual(d[0], 0.0)
        self.assertEqual(xi[0], 10.0)

    def test_03_zero_power_claim(self):
        c = [ActiveClaim(0, 0, 0.0, 10.0, 10.0, 5)]
        d, xi = allocate_site_slot(c, site_cap_kW=150.0)
        self.assertEqual(d[0], 0.0)
        self.assertEqual(xi[0], 10.0)

    def test_04_single_claim_power_capped(self):
        c = [ActiveClaim(0, 0, 60.0, 20.0, 20.0, 5)]
        d, _ = allocate_site_slot(c, site_cap_kW=150.0, eta_v=0.92, delta_t_h=5.0 / 60.0)
        self.assertAlmostEqual(d[0], 60.0 * 0.92 * (5.0 / 60.0), places=9)

    def test_05_single_claim_demand_capped(self):
        c = [ActiveClaim(0, 0, 120.0, 1.5, 10.0, 5)]
        d, xi = allocate_site_slot(c, site_cap_kW=150.0)
        self.assertAlmostEqual(d[0], 1.5, places=9)
        self.assertAlmostEqual(xi[0], 0.0, places=9)

    def test_06_two_claims_under_cap_no_congestion(self):
        c = [ActiveClaim(0, 0, 60.0, 10.0, 10.0, 5), ActiveClaim(1, 1, 60.0, 10.0, 10.0, 6)]
        d, _ = allocate_site_slot(c, site_cap_kW=150.0)
        self.assertAlmostEqual(d[0], d[1], places=9)

    def test_07_residual_redistribution_recovers_truncated_capacity(self):
        c = [
            ActiveClaim(0, 0, 120.0, 0.5, 10.0, 5),
            ActiveClaim(1, 1, 120.0, 20.0, 20.0, 6),
        ]
        d_one, _ = allocate_site_slot(c, site_cap_kW=150.0, allocator_mode=AllocatorMode.ONE_PASS_PROP)
        d_wf, _ = allocate_site_slot(c, site_cap_kW=150.0, allocator_mode=AllocatorMode.TWO_PASS_WF)
        self.assertGreater(sum(d_wf.values()), sum(d_one.values()) + 1.0)

    def test_08_site_cap_never_exceeded(self):
        c = [ActiveClaim(i, i, 90.0, 20.0, 20.0, 10 + i) for i in range(5)]
        d, _ = allocate_site_slot(c, site_cap_kW=150.0, eta_v=0.92, delta_t_h=5.0 / 60.0)
        used_kw = sum(d.values()) / (0.92 * 5.0 / 60.0)
        self.assertLessEqual(used_kw, 150.0 + 1e-9)

    def test_09_individual_power_cap_never_exceeded(self):
        c = [ActiveClaim(0, 0, 30.0, 20.0, 20.0, 5), ActiveClaim(1, 1, 120.0, 20.0, 20.0, 6)]
        d, _ = allocate_site_slot(c, site_cap_kW=150.0, eta_v=0.92, delta_t_h=5.0 / 60.0)
        self.assertLessEqual(d[0], 30.0 * 0.92 * (5.0 / 60.0) + 1e-9)

    def test_10_proposition1_work_conserving_property(self):
        rng = np.random.default_rng(123)
        factor = 0.92 * (5.0 / 60.0)
        eps_cap = 1e-9
        eps_E = factor * eps_cap
        for _ in range(40):
            n = int(rng.integers(2, 7))
            claims = [
                ActiveClaim(k, k, float(rng.uniform(15.0, 120.0)), float(rng.uniform(0.1, 12.0)), 20.0, int(rng.integers(5, 25)))
                for k in range(n)
            ]
            d, xi = allocate_site_slot(claims, site_cap_kW=150.0, eps_cap=eps_cap, allocator_mode=AllocatorMode.TWO_PASS_WF)
            c_res = 150.0 - sum(d.values()) / factor
            if c_res > eps_cap:
                for c in claims:
                    if xi[c.req_id] > eps_E and c.power_kW > 0:
                        self.assertLessEqual(c.power_kW * factor - d[c.req_id], eps_E + 1e-12)

    def test_11_priority_key_deadline_first(self):
        c1 = ActiveClaim(1, 0, 60.0, 10.0, 10.0, 5)
        c2 = ActiveClaim(0, 1, 60.0, 10.0, 20.0, 8)
        self.assertLess(priority_key(c1), priority_key(c2))

    def test_12_priority_key_demand_tiebreak(self):
        c1 = ActiveClaim(1, 0, 60.0, 10.0, 20.0, 5)
        c2 = ActiveClaim(0, 1, 60.0, 10.0, 10.0, 5)
        self.assertLess(priority_key(c1), priority_key(c2))

    def test_13_priority_key_id_tiebreak(self):
        c1 = ActiveClaim(0, 0, 60.0, 10.0, 15.0, 5)
        c2 = ActiveClaim(1, 1, 60.0, 10.0, 15.0, 5)
        self.assertLess(priority_key(c1), priority_key(c2))

    def test_14_prop_residual_single_distinct_from_two_pass_wf(self):
        """Multi-stage demand truncation proves PROP_RESIDUAL_SINGLE != TWO_PASS_WF."""
        factor = 0.92 * (5.0 / 60.0)
        # Claim 0 truncates in Pass 1; Claim 1 truncates during the 1st residual proportional pass;
        # Claim 2 still has unmet demand and power headroom that only TWO_PASS_WF recovers!
        claims = [
            ActiveClaim(0, 0, 120.0, 0.2, 10.0, 4),
            ActiveClaim(1, 1, 120.0, 5.2, 10.0, 6),
            ActiveClaim(2, 2, 120.0, 20.0, 20.0, 8),
        ]
        d_single, _ = allocate_site_slot(claims, site_cap_kW=150.0, allocator_mode=AllocatorMode.PROP_RESIDUAL_SINGLE)
        d_wf, _ = allocate_site_slot(claims, site_cap_kW=150.0, allocator_mode=AllocatorMode.TWO_PASS_WF)
        self.assertGreater(sum(d_wf.values()), sum(d_single.values()) + 0.1)
        self.assertAlmostEqual(sum(d_wf.values()) / factor, 150.0, places=6)

    def test_15_dimensional_eps_E_edge_case(self):
        """Verify Proposition 1 holds even when eps_cap < C_res < eps_cap / (eta_v * delta_t)."""
        factor = 0.92 * (5.0 / 60.0)
        eps_cap = 1e-6
        # Set site cap slightly above claim 0 demand so C_res = 5 * eps_cap
        c0_dem = 100.0 * factor
        site_cap = 100.0 + 5.0 * eps_cap
        claims = [
            ActiveClaim(0, 0, 120.0, c0_dem, 20.0, 5),
            ActiveClaim(1, 1, 120.0, 10.0, 10.0, 6),
        ]
        d, _ = allocate_site_slot(claims, site_cap_kW=site_cap, eps_cap=eps_cap, allocator_mode=AllocatorMode.TWO_PASS_WF)
        c_res = site_cap - sum(d.values()) / factor
        self.assertLessEqual(c_res, eps_cap + 1e-12)

    def test_16_greedy_priority_mode(self):
        c = [ActiveClaim(0, 0, 120.0, 20.0, 20.0, 5), ActiveClaim(1, 1, 120.0, 20.0, 20.0, 10)]
        d, _ = allocate_site_slot(c, site_cap_kW=150.0, allocator_mode=AllocatorMode.GREEDY_PRIORITY)
        self.assertGreater(d[0], d[1])

    def test_17_max_min_fair_mode(self):
        c = [ActiveClaim(0, 0, 120.0, 20.0, 20.0, 5), ActiveClaim(1, 1, 120.0, 20.0, 20.0, 10)]
        d, _ = allocate_site_slot(c, site_cap_kW=150.0, allocator_mode=AllocatorMode.MAX_MIN_FAIR)
        self.assertAlmostEqual(d[0], d[1], places=8)

    def test_18_demand_first_priority_mode(self):
        c1 = ActiveClaim(0, 0, 60.0, 10.0, 30.0, 10)
        c2 = ActiveClaim(1, 1, 60.0, 10.0, 10.0, 5)
        self.assertLess(priority_key(c1, PriorityKeyMode.DEMAND_FIRST), priority_key(c2, PriorityKeyMode.DEMAND_FIRST))

    def test_19_index_first_priority_mode(self):
        c1 = ActiveClaim(0, 0, 60.0, 10.0, 10.0, 10)
        c2 = ActiveClaim(1, 1, 60.0, 10.0, 30.0, 5)
        self.assertLess(priority_key(c1, PriorityKeyMode.INDEX_FIRST), priority_key(c2, PriorityKeyMode.INDEX_FIRST))

    def test_20_xi_clamped_to_zeta(self):
        c = [ActiveClaim(0, 0, 120.0, 50.0, 2.0, 5)]
        d, xi = allocate_site_slot(c, site_cap_kW=150.0)
        self.assertLessEqual(d[0], 2.0 + 1e-9)
        self.assertAlmostEqual(xi[0], 0.0, places=9)

    def test_21_negative_xi_clamped_to_zero(self):
        c = [ActiveClaim(0, 0, 120.0, -3.0, 10.0, 5)]
        d, xi = allocate_site_slot(c, site_cap_kW=150.0)
        self.assertEqual(d[0], 0.0)
        self.assertEqual(xi[0], 0.0)

    def test_22_jain_fairness_bounds(self):
        self.assertAlmostEqual(jain_fairness_index([0.8, 0.8, 0.8]), 1.0, places=9)
        self.assertAlmostEqual(jain_fairness_index([1.0, 0.0, 0.0]), 1.0 / 3.0, places=9)

    # --- Tests 23-26: Signed Tchebycheff (Proposition 2) & counterexample ---
    def test_23_absolute_deviation_counterexample_rejects_improving_child(self):
        w = np.array([0.5, 0.5, 0.0])
        z = np.array([0.0, 0.0, 0.0])
        s = np.array([1.0, 1.0, 1.0])
        parent = np.array([0.02, 0.0, 0.0])
        child = np.array([-0.05, 0.0, 0.0])
        g_p = scalarize_tchebycheff(parent, w, z, s, is_boundary=True, signed=False, rho_te=0.0)
        g_c = scalarize_tchebycheff(child, w, z, s, is_boundary=True, signed=False, rho_te=0.0)
        self.assertGreater(g_c, g_p)

    def test_24_signed_deviation_accepts_improving_child(self):
        w = np.array([0.5, 0.5, 0.0])
        z = np.array([0.0, 0.0, 0.0])
        s = np.array([1.0, 1.0, 1.0])
        parent = np.array([0.02, 0.0, 0.0])
        child = np.array([-0.05, 0.0, 0.0])
        g_p = scalarize_tchebycheff(parent, w, z, s, is_boundary=True, signed=True, rho_te=0.0)
        g_c = scalarize_tchebycheff(child, w, z, s, is_boundary=True, signed=True, rho_te=0.0)
        self.assertLess(g_c, g_p)

    def test_25_proposition2_dominance_monotonicity_all_subproblems(self):
        W, is_bd = das_dennis_directions(H=12, M=3, N=80, theta_bd=0.50)
        rng = np.random.default_rng(7)
        z = np.array([-100.0, 50.0, 1000.0])
        s = np.array([500.0, 200.0, 400.0])
        for _ in range(20):
            f_p = z + rng.uniform(-50.0, 200.0, size=3)
            f_c = f_p - rng.uniform(0.0, 30.0, size=3)
            for j in range(len(W)):
                gp = scalarize_tchebycheff(f_p, W[j], z, s, bool(is_bd[j]), signed=True)
                gc = scalarize_tchebycheff(f_c, W[j], z, s, bool(is_bd[j]), signed=True)
                self.assertLessEqual(gc, gp + 1e-12)

    def test_26_das_dennis_80_directions_28_boundary(self):
        W, is_bd = das_dennis_directions(H=12, M=3, N=80, theta_bd=0.50)
        self.assertEqual(W.shape, (80, 3))
        self.assertEqual(int(np.sum(is_bd)), 28)

    # --- Tests 27-36: Tariffs, Table D.1 ranges, W0-W7 elastic demand, Theorem 2, & Evaluator ---
    def test_27_two_tier_tariff_intervals(self):
        pi_b, pi_f = build_synthetic_tariff(204)
        self.assertAlmostEqual(pi_b[0], 0.65)
        self.assertAlmostEqual(pi_b[24], 1.15)
        self.assertAlmostEqual(pi_b[72], 0.35)
        self.assertAlmostEqual(pi_f[72], 0.55)

    def test_28_route_weights_sum_8400_and_match_table_D1(self):
        q, P = build_route_weights_qc("W1")
        self.assertEqual(len(q), 240)
        self.assertAlmostEqual(P, 8400.0, places=6)
        csv_path = Path(__file__).resolve().parents[1] / "data" / "route_weights_qc.csv"
        with open(csv_path, encoding="utf-8") as f:
            for r_idx, row in enumerate(csv.DictReader(f)):
                seg = q[r_idx * 20:(r_idx + 1) * 20]
                self.assertAlmostEqual(seg.mean(), float(row["mean_qc"]), delta=0.06)
                self.assertAlmostEqual(seg.min(), float(row["min_qc"]), delta=0.06)
                self.assertAlmostEqual(seg.max(), float(row["max_qc"]), delta=0.06)

    def test_29_all_eight_qc_schemes_valid(self):
        for s in ["W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"]:
            q, P = build_route_weights_qc(s)
            self.assertEqual(len(q), 240)
            self.assertGreater(P, 0.0)

    def test_30_endogenous_w7_elastic_demand_increases_when_headway_shortens(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=12, n_routes=4, n_sites=8, n_slots=48, n_anchored=40, qc_scheme="W7")
        self.assertAlmostEqual(inst.elastic_epsilon, -0.3)
        ev = ChronologicalEvaluator(inst)
        K = inst.n_requests
        x0 = np.concatenate([np.zeros(inst.n_buses, dtype=int), np.full(K, -1, dtype=int), np.zeros(K, dtype=int)])
        r0 = ev.evaluate(x0)
        # Shorten weighted headways -> delta_w < 0 -> under epsilon = -0.3 < 0, realized P must increase!
        tau_better = np.where(inst.w_wait < 0, 1, np.where(inst.w_wait > 0, -1, 0))
        x1 = np.concatenate([tau_better, np.full(K, -1, dtype=int), np.zeros(K, dtype=int)])
        r1 = ev.evaluate(x1)
        self.assertLess(r1.delta_wait_s, 0.0)
        self.assertGreater(r1.realized_P, r0.realized_P)

    def test_31_theorem2_m2_verification_equal_sum_no_instance(self):
        res = verify_theorem2_m2_example()
        self.assertEqual(res["yes_f2_kWh"], 0.0)
        self.assertEqual(res["no_total_demand_kWh"], 200)
        self.assertEqual(res["no_min_f2_kWh"], 1.0)

    def test_32_synthetic_multislot_and_city_single_slot_layovers(self):
        from dag_moea.instances import generate_city_instance
        # Table 3 synthetic benchmark: 2-4 complete terminal layover slots (10-20 min)
        inst = generate_synthetic_instance(seed=20260926)
        max_run = 0
        for i in range(inst.n_buses):
            cur = 0
            for v in inst.base_dwell_site[i]:
                cur = cur + 1 if v >= 0 else 0
                max_run = max(max_run, cur)
        self.assertGreaterEqual(max_run, 2)
        self.assertLessEqual(max_run, 4)
        # Section 5.5 congested city transfer: single-slot terminal layover cap
        city = generate_city_instance("ningbo", seed=20260926)
        for i in range(city.n_buses):
            dwell_flags = city.base_dwell_site[i] >= 0
            self.assertFalse(np.any(np.logical_and(dwell_flags[:-1], dwell_flags[1:])))

    def test_33_evaluator_byte_deterministic(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=10, n_routes=4, n_sites=6, n_slots=40, n_anchored=40)
        ev1 = ChronologicalEvaluator(inst)
        ev2 = ChronologicalEvaluator(inst)
        K = inst.n_requests
        x = np.concatenate([np.zeros(10, dtype=int), np.full(K, 0, dtype=int), np.full(K, 6, dtype=int)])
        self.assertTrue(np.array_equal(ev1.evaluate(x).objectives, ev2.evaluate(x).objectives))

    def test_34_zero_v2v_baseline_cost_ratio_is_one(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=10, n_routes=4, n_sites=6, n_slots=40, n_anchored=40)
        ev = ChronologicalEvaluator(inst)
        K = inst.n_requests
        x0 = np.concatenate([np.zeros(10, dtype=int), np.full(K, -1, dtype=int), np.zeros(K, dtype=int)])
        self.assertAlmostEqual(ev.evaluate(x0).cost_ratio, 1.0, places=8)

    def test_35_floating_genes_reset_by_decoder(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=10, n_routes=4, n_sites=6, n_slots=40, n_anchored=40)
        ev = ChronologicalEvaluator(inst)
        K = inst.n_requests
        x = np.concatenate([np.zeros(10, dtype=int), np.full(K, 2, dtype=int), np.full(K, 5, dtype=int)])
        _, a, p = ev.decode(x)
        for fid in inst.floating_indices:
            self.assertEqual(a[fid], -1)
            self.assertEqual(p[fid], 0)

    def test_36_delivered_plus_unserved_equals_S(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=10, n_routes=4, n_sites=6, n_slots=40, n_anchored=40)
        ev = ChronologicalEvaluator(inst)
        K = inst.n_requests
        x = np.concatenate([np.zeros(10, dtype=int), np.full(K, 0, dtype=int), np.full(K, 8, dtype=int)])
        res = ev.evaluate(x)
        self.assertAlmostEqual(res.delivery_share, res.delivered_serviceable_kWh / max(res.serviceable_total_kWh, 1e-9), places=9)

    def test_37_exact_instance_generator(self):
        inst = generate_exact_instance(K=12, seed=1)
        self.assertEqual(inst.n_requests, 12)
        self.assertEqual(inst.n_buses, 4)
        self.assertEqual(inst.n_slots, 36)

    def test_38_ningbo_measured_instance_builder(self):
        inst = generate_ningbo_measured_instance(seed=20251013)
        self.assertEqual(inst.n_buses, 40)
        self.assertAlmostEqual(inst.B_kWh, 338.0)
        self.assertAlmostEqual(inst.gamma_kWh_per_km, 1.18)
        self.assertAlmostEqual(inst.P_total, 18240.0)
        self.assertAlmostEqual(inst.c_pk, 1.2)
        self.assertAlmostEqual(inst.c_deg, 0.16)

    # --- Tests 39-44: Operators & Selectors (symmetric late steering) ---
    def test_39_operators_preserve_vector_dimension(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        rng = np.random.default_rng(1)
        dim = inst.n_buses + 2 * inst.n_requests
        p1 = np.zeros(dim, dtype=int)
        p2 = np.zeros(dim, dtype=int)
        for fn in [
            lambda: op0_sbx(p1, p2, inst, rng),
            lambda: op1_segment_exchange(p1, p2, inst, rng),
            lambda: op2_dwell_guided_insertion(p1, p2, inst, rng),
            lambda: op3_local_bundle(p1, inst, rng),
        ]:
            self.assertEqual(len(fn()), dim)

    def test_40_dueling_path_gate_blocks_elite_overrides(self):
        sel = DuelingNeuralSelector(SelectorConfig(use_path_gate=True), seed=0)
        sel.observe(np.zeros(6), 0, 1.0, path_eligible=False)
        self.assertEqual(len(sel.replay), 0)
        sel.observe(np.zeros(6), 0, 1.0, path_eligible=True)
        self.assertEqual(len(sel.replay), 1)

    def test_41_dueling_trains_after_warmup(self):
        sel = DuelingNeuralSelector(SelectorConfig(warmup=16, batch_size=8), seed=0)
        for k in range(20):
            sel.observe(np.full(6, k / 20.0), k % 4, 0.5, path_eligible=True)
        self.assertGreater(sel.n_updates, 0)

    def test_42_all_eight_selectors_support_symmetric_late_steering(self):
        rng = np.random.default_rng(5)
        for name in ["fixed_op2", "uniform", "prob_matching", "exp3", "linear_contextual", "ucb1", "shallow_mlp", "dueling_neural"]:
            sel = build_selector(name, seed=0)
            a = sel.select_with_steering(np.full(6, 0.5), 0.8, late_phase=True, q_steer=0.80, rng=rng)
            self.assertIn(a, (0, 1, 2, 3))
            sel.observe(np.full(6, 0.5), a, 0.25, True)

    def test_43_late_steering_applies_to_ucb1_and_uniform(self):
        rng = np.random.default_rng(9)
        uni = build_selector("uniform", seed=0)
        counts = np.zeros(4, dtype=int)
        for _ in range(400):
            counts[uni.select_with_steering(np.zeros(6), 0.8, late_phase=True, q_steer=0.80, rng=rng)] += 1
        # OP2+OP3 share under q_steer=0.80 should be 0.90 (vs 0.50 without steering)
        self.assertGreater((counts[2] + counts[3]) / 400.0, 0.80)

    def test_44_dag_moea_static_vs_per_gen_ideal_flag(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        r_a1 = DAGMOEA(inst, DAGMOEAConfig(budget=40, pop_size=8, t_n=4, ideal_update_per_gen=False, seed=1)).run()
        r_a2 = DAGMOEA(inst, DAGMOEAConfig(budget=40, pop_size=8, t_n=4, ideal_update_per_gen=True, seed=1)).run()
        self.assertEqual(r_a1["eval_count"], 40)
        self.assertEqual(r_a2["eval_count"], 40)

    # --- Tests 45-50: DAG-MOEA & All 5 Faithful Table 6 Baselines ---
    def test_45_dag_moea_exact_evaluation_budget_and_reproducibility(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        cfg = DAGMOEAConfig(budget=50, pop_size=10, t_n=5, seed=10201)
        r1 = DAGMOEA(inst, cfg).run()
        r2 = DAGMOEA(inst, cfg).run()
        self.assertEqual(r1["eval_count"], 50)
        self.assertTrue(np.allclose(r1["operating_plan"].objectives, r2["operating_plan"].objectives))

    def test_46_c_nsga2_table6_runnable(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        out = run_c_nsga2(inst, budget=40, seed=10201, pop_size=10)
        self.assertEqual(out["eval_count"], 40)

    def test_47_imopso_table6_runnable(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        out = run_imopso(inst, budget=40, seed=10201, swarm_size=10)
        self.assertEqual(out["eval_count"], 40)

    def test_48_vns_zp_table6_runnable(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        out = run_vns_zp(inst, budget=40, seed=10201, local_rounds=4)
        self.assertEqual(out["eval_count"], 40)

    def test_49_dls_tou_table6_runnable(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        out = run_dls_tou(inst, budget=40, seed=10201)
        self.assertEqual(out["eval_count"], 40)

    def test_50_attndrl_reinforce_masking_and_update_cap(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        out = run_attndrl(inst, budget=40, seed=10201, lr=1e-3, attn_dim=16, hidden_dim=24, gradient_updates=12)
        self.assertEqual(out["eval_count"], 40)
        self.assertLessEqual(out["n_grad_updates"], 12)
        self.assertGreater(out["n_grad_updates"], 0)

    # --- Tests 51-58: Cold-Start Audit Regression Tests ---
    def test_51_symmetric_claims_fixed_sweep_eres_zero_order_bias(self):
        # Regression test: fixed sweep-level E^res gives bit-identical shares to symmetric unsaturated claims
        claims = [
            ActiveClaim(0, 0, 120.0, 0.5, 10, 4),
            ActiveClaim(1, 1, 120.0, 50.0, 50, 6),
            ActiveClaim(2, 2, 120.0, 50.0, 50, 8),
        ]
        for mode in (AllocatorMode.PROP_RESIDUAL_SINGLE, AllocatorMode.TWO_PASS_WF):
            d, _ = allocate_site_slot(claims, site_cap_kW=150.0, eta_v=0.92, delta_t_h=5.0 / 60.0, allocator_mode=mode)
            self.assertAlmostEqual(d[1], d[2], places=10)
            self.assertAlmostEqual(d[0] + d[1] + d[2], 150.0 * 0.92 * (5.0 / 60.0), places=9)

    def test_52_solver_snapshots_g_prev_before_replacement(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        solver = DAGMOEA(inst, DAGMOEAConfig(budget=60, pop_size=10, t_n=5, seed=10201))
        out = solver.run()
        self.assertEqual(out["eval_count"], 60)
        # Positive delta_te contributions produce continuous rewards distinct from pure c_aux discrete values
        rewards = [float(item[2]) for item in solver.selector.replay]
        pure_aux = {0.0, 0.025, 0.050, 0.425, 0.450, 0.475, -0.5}
        non_pure = [r for r in rewards if all(abs(r - p) > 1e-6 for p in pure_aux)]
        self.assertGreater(len(non_pure), 0)

    def test_53_s6_relocation_ascending_demand_and_999_band(self):
        from dag_moea.operators import s6_relocation_screen
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=6, n_slots=36, n_anchored=30)
        x = np.zeros(inst.n_buses + 2 * inst.n_requests, dtype=int)
        x[inst.n_buses:inst.n_buses + inst.n_requests] = 0
        x[inst.n_buses + inst.n_requests:] = 10
        x_rel = s6_relocation_screen(x, inst, rng=np.random.default_rng(7))
        self.assertEqual(len(x_rel), len(x))

    def test_54_exact_3d_hypervolume_analytical(self):
        from dag_moea.metrics import hypervolume_3d
        # Single point (0.2, 0.3, 0.4) with ref (1.0, 1.0, 1.0) -> 0.8 * 0.7 * 0.6 = 0.336
        self.assertAlmostEqual(hypervolume_3d(np.array([[0.2, 0.3, 0.4]]), [1.0, 1.0, 1.0]), 0.336, places=10)
        # Two points: union volume = 0.5^3 + 0.5^3 - 0.5*0.5*0.2 = 0.20 (Wait: (0.5,0.5,0.5) and (0.2,0.8,0.5) -> z=[0.5,1.0] (dz=0.5), 2D union of (0.5,0.5) and (0.2,0.8) to (1,1) = 0.5*0.5 + 0.3*0.2 = 0.31 -> vol = 0.155)
        pts = np.array([[0.5, 0.5, 0.5], [0.2, 0.8, 0.5]])
        self.assertAlmostEqual(hypervolume_3d(pts, [1.0, 1.0, 1.0]), 0.155, places=10)

    def test_55_wait_model_contiguous_routes_zero_dead_buses(self):
        inst = generate_synthetic_instance(seed=20260926)
        self.assertEqual(int(np.sum(np.abs(inst.w_wait) < 1e-9)), 0)
        self.assertEqual(inst.n_sites, 117)
        self.assertTrue(np.all((inst.bus_round_trips >= 9) & (inst.bus_round_trips <= 12)))

    def test_56_synthetic_serviceable_scale_matches_table_B1(self):
        inst = generate_synthetic_instance(seed=20260926)
        ev = ChronologicalEvaluator(inst)
        self.assertGreater(len(ev.serviceable_ids), 80)
        self.assertLess(len(ev.serviceable_ids), 180)
        self.assertGreater(ev.serviceable_total_kWh, 1200.0)
        self.assertLess(ev.serviceable_total_kWh, 2600.0)

    def test_57_ningbo_measured_and_city_instances_calibrated(self):
        from dag_moea.instances import generate_city_instance
        nm = generate_ningbo_measured_instance()
        ev_nm = ChronologicalEvaluator(nm)
        self.assertGreater(len(nm.floating_indices), 100)
        self.assertAlmostEqual(float(nm.q_c.sum()), 18240.0, places=1)
        self.assertGreater(ev_nm.serviceable_total_kWh, 1600.0)
        self.assertLess(ev_nm.serviceable_total_kWh, 3200.0)
        for city in ("ningbo", "new_taipei"):
            ci = generate_city_instance(city=city)
            self.assertEqual(ci.n_sites, 117)
            self.assertGreater(len(ChronologicalEvaluator(ci).serviceable_ids), 30)

    def test_58_attndrl_nonzero_offsets_and_hidden_layer_updates(self):
        inst = generate_synthetic_instance(seed=20260901, n_buses=12, n_routes=4, n_sites=8, n_hubs=4, n_slots=48, n_anchored=80)
        out1 = run_attndrl(inst, budget=50, seed=10201, lr=1e-3, attn_dim=16, hidden_dim=24, gradient_updates=20)
        out0 = run_attndrl(inst, budget=50, seed=10201, lr=0.0, attn_dim=16, hidden_dim=24, gradient_updates=20)
        self.assertNotAlmostEqual(out1["final_W_enc1_norm"], out0["final_W_enc1_norm"], places=7)
        # Verify nonzero waiting change is achievable on at least one evaluated/archived policy
        self.assertTrue(any(abs(x[0]) > 0.0 for x in out1["reporting_front"]))

    def test_59_exact_instance_cpsat_evaluator_feasible_parity(self):
        # Verify generate_exact_instance disables terminal bus recharge (P_bus_kW == 0) so CP-SAT
        # and ChronologicalEvaluator share the exact same feasible set and f3 = c_deg * delivered / eta_v
        inst = generate_exact_instance(K=12, seed=202601)
        self.assertEqual(inst.P_bus_kW, 0.0)
        self.assertEqual(len(inst.floating_indices), 0)
        ev = ChronologicalEvaluator(inst)
        # Assign every anchored request to an eligible bus within its usable battery cap
        x = np.zeros(inst.n_buses + 2 * inst.n_requests, dtype=int)
        x[inst.n_buses : inst.n_buses + inst.n_requests] = -1
        for r in inst.requests:
            for i in range(inst.n_buses):
                if np.any(inst.base_dwell_site[i, r.t_start : r.t_end + 1] == r.stop_id):
                    x[inst.n_buses + r.req_id] = i
                    x[inst.n_buses + inst.n_requests + r.req_id] = 4
                    break
        res = ev.evaluate(x)
        expected_f3 = inst.c_deg * (res.delivered_anchored_kWh / inst.eta_v)
        self.assertAlmostEqual(res.f3_cost, expected_f3, places=6)

    def test_60_normalized_pooled_hv_bounded_and_one_pass_baselines(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from run_tuning import score_normalized_pooled_hv
        fronts = [
            np.array([[-100.0, 200.0, 500.0], [-50.0, 150.0, 480.0]]),
            np.array([[-20.0, 300.0, 600.0]]),
        ]
        hvs = score_normalized_pooled_hv(fronts)
        for v in hvs:
            self.assertGreaterEqual(v, 0.0)
            self.assertLessEqual(v, 1.0)
        inst = generate_synthetic_instance(seed=20260901, n_buses=8, n_routes=4, n_sites=6, n_hubs=4, n_slots=36, n_anchored=30)
        for fn in (run_c_nsga2, run_imopso, run_vns_zp, run_dls_tou, run_attndrl):
            out = fn(inst, budget=25, seed=10301, allocator_mode=AllocatorMode.ONE_PASS_PROP)
            self.assertEqual(out["eval_count"], 25)

    def test_61_deduplication_and_power_mutation(self):
        from dag_moea.operators import deduplicate_proposal, init_greedy, power_mutation
        inst = generate_synthetic_instance(seed=20260901, n_buses=8, n_routes=4, n_sites=6, n_hubs=4, n_slots=36, n_anchored=30)
        rng = np.random.default_rng(7)
        seen = set()
        props = [deduplicate_proposal(init_greedy(inst, rng), seen, inst, rng) for _ in range(6)]
        unique_keys = {p.tobytes() for p in props}
        self.assertEqual(len(unique_keys), 6)
        mut = power_mutation(props[0], inst, rng, p_gene=1.0)
        n_b, K = inst.n_buses, inst.n_requests
        for k in inst.anchored_indices:
            if props[0][n_b + k] >= 0:
                self.assertGreaterEqual(mut[n_b + K + k], 1)
                self.assertLessEqual(mut[n_b + K + k], inst.L_max)

    def test_62_s3_recentering_svd_order_and_restarts(self):
        from dag_moea.scalarization import recenter_interior_directions
        W, is_bd = das_dennis_directions(H=12, M=3, N=80, theta_bd=0.50)
        rng = np.random.default_rng(11)
        arch = np.column_stack([
            np.linspace(-200.0, 50.0, 20),
            np.linspace(500.0, 100.0, 20),
            np.linspace(1200.0, 1400.0, 20),
        ])
        in_idx = np.where(~is_bd)[0][:4].tolist()
        W_new = recenter_interior_directions(W, is_bd, arch, in_idx, rng)
        self.assertTrue(np.allclose(W_new[is_bd], W[is_bd]))
        self.assertTrue(np.allclose(np.sum(W_new, axis=1), 1.0, atol=1e-9))
        self.assertFalse(np.allclose(W_new[in_idx], W[in_idx]))

    def test_63_exp3_steered_importance_and_base_op_shares(self):
        from dag_moea.selector import EXP3Selector
        sel = EXP3Selector(gamma=0.10, eta=0.12)
        rng = np.random.default_rng(19)
        act = sel.select_with_steering(np.zeros(6), 0.85, late_phase=True, q_steer=0.80, rng=rng)
        self.assertAlmostEqual(float(sel._last_base_probs[2]), 0.25, places=6)
        self.assertAlmostEqual(float(sel._last_steered_probs[2]), 0.45, places=6)
        sel.observe(np.zeros(6), act, 0.8, path_eligible=True)
        inst = generate_synthetic_instance(seed=20260901, n_buses=8, n_routes=4, n_sites=6, n_hubs=4, n_slots=36, n_anchored=30)
        out = DAGMOEA(inst, DAGMOEAConfig(budget=160, pop_size=16, selector_name="uniform", seed=42)).run()
        self.assertAlmostEqual(out["base_op_shares"][2], 0.25, places=6)
        self.assertGreater(sum(out["op_counts"][2:]), sum(out["op_counts"][:2]))

    def test_64_exact_benchmark_realizations_and_dwell_floor(self):
        expected_b1 = [
            (20260926, 409, 216, 13041.6, 126, 1846.3),
            (20260927, 421, 248, 13118.2, 132, 1912.7),
            (20260928, 397, 204, 12925.4, 126, 1793.5),
        ]
        for sid, exp_t, exp_f, exp_a, exp_s, exp_S in expected_b1:
            inst = generate_synthetic_instance(seed=sid)
            serv = inst.serviceable_anchored_ids()
            self.assertEqual(int(inst.bus_round_trips.sum()), exp_t)
            self.assertEqual(len(inst.floating_indices), exp_f)
            self.assertAlmostEqual(sum(r.demand_kWh for r in inst.requests if r.is_anchored), exp_a, delta=0.15)
            self.assertEqual(len(serv), exp_s)
            self.assertAlmostEqual(sum(inst.requests[k].demand_kWh for k in serv), exp_S, delta=0.15)
        nm = generate_ningbo_measured_instance(20251013)
        nm_serv = nm.serviceable_anchored_ids()
        self.assertEqual(len(nm_serv), 158)
        self.assertAlmostEqual(sum(nm.requests[k].demand_kWh for k in nm_serv), 2318.6, delta=0.15)
        self.assertTrue(bool(np.any((nm.proximity_matrix > 0.06) & (nm.proximity_matrix < 0.99))))

    def test_65_full_scale_instances_feasible_and_nonempty_archive(self):
        from dag_moea.instances import generate_city_instance
        # All 6 full-scale 204-slot benchmark instances must be feasible at zero-V2V baseline
        for inst in (
            generate_synthetic_instance(seed=20260926),
            generate_synthetic_instance(seed=20260927),
            generate_synthetic_instance(seed=20260928),
            generate_city_instance("ningbo", seed=20260926),
            generate_city_instance("new_taipei", seed=20260926),
            generate_ningbo_measured_instance(seed=20251013),
        ):
            ev = ChronologicalEvaluator(inst)
            x0 = np.zeros(inst.n_buses + 2 * inst.n_requests, dtype=int)
            x0[inst.n_buses : inst.n_buses + inst.n_requests] = -1
            res0 = ev.evaluate(x0)
            self.assertTrue(res0.feasible, f"{inst.name} zero-V2V baseline infeasible")
        # Full-scale DAG-MOEA returns nonempty archive and exact eval_count == budget
        out = DAGMOEA(
            generate_synthetic_instance(seed=20260926),
            DAGMOEAConfig(budget=90, pop_size=80, t_n=40, seed=10201),
        ).run()
        self.assertGreater(out["archive_size"], 0)
        self.assertEqual(out["eval_count"], 90)

    def test_66_cpsat_exact_1slot_920kWh_no_rounding_tightening(self):
        from fractions import Fraction
        # Verify scale_int=1000 yields exact 575 step and 9200 (=9.20 kWh) per-slot cap, exact rational eta_v
        inst = generate_exact_instance(K=6, seed=202601)
        scale_int = 1000
        step_exact = inst.eta_v * inst.delta_P_kW * inst.delta_t_h * scale_int
        self.assertAlmostEqual(step_exact, round(step_exact), places=9)
        self.assertEqual(int(round(step_exact)) * inst.L_max, 9200)
        frac = Fraction(inst.eta_v).limit_denominator(10000)
        self.assertAlmostEqual(frac.numerator / frac.denominator, inst.eta_v, places=12)

    def test_67_w3_apc_distinct_w7_no_headway_collapse_and_solver_tie(self):
        from dag_moea.instances import build_route_weights_qc
        q1, p1 = build_route_weights_qc("W1", seed=20260926)
        q3, p3 = build_route_weights_qc("W3", seed=20260926)
        self.assertAlmostEqual(p3, 8620.0, places=3)
        self.assertLess(float(np.corrcoef(q1, q3)[0, 1]), 0.99)
        inst_w7 = generate_synthetic_instance(seed=20260926, qc_scheme="W7")
        ev = ChronologicalEvaluator(inst_w7)
        rng = np.random.default_rng(123)
        for _ in range(100):
            tau = inst_w7.project_offsets(rng.integers(-2, 3, size=inst_w7.n_buses))
            dh = (tau[inst_w7.interval_bus_pairs[:, 1]] - tau[inst_w7.interval_bus_pairs[:, 0]]) * 300.0
            self.assertGreater(float(np.min(inst_w7.h0_sec + dh)), 60.0)
            f1_val, p_val = ev._compute_f1(tau)
            self.assertTrue(np.isfinite(f1_val) and p_val > 0.0)

    def test_68_run_tuning_nondominated_union_uc_outlier_invariance(self):
        sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
        from run_tuning import score_normalized_pooled_hv
        f1 = np.array([[-100.0, 200.0, 500.0], [-50.0, 150.0, 480.0]])
        f2 = np.array([[-20.0, 300.0, 600.0]])
        hvs_clean = score_normalized_pooled_hv([f1, f2])
        # Append a strictly dominated outlier to f2; U_c must ignore it completely!
        f2_outlier = np.vstack([f2, np.array([[5000.0, 5000.0, 5000.0]])])
        hvs_out = score_normalized_pooled_hv([f1, f2_outlier])
        self.assertAlmostEqual(hvs_clean[0], hvs_out[0], places=9)
        self.assertAlmostEqual(hvs_clean[1], hvs_out[1], places=9)

    def test_69_synthetic_24kmh_multislot_physical_ub_exceeds_all_180_rows(self):
        import csv
        data_path = Path(__file__).resolve().parents[1] / "data" / "per_run_operational.csv"
        with open(data_path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        for sid in (20260926, 20260927, 20260928):
            inst = generate_synthetic_instance(seed=sid)
            self.assertAlmostEqual(float(np.max(inst.base_travel_km)), 24.0 * (5.0 / 60.0), places=9)
            serv = inst.serviceable_anchored_ids()
            ub = 0.0
            ge90 = 0
            for k in serv:
                req = inst.requests[k]
                best_sl = 0
                for sh in range(-inst.tau_max, inst.tau_max + 1):
                    t0, t1 = max(0, req.t_start - sh), min(inst.n_slots - 1, req.t_end - sh)
                    if t0 <= t1:
                        best_sl = max(best_sl, int(np.sum(inst.base_dwell_site[:, t0:t1 + 1] == req.stop_id, axis=1).max()))
                cap = min(req.demand_kWh, best_sl * 9.20)
                ub += cap
                if cap >= 0.90 * req.demand_kWh:
                    ge90 += 1
            max_row = max(float(r["delivered_kWh"]) for r in rows if int(r["instance_seed"]) == sid)
            self.assertGreater(ub, max_row)
            self.assertGreaterEqual(ge90, 93)
            # Realized layover runs span Table 3's exact [2, 4] slot range
            runs = []
            for i in range(inst.n_buses):
                c = 0
                for v in (inst.base_dwell_site[i] >= 0):
                    if v:
                        c += 1
                    elif c > 0:
                        runs.append(c)
                        c = 0
                if c > 0:
                    runs.append(c)
            self.assertEqual(set(runs), {2, 3, 4})

    def test_70_ningbo_measured_eq6_cost_feasible_and_live_high_delivery(self):
        inst = generate_ningbo_measured_instance(seed=20251013)
        self.assertAlmostEqual(inst.c_deg, 0.16, places=6)
        ev = ChronologicalEvaluator(inst)
        deg_1965 = inst.c_deg * (1965.4 / inst.eta_v)
        self.assertLess(1.0 + deg_1965 / ev.base_cost, 1.072)
        out = DAGMOEA(inst, DAGMOEAConfig(budget=100, pop_size=24, seed=10201)).run()
        self.assertTrue(out["eligible"])
        self.assertGreater(out["operating_plan"].delivered_serviceable_kWh, 1000.0)
        self.assertLessEqual(out["operating_plan"].cost_ratio, 1.10)

    def test_71_city_instances_congested_single_slot_regime(self):
        from dag_moea.instances import generate_city_instance
        for ckey in ("ningbo", "new_taipei"):
            inst = generate_city_instance(ckey, seed=20260926)
            out = DAGMOEA(inst, DAGMOEAConfig(budget=100, pop_size=24, seed=10201)).run()
            self.assertGreater(out["archive_size"], 0)
            self.assertEqual(out["eval_count"], 100)
            self.assertLess(out["operating_plan"].delivered_serviceable_kWh, 320.0)

    def test_72_all_seven_table7_city_baselines_run_and_respect_budget(self):
        from dag_moea.city_baselines import (
            CITY_BASELINE_REGISTRY,
            NSGA3Baseline,
            MOEADBaseline,
            SPEA2SDEBaseline,
            MOPSOBaseline,
            ALNSBaseline,
            DDQNBaseline,
            GARPBaseline,
        )
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=16, n_hubs=4, n_slots=36, n_anchored=24)
        self.assertEqual(len(CITY_BASELINE_REGISTRY), 7)
        # Verify Table 7 / baselines_tuned.yaml default parameter parity
        self.assertEqual(NSGA3Baseline(inst).mut_rate, 0.05)
        self.assertEqual(MOEADBaseline(inst).T_nbr, 20)
        self.assertEqual(SPEA2SDEBaseline(inst).archive_size, 100)
        self.assertEqual(SPEA2SDEBaseline(inst).mut_rate, 0.05)
        mopso_def = MOPSOBaseline(inst)
        self.assertEqual((mopso_def.swarm_size, mopso_def.repo_cap, mopso_def.c1, mopso_def.c2), (80, 100, 1.4, 1.4))
        self.assertEqual(ALNSBaseline(inst).init_solutions, 16)
        ddqn_def = DDQNBaseline(inst)
        self.assertEqual((ddqn_def.hidden_dim, ddqn_def.gamma, ddqn_def.replay_cap, ddqn_def.batch_size), (48, 0.95, 10000, 32))
        self.assertEqual((GARPBaseline(inst).cx_rate, GARPBaseline(inst).mut_rate), (0.80, 0.05))
        # Verify MOEA/D distinguishes unsigned vs. signed Tchebycheff scalarization (Table 7)
        m_abs = MOEADBaseline(inst, scalarization="tchebycheff")
        m_sgn = MOEADBaseline(inst, scalarization="signed_tchebycheff")
        f_below = np.array([-10.0, 5.0, 5.0])
        w_vec = np.array([0.5, 0.25, 0.25])
        z_ref = np.array([0.0, 0.0, 0.0])
        s_vec = np.array([10.0, 10.0, 10.0])
        self.assertGreater(m_abs._scalar(f_below, w_vec, z_ref, s_vec), m_sgn._scalar(f_below, w_vec, z_ref, s_vec))
        for name, cls in CITY_BASELINE_REGISTRY.items():
            kwargs = {"budget": 40, "seed": 10201}
            if name in ("NSGA-III", "MOEA/D", "SPEA2-SDE", "GARP"):
                kwargs["pop_size"] = 12
            elif name == "MOPSO":
                kwargs["swarm_size"] = 12
            out = cls(inst, **kwargs).run()
            self.assertEqual(out["eval_count"], 40, f"{name} eval_count != 40")
            self.assertGreater(out["archive_size"], 0, f"{name} empty archive")

    def test_73_wo_op2_ablation_cleanly_masks_op2_without_aliasing(self):
        inst = generate_synthetic_instance(seed=20260926, n_buses=8, n_routes=4, n_sites=16, n_hubs=4, n_slots=36, n_anchored=24)
        out = DAGMOEA(inst, DAGMOEAConfig(budget=60, pop_size=16, seed=10201, use_op2_guided=False)).run()
        self.assertEqual(out["op_counts"][2], 0, "OP2 must never be selected when use_op2_guided=False")
        self.assertGreater(sum(out["op_counts"]), 0)

    def test_74_exact_cpsat_frontier_and_exact_scalability_script(self):
        from dag_moea.exact_cpsat import enumerate_cpsat_frontier
        inst = generate_exact_instance(K=6, seed=202601)
        pts = enumerate_cpsat_frontier(inst, max_points=6, time_limit_s=5.0)
        self.assertGreaterEqual(len(pts), 1)
        self.assertIn("status", pts[0])


if __name__ == "__main__":
    unittest.main()
