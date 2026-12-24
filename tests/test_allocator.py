"""42 unit tests verifying Algorithm 3, Proposition 1, Proposition 2, evaluator, and DAG-MOEA."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from dag_moea.allocator import (
    AllocatorMode,
    EPS_CAP_KW,
    PriorityMode,
    SlotClaim,
    allocate_slot_energy,
    jain_fairness_index,
    priority_key,
)
from dag_moea.evaluator import ChronologicalEvaluator, project_offsets
from dag_moea.exact_cpsat import verify_theorem2_m2_example
from dag_moea.instances import build_route_weights_qc, build_two_tier_tariff, generate_exact_instance, generate_synthetic_instance
from dag_moea.operators import build_event_guided_solution, op0_sbx, op1_segment_exchange, op2_guided_insertion, op3_local_bundle, s6_final_relocation
from dag_moea.scalarization import SignedTchebycheff, das_dennis_directions
from dag_moea.selector import DuelingNeuralSelector, create_selector
from dag_moea.solver import DAGMOEA, DAGMOEAConfig


ETA = 0.92
DT = 5.0 / 60.0
SCALE = ETA * DT


class TestAllocatorAndCore(unittest.TestCase):
    # --- Tests 1-14: Algorithm 3 allocator & Proposition 2 (work-conserving) ---
    def test_01_empty_claims(self):
        d, xi = allocate_slot_energy([], 150.0, ETA, DT)
        self.assertEqual(d, {})
        self.assertEqual(xi, {})

    def test_02_zero_site_cap(self):
        c = [SlotClaim(1, 10, 20.0, 20.0, 60.0)]
        d, xi = allocate_slot_energy(c, 0.0, ETA, DT)
        self.assertEqual(d[1], 0.0)
        self.assertAlmostEqual(xi[1], 20.0)

    def test_03_zero_power_claim(self):
        c = [SlotClaim(1, 10, 20.0, 20.0, 0.0)]
        d, xi = allocate_slot_energy(c, 150.0, ETA, DT)
        self.assertEqual(d[1], 0.0)
        self.assertAlmostEqual(xi[1], 20.0)

    def test_04_single_claim_power_capped(self):
        c = [SlotClaim(1, 10, 20.0, 20.0, 60.0)]
        d, xi = allocate_slot_energy(c, 150.0, ETA, DT)
        self.assertAlmostEqual(d[1], 60.0 * SCALE, places=9)
        self.assertAlmostEqual(xi[1], 20.0 - 60.0 * SCALE, places=9)

    def test_05_single_claim_demand_capped(self):
        c = [SlotClaim(1, 10, 20.0, 1.5, 120.0)]
        d, xi = allocate_slot_energy(c, 150.0, ETA, DT)
        self.assertAlmostEqual(d[1], 1.5, places=9)
        self.assertAlmostEqual(xi[1], 0.0, places=9)

    def test_06_two_claims_under_cap_no_congestion(self):
        c = [SlotClaim(1, 10, 20.0, 10.0, 60.0), SlotClaim(2, 12, 20.0, 10.0, 60.0)]
        d, _ = allocate_slot_energy(c, 150.0, ETA, DT)
        self.assertAlmostEqual(d[1], 60.0 * SCALE, places=9)
        self.assertAlmostEqual(d[2], 60.0 * SCALE, places=9)

    def test_07_residual_redistribution_recovers_truncated_capacity(self):
        # Claim 1 has tiny remaining demand (0.5 kWh) and offers 120 kW; Claim 2 wants 10 kWh and offers 120 kW
        # Under P^cap = 150 kW, Pass 1 scales both by 150/240 = 0.625, leaving large unused residual from Claim 1
        c = [SlotClaim(1, 10, 20.0, 0.5, 120.0), SlotClaim(2, 12, 20.0, 10.0, 120.0)]
        d_leg, _ = allocate_slot_energy(c, 150.0, ETA, DT, mode=AllocatorMode.PROP_SHARE_LEGACY)
        d_wf, _ = allocate_slot_energy(c, 150.0, ETA, DT, mode=AllocatorMode.TWO_PASS_WF)
        self.assertGreater(d_wf[2], d_leg[2] + 1.0)
        # Claim 2 reaches its full 120 kW per-slot cap
        self.assertAlmostEqual(d_wf[2], 120.0 * SCALE, places=9)

    def test_08_site_cap_never_exceeded(self):
        claims = [SlotClaim(k, 10 + k, 30.0, 25.0, 90.0) for k in range(5)]
        d, _ = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.TWO_PASS_WF)
        used_kw = sum(d.values()) / SCALE
        self.assertLessEqual(used_kw, 150.0 + 1e-9)

    def test_09_individual_power_cap_never_exceeded(self):
        claims = [SlotClaim(1, 10, 30.0, 0.2, 120.0), SlotClaim(2, 11, 30.0, 20.0, 45.0)]
        d, _ = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.TWO_PASS_WF)
        self.assertLessEqual(d[2], 45.0 * SCALE + 1e-9)

    def test_10_proposition2_work_conserving_property(self):
        rng = np.random.default_rng(77)
        for _ in range(50):
            n = int(rng.integers(1, 10))
            claims = [
                SlotClaim(k, int(rng.integers(5, 50)), 40.0, float(rng.uniform(0.1, 25.0)), float(rng.choice([0, 30, 60, 90, 120])))
                for k in range(n)
            ]
            d, xi = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.TWO_PASS_WF)
            c_res = 150.0 - sum(d.values()) / SCALE
            if c_res > EPS_CAP_KW:
                for c in claims:
                    if xi[c.k] > EPS_CAP_KW and c.power_kW > 0.0:
                        self.assertAlmostEqual(d[c.k], c.power_kW * SCALE, places=7)

    def test_11_priority_key_deadline_first(self):
        self.assertLess(priority_key(5, 10, 20.0), priority_key(1, 12, 50.0))

    def test_12_priority_key_demand_tiebreak(self):
        self.assertLess(priority_key(5, 10, 40.0), priority_key(1, 10, 20.0))

    def test_13_priority_key_id_tiebreak(self):
        self.assertLess(priority_key(2, 10, 20.0), priority_key(7, 10, 20.0))

    def test_14_priority_order_governs_residual(self):
        # Claim 1 truncated; Claims 2 (earlier deadline) and 3 (later) compete for scarce residual
        claims = [
            SlotClaim(1, 20, 20.0, 0.1, 120.0),
            SlotClaim(2, 10, 20.0, 20.0, 120.0),
            SlotClaim(3, 30, 20.0, 20.0, 120.0),
        ]
        d, _ = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.TWO_PASS_WF)
        self.assertGreater(d[2], d[3])

    # --- Tests 15-22: Alternative allocators, fairness, demand clamping, multi-slot ---
    def test_15_greedy_priority_mode(self):
        claims = [SlotClaim(1, 10, 20.0, 15.0, 120.0), SlotClaim(2, 15, 20.0, 15.0, 120.0)]
        d, _ = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.GREEDY_PRIORITY)
        self.assertAlmostEqual(d[1], 120.0 * SCALE, places=9)
        self.assertAlmostEqual(d[2], 30.0 * SCALE, places=9)

    def test_16_prop_residual_single_mode(self):
        claims = [SlotClaim(1, 10, 20.0, 0.5, 120.0), SlotClaim(2, 12, 20.0, 10.0, 120.0)]
        d, _ = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.PROP_RESIDUAL_SINGLE)
        self.assertAlmostEqual(d[2], 120.0 * SCALE, places=9)

    def test_17_max_min_fair_mode(self):
        claims = [SlotClaim(1, 10, 10.0, 10.0, 120.0), SlotClaim(2, 12, 20.0, 20.0, 120.0)]
        d, _ = allocate_slot_energy(claims, 150.0, ETA, DT, mode=AllocatorMode.MAX_MIN_FAIR)
        self.assertAlmostEqual(d[1] / 10.0, d[2] / 20.0, places=6)

    def test_18_demand_first_priority_mode(self):
        k1 = priority_key(1, 5, 10.0, PriorityMode.DEMAND_FIRST)
        k2 = priority_key(2, 20, 50.0, PriorityMode.DEMAND_FIRST)
        self.assertLess(k2, k1)

    def test_19_index_first_priority_mode(self):
        k1 = priority_key(1, 50, 5.0, PriorityMode.INDEX_FIRST)
        k2 = priority_key(2, 5, 50.0, PriorityMode.INDEX_FIRST)
        self.assertLess(k1, k2)

    def test_20_xi_clamped_to_zeta(self):
        c = [SlotClaim(1, 10, 5.0, 99.0, 120.0)]
        d, xi = allocate_slot_energy(c, 150.0, ETA, DT)
        self.assertLessEqual(d[1], 5.0 + 1e-9)
        self.assertLessEqual(xi[1], 5.0 + 1e-9)

    def test_21_negative_xi_clamped_to_zero(self):
        c = [SlotClaim(1, 10, 10.0, -3.0, 120.0)]
        d, xi = allocate_slot_energy(c, 150.0, ETA, DT)
        self.assertEqual(d[1], 0.0)
        self.assertEqual(xi[1], 0.0)

    def test_22_jain_fairness_bounds(self):
        self.assertAlmostEqual(jain_fairness_index([0.8, 0.8, 0.8]), 1.0)
        self.assertLess(jain_fairness_index([1.0, 0.0, 0.0]), 0.4)

    # --- Tests 23-30: Signed Tchebycheff (Proposition 1) & counterexample ---
    def test_23_absolute_deviation_counterexample_rejects_improving_child(self):
        W = np.array([[0.5, 0.5]])
        sc_abs = SignedTchebycheff(W, theta_bd=0.5, rho_te=0.0, signed=False)
        z = np.array([0.0, 0.0])
        s = np.array([1.0, 1.0])
        g_parent = sc_abs.evaluate(np.array([0.02, 0.00]), 0, z, s)
        g_child = sc_abs.evaluate(np.array([-0.05, 0.00]), 0, z, s)
        self.assertGreater(g_child, g_parent)  # Absolute deviation falsely rejects

    def test_24_signed_deviation_accepts_improving_child(self):
        W = np.array([[0.5, 0.5]])
        sc_sgn = SignedTchebycheff(W, theta_bd=0.5, rho_te=0.0, signed=True)
        z = np.array([0.0, 0.0])
        s = np.array([1.0, 1.0])
        g_parent = sc_sgn.evaluate(np.array([0.02, 0.00]), 0, z, s)
        g_child = sc_sgn.evaluate(np.array([-0.05, 0.00]), 0, z, s)
        self.assertLessEqual(g_child, g_parent)

    def test_25_proposition1_dominance_monotonicity_all_subproblems(self):
        W = das_dennis_directions(12, 3, 80)
        sc = SignedTchebycheff(W, theta_bd=0.50, signed=True)
        z = np.array([-50.0, 100.0, 150000.0])
        s = np.array([100.0, 500.0, 20000.0])
        f_dom = np.array([-80.0, 80.0, 148000.0])  # beats z on every coordinate!
        f_par = np.array([-30.0, 120.0, 152000.0])
        for j in range(W.shape[0]):
            self.assertLessEqual(sc.evaluate(f_dom, j, z, s), sc.evaluate(f_par, j, z, s))

    def test_26_das_dennis_80_directions_28_boundary(self):
        W = das_dennis_directions(12, 3, 80)
        self.assertEqual(W.shape, (80, 3))
        self.assertEqual(int(np.sum(W[:, 0] >= 0.50 - 1e-12)), 28)

    def test_27_two_tier_tariff_intervals(self):
        pi_b, pi_f = build_two_tier_tariff(204, 5)
        self.assertAlmostEqual(pi_b[0], 0.65)    # 06:00 shoulder
        self.assertAlmostEqual(pi_b[12], 1.15)   # 07:00 peak
        self.assertAlmostEqual(pi_b[60], 0.35)   # 11:00 valley
        self.assertAlmostEqual(pi_f[60], 0.55)   # floating valley
        self.assertAlmostEqual(pi_b[132], 1.15)  # 17:00 peak
        self.assertAlmostEqual(pi_b[168], 0.65)  # 20:00 shoulder

    def test_28_route_weights_sum_8400(self):
        q, P = build_route_weights_qc("W1")
        self.assertEqual(q.size, 240)
        self.assertAlmostEqual(P, 8400.0, places=6)

    def test_29_all_eight_qc_schemes_valid(self):
        for s in ["W0", "W1", "W2", "W3", "W4", "W5", "W6", "W7"]:
            q, P = build_route_weights_qc(s)
            self.assertTrue(np.all(q > 0.0))
            self.assertGreater(P, 0.0)

    def test_30_theorem2_m2_verification(self):
        res = verify_theorem2_m2_example()
        self.assertTrue(res["feasible_ok"])
        self.assertTrue(res["infeasible_has_shortfall"])

    # --- Tests 31-37: Evaluator determinism, feasibility, & caps ---
    def test_31_evaluator_byte_deterministic(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=10, n_H=3, n_R=4, n_S=24, T=72, n_anchored=60)
        rng = np.random.default_rng(1)
        x = build_event_guided_solution(inst, rng)
        r1 = ChronologicalEvaluator(inst).evaluate(x)
        r2 = ChronologicalEvaluator(inst).evaluate(x)
        self.assertTrue(np.array_equal(r1.f_vec, r2.f_vec))
        self.assertEqual(r1.delivered_anchored_kWh, r2.delivered_anchored_kWh)

    def test_32_zero_v2v_baseline_cost_ratio_is_one(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=10, n_H=3, n_R=4, n_S=24, T=72, n_anchored=60)
        ev = ChronologicalEvaluator(inst)
        x0 = np.concatenate([np.zeros(inst.n_I), np.full(inst.K, -1), np.zeros(inst.K)]).astype(np.int32)
        res = ev.evaluate(x0)
        self.assertTrue(res.feasible)
        self.assertAlmostEqual(res.cost_ratio, 1.0, places=9)
        self.assertAlmostEqual(res.waiting_change_s, 0.0, places=9)

    def test_33_floating_genes_reset_by_decoder(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=8, n_H=2, n_R=4, n_S=20, T=60, n_anchored=40)
        ev = ChronologicalEvaluator(inst)
        x = np.ones(inst.n_I + 2 * inst.K, dtype=np.int32)
        _, a, p = ev.decode_vector(x)
        self.assertTrue(np.all(a[~inst.is_anchored] == -1))
        self.assertTrue(np.all(p[~inst.is_anchored] == 0))

    def test_34_project_offsets_domain_bounds(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=8, n_H=2, n_R=4, n_S=20, T=60, n_anchored=40)
        tau = np.array([10, -10, 5, -5, 0, 1, -2, 3])
        proj = project_offsets(tau, inst)
        self.assertTrue(np.all(proj >= -inst.tau_max))
        self.assertTrue(np.all(proj <= inst.tau_max))

    def test_35_delivered_plus_unserved_equals_S(self):
        inst = generate_synthetic_instance(seed=20260927, n_I=10, n_H=3, n_R=4, n_S=24, T=72, n_anchored=60)
        ev = ChronologicalEvaluator(inst)
        x = build_event_guided_solution(inst, np.random.default_rng(5))
        res = ev.evaluate(x)
        self.assertAlmostEqual(res.delivered_anchored_kWh + res.unserved_serviceable_kWh, res.serviceable_demand_S_kWh, places=6)

    def test_36_exact_instance_generator(self):
        inst = generate_exact_instance(K=12)
        self.assertEqual(inst.K, 12)
        self.assertEqual(inst.n_I, 4)
        self.assertEqual(inst.T, 36)

    def test_37_operators_preserve_vector_dimension(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=8, n_H=2, n_R=4, n_S=20, T=60, n_anchored=40)
        rng = np.random.default_rng(9)
        x1 = build_event_guided_solution(inst, rng)
        x2 = build_event_guided_solution(inst, rng)
        for cand in [
            op0_sbx(x1, x2, inst, rng),
            op1_segment_exchange(x1, x2, inst, rng),
            op2_guided_insertion(x1, x2, inst, rng),
            op3_local_bundle(x1, inst, rng),
            s6_final_relocation(x1, inst, rng),
        ]:
            self.assertEqual(cand.shape, x1.shape)

    # --- Tests 38-42: Selectors, path gate, and end-to-end DAG-MOEA ---
    def test_38_dueling_path_gate_blocks_elite_overrides(self):
        sel = DuelingNeuralSelector(seed=10201, path_gate=True)
        s = np.zeros(6)
        sel.observe(s, 2, 0.8, path_eligible=False)
        self.assertEqual(len(sel.replay), 0)
        sel.observe(s, 2, 0.8, path_eligible=True)
        self.assertEqual(len(sel.replay), 1)

    def test_39_dueling_trains_after_C_start(self):
        sel = DuelingNeuralSelector(seed=10201, C_start=8, batch_size=4)
        s = np.array([0.2, 0.1, 0.0, 0.5, 0.3, 0.1])
        for step in range(10):
            sel.observe(s, step % 4, 0.5, path_eligible=True)
        self.assertEqual(sel.train_steps, 3)

    def test_40_all_eight_selectors_instantiate_and_act(self):
        s = np.array([0.3, 0.1, 0.2, 0.4, 0.2, 0.1])
        for name in ["uniform", "fixed_op2", "prob_matching", "exp3", "ucb1", "linear_contextual", "shallow_mlp", "dueling_neural"]:
            sel = create_selector(name, seed=10201)
            a = sel.select(s, eval_frac=0.5, late_phase=True)
            self.assertIn(a, (0, 1, 2, 3))
            sel.observe(s, a, 0.4, path_eligible=True)

    def test_41_dag_moea_exact_evaluation_budget(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=8, n_H=2, n_R=4, n_S=20, T=60, n_anchored=40)
        cfg = DAGMOEAConfig(E=60, N=12, T_n=6)
        out = DAGMOEA(inst, cfg, seed=10201).run()
        self.assertEqual(out.eval_calls, 60)
        self.assertGreater(len(out.archive), 0)

    def test_42_dag_moea_reproducible_seed(self):
        inst = generate_synthetic_instance(seed=20260926, n_I=8, n_H=2, n_R=4, n_S=20, T=60, n_anchored=40)
        cfg = DAGMOEAConfig(E=50, N=10, T_n=5)
        o1 = DAGMOEA(inst, cfg, seed=10201).run()
        o2 = DAGMOEA(inst, cfg, seed=10201).run()
        self.assertTrue(np.array_equal(o1.reporting_F, o2.reporting_F))


if __name__ == "__main__":
    unittest.main()
