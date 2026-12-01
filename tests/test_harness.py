"""Unit tests verifying all statistical, boundary, and gating invariants."""
from __future__ import annotations

import math
import unittest

from harness import (
    ApiInfraError,
    GatePolicy,
    GraderInfraError,
    PairedHarness,
    PairRecord,
    RunResult,
    SandboxInfraError,
    TimeoutInfraError,
    classify_3label,
    classify_pair,
    evaluate_gate,
    execute_with_boundary,
)
from paired_fixture import (
    CASES,
    experiment,
    experiment_core_2x2,
    experiment_mnar_stress_test,
    experiment_partial_coupling,
    experiment_targeted_reruns_and_stochastic,
    run as legacy_run,
)
from stats import (
    empirical_infra_correlation,
    exact_mcnemar_pvalue,
    paired_diff_stats,
    pass_at_k,
    pass_hat_k,
    wilson_ci,
)


class TestStats(unittest.TestCase):
    def test_wilson_ci_bounds(self):
        lo, hi = wilson_ci(0, 137)
        self.assertEqual(lo, 0.0)
        self.assertAlmostEqual(hi, 0.0273, places=3)
        lo2, hi2 = wilson_ci(47, 137)
        self.assertTrue(0.26 < lo2 < 0.28)
        self.assertTrue(0.42 < hi2 < 0.43)
        self.assertEqual(wilson_ci(0, 0), (0.0, 0.0))

    def test_exact_mcnemar_known_values(self):
        self.assertEqual(exact_mcnemar_pvalue(0, 0), 1.0)
        self.assertEqual(exact_mcnemar_pvalue(5, 5), 1.0)
        # 10 discordant, all on one side -> 2 * (0.5)^10 = 2 / 1024
        self.assertAlmostEqual(exact_mcnemar_pvalue(10, 0), 2.0 / 1024.0, places=10)
        self.assertAlmostEqual(exact_mcnemar_pvalue(0, 10), 2.0 / 1024.0, places=10)
        # Large n stability (should not overflow float)
        p_large = exact_mcnemar_pvalue(1200, 1100)
        self.assertTrue(0.0 < p_large < 0.05)

    def test_paired_diff_variance_reduction_and_clustering(self):
        # Strongly positively correlated task scores -> paired SE << unpaired SE
        left = [0.1, 0.9, 0.2, 0.8, 0.15, 0.85, 0.25, 0.75]
        right = [x + 0.05 for x in left]
        st = paired_diff_stats(left, right)
        self.assertAlmostEqual(st["mean_diff"], 0.05, places=6)
        self.assertEqual(st["se_paired"], 0.0)
        self.assertGreater(st["se_unpaired"], 0.1)
        self.assertAlmostEqual(st["variance_reduction"], 1.0, places=6)

        # Clustered SE larger than naive SE when observations within cluster are identical
        left_c = [1.0] * 10 + [1.0] * 10
        right_c = [0.0] * 10 + [1.0] * 10
        clusters = ["A"] * 10 + ["B"] * 10
        stc = paired_diff_stats(left_c, right_c, cluster_ids=clusters)
        self.assertGreater(stc["se_clustered"], stc["se_paired"])
        self.assertEqual(stc["n_clusters"], 2)

    def test_pass_k_estimators(self):
        self.assertAlmostEqual(pass_hat_k(5, 5, 3), 1.0)
        self.assertAlmostEqual(pass_hat_k(2, 5, 3), 0.0)
        # C(4, 3) / C(5, 3) = 4 / 10 = 0.4
        self.assertAlmostEqual(pass_hat_k(4, 5, 3), 0.4)
        # pass@3 with 2 successes out of 5: 1 - C(3,3)/C(5,3) = 0.9
        self.assertAlmostEqual(pass_at_k(2, 5, 3), 0.9)

    def test_empirical_infra_correlation(self):
        seq = [True, False, False, True, False, False, False, True]
        self.assertAlmostEqual(empirical_infra_correlation(seq, seq), 1.0, places=6)
        self.assertAlmostEqual(
            empirical_infra_correlation(seq, [not x for x in seq]), -1.0, places=6
        )


class TestHarness(unittest.TestCase):
    def test_full_3x3_matrix(self):
        expected = {
            ("PASS", "PASS"): "NO_REGRESSION",
            ("PASS", "ASSERT_FAIL"): "REGRESSION",
            ("PASS", "INFRA"): "UNRESOLVED",
            ("ASSERT_FAIL", "PASS"): "IMPROVEMENT",
            ("ASSERT_FAIL", "ASSERT_FAIL"): "PERSISTENT_FAIL",
            ("ASSERT_FAIL", "INFRA"): "UNRESOLVED",
            ("INFRA", "PASS"): "UNRESOLVED",
            ("INFRA", "ASSERT_FAIL"): "UNRESOLVED",
            ("INFRA", "INFRA"): "UNRESOLVED",
        }
        for (l_st, r_st), verdict in expected.items():
            self.assertEqual(
                classify_pair(RunResult(l_st), RunResult(r_st)),
                verdict,
                f"Mismatch for ({l_st}, {r_st})",
            )
        # Verify critical difference vs legacy 3-label rule on ASSERT_FAIL -> PASS
        self.assertEqual(classify_3label(RunResult("ASSERT_FAIL"), RunResult("PASS")), "UNRESOLVED")
        self.assertEqual(classify_pair(RunResult("ASSERT_FAIL"), RunResult("PASS")), "IMPROVEMENT")

    def test_boundary_exception_typing(self):
        r_to = execute_with_boundary(
            lambda c, s: (_ for _ in ()).throw(TimeoutError("deadline")),
            lambda c, out: True,
            "case",
            0,
        )
        self.assertEqual(r_to.status, "INFRA")
        self.assertEqual(r_to.infra_kind, "INFRA:TIMEOUT")

        r_sb = execute_with_boundary(
            lambda c, s: (_ for _ in ()).throw(SandboxInfraError("OOM exit 137")),
            lambda c, out: True,
            "case",
            0,
        )
        self.assertEqual(r_sb.status, "INFRA")
        self.assertEqual(r_sb.infra_kind, "INFRA:SANDBOX")

        r_api = execute_with_boundary(
            lambda c, s: (_ for _ in ()).throw(ApiInfraError("HTTP 429")),
            lambda c, out: True,
            "case",
            0,
        )
        self.assertEqual(r_api.status, "INFRA")
        self.assertEqual(r_api.infra_kind, "INFRA:API")

        # Grader crash must be typed INFRA:GRADER, never ASSERT_FAIL
        r_gr = execute_with_boundary(
            lambda c, s: "valid_output",
            lambda c, out: (_ for _ in ()).throw(ValueError("judge JSON parse error")),
            "case",
            0,
        )
        self.assertEqual(r_gr.status, "INFRA")
        self.assertEqual(r_gr.infra_kind, GraderInfraError.kind)
        self.assertEqual(r_gr.output, "valid_output")

        # Normal assertion fail
        r_af = execute_with_boundary(lambda c, s: ["a"], lambda c, out: out == ["a", ""], "case", 0)
        self.assertEqual(r_af.status, "ASSERT_FAIL")
        self.assertEqual(r_af.output, ["a"])

    def test_ab_ba_counterbalancing(self):
        orders = []
        harness = PairedHarness(
            reference_fn=lambda c, s: RunResult("PASS", output=c),
            candidate_fn=lambda c, s: RunResult("PASS", output=c),
            counterbalance=True,
        )
        recs = harness.run_suite([("c1", 1), ("c2", 2)], seeds=[0, 1, 2, 3])
        orders = [r.execution_order for r in recs]
        self.assertEqual(orders.count("AB"), 4)
        self.assertEqual(orders.count("BA"), 4)

    def test_targeted_rerun_never_reruns_assert_fail(self):
        # Case "reg" always fails assertion on attempt 1; if rerun were wrongly invoked
        # on ASSERT_FAIL it would flip to PASS. Verify it stays REGRESSION!
        calls = {"reg": 0, "flaky_infra": 0}

        def cand(case_id: str, seed: int) -> RunResult:
            calls[case_id] += 1
            if case_id == "reg":
                return RunResult("ASSERT_FAIL" if calls["reg"] == 1 else "PASS")
            # flaky_infra fails INFRA on first attempt, PASS on rerun
            return RunResult("INFRA" if calls["flaky_infra"] == 1 else "PASS")

        harness = PairedHarness(
            reference_fn=lambda c, s: RunResult("PASS"),
            candidate_fn=cand,
            counterbalance=False,
        )
        recs, meta = harness.run_with_targeted_reruns(
            [("reg", "reg"), ("flaky_infra", "flaky_infra")], seeds=[0], max_rerun_rounds=2
        )
        by_id = {r.case_id: r for r in recs}
        self.assertEqual(calls["reg"], 1, "REGRESSION pair must NEVER be rerun")
        self.assertEqual(by_id["reg"].classification, "REGRESSION")
        self.assertEqual(calls["flaky_infra"], 2, "UNRESOLVED pair must be rerun")
        self.assertEqual(by_id["flaky_infra"].classification, "NO_REGRESSION")
        self.assertEqual(meta["final_unresolved"], 0)

    def test_dual_gate_decisions(self):
        # 1. Clean high-coverage suite -> SHIP
        clean = [
            PairRecord(f"c{i}", 0, RunResult("PASS"), RunResult("PASS"), "NO_REGRESSION", "NO_REGRESSION", False)
            for i in range(40)
        ]
        self.assertEqual(evaluate_gate(clean).decision, "SHIP")

        # 2. High UNRESOLVED rate -> RERUN_UNRESOLVED
        noisy = clean[:30] + [
            PairRecord(f"u{i}", 0, RunResult("INFRA"), RunResult("INFRA"), "UNRESOLVED", "UNRESOLVED", False)
            for i in range(10)
        ]
        self.assertEqual(evaluate_gate(noisy, GatePolicy(max_unresolved_rate=0.15)).decision, "RERUN_UNRESOLVED")

        # 3. MNAR INFRA surge (0 semantic regressions!) -> BLOCK
        mnar = [
            PairRecord(f"c{i}", 0, RunResult("PASS"), RunResult("PASS"), "NO_REGRESSION", "NO_REGRESSION", False)
            for i in range(25)
        ] + [
            PairRecord(f"m{i}", 0, RunResult("PASS"), RunResult("INFRA", infra_kind="INFRA:TIMEOUT"), "UNRESOLVED", "UNRESOLVED", True)
            for i in range(15)
        ]
        rep = evaluate_gate(mnar, GatePolicy(max_infra_delta=0.05, infra_alpha=0.05))
        self.assertEqual(rep.counts["REGRESSION"], 0)
        self.assertEqual(rep.decision, "BLOCK")
        self.assertTrue(any("INFRA_REGRESSION_MNAR" in r for r in rep.reasons))


class TestVerificationSuite(unittest.TestCase):
    def test_legacy_run_backwards_compatibility(self):
        res = legacy_run(CASES[1], seed=0, stream="shared", broken=True)
        self.assertEqual(res["status"], "ASSERT_FAIL")
        self.assertEqual(res["output"], ["a"])

    def test_all_four_experiments_pass_invariants(self):
        payload = experiment()
        self.assertEqual(payload["results"]["correct/independent"]["naive_flags"], 37)
        self.assertEqual(payload["results"]["correct/matched"]["naive_flags"], 0)
        self.assertEqual(payload["results"]["broken/independent"]["REGRESSION"], 40)
        self.assertEqual(payload["results"]["broken/matched"]["REGRESSION"], 47)
        self.assertEqual(payload["mnar_informative_censoring"]["gate_decision"], "BLOCK")
        self.assertEqual(payload["mnar_informative_censoring"]["semantic_regressions_seen"], 0)
        self.assertEqual(len(payload["partial_coupling_sweep"]), 5)
        tr = payload["targeted_rerun_and_stochastic"]["targeted_rerun_recovery"]
        self.assertGreater(tr["final_recall"], 0.95)


    def test_demo_script_runs_cleanly(self):
        import io
        from contextlib import redirect_stdout
        import demo
        from web_demo import run_pr_evaluation

        buf = io.StringIO()
        with redirect_stdout(buf):
            demo.run_demo(step_mode=False, color=False, fast=True)
        out = buf.getvalue()
        self.assertIn("PR #104", out)
        self.assertIn("PR #105", out)
        self.assertIn("PR #106", out)
        self.assertIn("SHIP", out)
        self.assertIn("INFRA_REGRESSION_MNAR", out)

        # Verify all 3 live web console PR backend endpoints
        p104_0 = run_pr_evaluation("104", mode="matched", rerun_rounds=0)
        p104_3 = run_pr_evaluation("104", mode="matched", rerun_rounds=3)
        p105 = run_pr_evaluation("105", mode="matched", rerun_rounds=0)
        p106 = run_pr_evaluation("106", mode="matched", rerun_rounds=0)

        self.assertEqual(p104_0["gate"]["decision"], "RERUN_UNRESOLVED")
        self.assertEqual(p104_3["gate"]["decision"], "SHIP")
        self.assertEqual(p105["gate"]["decision"], "BLOCK")
        self.assertEqual(p105["gate"]["counts"]["REGRESSION"], 47)
        self.assertEqual(p106["gate"]["decision"], "BLOCK")
        self.assertEqual(p106["gate"]["counts"]["REGRESSION"], 0)
        self.assertGreater(p106["gate"]["infra_delta"], 0.20)


if __name__ == "__main__":
    unittest.main()
