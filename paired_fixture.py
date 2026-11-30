"""Synthetic protocol verification suite for the paired regression harness.

Run:
    python3 paired_fixture.py --out results.json

Only Python's standard library is used. All faults are deterministically injected
via SHA-256 so every number, confidence interval, and p-value reproduces exactly.
This is a controlled protocol check, not a benchmark of live LLM agents.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
from collections import defaultdict
from typing import Any

from harness import (
    GatePolicy,
    PairedHarness,
    RunResult,
    TimeoutInfraError,
    classify_3label,
    classify_pair,
    evaluate_gate,
    execute_with_boundary,
)
from stats import pass_at_k, pass_hat_k

CASES = [
    ("ordinary", "a,b", ["a", "b"]),
    ("trailing", "a,", ["a", ""]),
    ("quoted", '"a,b",c', ["a,b", "c"]),
    ("escaped", '"a""b",c', ['a"b', "c"]),
    ("multiline", '"a\nb",c', ["a\nb", "c"]),
    ("empty", ',"",', ["", "", ""]),
]

# Keep legacy 3-label helper exported under its original name for compatibility.
classify = classify_3label


def _hash_u01(key: str) -> float:
    """Deterministic uniform [0, 1) draw from SHA-256."""
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:4], "big") / float(1 << 32)


def _legacy_infra(stream: str, seed: int, name: str) -> bool:
    """Exact original 25% fault hash (preserves verbatim Experiment 1 numbers)."""
    key = f"{stream}:{seed}:{name}".encode()
    return hashlib.sha256(key).digest()[0] % 4 == 0


def run(case: tuple[str, str, list[str]], seed: int, stream: str, broken: bool = False) -> dict[str, Any]:
    """Original run() signature preserved for exact backwards compatibility."""
    name, text, expected = case
    if _legacy_infra(stream, seed, name):
        return {"status": "INFRA", "output": None}
    actual = next(csv.reader(io.StringIO(text, newline="")))
    if broken:
        while actual and actual[-1] == "":
            actual.pop()
    return {"status": "PASS" if actual == expected else "ASSERT_FAIL", "output": actual}


def _csv_runner(
    case: tuple[str, str, list[str]],
    seed: int,
    stream: str,
    broken: bool = False,
    extra_timeout_prob: float = 0.0,
) -> RunResult:
    name, text, expected = case

    def _subject(c: tuple[str, str, list[str]], s: int) -> list[str]:
        if _legacy_infra(stream, s, name):
            raise TimeoutInfraError("Injected transient environment fault")
        if extra_timeout_prob > 0.0 and _hash_u01(f"mnar:{s}:{name}") < extra_timeout_prob:
            raise TimeoutInfraError("Candidate-induced timeout (MNAR fault)")
        actual = next(csv.reader(io.StringIO(text, newline="")))
        if broken:
            while actual and actual[-1] == "":
                actual.pop()
        return actual

    def _grader(c: tuple[str, str, list[str]], output: list[str]) -> bool:
        return output == expected

    return execute_with_boundary(_subject, _grader, case, seed)


# ---------------------------------------------------------------------------
# Experiment 1: Core 2x2 Benchmark (exact original counts + SOTA stats)
# ---------------------------------------------------------------------------

def experiment_core_2x2() -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Reproduce the original 4-condition CSV benchmark with Wilson CIs, McNemar & Dual-Gate."""
    summary: dict[str, Any] = {}
    records_out: list[dict[str, Any]] = []
    policy = GatePolicy(strict_zero_regressions=False, max_unresolved_rate=0.15)
    case_items = [(c[0], c) for c in CASES]
    seeds = list(range(32))

    for candidate in ("correct", "broken"):
        for mode in ("independent", "matched"):
            ls = "shared" if mode == "matched" else "reference"
            rs = "shared" if mode == "matched" else "candidate"
            is_broken = candidate == "broken"

            harness = PairedHarness(
                reference_fn=lambda c, s, st=ls: _csv_runner(c, s, st, broken=False),
                candidate_fn=lambda c, s, st=rs, br=is_broken: _csv_runner(c, s, st, broken=br),
                counterbalance=True,
            )
            recs = harness.run_suite(case_items, seeds)
            gate = evaluate_gate(recs, policy)

            # Per-case localization breakdown
            per_case: dict[str, dict[str, int]] = {}
            by_case = defaultdict(list)
            for r in recs:
                by_case[r.case_id].append(r)
            for cname, _, _ in CASES:
                crecs = by_case[cname]
                per_case[cname] = {
                    "naive_flags": sum(1 for r in crecs if r.naive_flag),
                    "REGRESSION": sum(1 for r in crecs if r.classification == "REGRESSION"),
                    "NO_REGRESSION": sum(1 for r in crecs if r.classification == "NO_REGRESSION"),
                    "UNRESOLVED": sum(1 for r in crecs if r.classification == "UNRESOLVED"),
                }

            cond_key = f"{candidate}/{mode}"
            summary[cond_key] = {
                # Legacy top-level keys preserved verbatim
                "REGRESSION": gate.counts["REGRESSION"],
                "NO_REGRESSION": gate.counts["NO_REGRESSION"],
                "UNRESOLVED": gate.counts["UNRESOLVED"],
                "naive_flags": gate.naive_flags,
                "pairs": gate.pairs,
                "invocations": gate.pairs * 2,
                # SOTA statistical & gate metadata
                "gate_decision": gate.decision,
                "gate_reasons": gate.reasons,
                "resolved_pairs": gate.resolved_pairs,
                "unresolved_rate": round(gate.unresolved_rate, 4),
                "unresolved_ci_95": [round(x, 4) for x in gate.unresolved_ci],
                "regression_rate_resolved": round(gate.regression_rate_resolved, 4),
                "regression_ci_95": [round(x, 4) for x in gate.regression_ci_resolved],
                "semantic_mcnemar_p": float(f"{gate.semantic_mcnemar_p:.4e}"),
                "infra_delta": round(gate.infra_delta, 4),
                "infra_mcnemar_p": float(f"{gate.infra_mcnemar_p:.4e}"),
                "empirical_rho": round(gate.empirical_rho, 4),
                "per_case": per_case,
            }

            for r in recs:
                records_out.append({"candidate": candidate, "mode": mode, **r.to_dict()})

    # Exact backwards-compatibility invariants matching the original repo
    assert summary["correct/independent"]["naive_flags"] == 37
    assert summary["correct/independent"]["REGRESSION"] == 0
    assert summary["correct/independent"]["UNRESOLVED"] == 91
    assert summary["correct/matched"]["naive_flags"] == 0
    assert summary["correct/matched"]["REGRESSION"] == 0
    assert summary["correct/matched"]["UNRESOLVED"] == 55
    assert summary["broken/independent"]["naive_flags"] == 77
    assert summary["broken/independent"]["REGRESSION"] == 40
    assert summary["broken/matched"]["naive_flags"] == 47
    assert summary["broken/matched"]["REGRESSION"] == 47
    assert summary["broken/matched"]["UNRESOLVED"] == 55
    assert summary["broken/matched"]["gate_decision"] == "BLOCK"
    assert summary["correct/matched"]["gate_decision"] == "RERUN_UNRESOLVED"

    return summary, records_out


# ---------------------------------------------------------------------------
# Experiment 2: Partial Coupling Sweep (rho in [0, 1])
# ---------------------------------------------------------------------------

def experiment_partial_coupling(p: float = 0.25, n_seeds: int = 160) -> list[dict[str, Any]]:
    """Verify closed-form partial-coupling identities across rho in {0, 0.25, 0.5, 0.75, 1.0}."""
    case_items = [(c[0], c) for c in CASES]
    seeds = list(range(n_seeds))
    rows: list[dict[str, Any]] = []

    for rho_target in (0.0, 0.25, 0.5, 0.75, 1.0):
        def _coupled_run(
            c: tuple[str, str, list[str]], s: int, side: str, broken: bool, rho_t: float = rho_target
        ) -> RunResult:
            name, text, expected = c
            # Mixture coupling: with prob rho_target both sides share one Bernoulli(p) draw;
            # with prob (1 - rho_target) each side draws independently -> exact Corr(I_L, I_R) = rho_target.
            use_shared = _hash_u01(f"couple:{rho_t}:{s}:{name}") < rho_t
            stream = "shared" if use_shared else side
            fault = _hash_u01(f"fault:{stream}:{rho_t}:{s}:{name}") < p
            if fault:
                return RunResult(status="INFRA", output=None, infra_kind="INFRA:TIMEOUT")
            actual = next(csv.reader(io.StringIO(text, newline="")))
            if broken:
                while actual and actual[-1] == "":
                    actual.pop()
            return RunResult(status="PASS" if actual == expected else "ASSERT_FAIL", output=actual)

        # Clean candidate: measures naive false-alarm decay
        clean_recs = PairedHarness(
            reference_fn=lambda c, s: _coupled_run(c, s, "ref", broken=False),
            candidate_fn=lambda c, s: _coupled_run(c, s, "cand", broken=False),
        ).run_suite(case_items, seeds)
        clean_gate = evaluate_gate(clean_recs)

        # Broken candidate: measures recall & unresolved loss
        broken_recs = PairedHarness(
            reference_fn=lambda c, s: _coupled_run(c, s, "ref", broken=False),
            candidate_fn=lambda c, s: _coupled_run(c, s, "cand", broken=True),
        ).run_suite(case_items, seeds)
        broken_gate = evaluate_gate(broken_recs)

        true_broken = n_seeds * 2  # trailing + empty
        recall = broken_gate.counts["REGRESSION"] / true_broken

        # Closed-form theoretical values
        theo_unres = p * (2.0 - p - rho_target * (1.0 - p))
        theo_naive_fp = p * (1.0 - p) * (1.0 - rho_target)
        theo_recall = 1.0 - theo_unres

        rows.append(
            {
                "rho_target": rho_target,
                "empirical_rho": round(clean_gate.empirical_rho, 4),
                "pairs": clean_gate.pairs,
                "empirical_unresolved_rate": round(clean_gate.unresolved_rate, 4),
                "theoretical_unresolved_rate": round(theo_unres, 4),
                "empirical_naive_fp_clean": round(clean_gate.naive_flags / clean_gate.pairs, 4),
                "theoretical_naive_fp_clean": round(theo_naive_fp, 4),
                "empirical_recall_broken": round(recall, 4),
                "theoretical_recall_broken": round(theo_recall, 4),
            }
        )

    assert rows[-1]["empirical_naive_fp_clean"] == 0.0
    assert rows[-1]["empirical_unresolved_rate"] < rows[0]["empirical_unresolved_rate"]
    return rows


# ---------------------------------------------------------------------------
# Experiment 3: Informative Censoring (MNAR) Stress Test
# ---------------------------------------------------------------------------

def experiment_mnar_stress_test() -> dict[str, Any]:
    """Candidate passes assertions when it finishes, but causes +30pp extra timeouts.

    Proves that 3-label semantic classification alone reports 0 REGRESSIONS, while
    Gate 2 (Delta P(INFRA) McNemar) immediately catches and BLOCKS the regression.
    """
    case_items = [(c[0], c) for c in CASES]
    seeds = list(range(32))
    harness = PairedHarness(
        reference_fn=lambda c, s: _csv_runner(c, s, "shared", broken=False, extra_timeout_prob=0.0),
        candidate_fn=lambda c, s: _csv_runner(c, s, "shared", broken=False, extra_timeout_prob=0.40),
    )
    recs = harness.run_suite(case_items, seeds)
    gate = evaluate_gate(recs, GatePolicy(max_infra_delta=0.05, infra_alpha=0.05))

    assert gate.counts["REGRESSION"] == 0, "Semantic classifier sees 0 regressions when candidate times out"
    assert gate.decision == "BLOCK", "Gate 2 must BLOCK on candidate-induced MNAR INFRA surge"
    assert any("INFRA_REGRESSION_MNAR" in reason for reason in gate.reasons)

    return {
        "scenario": "Clean parser + 40% candidate-only timeout bug (MNAR informative censoring)",
        "semantic_regressions_seen": gate.counts["REGRESSION"],
        "gate_decision": gate.decision,
        "gate_reasons": gate.reasons,
        "ref_infra_rate": round(gate.ref_infra_rate, 4),
        "cand_infra_rate": round(gate.cand_infra_rate, 4),
        "infra_delta": round(gate.infra_delta, 4),
        "infra_mcnemar_p": float(f"{gate.infra_mcnemar_p:.4e}"),
    }


# ---------------------------------------------------------------------------
# Experiment 4: Targeted UNRESOLVED Reruns + pass^k vs "Retry Until Green"
# ---------------------------------------------------------------------------

def experiment_targeted_reruns_and_stochastic() -> dict[str, Any]:
    """Part A: UNRESOLVED-only reruns recover recall cheaply.
    Part B: Stochastic flaky regression exposes why 'retry until green' hides bugs.
    """
    # Part A: Targeted rerun on broken/matched
    case_items = [(c[0], c) for c in CASES]
    seeds = list(range(32))
    harness = PairedHarness(
        reference_fn=lambda c, s: _csv_runner(c, s, "shared", broken=False),
        candidate_fn=lambda c, s: _csv_runner(c, s, "shared", broken=True),
    )
    final_recs, rerun_meta = harness.run_with_targeted_reruns(case_items, seeds, max_rerun_rounds=3)
    final_gate = evaluate_gate(final_recs)
    final_recall = final_gate.counts["REGRESSION"] / 64.0

    assert final_gate.counts["REGRESSION"] > 47, "Targeted reruns must recover missed broken pairs"
    assert final_gate.unresolved_pairs < 55
    assert rerun_meta["compute_saved_vs_full_rerun"] > 0.5

    # Part B: Stochastic flaky regression (q = 0.30 fail prob across 40 tasks x 5 trials)
    n_tasks, n_trials, fail_q, k = 40, 5, 0.30, 3
    ref_pass_hat_k, cand_pass_hat_k, cand_pass_at_k = [], [], []
    retry_until_green_passes = 0

    for t in range(n_tasks):
        ref_succ = n_trials  # Healthy baseline passes 100%
        cand_outcomes = [_hash_u01(f"stoch:task={t}:trial={j}") >= fail_q for j in range(n_trials)]
        cand_succ = sum(cand_outcomes)
        ref_pass_hat_k.append(pass_hat_k(ref_succ, n_trials, k))
        cand_pass_hat_k.append(pass_hat_k(cand_succ, n_trials, k))
        cand_pass_at_k.append(pass_at_k(cand_succ, n_trials, k))
        # "Retry until green" with m=k attempts: passes if ANY of first k trials passes
        if any(cand_outcomes[:k]):
            retry_until_green_passes += 1

    mean_ref_pass_hat = sum(ref_pass_hat_k) / n_tasks
    mean_cand_pass_hat = sum(cand_pass_hat_k) / n_tasks
    mean_cand_pass_at = sum(cand_pass_at_k) / n_tasks
    retry_green_rate = retry_until_green_passes / n_tasks

    assert retry_green_rate > 0.90, "Retry-until-green hides >90% of q=0.30 regressions at m=3"
    assert mean_cand_pass_hat < 0.50, "Honest pass^3 exposes severe reliability degradation"

    return {
        "targeted_rerun_recovery": {
            "initial_recall": round(47 / 64.0, 4),
            "final_recall": round(final_recall, 4),
            "initial_regressions": 47,
            "final_regressions": final_gate.counts["REGRESSION"],
            **rerun_meta,
        },
        "stochastic_retry_trap": {
            "tasks": n_tasks,
            "trials_per_task": n_trials,
            "true_per_trial_fail_prob": fail_q,
            "k": k,
            "theoretical_retry_until_green_pass_rate": round(1.0 - fail_q**k, 4),
            "empirical_retry_until_green_pass_rate": round(retry_green_rate, 4),
            "empirical_pass_at_k": round(mean_cand_pass_at, 4),
            "reference_pass_hat_k": round(mean_ref_pass_hat, 4),
            "candidate_pass_hat_k": round(mean_cand_pass_hat, 4),
            "theoretical_candidate_pass_hat_k": round((1.0 - fail_q) ** k, 4),
        },
    }


def experiment() -> dict[str, Any]:
    """Run all four reproducible verification experiments."""
    for case in CASES:
        assert next(csv.reader(io.StringIO(case[1], newline=""))) == case[2]

    core_summary, core_records = experiment_core_2x2()
    partial_coupling = experiment_partial_coupling()
    mnar = experiment_mnar_stress_test()
    reruns_and_stoch = experiment_targeted_reruns_and_stochastic()

    return {
        "scope": "Synthetic protocol verification suite (stdlib Python only; deterministic SHA-256 faults; no live agent runs)",
        "results": core_summary,
        "partial_coupling_sweep": partial_coupling,
        "mnar_informative_censoring": mnar,
        "targeted_rerun_and_stochastic": reruns_and_stoch,
        "records": core_records,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run paired regression harness verification suite.")
    parser.add_argument("--out", default="results.json", help="Output JSON path (default: results.json)")
    parser.add_argument("--compact", action="store_true", help="Write compact JSON without indentation")
    args = parser.parse_args()

    payload = experiment()
    with open(args.out, "w") as f:
        if args.compact:
            json.dump(payload, f, separators=(",", ":"))
        else:
            json.dump(payload, f, indent=2)

    print("=== EXPERIMENT 1: CORE 2x2 BENCHMARK (n=192 pairs/condition) ===")
    for k, v in payload["results"].items():
        print(
            f"  {k:20s} | naive={v['naive_flags']:2d} | REG={v['REGRESSION']:2d} "
            f"| UNRES={v['UNRESOLVED']:2d} ({v['unresolved_rate']:.1%}) "
            f"| rho={v['empirical_rho']:+.3f} | McNemar p={v['semantic_mcnemar_p']:.2e} "
            f"| gate={v['gate_decision']}"
        )

    print("\n=== EXPERIMENT 2: PARTIAL COUPLING SWEEP (p=0.25, n=960 pairs/level) ===")
    for row in payload["partial_coupling_sweep"]:
        print(
            f"  rho_target={row['rho_target']:.2f} (emp {row['empirical_rho']:+.2f}) "
            f"| UNRES={row['empirical_unresolved_rate']:.1%} (theo {row['theoretical_unresolved_rate']:.1%}) "
            f"| NaiveFP={row['empirical_naive_fp_clean']:.1%} (theo {row['theoretical_naive_fp_clean']:.1%}) "
            f"| Recall={row['empirical_recall_broken']:.1%} (theo {row['theoretical_recall_broken']:.1%})"
        )

    m = payload["mnar_informative_censoring"]
    print("\n=== EXPERIMENT 3: MNAR INFORMATIVE CENSORING STRESS TEST ===")
    print(
        f"  Semantic REG={m['semantic_regressions_seen']} | "
        f"Ref INFRA={m['ref_infra_rate']:.1%} vs Cand INFRA={m['cand_infra_rate']:.1%} "
        f"(Delta={m['infra_delta']:+.1%}, McNemar p={m['infra_mcnemar_p']:.2e}) "
        f"| gate={m['gate_decision']}"
    )

    tr = payload["targeted_rerun_and_stochastic"]["targeted_rerun_recovery"]
    st = payload["targeted_rerun_and_stochastic"]["stochastic_retry_trap"]
    print("\n=== EXPERIMENT 4A: TARGETED UNRESOLVED-ONLY RERUNS (3 rounds) ===")
    print(
        f"  Recall: {tr['initial_recall']:.1%} ({tr['initial_regressions']}/64) -> "
        f"{tr['final_recall']:.1%} ({tr['final_regressions']}/64) | "
        f"UNRES: {tr['initial_unresolved']} -> {tr['final_unresolved']} | "
        f"Compute saved vs full rerun: {tr['compute_saved_vs_full_rerun']:.1%}"
    )
    print("\n=== EXPERIMENT 4B: STOCHASTIC FLAKY REGRESSION (q=0.30, k=3) ===")
    print(
        f"  Retry-until-green pass rate: {st['empirical_retry_until_green_pass_rate']:.1%} "
        f"(theo {st['theoretical_retry_until_green_pass_rate']:.1%}) vs "
        f"Honest pass^3: ref={st['reference_pass_hat_k']:.1%} -> cand={st['candidate_pass_hat_k']:.1%} "
        f"(theo {st['theoretical_candidate_pass_hat_k']:.1%})"
    )
