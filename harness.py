"""Reusable SOTA paired regression harness (Python standard library only).

Core invariants:
1. Infrastructure failures are typed at the execution boundary BEFORE scoring
   and are never mislabeled as semantic regressions.
2. Full 3x3 paired state classification distinguishes REGRESSION, NO_REGRESSION,
   IMPROVEMENT, PERSISTENT_FAIL, and UNRESOLVED (unlike naive 3-label rules that
   collapse reference assertion failures into UNRESOLVED).
3. Dual-Gate CI policy monitors both semantic regressions (Gate 1) and
   informative censoring / candidate-induced INFRA (Gate 2: Delta P(INFRA)),
   plus an unresolved-coverage floor (Gate 3).
4. Targeted rerun loops strictly re-execute ONLY UNRESOLVED pairs — refusing to
   rerun ASSERT_FAIL / REGRESSION ("retry until green" is forbidden).
"""
from __future__ import annotations

import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from typing import Any, Callable, Sequence

from stats import (
    empirical_infra_correlation,
    exact_mcnemar_pvalue,
    paired_diff_stats,
    wilson_ci,
)


# ---------------------------------------------------------------------------
# Boundary-level INFRA exception hierarchy
# ---------------------------------------------------------------------------

class InfraError(RuntimeError):
    """Base error for environment/infrastructure failures caught before scoring."""

    kind: str = "INFRA:UNKNOWN"

    def __init__(self, message: str = "", kind: str | None = None):
        super().__init__(message)
        if kind is not None:
            self.kind = kind


class SandboxInfraError(InfraError):
    kind = "INFRA:SANDBOX"


class ApiInfraError(InfraError):
    kind = "INFRA:API"


class ToolInfraError(InfraError):
    kind = "INFRA:TOOL"


class TimeoutInfraError(InfraError):
    kind = "INFRA:TIMEOUT"


class GraderInfraError(InfraError):
    kind = "INFRA:GRADER"


# ---------------------------------------------------------------------------
# Data records
# ---------------------------------------------------------------------------

@dataclass
class RunResult:
    status: str  # "PASS" | "ASSERT_FAIL" | "INFRA"
    output: Any = None
    infra_kind: str | None = None
    error: str | None = None
    latency_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        d = {"status": self.status, "output": self.output}
        if self.infra_kind is not None:
            d["infra_kind"] = self.infra_kind
        if self.error is not None:
            d["error"] = self.error
        if self.latency_ms is not None:
            d["latency_ms"] = round(self.latency_ms, 3)
        return d


@dataclass
class PairRecord:
    case_id: str
    seed: int
    reference: RunResult
    candidate_run: RunResult
    classification: str  # 5-label SOTA verdict
    classification_3label: str  # Legacy 3-label verdict for backwards compatibility
    naive_flag: bool
    execution_order: str = "AB"  # "AB" (ref->cand) or "BA" (cand->ref)
    attempt: int = 1
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "case": self.case_id,
            "seed": self.seed,
            "execution_order": self.execution_order,
            "attempt": self.attempt,
            "reference": self.reference.to_dict(),
            "candidate_run": self.candidate_run.to_dict(),
            "classification": self.classification,
            "classification_3label": self.classification_3label,
            "naive_flag": self.naive_flag,
            **({"metadata": self.metadata} if self.metadata else {}),
        }


@dataclass
class GatePolicy:
    """Three-outcome CI decision gate (SHIP / BLOCK / RERUN_UNRESOLVED)."""

    # Gate 1: Semantic regression policy
    strict_zero_regressions: bool = False
    semantic_alpha: float = 0.05
    max_regression_rate: float = 0.0  # Used when strict_zero_regressions=False & one-sided

    # Gate 2: Informative censoring (MNAR INFRA) policy
    infra_alpha: float = 0.05
    max_infra_delta: float = 0.05  # Trigger only if P(I_R) - P(I_L) exceeds this AND p < infra_alpha

    # Gate 3: Coverage floor
    max_unresolved_rate: float = 0.15


@dataclass
class GateReport:
    decision: str  # "SHIP" | "BLOCK" | "RERUN_UNRESOLVED"
    reasons: list[str]
    pairs: int
    resolved_pairs: int
    unresolved_pairs: int
    unresolved_rate: float
    unresolved_ci: tuple[float, float]
    counts: dict[str, int]
    naive_flags: int
    regression_rate_resolved: float
    regression_ci_resolved: tuple[float, float]
    semantic_mcnemar_p: float
    ref_infra_rate: float
    cand_infra_rate: float
    infra_delta: float
    infra_mcnemar_p: float
    empirical_rho: float
    paired_stats: dict[str, float | int]
    unresolved_pair_keys: list[tuple[str, int]]

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["unresolved_ci"] = [round(x, 4) for x in self.unresolved_ci]
        d["regression_ci_resolved"] = [round(x, 4) for x in self.regression_ci_resolved]
        d["unresolved_rate"] = round(self.unresolved_rate, 4)
        d["regression_rate_resolved"] = round(self.regression_rate_resolved, 4)
        d["ref_infra_rate"] = round(self.ref_infra_rate, 4)
        d["cand_infra_rate"] = round(self.cand_infra_rate, 4)
        d["infra_delta"] = round(self.infra_delta, 4)
        d["empirical_rho"] = round(self.empirical_rho, 4)
        d["semantic_mcnemar_p"] = float(f"{self.semantic_mcnemar_p:.4e}")
        d["infra_mcnemar_p"] = float(f"{self.infra_mcnemar_p:.4e}")
        return d


# ---------------------------------------------------------------------------
# Classifiers
# ---------------------------------------------------------------------------

def classify_3label(left: dict[str, Any] | RunResult, right: dict[str, Any] | RunResult) -> str:
    """Original 4-line 3-label classifier (exact for 100%-passing reference baselines)."""
    l_status = left.status if isinstance(left, RunResult) else left["status"]
    r_status = right.status if isinstance(right, RunResult) else right["status"]
    if l_status != "PASS" or r_status == "INFRA":
        return "UNRESOLVED"
    return "REGRESSION" if r_status == "ASSERT_FAIL" else "NO_REGRESSION"


def classify_pair(left: dict[str, Any] | RunResult, right: dict[str, Any] | RunResult) -> str:
    """Full 3x3 paired outcome classifier (5-label SOTA matrix).

    - Any INFRA on either side -> UNRESOLVED (censored measurement)
    - PASS -> PASS             -> NO_REGRESSION
    - PASS -> ASSERT_FAIL      -> REGRESSION     (discordant break b)
    - ASSERT_FAIL -> PASS      -> IMPROVEMENT    (discordant fix c)
    - ASSERT_FAIL -> ASSERT_FAIL -> PERSISTENT_FAIL (baseline debt d)
    """
    l_status = left.status if isinstance(left, RunResult) else left["status"]
    r_status = right.status if isinstance(right, RunResult) else right["status"]
    valid = {"PASS", "ASSERT_FAIL", "INFRA"}
    if l_status not in valid or r_status not in valid:
        raise ValueError(f"Unknown status in pair: left={l_status!r}, right={r_status!r}")
    if l_status == "INFRA" or r_status == "INFRA":
        return "UNRESOLVED"
    if l_status == "PASS" and r_status == "PASS":
        return "NO_REGRESSION"
    if l_status == "PASS" and r_status == "ASSERT_FAIL":
        return "REGRESSION"
    if l_status == "ASSERT_FAIL" and r_status == "PASS":
        return "IMPROVEMENT"
    return "PERSISTENT_FAIL"


# ---------------------------------------------------------------------------
# Boundary execution wrapper
# ---------------------------------------------------------------------------

def execute_with_boundary(
    runner: Callable[[Any, int], Any],
    grader: Callable[[Any, Any], bool],
    case: Any,
    seed: int,
    extra_infra_exceptions: tuple[type[BaseException], ...] = (TimeoutError, ConnectionError),
) -> RunResult:
    """Execute a subject + grader while typing INFRA faults at the boundary before scoring.

    - InfraError subclasses and extra_infra_exceptions during runner -> INFRA:<kind>
    - Exceptions inside the grader -> INFRA:GRADER (never mislabeled as ASSERT_FAIL)
    - Grader returning True / False -> PASS / ASSERT_FAIL
    """
    t0 = time.perf_counter()
    try:
        output = runner(case, seed)
    except InfraError as exc:
        return RunResult(
            status="INFRA",
            output=None,
            infra_kind=exc.kind,
            error=str(exc) or exc.__class__.__name__,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except extra_infra_exceptions as exc:
        kind = "INFRA:TIMEOUT" if isinstance(exc, TimeoutError) else "INFRA:API"
        return RunResult(
            status="INFRA",
            output=None,
            infra_kind=kind,
            error=str(exc) or exc.__class__.__name__,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    try:
        passed = bool(grader(case, output))
    except InfraError as exc:
        return RunResult(
            status="INFRA",
            output=output,
            infra_kind=exc.kind,
            error=str(exc) or exc.__class__.__name__,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )
    except Exception as exc:
        # Grader malfunction is an evaluation-infra fault, not a model failure.
        return RunResult(
            status="INFRA",
            output=output,
            infra_kind=GraderInfraError.kind,
            error=f"{exc.__class__.__name__}: {exc}",
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    return RunResult(
        status="PASS" if passed else "ASSERT_FAIL",
        output=output,
        latency_ms=(time.perf_counter() - t0) * 1000.0,
    )


# ---------------------------------------------------------------------------
# Dual-Gate Evaluation & Paired Harness Orchestrator
# ---------------------------------------------------------------------------

def evaluate_gate(records: Sequence[PairRecord], policy: GatePolicy | None = None) -> GateReport:
    """Evaluate paired records against the 3-gate SOTA CI policy."""
    pol = policy or GatePolicy()
    n = len(records)
    counts = Counter(r.classification for r in records)
    naive_flags = sum(1 for r in records if r.naive_flag)

    reg = counts["REGRESSION"]
    imp = counts["IMPROVEMENT"]
    noreg = counts["NO_REGRESSION"]
    persist = counts["PERSISTENT_FAIL"]
    unres = counts["UNRESOLVED"]
    resolved = reg + imp + noreg + persist

    # Gate 1: Semantic McNemar on discordant pairs (b=REGRESSION, c=IMPROVEMENT)
    semantic_p = exact_mcnemar_pvalue(reg, imp)
    reg_rate_res = (reg / resolved) if resolved else 0.0
    reg_ci = wilson_ci(reg, resolved)

    # Gate 2: Differential INFRA (MNAR check) via McNemar on INFRA indicator
    ref_infra_flags = [r.reference.status == "INFRA" for r in records]
    cand_infra_flags = [r.candidate_run.status == "INFRA" for r in records]
    ref_infra_rate = (sum(ref_infra_flags) / n) if n else 0.0
    cand_infra_rate = (sum(cand_infra_flags) / n) if n else 0.0
    infra_delta = cand_infra_rate - ref_infra_rate

    b_infra = sum(1 for l_i, r_i in zip(ref_infra_flags, cand_infra_flags) if (not l_i) and r_i)
    c_infra = sum(1 for l_i, r_i in zip(ref_infra_flags, cand_infra_flags) if l_i and (not r_i))
    infra_p = exact_mcnemar_pvalue(b_infra, c_infra)
    rho = empirical_infra_correlation(ref_infra_flags, cand_infra_flags)

    # Gate 3: Unresolved coverage floor
    unres_rate = (unres / n) if n else 0.0
    unres_ci = wilson_ci(unres, n)
    unresolved_keys = [(r.case_id, r.seed) for r in records if r.classification == "UNRESOLVED"]

    # Cluster-aware paired score stats on resolved pairs (PASS=1.0, ASSERT_FAIL=0.0)
    resolved_recs = [r for r in records if r.classification != "UNRESOLVED"]
    p_stats = paired_diff_stats(
        [1.0 if r.reference.status == "PASS" else 0.0 for r in resolved_recs],
        [1.0 if r.candidate_run.status == "PASS" else 0.0 for r in resolved_recs],
        cluster_ids=[r.case_id for r in resolved_recs],
    )

    # Decision synthesis
    reasons: list[str] = []
    semantic_block = False
    if pol.strict_zero_regressions and reg > 0:
        semantic_block = True
        reasons.append(f"SEMANTIC_REGRESSION: {reg} regression(s) detected under strict zero-tolerance policy")
    elif reg > imp and semantic_p < pol.semantic_alpha and reg_rate_res > pol.max_regression_rate:
        semantic_block = True
        reasons.append(
            f"SEMANTIC_REGRESSION: b={reg} vs c={imp} (exact McNemar p={semantic_p:.2e} < {pol.semantic_alpha})"
        )

    infra_block = False
    if infra_delta > pol.max_infra_delta and infra_p < pol.infra_alpha:
        infra_block = True
        reasons.append(
            f"INFRA_REGRESSION_MNAR: candidate INFRA +{infra_delta:.1%} above reference "
            f"(b_infra={b_infra}, c_infra={c_infra}, p={infra_p:.2e})"
        )

    if semantic_block or infra_block:
        decision = "BLOCK"
    elif unres_rate > pol.max_unresolved_rate:
        decision = "RERUN_UNRESOLVED"
        reasons.append(
            f"LOW_COVERAGE: {unres}/{n} ({unres_rate:.1%}) pairs UNRESOLVED exceeds floor {pol.max_unresolved_rate:.1%}"
        )
    else:
        decision = "SHIP"
        reasons.append("ALL_GATES_PASSED")

    return GateReport(
        decision=decision,
        reasons=reasons,
        pairs=n,
        resolved_pairs=resolved,
        unresolved_pairs=unres,
        unresolved_rate=unres_rate,
        unresolved_ci=unres_ci,
        counts={
            "REGRESSION": reg,
            "NO_REGRESSION": noreg,
            "IMPROVEMENT": imp,
            "PERSISTENT_FAIL": persist,
            "UNRESOLVED": unres,
        },
        naive_flags=naive_flags,
        regression_rate_resolved=reg_rate_res,
        regression_ci_resolved=reg_ci,
        semantic_mcnemar_p=semantic_p,
        ref_infra_rate=ref_infra_rate,
        cand_infra_rate=cand_infra_rate,
        infra_delta=infra_delta,
        infra_mcnemar_p=infra_p,
        empirical_rho=rho,
        paired_stats=p_stats,
        unresolved_pair_keys=unresolved_keys,
    )


class PairedHarness:
    """Reusable paired regression harness with AB/BA interleaving & UNRESOLVED-only reruns."""

    def __init__(
        self,
        reference_fn: Callable[[Any, int], RunResult],
        candidate_fn: Callable[[Any, int], RunResult],
        counterbalance: bool = True,
    ):
        self.reference_fn = reference_fn
        self.candidate_fn = candidate_fn
        self.counterbalance = counterbalance

    def _run_pair(self, case_id: str, case: Any, seed: int, pair_index: int, attempt: int = 1) -> PairRecord:
        run_ba = self.counterbalance and ((pair_index + seed + attempt) % 2 == 1)
        if run_ba:
            right = self.candidate_fn(case, seed)
            left = self.reference_fn(case, seed)
            order = "BA"
        else:
            left = self.reference_fn(case, seed)
            right = self.candidate_fn(case, seed)
            order = "AB"

        return PairRecord(
            case_id=case_id,
            seed=seed,
            reference=left,
            candidate_run=right,
            classification=classify_pair(left, right),
            classification_3label=classify_3label(left, right),
            naive_flag=(left.status == "PASS" and right.status != "PASS"),
            execution_order=order,
            attempt=attempt,
        )

    def run_suite(
        self,
        cases: Sequence[tuple[str, Any]],
        seeds: Sequence[int],
    ) -> list[PairRecord]:
        records: list[PairRecord] = []
        idx = 0
        for seed in seeds:
            for case_id, case_obj in cases:
                records.append(self._run_pair(case_id, case_obj, seed, idx, attempt=1))
                idx += 1
        return records

    def run_with_targeted_reruns(
        self,
        cases: Sequence[tuple[str, Any]],
        seeds: Sequence[int],
        max_rerun_rounds: int = 3,
        seed_stride: int = 10_000,
    ) -> tuple[list[PairRecord], dict[str, Any]]:
        """Run suite and rerun ONLY UNRESOLVED pairs across fresh environment attempts.

        Strictly never reruns PASS or ASSERT_FAIL / REGRESSION pairs (preventing
        survivorship-biased "retry until green").
        """
        case_lookup = {cid: obj for cid, obj in cases}
        records = self.run_suite(cases, seeds)
        initial_unresolved = sum(1 for r in records if r.classification == "UNRESOLVED")
        total_pair_executions = len(records)
        rounds_meta: list[dict[str, int]] = [
            {
                "round": 1,
                "executed_pairs": len(records),
                "remaining_unresolved": initial_unresolved,
            }
        ]

        for round_idx in range(2, max_rerun_rounds + 2):
            unresolved_indices = [
                i for i, r in enumerate(records) if r.classification == "UNRESOLVED"
            ]
            if not unresolved_indices:
                break
            for idx in unresolved_indices:
                prev = records[idx]
                # Double-check invariant: NEVER rerun resolved semantic outcomes
                assert prev.classification == "UNRESOLVED"
                fresh_seed = prev.seed + (round_idx - 1) * seed_stride
                new_rec = self._run_pair(
                    prev.case_id,
                    case_lookup[prev.case_id],
                    fresh_seed,
                    idx,
                    attempt=round_idx,
                )
                # Preserve original logical seed for traceability while logging rerun seed
                new_rec.metadata["original_seed"] = prev.seed
                new_rec.metadata["rerun_seed"] = fresh_seed
                new_rec.seed = prev.seed
                records[idx] = new_rec
                total_pair_executions += 1

            remaining = sum(1 for r in records if r.classification == "UNRESOLVED")
            rounds_meta.append(
                {
                    "round": round_idx,
                    "executed_pairs": len(unresolved_indices),
                    "remaining_unresolved": remaining,
                }
            )

        full_rerun_equivalent = len(records) * len(rounds_meta)
        rerun_summary = {
            "rounds": rounds_meta,
            "initial_unresolved": initial_unresolved,
            "final_unresolved": sum(1 for r in records if r.classification == "UNRESOLVED"),
            "total_pair_executions": total_pair_executions,
            "full_suite_rerun_executions": full_rerun_equivalent,
            "compute_saved_vs_full_rerun": round(
                1.0 - total_pair_executions / full_rerun_equivalent, 4
            )
            if full_rerun_equivalent
            else 0.0,
        }
        return records, rerun_summary
