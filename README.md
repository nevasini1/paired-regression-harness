# Paired Regression Harness

> **Did the change break, or did the test environment fail?**

When an evaluation or CI check turns red after changing a prompt, model, or tool, a binary pass/fail result cannot tell a **semantic regression** apart from an **infrastructure fault** (HTTP 429, timeout, container OOM, sandbox crash).

This repository provides a **zero-dependency, Python standard-library** paired regression harness and controlled verification suite that separates capability regressions from environment noise, quantifies statistical uncertainty, and guards against informative censoring.

---

## Core Protocol

Every test case runs as a **matched pair** (reference alongside candidate, counterbalanced AB/BA) with **boundary-level `INFRA` typing** caught before scoring, producing a full **3×3 paired outcome matrix**:

| Reference (`L`) \ Candidate (`R`) | `PASS` | `ASSERT_FAIL` | `INFRA` |
|---|---|---|---|
| **`PASS`** | `NO_REGRESSION` | **`REGRESSION`** *(discordant break $b$)* | `UNRESOLVED` |
| **`ASSERT_FAIL`** | **`IMPROVEMENT`** *(discordant fix $c$)* | `PERSISTENT_FAIL` *(baseline debt $d$)* | `UNRESOLVED` |
| **`INFRA`** | `UNRESOLVED` | `UNRESOLVED` | `UNRESOLVED` |

> **First principle:** An infrastructure failure is a **missing measurement**, never a regression — *monitored by a separate differential `INFRA` gate ($\Delta P(\text{INFRA})$) so candidate-induced timeouts or OOMs can never hide behind `UNRESOLVED`.*

---

## Architecture (Python stdlib only)

- **[`harness.py`](harness.py)** — Reusable paired harness library:
  - Boundary exception taxonomy (`SandboxInfraError`, `ApiInfraError`, `ToolInfraError`, `TimeoutInfraError`, `GraderInfraError`) via `execute_with_boundary()`
  - Full 5-label 3×3 classifier `classify_pair()` + legacy 4-line `classify_3label()`
  - Counterbalanced **AB/BA interleaved runner** (`PairedHarness`)
  - **Dual-Gate 3-way CI policy** (`evaluate_gate()` → `SHIP` | `BLOCK` | `RERUN_UNRESOLVED`):
    1. **Gate 1 (Semantic):** Exact two-sided McNemar test on $(b, c)$ + 95% Wilson CI + cluster-aware paired SE
    2. **Gate 2 (Informative Censoring / MNAR):** Separate McNemar test on $\Delta P(\text{INFRA}) = P(I_R) - P(I_L)$
    3. **Gate 3 (Coverage Floor):** Requires $P(\text{UNRESOLVED}) \le \tau_{\max}$ before shipping
  - Budgeted **`UNRESOLVED`-only rerun loop** (`run_with_targeted_reruns()`) that strictly refuses to rerun `ASSERT_FAIL` / `REGRESSION` (preventing survivorship-biased *"retry until green"*).
- **[`stats.py`](stats.py)** — Pure-stdlib statistical inference:
  - `wilson_ci()`, `exact_mcnemar_pvalue()`, `paired_diff_stats()` (with Liang-Zeger cluster-robust SEs, *Miller 2024*), `empirical_infra_correlation()`, and unbiased `pass_at_k()` / `pass_hat_k()` (*Yao et al., 2024*).
- **[`paired_fixture.py`](paired_fixture.py)** — Four deterministic verification experiments (reproducing the original 2×2 CSV benchmark verbatim + partial coupling sweep, MNAR stress test, targeted rerun recovery, and stochastic `pass^k` vs. retry-until-green).
- **[`tests/test_harness.py`](tests/test_harness.py)** — Comprehensive `unittest` suite.

---

## Quick Start

```bash
# Interactive browser CI Gate Console (192-pair live heatmap + raw diff + reruns)
python3 demo.py --web

# Live 3-PR animated terminal CI pipeline (add --step to pause between PRs)
python3 demo.py

# Run all four deterministic verification experiments and write results.json
python3 paired_fixture.py --out results.json

# Run unit tests
python3 -m unittest discover -s tests -v
```

---

## Verification Results

### Experiment 1 — Core 2×2 Benchmark (`n = 192` pairs/condition, `p = 0.25`)

| Candidate | Mode | Naive Flags | `REGRESSION` | `NO_REGRESSION` | `UNRESOLVED` | Empirical $\hat\rho$ | Reg Rate (95% Wilson CI) | Exact McNemar $p$ | CI Gate |
|---|---|---:|---:|---:|---:|---:|---|---:|---|
| Correct | Independent | 37 *(0% prec)* | 0 | 101 | 91 (47.4%) | −0.028 | 0.0% [0.0%, 3.7%] | `1.00e+00` | `RERUN_UNRESOLVED` |
| Correct | Matched | 0 | 0 | 137 | 55 (28.6%) | +1.000 | 0.0% [0.0%, 2.7%] | `1.00e+00` | `RERUN_UNRESOLVED` |
| Broken | Independent | 77 *(37 noise)* | 40 | 61 | 91 (47.4%) | −0.028 | 39.6% [30.6%, 49.4%] | `1.82e-12` | `BLOCK` |
| Broken | Matched | 47 *(100% prec)* | **47** | 90 | **55 (28.6%)** | +1.000 | 34.3% [26.9%, 42.6%] | **`1.42e-14`** | `BLOCK` |

- **Lever 1 (Boundary `INFRA` typing)** eliminates all false alarms (`37 → 0`, **100% precision**) even with independent runs.
- **Lever 2 (Matched coupling / CRN)** slashes `UNRESOLVED` loss (`47.4% → 28.6%`), recovering **+35.6% more usable pairs** (`101 → 137`) and **+10.9 pp** regression recall (`62.5% → 73.4%`).

### Experiment 2 — Partial Coupling Sweep ($\rho \in [0, 1]$)
Confirms the closed-form coupling laws across $\rho \in \{0.0, 0.25, 0.50, 0.75, 1.0\}$:
- $P(\text{Naive FP} \mid \text{clean}) = p(1-p)(1-\rho)$
- $P(\text{UNRESOLVED}) = p\bigl(2 - p - \rho(1-p)\bigr)$
- $\text{Usable Yield / Recall} = (1-p)\bigl(1 - p(1-\rho)\bigr)$

### Experiment 3 — Informative Censoring (MNAR) Stress Test
Injects a candidate-only timeout bug (40% extra timeout rate on top of a clean parser):
- Semantic classifier alone sees **`REGRESSION = 0`** (all affected runs land in `UNRESOLVED`).
- **Gate 2 ($\Delta P(\text{INFRA})$ McNemar)** detects `Ref INFRA = 28.6%` vs `Cand INFRA = 52.6%` (**$\Delta = +24.0\text{ pp}$, $p = 2.84\times 10^{-14}$**) and emits **`BLOCK (INFRA_REGRESSION_MNAR)`**.

### Experiment 4 — Targeted `UNRESOLVED`-Only Reruns & `pass^k` vs. "Retry Until Green"
- **4A (Targeted Reruns):** Rerunning *only* `UNRESOLVED` pairs for 3 rounds recovers `broken/matched` recall from **73.4% (47/64) → 98.4% (63/64)** (`UNRESOLVED`: `55 → 1`), saving **65.2% compute** vs. full-suite reruns while never re-executing `REGRESSION` pairs.
- **4B (Retry-Until-Green Trap):** On a stochastic regression ($q = 0.30$ fail prob, $k = 3$), *"retry until green"* reports **97.5% pass rate** (theoretical: 97.3%), whereas unbiased **`pass^3`** exposes the reliability collapse (**100.0% → 31.8%**, theoretical: 34.3%).

---

## Scope & Limits

- `paired_fixture.py` is a **synthetic protocol verification suite** with deterministically injected faults (no live LLM agent trajectories or real CI runners).
- To apply `harness.py` to live agents, wrap your sandbox/API/tool/grader calls inside `execute_with_boundary()`, pin container resource limits, counterbalance AB/BA scheduling, and log trajectories alongside `PairRecord.to_dict()`.

## References

- Segato, Carlini et al. (Anthropic, Feb 2026) — *Quantifying infrastructure noise in agentic coding evals*
- He (Thinking Machines Lab, Sep 2025) — *Defeating Nondeterminism in LLM Inference*
- Miller (Anthropic, Nov 2024) — *Adding Error Bars to Evals: A Statistical Approach to Language Model Evaluations*
- Yao et al. (2024) — *$\tau$-bench: A Benchmark for Tool-Agent-User Interaction* (`pass^k`)
- Micco (Google Testing, 2016) — *Flaky Tests at Google and How We Mitigate Them*
- McNemar (1947) paired discordant test & Rubin (1976) MCAR/MAR/MNAR missingness

## License

MIT. See [LICENSE](LICENSE).
