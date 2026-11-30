"""Pure-stdlib statistical inference for paired evaluation harnesses.

Implements:
- Wilson score confidence intervals for binomial proportions
- Exact two-sided McNemar's test (using exact binomial sums / log-space for large n)
- Paired difference inference with cluster-robust standard errors (Miller, 2024)
- Empirical fault coupling correlation rho = Corr(I_L, I_R)
- Unbiased pass@k and pass^k multi-trial reliability estimators (Yao et al., 2024)
"""
from __future__ import annotations

import math
from collections import defaultdict
from typing import Iterable, Sequence

Z_95 = 1.959963984540054


def wilson_ci(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Return the (low, high) Wilson score confidence interval for k / n."""
    if total < 0 or successes < 0 or successes > total:
        raise ValueError(f"Invalid binomial counts: successes={successes}, total={total}")
    if total == 0:
        return (0.0, 0.0)
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2.0 * total)) / denom
    margin = z * math.sqrt((p * (1.0 - p) + z2 / (4.0 * total)) / total) / denom
    lo = 0.0 if successes == 0 else max(0.0, center - margin)
    hi = 1.0 if successes == total else min(1.0, center + margin)
    return (lo, hi)


def _log_binom_pmf(n: int, k: int, p: float = 0.5) -> float:
    return (
        math.lgamma(n + 1)
        - math.lgamma(k + 1)
        - math.lgamma(n - k + 1)
        + k * math.log(p)
        + (n - k) * math.log(1.0 - p)
    )


def exact_mcnemar_pvalue(b: int, c: int) -> float:
    """Exact two-sided McNemar test p-value for discordant pair counts (b, c).

    Tests H0: P(left=PASS, right=FAIL) == P(left=FAIL, right=PASS).
    Uses exact summation over Binom(b + c, 0.5) in log-space to avoid float overflow.
    """
    if b < 0 or c < 0:
        raise ValueError(f"Discordant counts must be non-negative: b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    if k * 2 == n:
        return 1.0
    # Log-sum-exp for tail probability sum_{i=0}^k P(X=i)
    log_terms = [_log_binom_pmf(n, i, 0.5) for i in range(k + 1)]
    max_log = max(log_terms)
    tail = math.exp(max_log) * sum(math.exp(lt - max_log) for lt in log_terms)
    return min(1.0, 2.0 * tail)


def paired_diff_stats(
    left_scores: Sequence[float],
    right_scores: Sequence[float],
    cluster_ids: Sequence[str] | None = None,
    z: float = Z_95,
) -> dict[str, float | int]:
    """Compute paired score delta, variance reduction, and cluster-aware SE.

    Following Miller (2024), when multiple seeds/questions share a task cluster,
    cluster-robust standard errors prevent underestimating uncertainty.
    """
    if len(left_scores) != len(right_scores):
        raise ValueError("left_scores and right_scores must have identical length")
    n = len(left_scores)
    if n == 0:
        return {
            "n": 0,
            "mean_left": 0.0,
            "mean_right": 0.0,
            "mean_diff": 0.0,
            "se_unpaired": 0.0,
            "se_paired": 0.0,
            "se_clustered": 0.0,
            "ci_low": 0.0,
            "ci_high": 0.0,
            "variance_reduction": 0.0,
            "n_clusters": 0,
        }

    mean_l = sum(left_scores) / n
    mean_r = sum(right_scores) / n
    diffs = [r - l for l, r in zip(left_scores, right_scores)]
    mean_d = sum(diffs) / n

    if n == 1:
        return {
            "n": 1,
            "mean_left": mean_l,
            "mean_right": mean_r,
            "mean_diff": mean_d,
            "se_unpaired": 0.0,
            "se_paired": 0.0,
            "se_clustered": 0.0,
            "ci_low": mean_d,
            "ci_high": mean_d,
            "variance_reduction": 0.0,
            "n_clusters": 1,
        }

    var_l = sum((x - mean_l) ** 2 for x in left_scores) / (n - 1)
    var_r = sum((x - mean_r) ** 2 for x in right_scores) / (n - 1)
    var_d = sum((d - mean_d) ** 2 for d in diffs) / (n - 1)

    se_unpaired = math.sqrt((var_l + var_r) / n)
    se_paired = math.sqrt(var_d / n)

    if cluster_ids is None:
        se_clustered = se_paired
        n_clusters = n
    else:
        if len(cluster_ids) != n:
            raise ValueError("cluster_ids length must match score sequences")
        groups: dict[str, list[float]] = defaultdict(list)
        for cid, d in zip(cluster_ids, diffs):
            groups[cid].append(d)
        n_clusters = len(groups)
        if n_clusters <= 1:
            se_clustered = se_paired
        else:
            # Liang-Zeger / sandwich cluster variance estimator for the sample mean
            cluster_residuals = [
                sum(d - mean_d for d in g) for g in groups.values()
            ]
            dof_scale = n_clusters / (n_clusters - 1)
            var_mean_cluster = dof_scale * sum(r * r for r in cluster_residuals) / (n * n)
            se_clustered = math.sqrt(var_mean_cluster)

    denom_var = var_l + var_r
    var_reduction = (1.0 - var_d / denom_var) if denom_var > 0 else 0.0

    return {
        "n": n,
        "mean_left": round(mean_l, 6),
        "mean_right": round(mean_r, 6),
        "mean_diff": round(mean_d, 6),
        "se_unpaired": round(se_unpaired, 6),
        "se_paired": round(se_paired, 6),
        "se_clustered": round(se_clustered, 6),
        "ci_low": round(mean_d - z * se_clustered, 6),
        "ci_high": round(mean_d + z * se_clustered, 6),
        "variance_reduction": round(var_reduction, 6),
        "n_clusters": n_clusters,
    }


def empirical_infra_correlation(
    left_infra: Iterable[bool], right_infra: Iterable[bool]
) -> float:
    """Compute empirical Pearson correlation rho = Corr(I_L, I_R) between binary fault streams."""
    l_vals = [1.0 if x else 0.0 for x in left_infra]
    r_vals = [1.0 if x else 0.0 for x in right_infra]
    if len(l_vals) != len(r_vals):
        raise ValueError("left_infra and right_infra must have identical length")
    n = len(l_vals)
    if n == 0:
        return 0.0
    p_l = sum(l_vals) / n
    p_r = sum(r_vals) / n
    cov = sum(l * r for l, r in zip(l_vals, r_vals)) / n - p_l * p_r
    denom = math.sqrt(max(0.0, p_l * (1.0 - p_l) * p_r * (1.0 - p_r)))
    if denom == 0.0:
        return 1.0 if l_vals == r_vals else 0.0
    return max(-1.0, min(1.0, cov / denom))


def pass_at_k(successes: int, trials: int, k: int) -> float:
    """Unbiased estimator of pass@k: P(at least 1 of k trials succeeds)."""
    if k <= 0 or k > trials or successes < 0 or successes > trials:
        raise ValueError(f"Invalid parameters: successes={successes}, trials={trials}, k={k}")
    if trials - successes < k:
        return 1.0
    return 1.0 - math.comb(trials - successes, k) / math.comb(trials, k)


def pass_hat_k(successes: int, trials: int, k: int) -> float:
    """Unbiased estimator of pass^k (Yao et al., 2024): P(all k trials succeed)."""
    if k <= 0 or k > trials or successes < 0 or successes > trials:
        raise ValueError(f"Invalid parameters: successes={successes}, trials={trials}, k={k}")
    if successes < k:
        return 0.0
    return math.comb(successes, k) / math.comb(trials, k)
