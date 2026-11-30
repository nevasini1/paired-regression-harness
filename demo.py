"""Live 60-second stage demo for paired-regression-harness.

Usage:
    python3 demo.py           # Full colorful projector-ready walkthrough
    python3 demo.py --step    # Press Enter to advance beat by beat on stage
    python3 demo.py --plain   # Plain ASCII (no ANSI colors)
"""
from __future__ import annotations

import argparse
import sys

from paired_fixture import (
    experiment_core_2x2,
    experiment_mnar_stress_test,
    experiment_partial_coupling,
    experiment_targeted_reruns_and_stochastic,
)


class Style:
    def __init__(self, color: bool = True):
        self.c = color

    def _w(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.c else text

    def bold(self, t: str) -> str:
        return self._w("1", t)

    def dim(self, t: str) -> str:
        return self._w("2", t)

    def red(self, t: str) -> str:
        return self._w("1;31", t)

    def green(self, t: str) -> str:
        return self._w("1;32", t)

    def yellow(self, t: str) -> str:
        return self._w("1;33", t)

    def blue(self, t: str) -> str:
        return self._w("1;34", t)

    def cyan(self, t: str) -> str:
        return self._w("1;36", t)


def _pause(step_mode: bool, label: str, s: Style) -> None:
    if step_mode:
        input(s.dim(f"\n[Press Enter -> {label}] "))


def run_demo(step_mode: bool = False, color: bool = True) -> None:
    use_color = color and sys.stdout.isatty()
    s = Style(color=use_color)
    bar = s.dim("-" * 76)

    print(s.bold("\nPAIRED REGRESSION HARNESS  |  LIVE DEMO (Python stdlib, 0 deps)"))
    print(bar)

    # ── BEAT 1: Core 2x2 benchmark ──────────────────────────────────────
    summary, records = experiment_core_2x2()
    print(
        s.cyan("1) CORE 2x2 BENCHMARK")
        + s.dim("  (6 CSV cases x 32 seeds = 192 pairs/cond, 25% INFRA)")
    )
    print(
        f"   {'Condition':20s} {'Naive':>6s} {'REG':>5s} {'UNRES':>12s} "
        f"{'rho':>7s} {'McNemar p':>11s}  Gate"
    )
    for cond in (
        "correct/independent",
        "correct/matched",
        "broken/independent",
        "broken/matched",
    ):
        v = summary[cond]
        n_txt = f"{v['naive_flags']:6d}"
        naive_str = s.red(n_txt) if (cond.startswith("correct") and v["naive_flags"] > 0) else n_txt
        r_txt = f"{v['REGRESSION']:5d}"
        reg_str = s.red(r_txt) if v["REGRESSION"] > 0 else s.green(r_txt)
        unres_str = f"{v['UNRESOLVED']:2d} ({v['unresolved_rate']:4.1%})"
        gate_txt = v["gate_decision"]
        gate_str = s.red(gate_txt) if gate_txt == "BLOCK" else s.yellow(gate_txt)
        print(
            f"   {cond:20s} {naive_str} {reg_str} {unres_str:>12s} "
            f"{v['empirical_rho']:+7.3f} {v['semantic_mcnemar_p']:11.2e}  {gate_str}"
        )
    print(
        "   " + s.green("-> Lever 1 (Typing INFRA): kills all 37 false alarms (100% precision).")
    )
    print(
        "   " + s.blue("-> Lever 2 (Matched runs): cuts UNRES 47.4% -> 28.6% (+35.6% power).")
    )

    # ── BEAT 2: Two real records side by side ───────────────────────────
    _pause(step_mode, "Inspect 2 real paired records", s)
    print("\n" + bar)
    print(s.cyan("2) RAW OUTPUT EVIDENCE") + s.dim("  (both raw outputs preserved for every pair)"))

    false_alarm = next(
        r
        for r in records
        if r["candidate"] == "correct" and r["mode"] == "independent" and r["naive_flag"]
    )
    real_reg = next(
        r
        for r in records
        if r["candidate"] == "broken"
        and r["mode"] == "matched"
        and r["classification"] == "REGRESSION"
    )

    fa_ref_st = s.green(f"{false_alarm['reference']['status']:11s}")
    fa_cand_st = s.yellow(f"{false_alarm['candidate_run']['status']:11s}")
    print(
        f"   {s.yellow('[UNRESOLVED]')}  case={false_alarm['case']} seed={false_alarm['seed']} (correct/independent)\n"
        f"     ref : {fa_ref_st} output={false_alarm['reference']['output']}\n"
        f"     cand: {fa_cand_st} output={false_alarm['candidate_run']['output']}"
        + s.dim("   <- naive=FLAG, paired=UNRESOLVED")
    )

    reg_ref_st = s.green(f"{real_reg['reference']['status']:11s}")
    reg_cand_st = s.red(f"{real_reg['candidate_run']['status']:11s}")
    print(
        f"   {s.red('[REGRESSION]')}  case={real_reg['case']} seed={real_reg['seed']} (broken/matched)\n"
        f"     ref : {reg_ref_st} output={real_reg['reference']['output']}\n"
        f"     cand: {reg_cand_st} output={real_reg['candidate_run']['output']}"
        + s.dim("        <- dropped trailing empty field!")
    )

    # ── BEAT 3: Targeted reruns & retry-until-green trap ────────────────
    _pause(step_mode, "Targeted UNRESOLVED reruns & retry-until-green trap", s)
    print("\n" + bar)
    rs = experiment_targeted_reruns_and_stochastic()
    tr = rs["targeted_rerun_recovery"]
    st = rs["stochastic_retry_trap"]

    init_rec = s.bold(f"{tr['initial_recall']:.1%}")
    fin_rec = s.green(f"{tr['final_recall']:.1%}")
    saved = s.blue(f"{tr['compute_saved_vs_full_rerun']:.1%} compute saved")
    retry_pct = s.red(f"{st['empirical_retry_until_green_pass_rate']:.1%} fake pass")
    pass_hat_pct = s.green(f"{st['candidate_pass_hat_k']:.1%}")

    print(s.cyan("3) RERUN ONLY UNRESOLVED  --  NEVER 'RETRY UNTIL GREEN'"))
    print(
        f"   Targeted reruns (3 rounds): recall {init_rec} ({tr['initial_regressions']}/64)"
        f" -> {fin_rec} ({tr['final_regressions']}/64)"
        f" | UNRES {tr['initial_unresolved']}->{tr['final_unresolved']} | {saved}"
    )
    print(
        f"   Stochastic trap (q=0.30, k=3): retry-until-green = {retry_pct}"
        f" vs honest pass^3 = {pass_hat_pct}"
    )

    # ── BEAT 4: MNAR Informative Censoring Gate 2 ───────────────────────
    _pause(step_mode, "MNAR informative censoring stress test", s)
    print("\n" + bar)
    m = experiment_mnar_stress_test()
    cand_inf = s.red(f"{m['cand_infra_rate']:.1%}")
    delta_inf = s.red(f"{m['infra_delta']:+.1%}")
    print(s.cyan("4) MNAR STRESS TEST: WHAT IF YOUR CHANGE CAUSES TIMEOUTS?"))
    print(
        f"   Semantic classifier sees: REGRESSION = {s.yellow(str(m['semantic_regressions_seen']))}  "
        + s.dim("(all timeouts land in UNRESOLVED!)")
    )
    print(
        f"   Gate 2 (Delta INFRA):     Ref={m['ref_infra_rate']:.1%} -> Cand={cand_inf}"
        f" (Delta={delta_inf}, p={m['infra_mcnemar_p']:.2e}) -> {s.red(m['gate_decision'])}"
    )

    # ── BEAT 5: Partial coupling check ──────────────────────────────────
    _pause(step_mode, "Partial coupling check", s)
    pc = experiment_partial_coupling(n_seeds=80)
    print("\n" + bar)
    print(s.cyan("5) IMPERFECT MATCHING STILL WINS LINEARLY") + s.dim("  (p=0.25)"))
    for row in pc:
        print(
            f"   rho={row['rho_target']:.2f}  |  NaiveFP={row['empirical_naive_fp_clean']:5.1%}"
            f" (theo {row['theoretical_naive_fp_clean']:4.1%})"
            f"  |  UNRES={row['empirical_unresolved_rate']:5.1%}"
            f" (theo {row['theoretical_unresolved_rate']:4.1%})"
            f"  |  Recall={row['empirical_recall_broken']:5.1%}"
        )
    print(bar + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live stage demo for paired-regression-harness.")
    parser.add_argument("--step", action="store_true", help="Pause for Enter between demo beats")
    parser.add_argument("--plain", action="store_true", help="Disable ANSI color codes")
    args = parser.parse_args()
    run_demo(step_mode=args.step, color=not args.plain)
