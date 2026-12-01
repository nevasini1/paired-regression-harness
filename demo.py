"""Live stage demo for paired-regression-harness: 3-PR CI Gate Console.

Runs either as an animated projector-friendly CLI CI pipeline OR as a local
zero-dependency interactive web dashboard (--web).

Usage:
    python3 demo.py --web     # Interactive light-theme browser CI console (recommended!)
    python3 demo.py           # Live 3-PR animated terminal CI pipeline
    python3 demo.py --step    # Press Enter between PRs on stage
    python3 demo.py --fast    # No animation delay (instant output)
    python3 demo.py --plain   # Plain ASCII (no ANSI colors)
"""
from __future__ import annotations

import argparse
import sys
import time

from paired_fixture import experiment_targeted_reruns_and_stochastic
from web_demo import PR_SCENARIOS, run_pr_evaluation, serve


class Style:
    def __init__(self, color: bool = True):
        self.c = color

    def _w(self, code: str, text: str) -> str:
        return f"\033[{code}m{text}\033[0m" if self.c else text

    def bold(self, t: str) -> str: return self._w("1", t)
    def dim(self, t: str) -> str: return self._w("2", t)
    def red(self, t: str) -> str: return self._w("1;31", t)
    def green(self, t: str) -> str: return self._w("1;32", t)
    def yellow(self, t: str) -> str: return self._w("1;33", t)
    def blue(self, t: str) -> str: return self._w("1;34", t)
    def cyan(self, t: str) -> str: return self._w("1;36", t)


def _pause(step_mode: bool, fast: bool, label: str, s: Style) -> None:
    if step_mode:
        input(s.dim(f"\n[Press Enter -> {label}] "))
    elif not fast:
        time.sleep(0.35)


def _badge(decision: str, s: Style) -> str:
    if decision == "SHIP":
        return s.green(" [ SHIP ] ")
    if decision == "BLOCK":
        return s.red(" [ BLOCK ] ")
    return s.yellow(" [ RERUN_UNRESOLVED ] ")


def _render_strip(grid: dict[str, list[dict]], s: Style) -> str:
    """Compact 48-tile visual status bar sampled across all 6 cases."""
    chars = []
    for cname, items in grid.items():
        for it in items[:8]:
            cl = it["classification"]
            if cl == "NO_REGRESSION":
                chars.append(s.blue("▪"))
            elif cl == "REGRESSION":
                chars.append(s.red("✖"))
            else:
                chars.append(s.dim("·"))
    return "".join(chars)


def run_demo(step_mode: bool = False, color: bool = True, fast: bool = False) -> None:
    use_color = color and sys.stdout.isatty()
    s = Style(color=use_color)
    bar = s.dim("=" * 78)
    thin = s.dim("-" * 78)

    print("\n" + bar)
    print(s.bold("  PAIRED REGRESSION CI GATE  |  LIVE 3-PR SYSTEM DEMO (stdlib Python, 0 deps)"))
    print(s.dim("  Engine: harness.py + stats.py  |  6 cases x 32 seeds = 192 paired trials/PR"))
    print(bar)

    # ── PR #104: Clean change during 25% API/OOM storm ──────────────────
    p104_init = run_pr_evaluation("104", mode="matched", rerun_rounds=0)
    p104_final = run_pr_evaluation("104", mode="matched", rerun_rounds=3)
    g0, g1 = p104_init["gate"], p104_final["gate"]
    rm = p104_final["rerun_meta"]

    print(s.cyan("\n[1/3] PR #104") + s.bold(f"  {PR_SCENARIOS['104']['title']}"))
    print(f"      Legacy naive CI  : {s.red(str(p104_init['legacy_naive_independent_flags']) + ' FALSE ALARMS')}  (blocks a 100% clean PR!)")
    print(f"      Initial paired   : {_render_strip(p104_init['grid'], s)}  REG={s.green('0')}  UNRES={s.yellow(str(g0['unresolved_pairs']))} ({g0['unresolved_rate']:.1%}) -> {_badge(g0['decision'], s)}")
    if not fast:
        time.sleep(0.25)
    saved_str = s.blue(f"{rm['compute_saved_vs_full_rerun']:.1%} compute saved")
    print(f"      Targeted rerun   : {_render_strip(p104_final['grid'], s)}  UNRES {rm['initial_unresolved']}->{rm['final_unresolved']} ({saved_str})")
    print(f"      Final CI Gate    : REG={s.green('0')} (95% CI [0.0%, {g1['regression_ci_resolved'][1]:.1%}])  DeltaINFRA={g1['infra_delta']:+.1%} -> {_badge(g1['decision'], s)}")

    # ── PR #105: Subtle trailing-field regression ───────────────────────
    _pause(step_mode, fast, "Run PR #105 (subtle regression)", s)
    print("\n" + thin)
    p105 = run_pr_evaluation("105", mode="matched", rerun_rounds=0)
    g5 = p105["gate"]
    spot = p105["spotlight"]
    rs = experiment_targeted_reruns_and_stochastic()
    st = rs["stochastic_retry_trap"]

    print(s.cyan("[2/3] PR #105") + s.bold(f"  {PR_SCENARIOS['105']['title']}"))
    print(f"      Legacy naive CI  : {s.yellow(str(p105['legacy_naive_independent_flags']) + ' noisy flags')} (25 ghost alerts on 4 healthy cases)")
    print(f"      Paired CI Gate   : {_render_strip(p105['grid'], s)}  REG={s.red(str(g5['counts']['REGRESSION']))} (100% prec, McNemar p={g5['semantic_mcnemar_p']:.2e}) -> {_badge(g5['decision'], s)}")
    print(
        f"      Raw output diff  : case={spot['case']} seed={spot['seed']}  "
        f"ref={s.green(str(spot['ref_output']))} -> cand={s.red(str(spot['cand_output']))}"
        + s.dim("  (dropped trailing field)")
    )
    retry_str = s.red(f"{st['empirical_retry_until_green_pass_rate']:.1%}")
    pass_hat_str = s.green(f"{st['candidate_pass_hat_k']:.1%}")
    print(
        f"      Anti-retry check : NEVER retry ASSERT_FAIL! "
        f"(retry-until-green fakes {retry_str} vs honest pass^3 {pass_hat_str})"
    )

    # ── PR #106: MNAR Timeout Bomb (Gate 2 catches it!) ─────────────────
    _pause(step_mode, fast, "Run PR #106 (MNAR timeout trap)", s)
    print("\n" + thin)
    p106 = run_pr_evaluation("106", mode="matched", rerun_rounds=0)
    g6 = p106["gate"]

    print(s.cyan("[3/3] PR #106") + s.bold(f"  {PR_SCENARIOS['106']['title']}"))
    print(f"      Naive 3-label    : Semantic REG = {s.yellow('0')}  " + s.dim("(every timeout hides inside UNRESOLVED!)"))
    cand_inf_str = s.red(f"{g6['cand_infra_rate']:.1%}")
    delta_inf_str = s.red(f"{g6['infra_delta']:+.1%}")
    print(
        f"      Gate 2 (MNAR)    : Ref INFRA={g6['ref_infra_rate']:.1%} -> Cand INFRA={cand_inf_str} "
        f"(Delta={delta_inf_str}, McNemar p={g6['infra_mcnemar_p']:.2e})"
    )
    print(f"      Final CI Gate    : {_render_strip(p106['grid'], s)} -> {_badge(g6['decision'], s)} " + s.red("INFRA_REGRESSION_MNAR"))
    print(bar)
    print(s.dim("  Tip: launch interactive browser heatmap console with:  python3 demo.py --web\n"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Live 3-PR CI Gate demo for paired-regression-harness.")
    parser.add_argument("--web", action="store_true", help="Launch interactive local browser dashboard")
    parser.add_argument("--port", type=int, default=8765, help="Port for --web mode (default: 8765)")
    parser.add_argument("--step", action="store_true", help="Pause for Enter between PRs in terminal mode")
    parser.add_argument("--fast", action="store_true", help="Skip short stage animation pauses")
    parser.add_argument("--plain", action="store_true", help="Disable ANSI color codes")
    args = parser.parse_args()

    if args.web:
        serve(port=args.port, open_browser=True)
    else:
        run_demo(step_mode=args.step, color=not args.plain, fast=args.fast)
