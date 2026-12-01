"""Zero-dependency live web console for Paired Regression Harness.

Serves an interactive light-theme CI Gate Dashboard backed directly by real
executions of harness.py, stats.py, and paired_fixture.py (Python stdlib only).

Launch:
    python3 demo.py --web
    python3 web_demo.py --port 8765
"""
from __future__ import annotations

import argparse
import json
import threading
import urllib.parse
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

from harness import (
    ApiInfraError,
    GatePolicy,
    PairedHarness,
    RunResult,
    SandboxInfraError,
    TimeoutInfraError,
    evaluate_gate,
    execute_with_boundary,
)
from paired_fixture import (
    CASES,
    _hash_u01,
    _legacy_infra,
    experiment_partial_coupling,
    experiment_targeted_reruns_and_stochastic,
)

# Realistic PR scenarios running through the real PairedHarness + Dual-Gate engine
PR_SCENARIOS: dict[str, dict[str, Any]] = {
    "104": {
        "id": "PR #104",
        "title": "refactor: clean parser upgrade under 25% cluster outage",
        "author": "@eval-eng",
        "change_summary": "Zero semantic bugs — running during an upstream HTTP 429 / container OOM storm.",
        "broken": False,
        "extra_timeout_prob": 0.0,
        "mode": "matched",
    },
    "105": {
        "id": "PR #105",
        "title": "perf: strip trailing whitespace in tool-output parser",
        "author": "@agent-dev",
        "change_summary": "Subtle semantic regression: drops trailing empty CSV fields on 2 of 6 edge cases.",
        "broken": True,
        "extra_timeout_prob": 0.0,
        "mode": "matched",
    },
    "106": {
        "id": "PR #106",
        "title": "prompt: add recursive self-reflection retry loop",
        "author": "@prompt-eng",
        "change_summary": "MNAR trap: passes every assertion when it finishes, but induces +40% candidate timeouts!",
        "broken": False,
        "extra_timeout_prob": 0.40,
        "mode": "matched",
    },
}


def _typed_runner(
    case: tuple[str, str, list[str]],
    seed: int,
    stream: str,
    broken: bool = False,
    extra_timeout_prob: float = 0.0,
) -> RunResult:
    import csv
    import io

    name, text, expected = case

    def _subject(c: tuple[str, str, list[str]], s: int) -> list[str]:
        if _legacy_infra(stream, s, name):
            # Deterministic realistic boundary fault subtype
            u = _hash_u01(f"kind:{stream}:{s}:{name}")
            if u < 0.45:
                raise ApiInfraError("HTTP 429 Too Many Requests (upstream rate limit)")
            if u < 0.80:
                raise SandboxInfraError("Container OOMKilled (exit code 137)")
            raise TimeoutInfraError("Tool execution wall-clock timeout (30.0s)")
        if extra_timeout_prob > 0.0 and _hash_u01(f"mnar:{s}:{name}") < extra_timeout_prob:
            raise TimeoutInfraError("Candidate step budget exceeded — recursive loop timeout (MNAR)")
        actual = next(csv.reader(io.StringIO(text, newline="")))
        if broken:
            while actual and actual[-1] == "":
                actual.pop()
        return actual

    return execute_with_boundary(_subject, lambda c, out: out == expected, case, seed)


def run_pr_evaluation(
    pr_id: str,
    mode: str = "matched",
    rerun_rounds: int = 0,
) -> dict[str, Any]:
    """Execute a full PR evaluation through PairedHarness + Dual-Gate policy."""
    if pr_id not in PR_SCENARIOS:
        raise KeyError(f"Unknown PR id: {pr_id}")
    spec = PR_SCENARIOS[pr_id]
    ls = "shared" if mode == "matched" else "reference"
    rs = "shared" if mode == "matched" else "candidate"
    case_items = [(c[0], c) for c in CASES]
    seeds = list(range(32))

    harness = PairedHarness(
        reference_fn=lambda c, s: _typed_runner(c, s, ls, broken=False, extra_timeout_prob=0.0),
        candidate_fn=lambda c, s: _typed_runner(
            c, s, rs, broken=spec["broken"], extra_timeout_prob=spec["extra_timeout_prob"]
        ),
        counterbalance=True,
    )

    rerun_meta: dict[str, Any] | None = None
    if rerun_rounds > 0:
        records, rerun_meta = harness.run_with_targeted_reruns(
            case_items, seeds, max_rerun_rounds=rerun_rounds
        )
    else:
        records = harness.run_suite(case_items, seeds)

    policy = GatePolicy(strict_zero_regressions=False, max_unresolved_rate=0.15, max_infra_delta=0.05)
    gate = evaluate_gate(records, policy)

    # Also compute what Legacy Naive Independent CI would have yelled on this exact PR
    legacy_harness = PairedHarness(
        reference_fn=lambda c, s: _typed_runner(c, s, "reference", broken=False, extra_timeout_prob=0.0),
        candidate_fn=lambda c, s: _typed_runner(
            c, s, "candidate", broken=spec["broken"], extra_timeout_prob=spec["extra_timeout_prob"]
        ),
        counterbalance=False,
    )
    legacy_recs = legacy_harness.run_suite(case_items, seeds)
    legacy_naive_flags = sum(1 for r in legacy_recs if r.naive_flag)

    # Per-case grid for the live visual heatmap (6 rows x 32 seeds)
    grid: dict[str, list[dict[str, Any]]] = {c[0]: [] for c in CASES}
    for r in records:
        grid[r.case_id].append(
            {
                "seed": r.seed,
                "case": r.case_id,
                "classification": r.classification,
                "naive_flag": r.naive_flag,
                "order": r.execution_order,
                "attempt": r.attempt,
                "ref_status": r.reference.status,
                "ref_output": r.reference.output,
                "ref_infra": r.reference.infra_kind,
                "ref_err": r.reference.error,
                "cand_status": r.candidate_run.status,
                "cand_output": r.candidate_run.output,
                "cand_infra": r.candidate_run.infra_kind,
                "cand_err": r.candidate_run.error,
            }
        )

    # Pick most illustrative pair for instant side-by-side diff spotlight
    spotlight = None
    for want in ("REGRESSION", "UNRESOLVED", "NO_REGRESSION"):
        found = next(
            (
                item
                for row in grid.values()
                for item in row
                if item["classification"] == want
                and (want != "UNRESOLVED" or item["cand_status"] == "INFRA")
            ),
            None,
        )
        if found:
            spotlight = found
            break

    return {
        "pr": spec,
        "mode": mode,
        "rerun_rounds": rerun_rounds,
        "gate": gate.to_dict(),
        "legacy_naive_independent_flags": legacy_naive_flags,
        "rerun_meta": rerun_meta,
        "cases": [c[0] for c in CASES],
        "grid": grid,
        "spotlight": spotlight,
    }


DASHBOARD_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>Paired Regression CI Gate — Live Console</title>
<style>
  * { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: #F7F5F0;
    --card: #FFFFFF;
    --border: #DDD7CB;
    --ink: #121A28;
    --ink2: #434D5E;
    --ink3: #6C7688;
    --red: #C8400E;
    --red-bg: #FDF1EC;
    --red-bd: #F0C2B0;
    --blue: #1D4ED8;
    --blue-bg: #EEF4FF;
    --blue-bd: #C4D8FA;
    --teal: #0F766E;
    --teal-bg: #EDFBF8;
    --teal-bd: #B2E4DA;
    --amber: #B45309;
    --amber-bg: #FEF7EB;
    --amber-bd: #F3D19C;
    --slate: #64748B;
    --slate-bg: #E8ECF2;
    --sans: "Avenir Next", -apple-system, BlinkMacSystemFont, "Helvetica Neue", sans-serif;
    --mono: "SF Mono", Menlo, Monaco, Consolas, monospace;
  }
  body {
    background: var(--bg);
    color: var(--ink);
    font-family: var(--sans);
    padding: 20px 28px 28px 28px;
    max-width: 1320px;
    margin: 0 auto;
  }
  .topbar {
    display: flex;
    justify-content: space-between;
    align-items: center;
    padding-bottom: 14px;
    border-bottom: 1.5px solid var(--border);
    margin-bottom: 16px;
  }
  .brand { display: flex; align-items: center; gap: 12px; }
  .dot-live {
    width: 11px; height: 11px; border-radius: 50%;
    background: var(--teal);
    box-shadow: 0 0 0 4px rgba(15,118,110,0.18);
  }
  .brand h1 { font-size: 20px; font-weight: 800; letter-spacing: -0.02em; }
  .brand-sub { font-family: var(--mono); font-size: 11.5px; color: var(--ink3); }

  .pr-tabs { display: grid; grid-template-columns: repeat(3, 1fr); gap: 12px; margin-bottom: 16px; }
  .pr-tab {
    background: var(--card);
    border: 1.5px solid var(--border);
    border-radius: 10px;
    padding: 12px 15px;
    cursor: pointer;
    text-align: left;
    transition: all 0.14s ease;
  }
  .pr-tab:hover { border-color: var(--blue); }
  .pr-tab.active {
    border-color: var(--blue);
    background: var(--blue-bg);
    box-shadow: 0 2px 10px rgba(29,78,216,0.10);
  }
  .pr-id { font-family: var(--mono); font-size: 11.5px; font-weight: 700; color: var(--blue); margin-bottom: 3px; }
  .pr-title { font-size: 14px; font-weight: 700; color: var(--ink); margin-bottom: 3px; }
  .pr-desc { font-size: 12px; color: var(--ink2); line-height: 1.35; }

  .controls {
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 12px;
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 11px 16px;
    margin-bottom: 16px;
    flex-wrap: wrap;
  }
  .btn-group { display: flex; gap: 8px; align-items: center; }
  button.btn {
    font-family: var(--mono);
    font-size: 12.5px;
    font-weight: 700;
    padding: 8px 14px;
    border-radius: 8px;
    border: 1.5px solid var(--border);
    background: var(--card);
    color: var(--ink);
    cursor: pointer;
    transition: all 0.12s;
  }
  button.btn:hover { background: #F1EFE9; }
  button.btn.primary { background: var(--blue); border-color: var(--blue); color: #fff; }
  button.btn.primary:hover { background: #1E40AF; }
  button.btn.amber { background: var(--amber); border-color: var(--amber); color: #fff; }
  button.btn.amber:hover { background: #92400E; }
  button.btn.active-mode { background: var(--ink); border-color: var(--ink); color: #fff; }
  button.btn:disabled { opacity: 0.45; cursor: not-allowed; }

  .gate-banner {
    display: grid;
    grid-template-columns: 1.45fr 1fr;
    gap: 14px;
    margin-bottom: 16px;
  }
  .gate-card {
    border-radius: 12px;
    padding: 16px 20px;
    border: 1.5px solid var(--border);
    background: var(--card);
    display: flex;
    justify-content: space-between;
    align-items: center;
    gap: 16px;
  }
  .gate-card.SHIP { background: var(--teal-bg); border-color: var(--teal-bd); border-left: 6px solid var(--teal); }
  .gate-card.BLOCK { background: var(--red-bg); border-color: var(--red-bd); border-left: 6px solid var(--red); }
  .gate-card.RERUN_UNRESOLVED { background: var(--amber-bg); border-color: var(--amber-bd); border-left: 6px solid var(--amber); }

  .gate-badge {
    font-family: var(--mono);
    font-size: 20px;
    font-weight: 800;
    padding: 8px 16px;
    border-radius: 8px;
    white-space: nowrap;
  }
  .gate-badge.SHIP { background: var(--teal); color: #fff; }
  .gate-badge.BLOCK { background: var(--red); color: #fff; }
  .gate-badge.RERUN_UNRESOLVED { background: var(--amber); color: #fff; }

  .naive-compare {
    background: var(--card);
    border: 1.5px solid var(--border);
    border-left: 5px solid var(--slate);
    border-radius: 12px;
    padding: 14px 18px;
    display: flex;
    flex-direction: column;
    justify-content: center;
  }

  .kpi-row {
    display: grid;
    grid-template-columns: repeat(5, 1fr);
    gap: 12px;
    margin-bottom: 16px;
  }
  .kpi {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 12px 14px;
  }
  .kpi-label { font-family: var(--mono); font-size: 10.5px; font-weight: 700; color: var(--ink3); text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 4px; }
  .kpi-val { font-family: var(--mono); font-size: 24px; font-weight: 800; color: var(--ink); line-height: 1.1; }
  .kpi-sub { font-family: var(--mono); font-size: 11px; color: var(--ink2); margin-top: 4px; }

  .main-grid {
    display: grid;
    grid-template-columns: 1.35fr 0.85fr;
    gap: 16px;
    margin-bottom: 16px;
  }
  .panel {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: 12px;
    padding: 16px 18px;
  }
  .panel-hdr {
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
  }
  .panel-title { font-size: 15px; font-weight: 700; color: var(--ink); }
  .legend { display: flex; gap: 12px; font-family: var(--mono); font-size: 11px; color: var(--ink2); }
  .leg-item { display: flex; align-items: center; gap: 5px; }
  .swatch { width: 11px; height: 11px; border-radius: 3px; display: inline-block; }

  .heatmap-row {
    display: grid;
    grid-template-columns: 88px repeat(32, 1fr) 54px;
    gap: 3px;
    align-items: center;
    margin-bottom: 6px;
  }
  .row-name { font-family: var(--mono); font-size: 12px; font-weight: 700; color: var(--ink); }
  .row-cnt { font-family: var(--mono); font-size: 11px; text-align: right; color: var(--ink2); }
  .tile {
    height: 22px;
    border-radius: 4px;
    cursor: pointer;
    transition: transform 0.08s ease;
    border: 1px solid rgba(0,0,0,0.06);
  }
  .tile:hover { transform: scale(1.22); z-index: 2; box-shadow: 0 2px 6px rgba(0,0,0,0.2); }
  .tile.selected { outline: 2.5px solid var(--ink); outline-offset: 1px; }
  .tile.NO_REGRESSION { background: #3B82F6; }
  .tile.REGRESSION { background: #C8400E; }
  .tile.UNRESOLVED { background: #CBD5E1; }
  .tile.IMPROVEMENT { background: #0F766E; }
  .tile.PERSISTENT_FAIL { background: #F59E0B; }
  .tile.rerun-resolved { box-shadow: inset 0 0 0 2px #0F766E; }

  .diff-box {
    background: #F4F1EA;
    border: 1px solid var(--border);
    border-radius: 8px;
    padding: 12px 14px;
    font-family: var(--mono);
    font-size: 12px;
    line-height: 1.55;
    margin-bottom: 10px;
  }
  .tag {
    display: inline-block;
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 700;
    padding: 2px 8px;
    border-radius: 999px;
  }
  .tag.PASS { background: var(--teal-bg); color: var(--teal); border: 1px solid var(--teal-bd); }
  .tag.ASSERT_FAIL { background: var(--red-bg); color: var(--red); border: 1px solid var(--red-bd); }
  .tag.INFRA { background: var(--slate-bg); color: #334155; border: 1px solid #CBD5E1; }

  .bottom-grid {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 16px;
  }
  .mini-bar-row {
    display: grid;
    grid-template-columns: 74px 1fr 118px;
    gap: 10px;
    align-items: center;
    margin-bottom: 7px;
    font-family: var(--mono);
    font-size: 11.5px;
  }
  .bar-track { height: 14px; background: #EEEAE0; border-radius: 4px; overflow: hidden; display: flex; }
  .bar-fill-red { background: var(--red); height: 100%; }
  .bar-fill-slate { background: #94A3B8; height: 100%; }
</style>
</head>
<body>
  <div class="topbar">
    <div class="brand">
      <div class="dot-live"></div>
      <div>
        <h1>Paired Regression CI Gate &middot; Live System Console</h1>
        <div class="brand-sub">Real-time Python stdlib execution (harness.py + stats.py) &middot; Synthetic controlled fixture &middot; 0 external deps</div>
      </div>
    </div>
    <div class="brand-sub" id="status-pill" style="background: var(--teal-bg); color: var(--teal); border: 1px solid var(--teal-bd); padding: 5px 11px; border-radius: 999px; font-weight: 700;">ENGINE READY</div>
  </div>

  <!-- 3 PR Scenarios -->
  <div class="pr-tabs">
    <button class="pr-tab active" data-pr="104" onclick="selectPR('104')">
      <div class="pr-id">PR #104 &middot; CLEAN UNDER OUTAGE</div>
      <div class="pr-title">Refactor parser during 25% API/OOM storm</div>
      <div class="pr-desc">Naive CI screams 37 false alarms. Paired Gate + targeted reruns ship cleanly.</div>
    </button>
    <button class="pr-tab" data-pr="105" onclick="selectPR('105')">
      <div class="pr-id">PR #105 &middot; SUBTLE REGRESSION</div>
      <div class="pr-title">Strip whitespace (drops trailing empty field)</div>
      <div class="pr-desc">100% precision localization on 2 broken cases; 0 ghost alerts on 4 healthy cases.</div>
    </button>
    <button class="pr-tab" data-pr="106" onclick="selectPR('106')">
      <div class="pr-id">PR #106 &middot; MNAR TIMEOUT BOMB</div>
      <div class="pr-title">Add recursive self-reflection loop</div>
      <div class="pr-desc">0 semantic regressions — yet Gate 2 catches +24 pp candidate timeout surge!</div>
    </button>
  </div>

  <!-- Controls -->
  <div class="controls">
    <div class="btn-group">
      <span style="font-family: var(--mono); font-size: 11.5px; color: var(--ink3); font-weight: 700;">COUPLING MODE:</span>
      <button class="btn active-mode" id="btn-matched" onclick="setMode('matched')">Matched CRN (&rho;=1)</button>
      <button class="btn" id="btn-independent" onclick="setMode('independent')">Independent (&rho;=0)</button>
    </div>
    <div class="btn-group">
      <button class="btn amber" id="btn-rerun" onclick="triggerRerun()">&#8635; Rerun ONLY UNRESOLVED Pairs (3 rounds)</button>
      <button class="btn primary" onclick="resetAndRun()">&#9654; Run Fresh Gate</button>
    </div>
  </div>

  <!-- Gate Decision Banner -->
  <div class="gate-banner">
    <div class="gate-card" id="gate-card">
      <div>
        <div style="font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--ink3); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px;" id="gate-pr-label">PR #104 &middot; DUAL-GATE CI VERDICT</div>
        <div style="font-size: 15px; font-weight: 700; color: var(--ink); margin-bottom: 4px;" id="gate-reason">Evaluating...</div>
        <div style="font-family: var(--mono); font-size: 11.5px; color: var(--ink2);" id="gate-sub">...</div>
      </div>
      <div class="gate-badge" id="gate-badge">...</div>
    </div>

    <div class="naive-compare">
      <div style="font-family: var(--mono); font-size: 11px; font-weight: 700; color: var(--ink3); text-transform: uppercase; letter-spacing: 0.08em; margin-bottom: 4px;">WHAT LEGACY NAIVE CI WOULD DO</div>
      <div style="font-size: 15px; font-weight: 700; color: var(--red);" id="naive-verdict">...</div>
      <div style="font-size: 12.5px; color: var(--ink2); margin-top: 3px;" id="naive-explain">...</div>
    </div>
  </div>

  <!-- 5 Telemetry KPIs -->
  <div class="kpi-row">
    <div class="kpi">
      <div class="kpi-label">Gate 1 &middot; Regressions</div>
      <div class="kpi-val" id="kpi-reg">-</div>
      <div class="kpi-sub" id="kpi-reg-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Gate 2 &middot; &Delta;P(INFRA) MNAR</div>
      <div class="kpi-val" id="kpi-mnar">-</div>
      <div class="kpi-sub" id="kpi-mnar-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Gate 3 &middot; UNRESOLVED</div>
      <div class="kpi-val" id="kpi-unres">-</div>
      <div class="kpi-sub" id="kpi-unres-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Coupling <span style="text-transform:none">&rho;</span> &amp; Power</div>
      <div class="kpi-val" id="kpi-rho">-</div>
      <div class="kpi-sub" id="kpi-rho-sub">-</div>
    </div>
    <div class="kpi">
      <div class="kpi-label">Targeted Rerun Savings</div>
      <div class="kpi-val" id="kpi-save">-</div>
      <div class="kpi-sub" id="kpi-save-sub">-</div>
    </div>
  </div>

  <!-- Heatmap + Pair Inspector -->
  <div class="main-grid">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">Live 192-Pair Execution Matrix (6 Cases &times; 32 Seeds &mdash; Click any tile)</div>
        <div class="legend">
          <span class="leg-item"><span class="swatch" style="background:#3B82F6"></span>NO_REG</span>
          <span class="leg-item"><span class="swatch" style="background:#C8400E"></span>REGRESSION</span>
          <span class="leg-item"><span class="swatch" style="background:#CBD5E1"></span>UNRESOLVED</span>
        </div>
      </div>
      <div id="heatmap-container"></div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">Raw Pair Diff &amp; Boundary Provenance</div>
        <span style="font-family: var(--mono); font-size: 11px; color: var(--ink3);" id="insp-meta">seed 0</span>
      </div>
      <div id="inspector"></div>
    </div>
  </div>

  <!-- Bottom Research Verification Panels -->
  <div class="bottom-grid">
    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">Partial Coupling Sweep (&rho; &isin; [0, 1], p = 0.25)</div>
        <span style="font-family: var(--mono); font-size: 11px; color: var(--blue);">LIVE FROM stats.py</span>
      </div>
      <div id="coupling-bars"></div>
    </div>

    <div class="panel">
      <div class="panel-hdr">
        <div class="panel-title">Stochastic Trap: "Retry Until Green" vs. pass^k</div>
        <span style="font-family: var(--mono); font-size: 11px; color: var(--red);">q = 0.30, k = 3</span>
      </div>
      <div id="retry-trap"></div>
    </div>
  </div>

<script>
let currentPR = "104";
let currentMode = "matched";
let currentReruns = 0;
let lastPayload = null;

async function loadPR() {
  document.getElementById("status-pill").textContent = "RUNNING HARNESS...";
  const res = await fetch(`/api/pr?id=${currentPR}&mode=${currentMode}&reruns=${currentReruns}`);
  const data = await res.json();
  lastPayload = data;
  renderAll(data);
  document.getElementById("status-pill").textContent = `VERIFIED (${data.gate.pairs} PAIRS)`;
}

function selectPR(pr) {
  currentPR = pr;
  currentReruns = 0;
  document.querySelectorAll(".pr-tab").forEach(el => {
    el.classList.toggle("active", el.dataset.pr === pr);
  });
  loadPR();
}

function setMode(mode) {
  currentMode = mode;
  currentReruns = 0;
  document.getElementById("btn-matched").classList.toggle("active-mode", mode === "matched");
  document.getElementById("btn-independent").classList.toggle("active-mode", mode === "independent");
  loadPR();
}

function triggerRerun() {
  currentReruns = 3;
  loadPR();
}

function resetAndRun() {
  currentReruns = 0;
  loadPR();
}

function renderAll(data) {
  const g = data.gate;
  const card = document.getElementById("gate-card");
  card.className = "gate-card " + g.decision;
  document.getElementById("gate-pr-label").textContent = `${data.pr.id} · ${data.mode.toUpperCase()} MODE · DUAL-GATE VERDICT`;
  document.getElementById("gate-reason").textContent = g.reasons.join("  |  ");
  document.getElementById("gate-sub").textContent =
    `Semantic McNemar p=${g.semantic_mcnemar_p.toExponential(2)} · MNAR ΔP(INFRA)=${(g.infra_delta*100).toFixed(1)}% (p=${g.infra_mcnemar_p.toExponential(2)})`;

  const badge = document.getElementById("gate-badge");
  badge.className = "gate-badge " + g.decision;
  badge.textContent = g.decision;

  // Legacy comparison
  const nf = data.legacy_naive_independent_flags;
  if (currentPR === "104") {
    document.getElementById("naive-verdict").textContent = `❌ BLOCKED — ${nf} False Alarms!`;
    document.getElementById("naive-explain").textContent = "Treats 37 upstream 429/OOM errors as broken code on a 100% clean PR.";
  } else if (currentPR === "105") {
    document.getElementById("naive-verdict").textContent = `⚠️ NOISY — ${nf} Flags (37 noise, 25 on clean cases)`;
    document.getElementById("naive-explain").textContent = "Lights up all 4 healthy CSV cases red, sending engineers to chase ghosts.";
  } else {
    document.getElementById("naive-verdict").textContent = `⚠️ Naive 3-label says: 0 REGRESSIONS`;
    document.getElementById("naive-explain").textContent = "Without Gate 2 (ΔP(INFRA)), candidate-induced timeouts hide inside UNRESOLVED!";
  }

  // KPIs
  const regEl = document.getElementById("kpi-reg");
  regEl.textContent = g.counts.REGRESSION;
  regEl.style.color = g.counts.REGRESSION > 0 ? "var(--red)" : "var(--teal)";
  document.getElementById("kpi-reg-sub").textContent =
    `95% CI [${(g.regression_ci_resolved[0]*100).toFixed(1)}%, ${(g.regression_ci_resolved[1]*100).toFixed(1)}%]`;

  const mnarEl = document.getElementById("kpi-mnar");
  mnarEl.textContent = `${g.infra_delta >= 0 ? "+" : ""}${(g.infra_delta*100).toFixed(1)}%`;
  mnarEl.style.color = g.infra_delta > 0.05 ? "var(--red)" : "var(--teal)";
  document.getElementById("kpi-mnar-sub").textContent =
    `Ref ${(g.ref_infra_rate*100).toFixed(1)}% → Cand ${(g.cand_infra_rate*100).toFixed(1)}%`;

  const unEl = document.getElementById("kpi-unres");
  unEl.textContent = `${g.unresolved_pairs} (${(g.unresolved_rate*100).toFixed(1)}%)`;
  unEl.style.color = g.unresolved_rate > 0.15 ? "var(--amber)" : "var(--teal)";
  document.getElementById("kpi-unres-sub").textContent = `Coverage floor ≤ 15.0%`;

  document.getElementById("kpi-rho").textContent = (g.empirical_rho >= 0 ? "+" : "") + g.empirical_rho.toFixed(3);
  document.getElementById("kpi-rho-sub").textContent = `${g.resolved_pairs} / ${g.pairs} resolved pairs`;

  if (data.rerun_meta) {
    document.getElementById("kpi-save").textContent = `${(data.rerun_meta.compute_saved_vs_full_rerun*100).toFixed(1)}%`;
    document.getElementById("kpi-save").style.color = "var(--blue)";
    document.getElementById("kpi-save-sub").textContent =
      `UNRES ${data.rerun_meta.initial_unresolved} → ${data.rerun_meta.final_unresolved} (${data.rerun_meta.total_pair_executions} runs)`;
  } else {
    document.getElementById("kpi-save").textContent = "—";
    document.getElementById("kpi-save").style.color = "var(--ink3)";
    document.getElementById("kpi-save-sub").textContent = "Click 'Rerun UNRESOLVED'";
  }

  document.getElementById("btn-rerun").disabled = g.unresolved_pairs === 0 || currentReruns > 0;

  // Render 192-pair heatmap
  const hc = document.getElementById("heatmap-container");
  hc.innerHTML = "";
  data.cases.forEach(cname => {
    const row = document.createElement("div");
    row.className = "heatmap-row";
    const items = data.grid[cname];
    const regCount = items.filter(x => x.classification === "REGRESSION").length;
    const unrCount = items.filter(x => x.classification === "UNRESOLVED").length;

    const lbl = document.createElement("div");
    lbl.className = "row-name";
    lbl.textContent = cname;
    row.appendChild(lbl);

    items.forEach(item => {
      const tile = document.createElement("div");
      tile.className = `tile ${item.classification}` + (item.attempt > 1 && item.classification !== "UNRESOLVED" ? " rerun-resolved" : "");
      tile.title = `${item.case} seed=${item.seed} -> ${item.classification} (attempt ${item.attempt})`;
      tile.onclick = () => showInspector(item, tile);
      row.appendChild(tile);
    });

    const cnt = document.createElement("div");
    cnt.className = "row-cnt";
    cnt.innerHTML = regCount > 0
      ? `<b style="color:var(--red)">${regCount} REG</b>`
      : `<span style="color:var(--ink3)">${unrCount} unres</span>`;
    row.appendChild(cnt);
    hc.appendChild(row);
  });

  if (data.spotlight) showInspector(data.spotlight, null);
}

function showInspector(item, tileEl) {
  document.querySelectorAll(".tile.selected").forEach(t => t.classList.remove("selected"));
  if (tileEl) tileEl.classList.add("selected");
  document.getElementById("insp-meta").textContent =
    `case=${item.case} · seed=${item.seed} · order=${item.order} · attempt=${item.attempt}`;

  const el = document.getElementById("inspector");
  el.innerHTML = `
    <div style="display:flex; justify-content:space-between; align-items:center; margin-bottom:10px;">
      <span style="font-size:13px; font-weight:700;">Paired Verdict:</span>
      <span class="tag ${item.classification === 'REGRESSION' ? 'ASSERT_FAIL' : (item.classification === 'NO_REGRESSION' ? 'PASS' : 'INFRA')}">${item.classification}</span>
    </div>
    <div class="diff-box">
      <div style="margin-bottom:6px;"><b>REFERENCE (left):</b> <span class="tag ${item.ref_status}">${item.ref_status}</span> ${item.ref_infra ? `<span style="color:var(--ink3)">[${item.ref_infra}]</span>` : ""}</div>
      <div style="color:var(--ink2); margin-bottom:10px;">output: ${JSON.stringify(item.ref_output)}${item.ref_err ? `<br/>error : ${item.ref_err}` : ""}</div>
      <div style="margin-bottom:6px;"><b>CANDIDATE (right):</b> <span class="tag ${item.cand_status}">${item.cand_status}</span> ${item.cand_infra ? `<span style="color:var(--red)">[${item.cand_infra}]</span>` : ""}</div>
      <div style="color:var(--ink2);">output: ${JSON.stringify(item.cand_output)}${item.cand_err ? `<br/>error : ${item.cand_err}` : ""}</div>
    </div>
    <div style="font-size:12.5px; color:var(--ink2); line-height:1.45;">
      <b>Naive binary flag:</b> <span style="font-family:var(--mono); font-weight:700; color:${item.naive_flag ? 'var(--red)' : 'var(--teal)'}">${item.naive_flag}</span><br/>
      ${item.classification === "UNRESOLVED"
        ? "Infrastructure fault intercepted at boundary before scoring — queued for UNRESOLVED-only rerun."
        : item.classification === "REGRESSION"
          ? "Confirmed semantic break with raw diff preserved. Strictly excluded from automatic retries."
          : "Both reference and candidate ran cleanly and matched specification."}
    </div>
  `;
}

async function loadBottomPanels() {
  const [cRes, rRes] = await Promise.all([fetch("/api/coupling"), fetch("/api/retry_trap")]);
  const cRows = await cRes.json();
  const rData = await rRes.json();

  const cb = document.getElementById("coupling-bars");
  cb.innerHTML = cRows.map(r => `
    <div class="mini-bar-row">
      <span>&rho; = ${r.rho_target.toFixed(2)}</span>
      <div class="bar-track">
        <div class="bar-fill-red" style="width:${(r.empirical_naive_fp_clean*200).toFixed(1)}%" title="Naive FP"></div>
        <div class="bar-fill-slate" style="width:${(r.empirical_unresolved_rate*100).toFixed(1)}%" title="UNRESOLVED"></div>
      </div>
      <span>FP ${(r.empirical_naive_fp_clean*100).toFixed(1)}% · U ${(r.empirical_unresolved_rate*100).toFixed(0)}%</span>
    </div>
  `).join("");

  const st = rData.stochastic_retry_trap;
  document.getElementById("retry-trap").innerHTML = `
    <div style="display:grid; grid-template-columns:1fr 1fr; gap:10px; margin-bottom:10px;">
      <div style="background:var(--red-bg); border:1px solid var(--red-bd); border-radius:8px; padding:10px 12px;">
        <div style="font-family:var(--mono); font-size:10.5px; color:var(--red); font-weight:700;">RETRY UNTIL GREEN (m=3)</div>
        <div style="font-family:var(--mono); font-size:24px; font-weight:800; color:var(--red);">${(st.empirical_retry_until_green_pass_rate*100).toFixed(1)}% pass</div>
        <div style="font-size:11.5px; color:var(--ink2);">Launders q=0.30 bug into green CI</div>
      </div>
      <div style="background:var(--teal-bg); border:1px solid var(--teal-bd); border-radius:8px; padding:10px 12px;">
        <div style="font-family:var(--mono); font-size:10.5px; color:var(--teal); font-weight:700;">HONEST PAIRED pass^3</div>
        <div style="font-family:var(--mono); font-size:24px; font-weight:800; color:var(--teal);">${(st.candidate_pass_hat_k*100).toFixed(1)}% pass</div>
        <div style="font-size:11.5px; color:var(--ink2);">Ref 100% → Cand ${(st.candidate_pass_hat_k*100).toFixed(1)}% (theo 34.3%)</div>
      </div>
    </div>
    <div style="font-family:var(--mono); font-size:11.5px; color:var(--ink2);">
      Rule enforced in harness.py: run_with_targeted_reruns() strictly refuses to re-execute ASSERT_FAIL pairs.
    </div>
  `;
}

loadPR();
loadBottomPanels();
</script>
</body>
</html>
"""


class DemoHandler(BaseHTTPRequestHandler):
    def log_message(self, format: str, *args: Any) -> None:
        return  # Keep stage terminal clean

    def _send_json(self, obj: Any, status: int = 200) -> None:
        raw = json.dumps(obj).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self) -> None:
        parsed = urllib.parse.urlparse(self.path)
        if parsed.path in ("/", "/index.html"):
            raw = DASHBOARD_HTML.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)
            return

        if parsed.path == "/api/pr":
            qs = urllib.parse.parse_qs(parsed.query)
            pr_id = qs.get("id", ["104"])[0]
            mode = qs.get("mode", ["matched"])[0]
            reruns = int(qs.get("reruns", ["0"])[0])
            try:
                self._send_json(run_pr_evaluation(pr_id, mode=mode, rerun_rounds=reruns))
            except KeyError as exc:
                self._send_json({"error": str(exc)}, status=404)
            return

        if parsed.path == "/api/coupling":
            self._send_json(experiment_partial_coupling(n_seeds=80))
            return

        if parsed.path == "/api/retry_trap":
            self._send_json(experiment_targeted_reruns_and_stochastic())
            return

        self._send_json({"error": "Not found"}, status=404)


def serve(host: str = "127.0.0.1", port: int = 8765, open_browser: bool = True) -> None:
    server = ThreadingHTTPServer((host, port), DemoHandler)
    url = f"http://{host}:{port}"
    print(f"\nPaired Regression CI Gate Console running at: {url}")
    print("Press Ctrl+C to stop.\n")
    if open_browser:
        threading.Timer(0.35, lambda: webbrowser.open(url)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopped.")
    finally:
        server.server_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Run local web console for paired-regression-harness.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()
    serve(host=args.host, port=args.port, open_browser=not args.no_browser)
