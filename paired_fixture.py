"""Synthetic protocol check, not a benchmark of agents or real CI failures.

Run: python3 paired_fixture.py --out results.json
Only Python's standard library is used. Faults below are deliberately injected.
"""
import argparse
import csv
import hashlib
import io
import json
from collections import Counter

CASES = [
    ("ordinary", "a,b", ["a", "b"]),
    ("trailing", "a,", ["a", ""]),
    ("quoted", '"a,b",c', ["a,b", "c"]),
    ("escaped", '"a""b",c', ['a"b', "c"]),
    ("multiline", '"a\nb",c', ["a\nb", "c"]),
    ("empty", ',"",', ["", "", ""]),
]


def run(case, seed, stream, broken=False):
    name, text, expected = case
    # Artificial transient failure before the parser is called, not inferred CI flakiness.
    key = f"{stream}:{seed}:{name}".encode()
    infra = hashlib.sha256(key).digest()[0] % 4 == 0
    if infra:
        return {"status": "INFRA", "output": None}
    actual = next(csv.reader(io.StringIO(text, newline="")))
    if broken:
        while actual and actual[-1] == "":
            actual.pop()
    return {"status": "PASS" if actual == expected else "ASSERT_FAIL", "output": actual}


def classify(left, right):
    if left["status"] != "PASS" or right["status"] == "INFRA":
        return "UNRESOLVED"
    return "REGRESSION" if right["status"] == "ASSERT_FAIL" else "NO_REGRESSION"


def experiment():
    results, records = {}, []
    for candidate in ("correct", "broken"):
        for mode in ("independent", "matched"):
            counts = Counter()
            naive = 0
            for seed in range(32):
                for case in CASES:
                    ls = "shared" if mode == "matched" else "reference"
                    rs = "shared" if mode == "matched" else "candidate"
                    left = run(case, seed, ls)
                    right = run(case, seed, rs, broken=candidate == "broken")
                    outcome = classify(left, right)
                    counts[outcome] += 1
                    naive_flag = left["status"] == "PASS" and right["status"] != "PASS"
                    naive += naive_flag
                    records.append({"candidate": candidate, "mode": mode, "seed": seed,
                                    "case": case[0], "reference": left, "candidate_run": right,
                                    "classification": outcome, "naive_flag": naive_flag})
            results[f"{candidate}/{mode}"] = {**dict(counts), "naive_flags": naive,
                                               "pairs": 192, "invocations": 384}
    # These checks protect the limited claims made in the README.
    assert results["correct/independent"]["naive_flags"] > 0
    assert results["correct/matched"].get("REGRESSION", 0) == 0
    assert results["correct/matched"]["naive_flags"] == 0
    assert results["broken/matched"].get("REGRESSION", 0) > 0
    assert results["broken/matched"].get("UNRESOLVED", 0) > 0
    assert all(sum(v.get(k, 0) for k in ("REGRESSION", "NO_REGRESSION", "UNRESOLVED")) == 192
               for v in results.values())
    for case in CASES:
        # Deterministic parser behavior, without injected infrastructure failure.
        assert next(csv.reader(io.StringIO(case[1], newline=""))) == case[2]
    return {"scope": "six synthetic CSV cases; 32 fixed seeds; no agent runs",
            "results": results, "records": records}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", default="results.json")
    args = parser.parse_args()
    result = experiment()
    with open(args.out, "w") as file:
        json.dump(result, file, indent=2)
    print(json.dumps(result["results"], indent=2))
