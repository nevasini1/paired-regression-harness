# Paired regression harness

Did the change break, or did the test environment fail?

When a check goes red after a change, a plain pass/fail result can't tell those
two apart. This is a small Python harness that can. It runs every test case
twice, once on a trusted reference and once on the candidate, and gives each
pair one of three labels.

| Label | Meaning |
|---|---|
| `REGRESSION` | The reference passed, and the candidate ran and failed its check. |
| `NO_REGRESSION` | Both passed. |
| `UNRESOLVED` | The reference didn't pass, or the candidate hit an infrastructure failure. There is no evidence either way. |

The whole rule:

```python
def classify(left, right):
    if left["status"] != "PASS" or right["status"] == "INFRA":
        return "UNRESOLVED"
    return "REGRESSION" if right["status"] == "ASSERT_FAIL" else "NO_REGRESSION"
```

## Run it

```bash
python3 paired_fixture.py --out results.json
```

It needs Python 3 and nothing else. The seeds are fixed, so you should get the
same numbers as the table below. Both raw outputs are kept for every pair in
`results.json`.

## What's in the test bed

- 6 CSV-parsing cases × 32 fixed seeds = 192 pairs per condition.
- Each run has a one-in-four chance of an injected infrastructure failure.
- The broken candidate drops trailing empty fields. That affects 2 of the 6
  cases, or 64 of the 192 pairs.
- In *independent* runs, the reference and candidate draw failures separately.
  In *matched* runs, they share one draw, so an environment failure hits both.

## Results

A naive flag means the reference passed and the candidate didn't.

| Candidate | Runs | Naive flags | `REGRESSION` | `NO_REGRESSION` | `UNRESOLVED` |
|---|---|---:|---:|---:|---:|
| Correct | Independent | 37 | 0 | 101 | 91 |
| Correct | Matched | 0 | 0 | 137 | 55 |
| Broken | Independent | 77 | 40 | 61 | 91 |
| Broken | Matched | 47 | 47 | 90 | 55 |

With independent runs, 37 of the naive flags are noise in both rows. With
matched runs, every flag is real. Matching doesn't find every break: of the 64
affected pairs, 47 are labeled `REGRESSION` and 17 stay `UNRESOLVED`.

## Limits

- The test bed is synthetic. There are no real agents or CI failures in it.
- Failures are injected and labeled perfectly. In a real system, telling an
  infrastructure failure from a wrong answer is the hard part.
- Perfect matching is an idealization. Real environments can only get close.

## AI assistance

OpenAI Codex was used to develop the protocol and generate the code. Claude
helped prepare this README.

## License

MIT. See [LICENSE](LICENSE).
