# Reading the evaluation

[中文](../zh/evaluation.md) · [Summary JSON](../../src/grounding_desk/reports/benchmark.json) · [Case index](../reports/failures.md) · [6-Stage chain audit](../reports/chain_attribution.md) · [Protocol B & WAL crash report](../reports/crash_and_protocol_b.md) · [Qwen experiment](../reports/qwen.md)

## Denominators and scoring

The [105 scripts](../../src/grounding_desk/edd/scenarios.py) span five rounds of 21 cases. Each agent starts with its own copy of the same business data. Eight trials per case and agent produce 1,680 replays at seed 42. The evaluator checks final state, side effects, entity references, context and handoff requirements. The simulator binds each human wrap-up to the trial's session ID. The original scenarios and expected assertions are unchanged.

| Measure | Grounding Desk rules | Simulated Naive ReAct |
| --- | ---: | ---: |
| Passed all checks | 536/840 | 435/840 |
| Matched terminal DB assertions | 536/840 | 669/840 |
| Ungrounded entities | 0 | 54 |
| Trials with a cross-order leak | 0/840 | 48/840 |
| Trials with a duplicate write | 0/840 | 50/840 |
| Handoff checks passed | 168/168 | 77/168 |
| pass¹ / pass⁴ / pass⁸ | 63.8% / 63.8% / 63.8% | 51.8% / 14.3% / 7.6% |

**passᵏ estimates the probability that all k selected trials pass.** With c successes in eight trials, the per-scenario estimator is `C(c,k) / C(8,k)`, or zero when c < k. The report averages over scenarios. The deterministic agent repeats the same results, so its three values coincide. It passed 17, 11, 5, 13 and 21 cases across the five rounds.

![Pass rate by repetition count and round](../reports/benchmark.svg)

## Why the database and overall rankings differ

A premature write can satisfy a terminal-state expectation while failing another check. The [simulated baseline](../../src/grounding_desk/sandbox/naive_react_agent.py) uses explicit probabilities for premature submission, duplicate writes and other faults. The comparison characterizes these two implementations on these scripts. It cannot establish the reliability of ReAct models in general.

Of the 38 rule misses, 22 awaited approval, 10 lacked a return method, four needed to resume a draft after a status inquiry, one needed a reason and one needed a full address. In R1-19 the user supplied only a city and attempted to set a fee waiver. The agent quoted ¥15 and asked for the street address. The evaluator expected an updated city and counted a miss. R2-01 and R2-03 involve two operations each, where the finishing order affects final slot checks. See the [case-by-case analysis](../reports/failures.md).

## Reproduce

```sh
uv run --frozen gdesk benchmark --output colab/outputs/replay
uv run --frozen gdesk protocol-b
uv run --frozen gdesk chain-audit
uv run --frozen gdesk crash-test --trials 100
uv run --frozen python examples/misses.py R1-19 R2-03
uv run --frozen python examples/transactions.py
```

The first command saves `grounded.json`, `baseline.json` and `benchmark.json`, with trial verdicts in the first two. `gdesk protocol-b` runs the outward-only symmetric interactive consent comparison (`102/105` full pass, `103/105` terminal DB match, `0` unauthorized writes on `GroundingDesk`; see [Protocol B & WAL Crash Report](../reports/crash_and_protocol_b.md)). `gdesk chain-audit` audits all six stages (`Clarification → Selection → Authorization → Recomputation → Receipt → Handoff`) across the 105 scenarios and 16 journeys (see [6-Stage Chain Attribution](../reports/chain_attribution.md) and [Resilience Deep Dive](chain_audit_and_resilience.md)). `gdesk crash-test` exercises `CUT_1..CUT_4` durable WAL crash reconciliation (`100/100` recovered, `0` duplicates). Omit IDs from `examples/misses.py` to group all Protocol-A misses in independent sandboxes. `examples/transactions.py` writes [16 supplemental transcripts](../reports/transactions.md); neither supplemental protocol alters the original 105-scenario Protocol-A scores.

Copy a new `benchmark.json` into `src/grounding_desk/reports/` to update the UI. Run `uv run --frozen --extra dev python examples/benchmark_chart.py` to redraw the plots.

## Limits

- Handoff quality is a proxy based on required fields, summary length, escalation code and AI silence on designated turns. No customers were surveyed.
- Zero observed leaks, duplicates or ungrounded IDs apply to this sample. Many expected writes never occurred. Read the completed transactions too.
- The simulator invokes `step` directly with burst and interruption flags. It does not measure live HTTP concurrency, packet timing or multi-process consistency.
- The default runtime does not load persistent long-term memory. This suite cannot establish memory-merge quality. The Qwen business evaluation pairs at most one run per case and reports no pass⁴ or pass⁸.
