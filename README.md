# Grounding Desk

[![CI](https://github.com/Alive0103/grounding-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/Alive0103/grounding-desk/actions/workflows/ci.yml)

[简体中文](README.zh-CN.md) · [Workbench & API](docs/en/workbench.md) · [System design](docs/en/runtime.md) · [4-Layer deep dive](docs/en/architecture_deep_dive.md) · [Evaluation](docs/en/evaluation.md) · [6-Stage chain & WAL](docs/en/chain_audit_and_resilience.md) · [Compact-DSL](docs/en/compact_dsl_spec.md) · [Research & roadmap](RESEARCH_AND_FUTURE_DIRECTIONS.md)

**A local customer service sandbox for inspecting what an agent heard, which order it selected, and what it actually changed.** Try a refund, interrupt it with a question about another order, then resume. Compare two isolated order histories and look up the tool receipt behind each answer.

The interface is bilingual. The built-in conversations and rules use Chinese. A fresh checkout runs with synthetic orders and no API keys or GPU.

## Start here

With Python 3.12+, uv, Node.js 22.12+, npm and curl installed, run from the project root on macOS or Linux.

```sh
./dev.sh
```

Open [the workbench](http://127.0.0.1:5173). The first response is a standalone tracking example. Choose **申请价保** to see a ¥35 price adjustment on order `ORD-772B`. Select **确认提交** to apply it, then move the snapshot slider back one turn to inspect the offer before it was accepted. Moving the slider leaves the order unchanged.

For a terminal-only run, use the same entry point without a browser.

```sh
uv run --frozen gdesk chat --dsl '申请 ORD-772B 价保' '确认提交'
uv run --frozen gdesk chat --json '把 ORD-901A 换货成 RUN_BLK_43'
uv run --frozen gdesk journeys
uv run --frozen gdesk benchmark --output colab/outputs/replay
uv run --frozen gdesk protocol-b
uv run --frozen gdesk chain-audit
uv run --frozen gdesk crash-test --trials 100
uv run --frozen gdesk compact-dsl
```

The second dialogue requests a stock-locked size. Inspect its `whisper_card` for the information passed to a human. See the [workbench guide](docs/en/workbench.md) for event streaming and human wrap-up.

## What happens on a turn

![An input passes through the compiler, frame stack, scoped tools and receipt audit. Human handoff, isolated baseline and evaluation are separate paths.](docs/diagrams/architecture.svg)

| You can try | What to inspect |
| --- | --- |
| Return and refund, pickup, exchange | Reason, pickup window, freight deduction, inventory and write receipts |
| Change an address, cancel an order, claim a price adjustment | A fresh quote when terms change, and a separate confirmation before execution |
| Check tracking or a delayed refund | Carrier events and clearing status. An expedite request needs confirmation. |
| Interrupt, switch orders, transfer to a human | Active and suspended frames, stale buttons, silent AI turns and verified wrap-up fields |

The default compiler uses rules. The API stages both sandboxes on private copies, checks the session version and turn epoch, then publishes the accepted result. This is a single-process demo with in-memory data and a simulated staff identity. Keep it on loopback and use synthetic inputs.

## Evidence

![Rule and simulated baseline pass rates by repetition count and scenario round](docs/reports/benchmark.svg)

In the original 105 scripts ([Protocol A](docs/en/evaluation.md)), the rule runtime passed **67/105** on every repetition (`pass¹ = pass⁴ = pass⁸ = 63.8%`), while the simulated baseline achieved **51.8%** on `pass¹` and **7.6%** on `pass⁸`. Although the baseline matched more raw database end-states (`79.6%` vs `63.8%`), the [6-stage end-to-end chain audit](docs/reports/chain_attribution.md) (`澄清 → 选单 → 授权 → 重算 → 回执 → 转人工`) shows why: across 840 baseline runs, unconsented Turn-1 tool calls produced **237 wrong/unauthorized writes (`28.2%`)** and **50 duplicate writes (`6.0%`)**, whereas `GroundingDesk` recorded **0 wrong writes and 0 duplicate writes** (`32` clean protective consent/slot pauses + `6` omissions; see [case index](docs/reports/failures.md)).

| Suite / Resilience Dimension | `GroundingDesk` | `NaiveReAct` Baseline | Reference & Artifact |
| --- | ---: | ---: | --- |
| **105 EDD · Protocol A** (fixed-turn replay, `pass⁸`) | **67/105 (`63.8%`)** · `0` wrong writes | `7.6%` `pass⁸` · `237/840` wrong writes | [`benchmark.json`](src/grounding_desk/reports/benchmark.json) · [`chain_attribution.md`](docs/reports/chain_attribution.md) |
| **105 EDD · Protocol B** (outward-only symmetric consent) | **102/105 (`97.1%`)** full · **103/105 (`98.1%`)** DB · `0` unauth writes | `54/105` full · `51` unauth writes | [`crash_and_protocol_b.md`](docs/reports/crash_and_protocol_b.md) · [`protocol_comparison.json`](src/grounding_desk/reports/protocol_comparison.json) |
| **16 Multi-Turn Transaction Journeys** (all 6 stages) | **16/16 (`100.0%`)** | **0/16 (`0.0%`)** (`6/16` raw DB) | [`transactions.md`](docs/reports/transactions.md) · [`examples/transactions.py`](examples/transactions.py) |
| **4-Cut-Point Durable WAL Crash Recovery** (`CUT_1..CUT_4` + `os._exit(9)`) | **100/100 (`100.0%`)** · `0` dup · `0` orphan (`2.07 ms` mean) | — | [`crash_reconciler.py`](src/grounding_desk/storage/crash_reconciler.py) · [`crash_recovery.json`](src/grounding_desk/reports/crash_recovery.json) |
| **Compact Command Wire DSL** (`1,320` `train + heldout` pairs) | **1,320/1,320 (`100.0%`)** lossless AST · **`170.9 → 24.4` tok (`7.00×` slim / `34.8` full)** | — | [`compact_dsl_spec.md`](docs/en/compact_dsl_spec.md) · [`compact_dsl.md`](docs/reports/compact_dsl.md) |

The [16 transaction dialogues](docs/reports/transactions.md) exercise complete 2PC transactions, changed terms, weak affirmation vs. explicit consent, cancellation, and handoff. For the Colab T4 Qwen experiment, see [the training report](docs/reports/qwen.md) and [reproduction guide](docs/en/training.md). The workbench never loads model weights automatically.

### Matched Qwen replays

[LoRA v2 on the same T4](docs/reports/round2.md) raised strict passes from **23 to 45 of 105** on the fixed scripts and from **7 to 15 of 16** on the transaction scripts. The fixed scripts produced no writes and six v2 cases still selected a wrong order. The original held-out command score fell from 105 to 102 of 120. The rule compiler stays active by default. In **Training → Original cases**, select **Regressed** to inspect the two cases that v2 lost.

![Held-out commands and business results by model](docs/reports/paired.svg)

## Project map

- [Session runtime](src/grounding_desk/runtime.py), [scoped actions](src/grounding_desk/actions.py), [Compact-DSL codec](src/grounding_desk/compiler/compact_dsl.py), and [4-cut-point WAL reconciler](src/grounding_desk/storage/crash_reconciler.py)
- [FastAPI service](src/grounding_desk/api.py) (with snapshot forking & live fault injection) and [Vue 3 workbench](web/src/App.vue) ([Chain & Resilience explorer](web/src/ResiliencePanel.vue))
- [Scenario suite](src/grounding_desk/edd/scenarios.py), [scorer](src/grounding_desk/edd/evaluator.py), [Protocol B consent auditor](src/grounding_desk/edd/consent_protocol.py), [6-stage chain auditor](src/grounding_desk/edd/chain_audit.py), and [reports](docs/reports)
- Deep-dive specs: [4-Layer Architecture](docs/en/architecture_deep_dive.md) · [6-Stage Chain & WAL Resilience](docs/en/chain_audit_and_resilience.md) · [Compact-DSL Grammar](docs/en/compact_dsl_spec.md) · [Empirical Findings & Future Roadmap](RESEARCH_AND_FUTURE_DIRECTIONS.md)
- Editable diagrams for [system architecture](docs/diagrams/architecture.svg) ([draw.io](docs/diagrams/architecture.drawio) · [Excalidraw](docs/diagrams/architecture.excalidraw)) and [6-stage chain & WAL state machine](docs/diagrams/six_stage_chain_and_wal.svg) ([draw.io](docs/diagrams/six_stage_chain_and_wal.drawio) · [Excalidraw](docs/diagrams/six_stage_chain_and_wal.excalidraw))
- [Apache 2.0 project license](LICENSE). Base model weights are a separate dependency.
