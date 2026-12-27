# Grounding Desk

[简体中文](README.zh-CN.md) · [Workbench & API](docs/en/workbench.md) · [System design](docs/en/runtime.md) · [Evaluation](docs/en/evaluation.md) · [Research plan](RESEARCH_AND_FUTURE_DIRECTIONS.md)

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
uv run --frozen gdesk chat '申请 ORD-772B 价保' '确认提交'
uv run --frozen gdesk chat --json '把 ORD-901A 换货成 RUN_BLK_43'
uv run --frozen gdesk benchmark --output colab/outputs/replay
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

In the original 105 scripts, the rule runtime passed **67/105** on every repetition. The simulated baseline achieved **51.8%** on pass¹ and **7.6%** on pass⁸. It matched more expected database end states (79.6% vs 63.8%). All 38 rule misses ended without a required write. The [case index](docs/reports/failures.md) distinguishes outstanding confirmations from missing details and interrupted drafts.

The [16 additional dialogues](docs/reports/transactions.md) exercise complete transactions, changed terms, cancellation and handoff. They have separate scores. For the actual Qwen experiment, see [the training report](docs/reports/qwen.md) and [reproduction guide](docs/en/training.md). The workbench never loads model weights automatically.

## Project map

- [Session runtime](src/grounding_desk/runtime.py) and [scoped actions](src/grounding_desk/actions.py)
- [FastAPI service](src/grounding_desk/api.py) and [Vue 3 workbench](web/src/App.vue)
- [Scenario suite](src/grounding_desk/edd/scenarios.py), [scorer](src/grounding_desk/edd/evaluator.py) and [reports](docs/reports)
- Editable diagrams for [draw.io](docs/diagrams/architecture.drawio) and [Excalidraw](docs/diagrams/architecture.excalidraw)
- [Apache 2.0 project license](LICENSE). Base model weights are a separate dependency.
