"""Command-line entry points for the sandbox, HTTP server and seeded EDD benchmark."""

import argparse
import json
import os
import sys
from pathlib import Path

from .compiler import DeterministicHybridDUCompiler, GeminiDUCompiler, VLLMHttpDUCompiler
from .edd.evaluator import EDDEvaluator
from .runtime import GroundingDesk, HUMAN
from .sandbox.domain_db import SandboxCommerceDB
from .sandbox.naive_react_agent import NaiveReActBaselineAgent

REPORTS = Path(__file__).parent / "reports"


def compiler(name):
    if name == "vllm":
        return VLLMHttpDUCompiler(
            base_url=os.getenv("GDESK_VLLM_URL", "http://localhost:8000/v1"),
            model=os.environ["GDESK_MODEL"], timeout_s=60, fallback_on_error=False,
        )
    if name == "gemini":
        return GeminiDUCompiler(model=os.environ["GDESK_MODEL"], api_key=os.environ["GEMINI_API_KEY"])
    return DeterministicHybridDUCompiler()


def chat(args):
    desk = GroundingDesk(SandboxCommerceDB.create_seeded(), compiler=compiler(args.compiler))
    if not args.turn and sys.stdin.isatty():
        print("本地沙盒 · 按回车发送，输入 /quit 退出。")
    choices = {}
    for line in args.turn or sys.stdin:
        text = line.strip()
        if text == "/quit":
            break
        if not text:
            continue
        out = desk.step(choices.get(text, text))
        choices = {button["label"]: button["payload"] for button in out.buttons}
        print(out.model_dump_json() if args.json else out.reply_text)
        if not args.json:
            for button in out.buttons:
                print(f"  · {button['label']}")
        if desk.ownership in HUMAN:
            if not args.json:
                print(*out.whisper_card.three_line_summary, sep="\n")
            break


def benchmark(args):
    evaluator = EDDEvaluator()
    reports = {}
    for key, agent in [("grounded", GroundingDesk), ("baseline", NaiveReActBaselineAgent)]:
        report = evaluator.evaluate(agent, agent_name=agent.__name__, seed=args.seed)
        print(report.format_rich_table())
        reports[key] = report.model_dump(mode="json", exclude={"scenario_summaries"})
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"{key}.json").write_text(report.model_dump_json(indent=2) + "\n")
    if args.output:
        (args.output / "benchmark.json").write_text(
            json.dumps({"seed": args.seed, **reports}, indent=2, ensure_ascii=False) + "\n"
        )


def main():
    p = argparse.ArgumentParser(prog="gdesk")
    sub = p.add_subparsers(dest="command", required=True)
    dialog = sub.add_parser("chat", help="interactive sandbox, or pass one or more turns")
    dialog.add_argument("turn", nargs="*")
    dialog.add_argument("--json", action="store_true")
    dialog.add_argument("--compiler", choices=("hybrid", "vllm", "gemini"), default="hybrid")
    bench = sub.add_parser("benchmark", help="compare both agents on 105 × 8 seeded replays")
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--output", type=Path)
    server = sub.add_parser("serve", help="serve the local FastAPI sandbox")
    server.add_argument("--port", type=int, default=8765)
    args = p.parse_args()
    if args.command == "serve":
        import uvicorn
        uvicorn.run("grounding_desk.api:app", host="127.0.0.1", port=args.port)
    elif args.command == "benchmark":
        benchmark(args)
    else:
        chat(args)


if __name__ == "__main__":
    main()
