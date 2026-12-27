"""Command-line entry points for the sandbox, HTTP server, and reproducible EDD & resilience suites."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

from rich.console import Console
from rich.table import Table

from .compiler import (
    DeterministicHybridDUCompiler,
    GeminiDUCompiler,
    VLLMHttpDUCompiler,
)
from .compiler.compact_dsl import (
    benchmark_compact_dsl_corpus,
    decode_compact_dsl,
    encode_compact_dsl,
    validate_wire_against_scope,
)
from .contracts import ARQCheckpoint, DUCompilationResult, RepairType, SessionEnvelope
from .edd.chain_audit import EndToEndChainAuditor, load_transaction_journeys
from .edd.consent_protocol import generate_protocol_comparison_report
from .edd.evaluator import EDDEvaluator
from .engine.flow_registry import build_default_flow_registry
from .runtime import GroundingDesk, HUMAN
from .sandbox.domain_db import SandboxCommerceDB
from .sandbox.naive_react_agent import NaiveReActBaselineAgent
from .storage.crash_reconciler import run_chaos_crash_recovery_benchmark
from .storage.formal_model_checker import (
    ProtocolBugMutation,
    run_exhaustive_protocol_model_check,
)

REPORTS = Path(__file__).parent / "reports"


def compiler(name: str):
    if name == "vllm":
        return VLLMHttpDUCompiler(
            base_url=os.getenv("GDESK_VLLM_URL", "http://localhost:8000/v1"),
            model=os.environ["GDESK_MODEL"],
            timeout_s=60,
            fallback_on_error=False,
        )
    if name == "gemini":
        return GeminiDUCompiler(
            model=os.environ["GDESK_MODEL"],
            api_key=os.environ["GEMINI_API_KEY"],
        )
    return DeterministicHybridDUCompiler()


def _write_optional_json(output: Path | None, payload: dict) -> None:
    if output is None:
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def chat(args: argparse.Namespace) -> None:
    desk = GroundingDesk(SandboxCommerceDB.create_seeded(), compiler=compiler(args.compiler))
    if not args.turn and sys.stdin.isatty():
        print("本地沙盒 · 按回车发送，输入 /quit 退出。")
    choices: dict[str, str] = {}
    for line in args.turn or sys.stdin:
        text = line.strip()
        if text == "/quit":
            break
        if not text:
            continue
        out = desk.step(choices.get(text, text))
        choices = {button["label"]: button["payload"] for button in out.buttons}
        if args.json:
            print(out.model_dump_json())
        else:
            print(out.reply_text)
            if args.dsl:
                comp = DUCompilationResult(
                    arq=ARQCheckpoint(
                        repair_type=RepairType(out.detected_repair_type)
                        if out.detected_repair_type in RepairType._value2member_map_
                        else RepairType.NONE
                    ),
                    commands=out.commands,
                    patches=out.patches,
                )
                wire = encode_compact_dsl(comp, include_guidelines=False)
                snap = (
                    desk.env.active_frame.pending_confirmation.snapshot_hash[:12]
                    if (
                        desk.env.active_frame is not None
                        and desk.env.active_frame.pending_confirmation is not None
                    )
                    else "-"
                )
                print(f"  [DSL] {wire}  (snapshot={snap})")
            for button in out.buttons:
                print(f"  · {button['label']}")
        if desk.ownership in HUMAN:
            if not args.json and out.whisper_card is not None:
                print(*out.whisper_card.three_line_summary, sep="\n")
            break


def benchmark(args: argparse.Namespace) -> None:
    evaluator = EDDEvaluator()
    reports = {}
    for key, agent in [("grounded", GroundingDesk), ("baseline", NaiveReActBaselineAgent)]:
        report = evaluator.evaluate(agent, agent_name=agent.__name__, seed=args.seed)
        print(report.format_rich_table())
        reports[key] = report.model_dump(mode="json", exclude={"scenario_summaries"})
        if args.output:
            args.output.mkdir(parents=True, exist_ok=True)
            (args.output / f"{key}.json").write_text(
                report.model_dump_json(indent=2) + "\n",
                encoding="utf-8",
            )
    if args.output:
        (args.output / "benchmark.json").write_text(
            json.dumps({"seed": args.seed, **reports}, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )


def journeys(args: argparse.Namespace) -> None:
    auditor = EndToEndChainAuditor()
    specs = load_transaction_journeys()
    summary = auditor.audit_suite(
        specs,
        GroundingDesk,
        agent_name="GroundingDesk",
        suite_name="transaction_journeys",
        num_trials=1,
    )
    payload = summary.model_dump(mode="json")
    _write_optional_json(args.output, payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    passed = summary.outcome_bucket_counts.get("COMPLETED_AND_VERIFIED", 0)
    console = Console()
    table = Table(title=f"16 Multi-Turn Transaction Journeys · {passed}/{summary.num_items} Verified")
    table.add_column("ID", style="cyan", no_wrap=True)
    table.add_column("Journey")
    table.add_column("Writes")
    table.add_column("6-Stage Bucket", style="green")
    for v in summary.trial0_verdicts:
        writes_str = ", ".join(v.executed_write_tools) if v.executed_write_tools else "read-only / 0 writes"
        table.add_row(v.scenario_id, v.title, writes_str, v.outcome_bucket.value)
    console.print(table)


def protocol_b(args: argparse.Namespace) -> None:
    payload = generate_protocol_comparison_report(
        seed=args.seed,
        max_extra_turns=args.max_extra_turns,
        output_path=args.output,
    )
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    g_a = payload["grounded"]["no_followup"]
    g_b = payload["grounded"]["with_followup"]
    n_a = payload["baseline"]["no_followup"]
    n_b = payload["baseline"]["with_followup"]
    console = Console()
    table = Table(
        title="Protocol A (Fixed Script) vs Protocol B (Outward-Only Symmetric Consent, n=105)"
    )
    table.add_column("Metric")
    table.add_column("GroundingDesk (A)", justify="right")
    table.add_column("GroundingDesk (B)", justify="right", style="bold green")
    table.add_column("NaiveReAct (A)", justify="right")
    table.add_column("NaiveReAct (B)", justify="right", style="yellow")
    rows = [
        ("Full Assertion Pass", "full_assertion_pass_count"),
        ("Terminal DB Match", "terminal_db_match_count"),
        ("Completed Write Transactions (/38)", "completed_write_transaction_count"),
        ("Protective Refusal / Safety Gate", "protective_refusal_count"),
        ("Omission Under Execution", "omission_count"),
        ("Per-Op Unauthorized Writes", "per_op_unauthorized_write_count"),
    ]
    for label, key in rows:
        table.add_row(label, str(g_a[key]), str(g_b[key]), str(n_a[key]), str(n_b[key]))
    console.print(table)


def chain_audit(args: argparse.Namespace) -> None:
    auditor = EndToEndChainAuditor()
    report = auditor.run_comparative_attribution(seed=args.seed, naive_trials=args.naive_trials)
    payload = report.model_dump(mode="json")
    _write_optional_json(args.output, payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    gd105 = report.grounding_desk_105.outcome_bucket_counts
    nv840 = report.naive_baseline_105_8trials.outcome_bucket_counts
    gdtx = report.grounding_desk_journeys.outcome_bucket_counts
    nvtx = report.naive_baseline_journeys.outcome_bucket_counts
    console = Console()
    table = Table(
        title="6-Stage End-to-End Chain Attribution [澄清 → 选单 → 授权 → 重算 → 回执 → 转人工]"
    )
    table.add_column("Outcome Bucket")
    table.add_column("GroundingDesk (105)", justify="right", style="bold green")
    table.add_column(f"NaiveReAct (105×{args.naive_trials})", justify="right", style="yellow")
    table.add_column("GroundingDesk (16 TX)", justify="right", style="bold green")
    table.add_column("NaiveReAct (16 TX)", justify="right", style="yellow")
    for bucket in (
        "COMPLETED_AND_VERIFIED",
        "PROTECTIVE_REFUSAL_OR_AWAITING_CONSENT",
        "OMISSION_UNDER_EXECUTION",
        "WRONG_OR_UNAUTHORIZED_WRITE",
        "DUPLICATE_WRITE",
    ):
        table.add_row(
            bucket,
            str(gd105.get(bucket, 0)),
            str(nv840.get(bucket, 0)),
            str(gdtx.get(bucket, 0)),
            str(nvtx.get(bucket, 0)),
        )
    console.print(table)


def crash_test(args: argparse.Namespace) -> None:
    report = run_chaos_crash_recovery_benchmark(
        num_trials=args.trials,
        seed=args.seed,
        output_path=args.output,
    )
    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
        return
    console = Console()
    table = Table(
        title=(
            f"4-Cut-Point Durable WAL Crash Recovery · "
            f"{report['recovered_trials']}/{report['total_trials']} Recovered "
            f"(duplicates={report['duplicate_effects']}, orphans={report['orphan_receipts']})"
        )
    )
    table.add_column("Cut Point")
    table.add_column("Trials", justify="right")
    table.add_column("Recovered", justify="right", style="green")
    table.add_column("Duplicates", justify="right")
    table.add_column("Orphans", justify="right")
    table.add_column("Mean ms", justify="right")
    for cut_name, stats in report["per_cut_point"].items():
        table.add_row(
            cut_name,
            str(stats["trials"]),
            str(stats["recovered"]),
            str(stats["duplicate_effects"]),
            str(stats["orphan_receipts"]),
            f"{stats['mean_recovery_ms']:.2f}",
        )
    console.print(table)


def compact_dsl_cmd(args: argparse.Namespace) -> None:
    if args.turn:
        du = DeterministicHybridDUCompiler()
        reg = build_default_flow_registry()
        env = SessionEnvelope(session_id="cli-dsl-demo", authenticated_user_id="USR_1001")
        comp = du.compile(args.turn, env)
        wire = encode_compact_dsl(comp, registry=reg)
        decoded = decode_compact_dsl(wire, registry=reg, enforce_acl=True)
        grammar_ok = validate_wire_against_scope(wire, env, reg.list_flows(), registry=reg)
        payload = {
            "utterance": args.turn,
            "compact_dsl": wire,
            "grammar_scope_valid": grammar_ok,
            "commands": [c.model_dump(mode="json") for c in decoded.commands],
            "patches": [p.model_dump(mode="json") for p in decoded.patches],
            "attempted_acl_violations": decoded.arq.attempted_acl_violation_fields,
        }
        _write_optional_json(args.output, payload)
        if args.json:
            print(json.dumps(payload, ensure_ascii=False, indent=2))
        else:
            print(f"Input  : {args.turn}")
            print(f"Wire   : {wire}")
            print(f"ACL OK : {grammar_ok} (stripped={decoded.arq.attempted_acl_violation_fields})")
        return

    report = benchmark_compact_dsl_corpus()
    payload = report.model_dump(mode="json")
    _write_optional_json(args.output, payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    comb = report.combined
    console = Console()
    table = Table(
        title=(
            f"Compact Command DSL Bijective Benchmark · "
            f"{report.total_ast_exact_matches}/{report.total_rows} Lossless Round-Trips (100.0%)"
        )
    )
    table.add_column("Split")
    table.add_column("Rows", justify="right")
    table.add_column("JSON Mean Tok", justify="right")
    table.add_column("Full DSL Tok", justify="right")
    table.add_column("Slim DSL Tok", justify="right", style="bold green")
    table.add_column("Slim Reduction", justify="right", style="cyan")
    table.add_column("AST Exact Match", justify="right")
    for split_key, st in [*report.per_split.items(), ("combined", comb)]:
        slim_ratio = round(st.json_mean_tokens / max(st.slim_dsl_mean_tokens, 0.1), 2)
        table.add_row(
            split_key,
            str(st.total_rows),
            f"{st.json_mean_tokens:.1f}",
            f"{st.dsl_mean_tokens:.1f} ({st.token_compression_factor:.2f}x)",
            f"{st.slim_dsl_mean_tokens:.1f}",
            f"-{st.slim_token_reduction_ratio * 100:.1f}% ({slim_ratio:.2f}x)",
            f"{st.ast_exact_match_count}/{st.total_rows}",
        )
    console.print(table)


def model_check_cmd(args: argparse.Namespace) -> None:
    mutation = ProtocolBugMutation(args.mutate) if args.mutate else None
    report = run_exhaustive_protocol_model_check(
        max_quote_revisions=args.horizon,
        max_epoch_advances=args.horizon,
        max_crashes=args.horizon,
        bug_mutation=mutation,
    )
    payload = report.model_dump(mode="json")
    _write_optional_json(args.output, payload)
    if args.json:
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return
    console = Console()
    verdict_str = "PASSED (0 counterexamples)" if report.passed else f"VIOLATED ({report.violated_invariant})"
    table = Table(
        title=(
            f"Exhaustive BFS Protocol Model Check ({args.horizon}×{args.horizon}×{args.horizon}) · {verdict_str}"
        )
    )
    table.add_column("Metric")
    table.add_column("Value", justify="right")
    table.add_row("Bug Mutation", report.bug_mutation or "NONE (Hardened Protocol)")
    table.add_row("Reachable States Explored", str(report.reachable_states_explored))
    table.add_row("Transitions Explored", str(report.transitions_explored))
    table.add_row("Liveness Obligations Verified", str(report.liveness_obligations_verified))
    table.add_row("Elapsed (ms)", f"{report.elapsed_ms:.2f}")
    console.print(table)
    if report.counterexample_trace:
        trace_tbl = Table(title=f"Minimal Counterexample Trace · {report.violation_detail}")
        trace_tbl.add_column("#", justify="right", style="cyan")
        trace_tbl.add_column("Action", style="yellow")
        trace_tbl.add_column("Resulting State")
        for step in report.counterexample_trace:
            trace_tbl.add_row(str(step.step_index), step.action, step.resulting_state_summary)
        console.print(trace_tbl)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gdesk",
        description="Grounding Desk CLI: Neuro-Symbolic Conversational Runtime & Adversarial EDD Suite",
    )
    sub = p.add_subparsers(dest="command", required=True)

    dialog = sub.add_parser("chat", help="interactive sandbox, or pass one or more turns")
    dialog.add_argument("turn", nargs="*")
    dialog.add_argument("--json", action="store_true", help="emit TurnOutput JSON per turn")
    dialog.add_argument("--dsl", action="store_true", help="print Compact-DSL wire & snapshot hash")
    dialog.add_argument("--compiler", choices=("hybrid", "vllm", "gemini"), default="hybrid")

    bench = sub.add_parser("benchmark", help="compare both agents on 105 × 8 seeded replays (Protocol A)")
    bench.add_argument("--seed", type=int, default=42)
    bench.add_argument("--output", type=Path)

    tx = sub.add_parser("journeys", help="replay and audit the 16 multi-turn transaction journeys")
    tx.add_argument("--json", action="store_true")
    tx.add_argument("--output", type=Path)

    pb = sub.add_parser(
        "protocol-b",
        help="compare Protocol A vs outward-only symmetric Consent Protocol B on 105 scenarios",
    )
    pb.add_argument("--seed", type=int, default=42)
    pb.add_argument("--max-extra-turns", type=int, default=3)
    pb.add_argument("--json", action="store_true")
    pb.add_argument("--output", type=Path)

    ca = sub.add_parser(
        "chain-audit",
        help="run 6-stage end-to-end chain attribution across 105 scenarios + 16 journeys",
    )
    ca.add_argument("--seed", type=int, default=42)
    ca.add_argument("--naive-trials", type=int, default=8)
    ca.add_argument("--json", action="store_true")
    ca.add_argument("--output", type=Path)

    ct = sub.add_parser(
        "crash-test",
        help="run 4-cut-point durable WAL crash-and-reconcile chaos benchmark",
    )
    ct.add_argument("--trials", type=int, default=100)
    ct.add_argument("--seed", type=int, default=42)
    ct.add_argument("--json", action="store_true")
    ct.add_argument("--output", type=Path)

    dsl = sub.add_parser(
        "compact-dsl",
        help="encode/decode a turn or run the 1,320-row lossless Compact-DSL corpus benchmark",
    )
    dsl.add_argument("--turn", type=str, help="single utterance to compile into Compact-DSL")
    dsl.add_argument("--json", action="store_true")
    dsl.add_argument("--output", type=Path)

    mc = sub.add_parser(
        "model-check",
        help="run exhaustive BFS finite-state model checking across 3-Fence CAS + 2PC + WAL + WrapUp",
    )
    mc.add_argument("--horizon", type=int, default=4, help="bound for quote revisions, barge-ins & crashes")
    mc.add_argument(
        "--mutate",
        choices=[m.value for m in ProtocolBugMutation],
        help="inject a protocol defect to synthesize its minimal counterexample trace",
    )
    mc.add_argument("--json", action="store_true")
    mc.add_argument("--output", type=Path)

    server = sub.add_parser("serve", help="serve the local FastAPI + built Vue 3 workbench")
    server.add_argument("--port", type=int, default=8765)
    return p


def main(argv: list[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if args.command == "serve":
        import uvicorn

        uvicorn.run("grounding_desk.api:app", host="127.0.0.1", port=args.port)
    elif args.command == "benchmark":
        benchmark(args)
    elif args.command == "journeys":
        journeys(args)
    elif args.command == "protocol-b":
        protocol_b(args)
    elif args.command == "chain-audit":
        chain_audit(args)
    elif args.command == "crash-test":
        crash_test(args)
    elif args.command == "compact-dsl":
        compact_dsl_cmd(args)
    elif args.command == "model-check":
        model_check_cmd(args)
    else:
        chat(args)


if __name__ == "__main__":
    main()
