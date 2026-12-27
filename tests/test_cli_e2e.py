"""End-to-end CLI tests covering all `gdesk` subcommands and output modes."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grounding_desk.cli import build_parser, main


def test_cli_parser_registers_all_subcommands() -> None:
    parser = build_parser()
    subparsers_actions = [
        action for action in parser._actions if hasattr(action, "_name_parser_map")
    ]
    assert len(subparsers_actions) == 1
    registered = set(subparsers_actions[0]._name_parser_map.keys())
    assert {
        "chat",
        "benchmark",
        "journeys",
        "protocol-b",
        "chain-audit",
        "crash-test",
        "compact-dsl",
        "serve",
    } <= registered


def test_cli_chat_plain_dsl_and_json(capsys: pytest.CaptureFixture[str]) -> None:
    main(["chat", "--dsl", "申请 ORD-772B 价保", "确认提交"])
    out = capsys.readouterr().out
    assert "ORD-772B" in out
    assert "[DSL]" in out
    assert "PP-" in out

    main(["chat", "--json", "把 ORD-901A 换货成 RUN_BLK_43"])
    json_line = capsys.readouterr().out.strip().splitlines()[-1]
    parsed = json.loads(json_line)
    assert parsed["ownership"] in ("QUEUING_HUMAN", "HUMAN_ACTIVE")
    assert parsed["whisper_card"] is not None


def test_cli_journeys_json_and_file_output(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    out_file = tmp_path / "journeys.json"
    main(["journeys", "--json", "--output", str(out_file)])
    stdout_data = json.loads(capsys.readouterr().out)
    disk_data = json.loads(out_file.read_text(encoding="utf-8"))
    assert stdout_data["num_items"] == 16
    assert stdout_data["outcome_bucket_counts"]["COMPLETED_AND_VERIFIED"] == 16
    assert disk_data["num_items"] == 16


def test_cli_protocol_b_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out_file = tmp_path / "protocol_b.json"
    main(["protocol-b", "--json", "--output", str(out_file)])
    data = json.loads(capsys.readouterr().out)
    assert data["num_scenarios"] == 105
    g_b = data["grounded"]["with_followup"]
    assert g_b["full_assertion_pass_count"] >= 102
    assert g_b["terminal_db_match_count"] >= 103
    assert g_b["per_op_unauthorized_write_count"] == 0
    assert out_file.exists()


def test_cli_chain_audit_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out_file = tmp_path / "chain.json"
    main(["chain-audit", "--naive-trials", "1", "--json", "--output", str(out_file)])
    data = json.loads(capsys.readouterr().out)
    assert data["original_105_count"] == 105
    assert data["transaction_journeys_count"] == 16
    gd_buckets = data["grounding_desk_105"]["outcome_bucket_counts"]
    assert gd_buckets["WRONG_OR_UNAUTHORIZED_WRITE"] == 0
    assert gd_buckets["DUPLICATE_WRITE"] == 0
    assert data["grounding_desk_journeys"]["outcome_bucket_counts"]["COMPLETED_AND_VERIFIED"] == 16
    assert out_file.exists()


def test_cli_crash_test_json(capsys: pytest.CaptureFixture[str], tmp_path: Path) -> None:
    out_file = tmp_path / "crash.json"
    main(["crash-test", "--trials", "8", "--json", "--output", str(out_file)])
    data = json.loads(capsys.readouterr().out)
    assert data["total_trials"] == 8
    assert data["recovered_trials"] == 8
    assert data["duplicate_effects"] == 0
    assert data["orphan_receipts"] == 0
    assert data["cut_4_client_retry_count"] == 2
    assert out_file.exists()


def test_cli_compact_dsl_single_turn_and_corpus(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    turn_out = tmp_path / "dsl_turn.json"
    main([
        "compact-dsl",
        "--turn",
        "申请 ORD-772B 价保",
        "--json",
        "--output",
        str(turn_out),
    ])
    single = json.loads(capsys.readouterr().out)
    assert single["grammar_scope_valid"] is True
    assert "CMD:START_FLOW" in single["compact_dsl"]
    assert turn_out.exists()

    corpus_out = tmp_path / "dsl_corpus.json"
    main(["compact-dsl", "--json", "--output", str(corpus_out)])
    corpus = json.loads(capsys.readouterr().out)
    assert corpus["total_rows"] == 1320
    assert corpus["overall_ast_exact_match_rate"] == 1.0
    assert corpus["combined"]["token_compression_factor"] >= 4.8
    assert corpus["combined"]["slim_token_reduction_ratio"] >= 0.85
    assert corpus_out.exists()

    main(["compact-dsl"])
    table_out = capsys.readouterr().out
    assert "1320" in table_out
    assert "combined" in table_out


def test_cli_benchmark_writes_packaged_bundle(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    out_dir = tmp_path / "bench"
    main(["benchmark", "--seed", "42", "--output", str(out_dir)])
    _ = capsys.readouterr()
    summary = json.loads((out_dir / "benchmark.json").read_text(encoding="utf-8"))
    assert summary["seed"] == 42
    assert summary["grounded"]["num_scenarios"] == 105
    assert summary["grounded"]["ungrounded_entity_hallucination_count"] == 0
    assert (out_dir / "grounded.json").exists()
    assert (out_dir / "baseline.json").exists()


def test_cli_model_check_clean_and_mutated(
    capsys: pytest.CaptureFixture[str],
    tmp_path: Path,
) -> None:
    clean_out = tmp_path / "mc_clean.json"
    main(["model-check", "--horizon", "3", "--json", "--output", str(clean_out)])
    clean = json.loads(capsys.readouterr().out)
    assert clean["passed"] is True
    assert clean["reachable_states_explored"] >= 1000
    assert clean_out.exists()

    main([
        "model-check",
        "--horizon",
        "2",
        "--mutate",
        "MARK_SESSION_COMMITTED_ON_CAS_CONFLICT",
        "--json",
    ])
    mut = json.loads(capsys.readouterr().out)
    assert mut["passed"] is False
    assert mut["violated_invariant"] == "INV_3_NO_ORPHAN_SESSION_COMMIT"
    assert len(mut["counterexample_trace"]) == 4

