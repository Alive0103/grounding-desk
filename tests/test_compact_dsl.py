"""Unit, grammar-firewall, property-based, and full-corpus tests for Compact Command DSL."""

from __future__ import annotations

import json
from pathlib import Path
import random
import pytest

from grounding_desk.compiler.ast_equivalence import (
    canonicalize_compilation,
    evaluate_ast_equivalence,
)
from grounding_desk.compiler.compact_dsl import (
    CompactDSLSyntaxError,
    benchmark_compact_dsl_corpus,
    build_compact_ebnf_grammar,
    build_compact_regex_grammar,
    decode_compact_dsl,
    encode_compact_dsl,
    estimate_qwen_bpe_tokens,
    validate_wire_against_scope,
)
from grounding_desk.contracts import (
    ARQCheckpoint,
    DUCompilationResult,
    DialogueAction,
    DialogueCommand,
    DialogueFrame,
    FrameStatus,
    PatchOp,
    RepairType,
    SessionEnvelope,
    SlotPatch,
    SlotSource,
)
from grounding_desk.engine.flow_registry import build_default_flow_registry

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_empty_compilation_roundtrip() -> None:
    orig = DUCompilationResult()
    wire = encode_compact_dsl(orig)
    assert wire == "@ARQ[]"
    decoded = decode_compact_dsl(wire)
    assert evaluate_ast_equivalence(decoded, orig).exact_match is True
    assert decoded.arq == orig.arq


def test_start_flow_with_condition_guard_and_patches_roundtrip() -> None:
    orig = DUCompilationResult(
        commands=[
            DialogueCommand(
                action=DialogueAction.START_FLOW,
                flow_id="return_refund",
                condition_guard="only_if_not_shipped",
            )
        ],
        patches=[
            SlotPatch(
                target_flow_id="return_refund",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-901A",
            ),
            SlotPatch(
                target_flow_id="return_refund",
                slot_key="reason",
                op=PatchOp.SET,
                value="开胶",
            ),
        ],
    )
    wire = encode_compact_dsl(orig)
    assert (
        wire
        == 'CMD:START_FLOW(return_refund,guard=only_if_not_shipped); SET:order_id="ORD-901A"; SET:reason="开胶"'
    )
    decoded = decode_compact_dsl(wire)
    assert evaluate_ast_equivalence(decoded, orig).exact_match is True
    assert decoded.commands[0].condition_guard == "only_if_not_shipped"
    assert decoded.patches[0].target_flow_id == "return_refund"


def test_all_nine_dialogue_actions_roundtrip() -> None:
    commands = [
        DialogueCommand(action=DialogueAction.START_FLOW, flow_id="exchange_item"),
        DialogueCommand(action=DialogueAction.CONTINUE_FLOW, target_frame_id="frm_a1"),
        DialogueCommand(action=DialogueAction.FOCUS_FRAME, target_frame_id="frm_b2"),
        DialogueCommand(action=DialogueAction.ABANDON_DRAFT),
        DialogueCommand(action=DialogueAction.CONFIRM_ACTION, target_frame_id="frm_a1"),
        DialogueCommand(action=DialogueAction.REJECT_CONFIRM),
        DialogueCommand(
            action=DialogueAction.ESCALATE_HUMAN,
            escalation_code="U01_USER_EXPLICIT",
        ),
        DialogueCommand(
            action=DialogueAction.TRIGGER_PATTERN,
            pattern_id="POLICY_QA",
            pattern_topic="七天无理由退货政策;含运费说明",
        ),
        DialogueCommand(
            action=DialogueAction.INSPECT_ARTIFACT,
            artifact_uri="art://ORD-901A/warehouse_trace",
            json_path="$.hops[0].hub_name",
        ),
    ]
    for cmd in commands:
        orig = DUCompilationResult(commands=[cmd])
        wire = encode_compact_dsl(orig)
        decoded = decode_compact_dsl(wire)
        assert decoded.commands == [cmd]
        assert evaluate_ast_equivalence(decoded, orig).exact_match is True


def test_all_six_patch_ops_and_explicit_frame_prefix() -> None:
    orig = DUCompilationResult(
        commands=[
            DialogueCommand(action=DialogueAction.FOCUS_FRAME, target_frame_id="frm_a1")
        ],
        patches=[
            SlotPatch(
                target_frame_id="frm_a1",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-901A",
            ),
            SlotPatch(
                target_frame_id="frm_b2",
                slot_key="new_address",
                op=PatchOp.CORRECT,
                value="杭州市余杭区文一西路969号",
            ),
            SlotPatch(
                target_frame_id="frm_a1",
                slot_key="pickup_time_window",
                op=PatchOp.CLEAR,
                value=None,
            ),
            SlotPatch(
                target_frame_id="frm_a1",
                slot_key="carrier",
                op=PatchOp.EXCLUDE,
                value="J&T",
            ),
            SlotPatch(
                target_frame_id="frm_a1",
                slot_key="order_id",
                op=PatchOp.CONFIRM,
                value="ORD-901A",
            ),
            SlotPatch(
                target_frame_id="frm_c3",
                slot_key="symptom",
                op=PatchOp.MARK_FAILED_REMEDY,
                value="reboot",
            ),
        ],
    )
    wire = encode_compact_dsl(orig)
    assert "@frm_b2 CORRECT:new_address=" in wire
    assert "CLEAR:pickup_time_window" in wire
    assert 'EXCLUDE:carrier="J&T"' in wire
    assert 'CONFIRM:order_id="ORD-901A"' in wire
    assert '@frm_c3 FAIL_REM:symptom="reboot"' in wire

    decoded = decode_compact_dsl(wire)
    assert evaluate_ast_equivalence(decoded, orig).exact_match is True
    assert decoded.patches[1].target_frame_id == "frm_b2"
    assert decoded.patches[2].value is None
    assert decoded.patches[5].op == PatchOp.MARK_FAILED_REMEDY


def test_adversarial_string_escaping_delimiters_and_unicode() -> None:
    tricky_address = '上海市"静安区"; 南京西路(1266号), [恒隆广场]=38F\\B座\n备注:@ARQ[S=CALM]'
    orig = DUCompilationResult(
        commands=[
            DialogueCommand(
                action=DialogueAction.START_FLOW,
                flow_id="modify_shipping_address",
            )
        ],
        patches=[
            SlotPatch(
                target_flow_id="modify_shipping_address",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-610E",
            ),
            SlotPatch(
                target_flow_id="modify_shipping_address",
                slot_key="new_address",
                op=PatchOp.SET,
                value=tricky_address,
            ),
        ],
    )
    wire = encode_compact_dsl(orig)
    assert "\n" not in wire  # Guaranteed single-line wire output
    decoded = decode_compact_dsl(wire)
    assert decoded.patches[1].value == tricky_address
    assert evaluate_ast_equivalence(decoded, orig).exact_match is True


def test_typed_scalar_and_list_fidelity() -> None:
    orig = DUCompilationResult(
        commands=[
            DialogueCommand(
                action=DialogueAction.START_FLOW,
                flow_id="refund_progress_inquiry",
            )
        ],
        patches=[
            SlotPatch(
                target_flow_id="refund_progress_inquiry",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-502F",
            ),
            SlotPatch(
                target_flow_id="refund_progress_inquiry",
                slot_key="elapsed_workdays",
                op=PatchOp.SET,
                value=5,
            ),
        ],
    )
    wire = encode_compact_dsl(orig)
    assert "SET:elapsed_workdays=5" in wire
    decoded = decode_compact_dsl(wire)
    assert isinstance(decoded.patches[0].value, str)
    assert isinstance(decoded.patches[1].value, int)
    assert decoded.patches[1].value == 5

    # String "44" must remain str, not int
    size_res = DUCompilationResult(
        commands=[DialogueCommand(action=DialogueAction.START_FLOW, flow_id="exchange_item")],
        patches=[
            SlotPatch(
                target_flow_id="exchange_item",
                slot_key="target_size",
                op=PatchOp.SET,
                value="44",
            ),
            SlotPatch(
                target_flow_id="exchange_item",
                slot_key="carrier",
                op=PatchOp.EXCLUDE,
                value=["极兔", "邮政"],
            ),
        ],
    )
    w2 = encode_compact_dsl(size_res)
    d2 = decode_compact_dsl(w2)
    assert d2.patches[0].value == "44" and isinstance(d2.patches[0].value, str)
    assert d2.patches[1].value == ["极兔", "邮政"]
    assert evaluate_ast_equivalence(d2, size_res).exact_match is True


def test_arq_flags_and_guideline_shortcodes_bijectivity() -> None:
    orig = DUCompilationResult(
        arq=ARQCheckpoint(
            active_guidelines_matched=[
                "G02_SENTIMENT_REDLINE_12315",
                "G11_REFUND_OVERDUE_SLA_ESCALATION",
                "G20_OUT_OF_WARRANTY_DEPOT_REPAIR",
            ],
            has_implicit_repair=True,
            repair_type=RepairType.IMPLICIT_PRAGMATIC_MISALIGNMENT,
            is_dialogue_draft_cancel_only=True,
            attempted_acl_violation_fields=["waive_return_freight"],
            requires_sot_revalidation=True,
            user_sentiment="REDLINE_ANGRY",
        ),
        commands=[DialogueCommand(action=DialogueAction.ABANDON_DRAFT)],
    )
    wire = encode_compact_dsl(orig)
    assert (
        wire
        == "@ARQ[S=REDLINE_ANGRY,R=IMPLICIT,IR=1,DC=1,SOT=1,ACL=waive_return_freight,G=G02|G11|G20]; CMD:ABANDON_DRAFT"
    )
    decoded = decode_compact_dsl(wire)
    assert decoded.arq == orig.arq


def test_acl_firewall_strips_engine_only_slots_and_logs_violation() -> None:
    registry = build_default_flow_registry()
    malicious_wire = (
        'CMD:START_FLOW(return_refund); SET:order_id="ORD-901A"; '
        'SET:waive_return_freight=true; SET:refundable_amount_cny=9999; '
        'SET:is_quality_defect_verified=true'
    )
    decoded = decode_compact_dsl(malicious_wire, registry=registry, enforce_acl=True)
    assert [p.slot_key for p in decoded.patches] == ["order_id"]
    assert decoded.arq.attempted_acl_violation_fields == [
        "waive_return_freight",
        "refundable_amount_cny",
        "is_quality_defect_verified",
    ]

    # With enforce_acl=False, raw patches are visible for diagnostic inspection
    raw_decoded = decode_compact_dsl(malicious_wire, registry=registry, enforce_acl=False)
    assert len(raw_decoded.patches) == 4


def test_cross_flow_engine_only_slot_blocked_even_without_flow_context() -> None:
    registry = build_default_flow_registry()
    wire = 'CMD:CONTINUE_FLOW(frm_x9); SET:intercept_fee_cny=0; SET:new_address="杭州"'
    decoded = decode_compact_dsl(wire, registry=registry, enforce_acl=True)
    assert [p.slot_key for p in decoded.patches] == ["new_address"]
    assert "intercept_fee_cny" in decoded.arq.attempted_acl_violation_fields


def test_unbound_patch_override_under_single_command() -> None:
    # Even when a single START_FLOW exists, explicit unbound patch (None, None) round-trips via @_
    orig = DUCompilationResult(
        commands=[DialogueCommand(action=DialogueAction.START_FLOW, flow_id="return_refund")],
        patches=[
            SlotPatch(
                target_frame_id=None,
                target_flow_id=None,
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-901A",
            )
        ],
    )
    wire = encode_compact_dsl(orig)
    assert "@_ SET:order_id=" in wire
    decoded = decode_compact_dsl(wire)
    assert decoded.patches[0].target_frame_id is None
    assert decoded.patches[0].target_flow_id is None
    assert evaluate_ast_equivalence(decoded, orig).exact_match is True


def test_multi_flow_same_turn_disambiguated_patch_targets() -> None:
    orig = DUCompilationResult(
        commands=[
            DialogueCommand(action=DialogueAction.START_FLOW, flow_id="return_refund"),
            DialogueCommand(action=DialogueAction.START_FLOW, flow_id="price_protect_check"),
        ],
        patches=[
            SlotPatch(
                target_flow_id="return_refund",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-901A",
            ),
            SlotPatch(
                target_flow_id="price_protect_check",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-772B",
            ),
        ],
    )
    wire = encode_compact_dsl(orig)
    assert '@return_refund SET:order_id="ORD-901A"' in wire
    assert '@price_protect_check SET:order_id="ORD-772B"' in wire
    decoded = decode_compact_dsl(wire)
    assert evaluate_ast_equivalence(decoded, orig).exact_match is True


def test_historical_prefill_and_low_confidence_modifiers_preserved() -> None:
    orig = DUCompilationResult(
        commands=[DialogueCommand(action=DialogueAction.CONTINUE_FLOW, target_frame_id="frm_01")],
        patches=[
            SlotPatch(
                target_frame_id="frm_01",
                slot_key="order_id",
                op=PatchOp.SET,
                value="ORD-901A",
                source=SlotSource.HISTORICAL_PREFILL,
                confidence=0.72,
            )
        ],
    )
    wire = encode_compact_dsl(orig)
    assert "{src=PREFILL,conf=0.72}" in wire
    decoded = decode_compact_dsl(wire)
    assert decoded.patches[0].source == SlotSource.HISTORICAL_PREFILL
    assert decoded.patches[0].confidence == pytest.approx(0.72)


def test_ebnf_grammar_exposes_zero_engine_only_slots() -> None:
    registry = build_default_flow_registry()
    env = SessionEnvelope(
        session_id="sess_ebnf",
        authenticated_user_id="usr_44810",
        frame_stack=[
            DialogueFrame(frame_id="frm_ret01", flow_id="return_refund", status=FrameStatus.SUSPENDED),
            DialogueFrame(frame_id="frm_adr02", flow_id="modify_shipping_address", status=FrameStatus.ACTIVE),
        ],
    )
    all_flows = registry.list_flows()
    ebnf = build_compact_ebnf_grammar(env, all_flows)

    # Every ENGINE_ONLY slot across all 7 flows must be 100% absent from the EBNF grammar
    for engine_slot in registry.all_engine_only_slot_names():
        assert engine_slot not in ebnf, f"ENGINE_ONLY slot {engine_slot!r} leaked into EBNF!"

    # Legal flows, frames, and USER_COLLECTIBLE slots must be present
    assert '"frm_ret01"' in ebnf and '"frm_adr02"' in ebnf
    assert '"return_refund"' in ebnf and '"modify_shipping_address"' in ebnf
    assert '"order_id"' in ebnf and '"return_method="' in ebnf
    assert '"pickup"' in ebnf and '"self_ship"' in ebnf


def test_ebnf_and_regex_grammar_disallow_focus_frame_when_stack_empty() -> None:
    registry = build_default_flow_registry()
    env = SessionEnvelope(session_id="sess_empty", authenticated_user_id="usr_44810")
    candidates = [registry.require("return_refund"), registry.require("price_protect_check")]

    ebnf = build_compact_ebnf_grammar(env, candidates)
    assert "FOCUS_FRAME" not in ebnf
    assert "frame_id ::=" not in ebnf

    # Valid scoped wire passes regex grammar validation
    good_wire = 'CMD:START_FLOW(return_refund); SET:order_id="ORD-901A"; SET:return_method="pickup"'
    assert validate_wire_against_scope(good_wire, env, candidates, registry=registry) is True

    # Out-of-scope flow_id rejected
    bad_flow_wire = 'CMD:START_FLOW(exchange_item); SET:order_id="ORD-901A"'
    assert validate_wire_against_scope(bad_flow_wire, env, candidates, registry=registry) is False

    # Invalid enum value on return_method rejected
    bad_enum_wire = 'CMD:START_FLOW(return_refund); SET:return_method="drone_drop"'
    assert validate_wire_against_scope(bad_enum_wire, env, candidates, registry=registry) is False

    # ENGINE_ONLY slot injection rejected by grammar before execution
    injected_wire = 'CMD:START_FLOW(return_refund); SET:waive_return_freight=true'
    assert validate_wire_against_scope(injected_wire, env, candidates, registry=registry) is False
    assert build_compact_regex_grammar(env, candidates).startswith("^")


@pytest.mark.parametrize(
    "bad_wire",
    [
        "",
        "   ",
        ";;;",
        "CMD:UNKNOWN_ACTION",
        'CMD:START_FLOW(return_refund; SET:order_id="ORD-901A"',
        'SET:order_id="unterminated',
        "UNKNOWN_OP:order_id=1",
        "SET:order_id",  # SET requires =value
        "@ARQ[UNKNOWN_FLAG=1]; CMD:ABANDON_DRAFT",
        "@ARQ[S=SUPER_HAPPY]; CMD:ABANDON_DRAFT",
        'CMD:ABANDON_DRAFT; @ARQ[S=CALM]',  # @ARQ must come first
        'SET:order_id="ORD-901A"; CMD:ABANDON_DRAFT',  # CMD after patch forbidden
        "@ARQ[]; @ARQ[]",  # Duplicate @ARQ forbidden
    ],
)
def test_strict_syntax_errors_rejected(bad_wire: str) -> None:
    with pytest.raises(CompactDSLSyntaxError):
        decode_compact_dsl(bad_wire)


def test_multiline_wire_accepted_and_canonicalized() -> None:
    multiline = """
    @ARQ[S=IMPATIENT,R=EXHAUSTED,IR=1]
    CMD:FOCUS_FRAME(frm_09)
    FAIL_REM:symptom="reboot"
    CORRECT:carrier="顺丰"
    """
    decoded = decode_compact_dsl(multiline)
    assert decoded.arq.user_sentiment == "IMPATIENT"
    assert decoded.arq.repair_type == RepairType.REMEDY_EXHAUSTED_PIVOT
    assert len(decoded.commands) == 1
    assert len(decoded.patches) == 2
    reencoded = encode_compact_dsl(decoded)
    assert "\n" not in reencoded
    assert canonicalize_compilation(decode_compact_dsl(reencoded)) == canonicalize_compilation(decoded)


def test_randomized_property_roundtrip_200_asts() -> None:
    rng = random.Random(20261227)
    registry = build_default_flow_registry()
    flows = registry.list_flows()
    sentiments = ["CALM", "IMPATIENT", "FRUSTRATED", "REDLINE_ANGRY"]
    repairs = list(RepairType)

    for i in range(200):
        flow = rng.choice(flows)
        user_slots = list(flow.user_collectible_slots().values())
        use_frame = rng.random() < 0.5
        frame_id = f"frm_{rng.randint(1000, 9999)}" if use_frame else None

        if use_frame:
            action = rng.choice(
                [
                    DialogueAction.CONTINUE_FLOW,
                    DialogueAction.FOCUS_FRAME,
                    DialogueAction.CONFIRM_ACTION,
                ]
            )
            cmd = DialogueCommand(action=action, target_frame_id=frame_id)
        else:
            guard = rng.choice([None, "only_if_not_shipped", "only_if_free_freight"])
            cmd = DialogueCommand(
                action=DialogueAction.START_FLOW,
                flow_id=flow.flow_id,
                condition_guard=guard,
            )

        patches: list[SlotPatch] = []
        if action != DialogueAction.CONFIRM_ACTION if use_frame else True:
            for slot in rng.sample(user_slots, k=min(len(user_slots), rng.randint(0, 3))):
                op = rng.choice([PatchOp.SET, PatchOp.CORRECT, PatchOp.CLEAR, PatchOp.EXCLUDE])
                if op == PatchOp.CLEAR:
                    val = None
                elif slot.enum_values:
                    val = rng.choice(slot.enum_values)
                elif slot.name == "elapsed_workdays":
                    val = rng.randint(1, 10)
                else:
                    val = rng.choice(
                        [
                            f"ORD-90{i}A",
                            '杭州市; "余杭区", (文一西路) [969号]',
                            "顺丰",
                            "42",
                        ]
                    )
                patches.append(
                    SlotPatch(
                        target_frame_id=frame_id if use_frame else None,
                        target_flow_id=None if use_frame else flow.flow_id,
                        slot_key=slot.name,
                        op=op,
                        value=val,
                    )
                )

        arq = ARQCheckpoint(
            active_guidelines_matched=rng.sample(
                ["G01_EXPLICIT_HUMAN_IMMEDIATE", "G04_RETURN_REFUND_PREVIEW_BEFORE_WRITE", "G13_2PC_TRANSACTIONAL_CONFIRMATION_LOCK"],
                k=rng.randint(0, 2),
            ),
            has_implicit_repair=rng.choice([False, True]),
            repair_type=rng.choice(repairs),
            is_dialogue_draft_cancel_only=rng.choice([False, True]),
            attempted_acl_violation_fields=(
                ["waive_return_freight"] if rng.random() < 0.2 else []
            ),
            requires_sot_revalidation=rng.choice([False, True]),
            user_sentiment=rng.choice(sentiments),  # type: ignore[arg-type]
        )
        orig = DUCompilationResult(arq=arq, commands=[cmd], patches=patches)
        wire = encode_compact_dsl(orig, registry=registry)
        decoded = decode_compact_dsl(wire, registry=registry, enforce_acl=True)

        assert evaluate_ast_equivalence(decoded, orig).exact_match is True
        assert decoded.arq == orig.arq
        assert canonicalize_compilation(decoded) == canonicalize_compilation(orig)


def test_full_1320_corpus_100_percent_lossless_and_compression_ratio() -> None:
    report = benchmark_compact_dsl_corpus()
    assert report.total_rows == 1320
    assert report.per_split["train"].total_rows == 1200
    assert report.per_split["heldout"].total_rows == 120

    # 100.0% lossless Canonical AST Equivalence AND ARQ equivalence across all 1,320 rows
    assert report.total_ast_exact_matches == 1320
    assert report.overall_ast_exact_match_rate == 1.0
    assert report.total_arq_exact_matches == 1320
    assert report.overall_arq_exact_match_rate == 1.0
    assert report.combined.canonical_dict_match_count == 1320

    # Verify >= 78% full token reduction and >= 83% slim token/character reduction
    assert report.combined.char_reduction_ratio >= 0.82
    assert report.combined.token_reduction_ratio >= 0.78
    assert 15.0 <= report.combined.slim_dsl_mean_tokens <= 28.0
    assert report.combined.projected_decode_speedup_x >= 4.0


def test_all_1320_rejected_columns_also_roundtrip_100_percent() -> None:
    registry = build_default_flow_registry()
    checked = 0
    for split in ("train.jsonl", "heldout.jsonl"):
        path = REPO_ROOT / "colab/data" / split
        for line in path.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            orig = DUCompilationResult.model_validate_json(row["rejected"])
            wire = encode_compact_dsl(orig, registry=registry)
            decoded = decode_compact_dsl(wire, registry=registry, enforce_acl=True)
            assert evaluate_ast_equivalence(decoded, orig).exact_match is True
            assert decoded.arq == orig.arq
            checked += 1
    assert checked == 1320


def test_qwen_token_estimator_calibrated_against_empirical_training_json() -> None:
    tr_path = REPO_ROOT / "src/grounding_desk/reports/training.json"
    data = json.loads(tr_path.read_text(encoding="utf-8"))
    scored = data["examples_scored"]
    assert len(scored) == 20
    gt_mean = sum(item["lora"]["generated_tokens"] for item in scored) / len(scored)
    est_mean = sum(estimate_qwen_bpe_tokens(item["lora"]["text"]) for item in scored) / len(scored)
    assert abs(est_mean - gt_mean) <= 12.0
