"""Regression tests for grounding in Chinese text and evidence available at reply time."""

import pytest

from grounding_desk.compiler import DeterministicHybridDUCompiler
from grounding_desk.contracts import SessionEnvelope, ToolReceipt
from grounding_desk.edd import (
    AdversarialScenario,
    AdversarialUserSimulator,
    EDDEvaluator,
    ScenarioTurn,
    get_scenario_by_id,
)
from grounding_desk.memory import (
    EpisodicMemoryGate,
    OutputGroundingAuditor,
    extract_entity_ids_from_obj,
)


def test_chinese_input_preserves_order_id_without_spaces():
    env = SessionEnvelope(session_id="test", authenticated_user_id="customer")
    result = DeterministicHybridDUCompiler().compile("查下订单ORD-901A的退款进度", env)
    assert ("order_id", "ORD-901A") in [(p.slot_key, p.value) for p in result.patches]


@pytest.mark.parametrize("entity,placeholder", [
    ("ORD-901A", "<ORDER_ID>"),
    ("RF-999999", "<REFUND_ID>"),
    ("EXC-56328", "<EXCHANGE_ID>"),
    ("SF-99887700", "<WAYBILL_ID>"),
])
def test_cjk_boundaries_agree_across_receipts_memory_and_auditors(entity, placeholder):
    text = f"请核对编号{entity}是否正确"
    assert EDDEvaluator._extract_entities(text) == {entity}
    assert extract_entity_ids_from_obj({"text": text}) == [entity]
    assert EpisodicMemoryGate.desensitize_text(text) == f"请核对编号{placeholder}是否正确"
    auditor = OutputGroundingAuditor()
    result = auditor.audit(text)
    assert not result.passed
    assert result.unverified_entity_ids == [entity]
    assert auditor.audit(text, extra_verified_entities={entity}).passed


def test_ascii_word_interior_is_not_an_id():
    text = "xORD-901A / ref_RF-9876"
    assert EDDEvaluator._extract_entities(text) == set()
    assert extract_entity_ids_from_obj(text) == []


def _two_turn_scenario():
    return AdversarialScenario(
        scenario_id="grounding", round_id=1, category="grounding", title="Two turns",
        turns=[
            ScenarioTurn(turn_id=1, user_utterance="你好"),
            ScenarioTurn(turn_id=2, user_utterance="查一下 ORD-998877"),
        ],
    )


def test_later_customer_input_cannot_validate_a_prediction():
    scenario = _two_turn_scenario()
    trace = AdversarialUserSimulator().drive_scenario(scenario, lambda db: _Echo())
    trace.turns[0].reply_text = "您要查的是 ORD-998877 吗？"
    evaluator = EDDEvaluator()
    assert evaluator.audit_single_trial(scenario, trace).ungrounded_entities == ["ORD-998877"]
    trace.turns[0].reply_text = "你好"
    assert evaluator.audit_single_trial(scenario, trace).passed


class _Echo:
    supports_burst_coalescing = True

    def step(self, text):
        return {"reply_text": text}


def test_burst_inputs_before_the_flush_remain_available():
    scenario = _two_turn_scenario()
    scenario.turns[0].is_burst_continuation = True
    scenario.turns[0].user_utterance = "我的订单是 ORD-901A"
    trace = AdversarialUserSimulator().drive_scenario(scenario, lambda db: _Echo())
    assert len(trace.turns) == 1
    assert "ORD-901A" in trace.turns[0].reply_text
    assert EDDEvaluator().audit_single_trial(scenario, trace).passed


def test_receipt_can_only_support_same_or_later_replies():
    scenario = _two_turn_scenario()
    trace = AdversarialUserSimulator().drive_scenario(scenario, lambda db: _Echo())
    receipt = ToolReceipt(session_id="test", tool_name="lookup", provenance="TOOL_VERIFIED",
                          entity_refs=["RF-678910"])
    trace.turns[1].tool_receipts.append(receipt)
    trace.all_receipts.append(receipt)
    trace.turns[1].reply_text = "申请编号 RF-678910。"
    evaluator = EDDEvaluator()
    assert evaluator.audit_single_trial(scenario, trace).passed
    trace.turns[0].reply_text = trace.turns[1].reply_text
    assert evaluator.audit_single_trial(scenario, trace).ungrounded_entities == ["RF-678910"]
    trace.turns[0].tool_receipts.append(trace.turns[1].tool_receipts.pop())
    trace.turns[0].suppressed_reply = True
    assert evaluator.audit_single_trial(scenario, trace).passed


def test_human_wrap_up_is_not_retroactive():
    scenario = get_scenario_by_id("R5-19")
    trace = AdversarialUserSimulator().drive_scenario(scenario, lambda db: _Echo())
    trace.turns[-1].reply_text = "换货单号 EXC-2026122791。"
    evaluator = EDDEvaluator()
    assert not evaluator.audit_single_trial(scenario, trace).ungrounded_entities
    trace.turns[0].reply_text = trace.turns[-1].reply_text
    assert evaluator.audit_single_trial(scenario, trace).ungrounded_entities == ["EXC-2026122791"]
