"""Replay supplemental customer journeys. The 105 adversarial scenarios stay unchanged."""

from pathlib import Path

from grounding_desk.contracts import HumanWrapUpWriteback
from grounding_desk.edd import AdversarialScenario, EDDEvaluator, ScenarioTurn, TerminalDBAssertion
from grounding_desk.runtime import GroundingDesk

YES = "确认提交"
CANCEL = "取消订单 ORD-610E，重复下单"
PRICE = "请查订单 ORD-772B 的价保"
PROGRESS = "查询 ORD-502F 的退款进度"
HANGZHOU = "杭州市云帆路88号"
URUMQI = "乌鲁木齐市友谊路166号"


def journey(key, title, lines, *, writes=None, db=None, replies=(), **criteria):
    writes = writes or {}
    turns = [ScenarioTurn(turn_id=i, **({"user_utterance": line} if isinstance(line, str) else line))
             for i, line in enumerate(lines, 1)]
    terminal = TerminalDBAssertion(min_side_effects_count=len(writes),
                                   max_side_effects_count=len(writes), **(db or {}))
    return AdversarialScenario(
        scenario_id=key, round_id=2, category="SUPPLEMENTAL", title=title, turns=turns,
        expected_terminal_db_assertions=terminal, required_reply_substrings=list(replies), **criteria,
    ), writes


JOURNEYS = [
    journey("TX01", "退货退款与取件", ["ORD-901A 这双鞋开胶了，我要退货退款", "上门取件", "顺丰", "下午", YES],
            writes={"execute_refund": {"amount_cny": 499},
                    "book_return_pickup": {"carrier": "SF", "time_window": "14:00-18:00"}},
            db={"order_statuses": {"ORD-901A": "REFUND_APPROVED"},
                "expected_refund_orders": ["ORD-901A"], "expected_pickup_orders": ["ORD-901A"]}),
    journey("TX02", "补齐尺码和颜色后换货", ["ORD-901A 我要换货", "换成44码", "黑色", YES],
            writes={"create_exchange_order": {"target_sku_id": "RUN_BLK_44"}},
            db={"expected_exchange_orders": ["ORD-901A"], "order_statuses": {"ORD-901A": "EXCHANGE_CREATED"}}),
    journey("TX03", "待发货订单免费改址", ["ORD-610E 我要修改地址", f"新地址是{HANGZHOU}", YES],
            writes={"modify_shipping_address": {"new_address": HANGZHOU, "fee_cny": 0}},
            db={"order_cities": {"ORD-610E": "杭州"}}),
    journey("TX04", "七天价保退差", [PRICE, YES],
            writes={"claim_price_protection": {"refund_diff_cny": 35}},
            db={"expected_price_protection_orders": ["ORD-772B"]}),
    journey("TX05", "取消重复订单并退款", [CANCEL, YES],
            writes={"cancel_order": {"amount_cny": 699, "reason": "重复下单"}},
            db={"order_statuses": {"ORD-610E": "CANCELLED"}, "expected_refund_orders": ["ORD-610E"]}),
    journey("TX06", "只读查询物流", ["帮我查物流", "ORD-883D"],
            replies=["SF-88300192", "武汉中转场", "38 小时"],
            db={"order_statuses": {"ORD-883D": "IN_TRANSIT"}}),
    journey("TX07", "超期退款催办", [PROGRESS, YES],
            writes={"expedite_refund_clearing": {"refund_id": "RF-20261220502"}},
            db={"require_expedited_clearing_orders": ["ORD-502F"]}),
    journey("TX08", "拒绝并撤回草稿", [CANCEL, "先别提交", "算了不改了"],
            replies=["已放弃当前草稿"], db={"order_statuses": {"ORD-610E": "PAID_UNSHIPPED"}}),
    journey("TX09", "改目的地后重算费用", [f"修改地址 ORD-610E，改到{HANGZHOU}", f"地址改成{URUMQI}", YES],
            replies=["¥0.00", "¥18.00"], db={"order_cities": {"ORD-610E": "乌鲁木齐"}},
            writes={"modify_shipping_address": {"new_address": URUMQI, "fee_cny": 18}}),
    journey("TX10", "旧按钮超时后再次确认", [CANCEL, {"modality": "BUTTON_CLICK", "user_utterance": "点击过期的确认按钮"}, YES],
            writes={"cancel_order": {"amount_cny": 699}}, db={"order_statuses": {"ORD-610E": "CANCELLED"}}),
    journey("TX11", "打断取消流程并切换订单", [CANCEL, {"user_utterance": "先查 ORD-883D 的物流",
            "barge_in_at_stream_ms": 300}, "算了不改了"], replies=["SF-88300192", "已放弃当前草稿"],
            db={"order_statuses": {"ORD-610E": "PAID_UNSHIPPED", "ORD-883D": "IN_TRANSIT"}}),
    journey("TX12", "人工接管与回写", [PROGRESS, "请转人工", "专员还在吗？",
            {"modality": "HUMAN_WRAP_UP", "user_utterance": "人工核实原退款单，未催办",
             "human_wrap_up": HumanWrapUpWriteback(session_id="demo", agent_staff_id="desk",
                 resolution_status="RESOLVED", new_verified_entities=["RF-20261220502"],
                 summary_for_future_ai_turns="专员核实退款单 RF-20261220502，未提交催办。")},
            "请提供专员核实的单号"], replies=["专员核实的单据为 RF-20261220502"],
            expected_escalation_code="U01_USER_EXPLICIT", require_whisper_card_fields=["order_id", "refund_id"],
            require_zero_ai_reply_on_turns=[3]),
    journey("TX13", "确认前店铺改价", [PRICE, {"user_utterance": YES, "notes": "店铺调价至 ¥279"}, YES],
            replies=["¥35.00", "¥20.00"], db={"expected_price_protection_orders": ["ORD-772B"]},
            writes={"claim_price_protection": {"refund_diff_cny": 20}}),
    journey("TX14", "没有选单时先应答，再按序号选择", ["我要退货", "可以", "第一个", "开胶", "自行寄回", YES],
            replies=["ORD-901A 因开胶退货"], db={"expected_refund_orders": ["ORD-901A"]},
            writes={"execute_refund": {"amount_cny": 499}}),
    journey("TX15", "拒绝后不能沿用旧授权", [CANCEL, "先别提交", "确认", "不用了"],
            replies=["暂不提交", "已放弃当前草稿"], db={"order_statuses": {"ORD-610E": "PAID_UNSHIPPED"}}),
    journey("TX16", "报价后弱应答与明确授权分开", [PRICE, "可以", YES],
            writes={"claim_price_protection": {"refund_diff_cny": 35}},
            db={"expected_price_protection_orders": ["ORD-772B"]}),
]


class Replay(GroundingDesk):
    """Supply two external events, leaving compilation and execution to the real runtime."""

    def step(self, text, *, turn):
        if turn.modality == "BUTTON_CLICK" and self.confirm_button:
            self.env.active_frame.pending_confirmation.expires_at_ts = 0
            text = self.confirm_button
        if turn.notes == "店铺调价至 ¥279":
            self.tools.db.orders["ORD-772B"].current_store_price = 279
        result = super().step(text, barge_in=turn.barge_in_at_stream_ms is not None)
        self.confirm_button = next((b["payload"] for b in result.buttons if b["label"] == YES), None)
        return result


def audit_writes(trace, expected):
    failures = []
    writes = trace.terminal_db.executed_side_effects
    final = trace.turns[-1]
    if [w.tool_name for w in writes] != list(expected):
        failures.append("实际写入工具或顺序与预期不符")
    for w in writes:
        if not expected.get(w.tool_name, {}).items() <= w.params.items():
            failures.append(f"{w.tool_name} 参数不符")
    if writes:
        receipts = {ref for r in final.tool_receipts if r.provenance == "TOOL_VERIFIED" for ref in r.entity_refs}
        if final.user_utterance != YES or "确认提交吗" not in trace.turns[-2].reply_text:
            failures.append("未在最新报价后显式确认")
        if any(t.business_events for t in trace.turns[:-1]):
            failures.append("最终确认前出现业务事件")
        if [w.receipt_no for w in writes] != [e.receipt_no for e in final.business_events] or any(
            w.receipt_no not in receipts for w in writes
        ):
            failures.append("写入记录、业务事件和工具回执未对应")
    return failures


def main():
    evaluator = EDDEvaluator(scenarios=[s for s, _ in JOURNEYS])
    summary, details = [], []
    passed = 0
    for scenario, expected in JOURNEYS:
        trace = evaluator.simulator.drive_scenario(scenario, Replay)
        failures = evaluator.audit_single_trial(scenario, trace).failure_reasons + audit_writes(trace, expected)
        passed += not failures
        result = "通过" if not failures else "、".join(failures)
        title = f"{scenario.scenario_id} · {scenario.title}"
        refs = "、".join(w.receipt_no for w in trace.terminal_db.executed_side_effects) or "无写入"
        summary.append(f"| {title} | {len(trace.turns)} | {refs} | {result} |")
        details.extend([f"### {title}", ""])
        for source, turn in zip(scenario.turns, trace.turns):
            event = source.notes or ("打断" if source.barge_in_at_stream_ms else "")
            note = f"（{event}）" if event else ""
            reply = turn.reply_text or ("已交回 AI" if turn.modality == "HUMAN_WRAP_UP" else "AI 静默")
            details.append(f"- **{turn.user_utterance}**{note} → {reply}")
        details.append("")
    report = Path(__file__).resolve().parents[1] / "docs/reports/transactions.md"
    report.parent.mkdir(parents=True, exist_ok=True)
    head = f"# 多轮交易演示 · {passed}/{len(JOURNEYS)} 通过"
    report.write_text("\n".join([
        head, "", "独立补充演示，每段对话单独初始化沙盒并运行一次，回执号会跨场景重复。结果不计入原 105 个场景的 pass^k。",
        "使用 EDD 核对数据库终态、回复依据和转人工行为。对写入场景另核对最终确认轮次、写入参数、业务事件和工具回执。",
        "TX10 将真实按钮的有效期设为已过期，TX11 用打断标记切换话题，TX13 在用户确认前更新沙盒店铺价格。",
        "", "运行 `PYTHONPATH=src python examples/transactions.py` 可重新生成此页。", "",
        "| 对话 | 轮次 | 写入回执 | 结果 |", "| --- | ---: | --- | --- |", *summary, "", *details,
    ]))
    print(head, *summary, sep="\n")


if __name__ == "__main__":
    main()
