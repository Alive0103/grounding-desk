"""Scoped sandbox reads and quotes. Only execute() may submit a confirmed quote."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from typing import Any

from .compiler.du_compiler import BUTTON_PREFIX
from .contracts import (
    BusinessEvent, ConstraintAwareSlotEntry, EscalationCode, SessionEnvelope, SlotSource, ToolReceipt,
)
from .engine.clarification import ClarificationPolicy
from .engine.flow_registry import build_default_flow_registry
from .sandbox.domain_db import normalize_carrier_code
from .sandbox.tools import ScopedSandboxToolExecutor

_FLOWS = build_default_flow_registry()
_POLICY = ClarificationPolicy()
_STATUS = {
    "DELIVERED": "已签收", "PAID_UNSHIPPED": "待发货", "IN_TRANSIT": "运输中",
    "REFUND_PROCESSING": "退款处理中", "REFUND_APPROVED": "退款已受理",
    "CANCELLED": "已取消", "EXCHANGE_CREATED": "已建换货单",
}
_CLEARING = {
    "SUBMITTED_PENDING_CLEARING": "等待清算", "CHANNEL_DELAY_NEEDS_EXPEDITE": "清算延迟",
    "EXPEDITED_CLEARING_SUBMITTED": "已提交催办", "SETTLED": "已结算",
}
_CARRIERS = {"SF": "顺丰", "JD": "京东", "EMS": "邮政", "YTO": "圆通", "ZTO": "中通", "J&T": "极兔"}
_WINDOWS = {"上午": "09:00-12:00", "下午": "14:00-18:00", "不限": "ANYTIME"}
_ERRORS = {
    "PERMISSION_DENIED": "当前账号无法访问该订单，请核对订单号或切换到下单账号。",
    "ORDER_NOT_FOUND": "当前账号下未找到该订单，请核对订单号。",
    "WAYBILL_NOT_FOUND": "未找到该运单，请核对单号。",
    "IN_TRANSIT_REMOTE_REROUTE_UNSUPPORTED": "包裹已在途中，不支持转寄到该地区，地址保持不变。",
    "ADDRESS_CHANGE_NOT_ALLOWED_FOR_STATUS": "订单当前状态不支持改址。",
    "REFUND_ALREADY_APPROVED": "该订单已受理退款，未重复提交。",
    "PRICE_PROTECTION_ALREADY_CLAIMED": "该订单已申请价保，未重复提交。",
    "ALLOCATION_LOCKED_REQUIRES_R01": "目标库存已锁定，需由专员审批。",
}


@dataclass
class Action:
    reply: str = ""
    receipts: list[ToolReceipt] = field(default_factory=list)
    events: list[BusinessEvent] = field(default_factory=list)
    buttons: list[dict[str, str]] = field(default_factory=list)
    slots: dict[str, Any] = field(default_factory=dict)
    done: bool = False
    requires_confirmation: bool = False
    escalation_code: EscalationCode | None = None
    action_name: str | None = None

    @property
    def escalate(self) -> bool:
        return self.escalation_code is not None


class _Turn:
    def __init__(self, env: SessionEnvelope, executor: ScopedSandboxToolExecutor):
        self.env = env
        self.frame = env.active_frame
        self.executor = executor
        self.action = Action()
        self.scope = dict(session_id=env.session_id, turn_index=env.turn_index)
        self.order_basis = {}

    def finish(self, reply: str, code: EscalationCode | None = None) -> Action:
        self.action.reply = reply
        self.action.escalation_code = code
        self.action.done = code is None
        return self.action

    def call(self, name: str, **params) -> dict | None:
        receipt, event, data = self.executor.dispatch(
            name, self.env.authenticated_user_id, params, **self.scope
        )
        self.action.receipts.append(receipt)
        if event and not data.get("idempotent_replay"):
            self.action.events.append(event)
        if receipt.provenance == "TOOL_VERIFIED":
            return data
        code = receipt.error_code
        if code in _ERRORS:
            self.finish(_ERRORS[code], data.get("required_escalation_code"))
        elif receipt.provenance == "EMPTY_RESULT" and name in {"list_user_orders", "query_refund_progress"}:
            self.finish("未查到退款记录。" if name == "query_refund_progress" else "未查到订单记录。")
        else:
            self.finish("暂时无法核实业务结果，请勿重复提交。", "E01_SOT_TOOL_FAILURE")

    def verify(self, **facts) -> None:
        """Bind authoritative values into the confirmation fingerprint."""
        for key, value in facts.items():
            self.frame.local_slots[key] = ConstraintAwareSlotEntry(
                value=value, source=SlotSource.TOOL_VERIFIED, confirmed=True,
                updated_at_version=self.env.state_version,
            )

    def ask(self, key: str, options: list[dict] | None = None, prompt: str = "") -> Action:
        frame = self.frame
        flow = _FLOWS.require(frame.flow_id)
        decision = _POLICY.decide(self.env, frame, flow, flow.slots[key], options)
        if decision.should_escalate:
            return self.finish("信息仍不明确，转由专员核实。", decision.escalation_code)
        if not decision.should_ask_user:
            self.verify(**{key: decision.selected_value})
            return self.prepare()
        question = decision.pending_question
        if prompt and question.prompt_type == "OPEN_SLOT":
            question.prompt_text = prompt
        if question.options and key != "order_id":
            question.prompt_text = {
                "return_method": "您希望上门取件还是自行寄回？",
                "carrier": "您希望哪家快递上门取件？",
                "pickup_time_window": "哪个时段方便上门取件？",
            }[key]
            question.options[-1].display_label = "以上都不是"
        self.action.reply = question.prompt_text
        target = {"sid": self.env.session_id, "frame_id": frame.frame_id, "question_id": question.question_id}

        def button(label, **fields):
            payload = BUTTON_PREFIX + json.dumps({**target, **fields})
            self.action.buttons.append({"label": label, "payload": payload})

        if question.prompt_type == "BINARY_SLOT_CONFIRM":
            button("确认", slot_key=key, op="CONFIRM", value=decision.selected_value)
            button("不是", slot_key=key, op="CLEAR")
        for option in question.options:
            button(option.display_label, option_key=option.option_key)
        return self.action

    def choose_order(self) -> Action:
        previous = self.frame.pending_question
        entry = self.frame.local_slots.get("order_id")
        # An empty patch leaves the choice open. Rejecting the list creates an empty slot.
        rejected = previous and previous.target_slot == "order_id" and (
            previous.prompt_type == "OPEN_SLOT" or entry is not None
        )
        if rejected or (entry and entry.source == SlotSource.HISTORICAL_PREFILL):
            return self.ask("order_id", prompt="请直接输入要办理的订单号。")
        data = self.call("list_user_orders")
        if not data:
            return self.action
        eligible = {
            "cancel_existing_order": {"PAID_UNSHIPPED"},
            "modify_shipping_address": {"PAID_UNSHIPPED", "IN_TRANSIT"},
            "return_refund": {"DELIVERED"},
            "exchange_item": {"DELIVERED"},
        }.get(self.frame.flow_id)
        choices = [
            {"entity_id": o["order_id"], "display_label": f'{o["product_name"]} · {o["order_id"]}'}
            for o in data["orders"] if not eligible or o["status"] in eligible
        ]
        return self.ask("order_id", choices)

    def resolve_reference(self, text: str) -> Action | None:
        """Resolve a source product against owned orders, keeping exchange targets separate."""
        frame = self.frame
        current = frame.local_slots.get("order_id")
        if re.search(r"ORD-", text, re.I) or not text:
            return
        source = text.split("换", 1)[0] if frame.flow_id == "exchange_item" else text
        names = set(re.findall(r"跑鞋|卫衣|冲锋衣|耳机|键盘", source))
        if not names:
            return
        data = self.call("list_user_orders")
        if not data:
            return self.action
        hints = names | set(re.findall(r"(?:\d{2}|[XSML]+)码|[黑白灰银](?=色|跑鞋|卫衣)", source))
        matches = [o["order_id"] for o in data["orders"] if all(h in o["product_name"] for h in hints)]
        if current and current.confirmed:
            if current.value in matches:
                return
            self.action.reply = "描述的商品和当前订单不一致，请提供要办理的订单号。"
            return self.action
        if len(matches) != 1 or re.search("不是|不用|不要|别动", source):
            frame.local_slots.pop("order_id", None)
            return self.ask("order_id", prompt="请提供原订单号，以便核对具体商品。")
        self.verify(order_id=matches[0])
        frame.pending_question = None

    def quote(self, name: str, text: str, **params) -> Action:
        self.action.reply = text + " 确认提交吗？"
        self.action.action_name = name
        self.action.requires_confirmation = True
        self.frame.derived_validation["quote"] = {
            "name": name, "summary": text, "params": params, "basis": self.order_basis,
        }
        return self.action

    def logistics(self, oid: str | None, waybill: str | None) -> Action:
        data = self.call("diagnose_logistics", order_id=oid, waybill_no=waybill)
        if not data:
            return self.action
        if waybill and data["waybill_no"] != waybill:
            return self.finish("运单与该订单不匹配，请核对后再查。")
        self.action.slots.update(order_id=data["order_id"], return_waybill=data["waybill_no"])
        text = f'{data["order_id"]} · {_STATUS[data["status"]]}'
        if data["waybill_no"]:
            text += f'，运单 {data["waybill_no"]}'
        trace = data["warehouse_trace"]
        if trace:
            text += f'。共 {len(trace)} 个节点，首站为{trace[0]["hub_name"]}，末站为{trace[-1]["hub_name"]}'
        elif data["anomaly_code"]:
            self.verify(hub_stall_reason=data["anomaly_code"])
            text += f'。已滞留 {data["stalled_hours"]} 小时，{data["detail"]}'
        elif data["current_hub"]:
            text += f'，最近节点为{data["current_hub"]}'
        return self.finish(text + "。")

    def progress(self, oid: str) -> Action:
        data = self.call("query_refund_progress", order_id=oid)
        if not data:
            return self.action
        refund = data["refunds"][-1]
        status = refund["clearing_status"]
        self.verify(bank_channel_status=status)
        text = (f'{oid} 的退款 {refund["refund_id"]} 金额为 ¥{refund["amount_cny"]:.2f}，'
                f'已提交 {refund["submitted_workdays_ago"]} 个工作日，目前{_CLEARING[status]}。')
        if refund["exceeds_sla"] and status == "CHANNEL_DELAY_NEEDS_EXPEDITE":
            return self.quote("query_refund_progress", text + "可向支付渠道提交催办。", expedite_if_sla_exceeded=True)
        return self.finish(text)

    def exchange(self, order: dict, slots: dict, confirm_order: bool = False) -> Action:
        for key in ("target_size", "target_color"):
            if key not in slots:
                return self.ask(key)
        family = order["sku_id"].split("_")[0]
        color = {"黑": "BLK", "白": "WHT", "灰": "GRY"}.get(slots["target_color"].removesuffix("色"))
        sku = f'{family}_{color}_{slots["target_size"]}'
        stock = self.executor.db.inventory.get(sku)
        if confirm_order and (not stock or stock.available_stock or not stock.allocation_locked_stock):
            return self.ask("order_id")
        if not stock or sku == order["sku_id"]:
            return self.finish("未找到可换的不同规格，请核对目标颜色和尺码。")
        self.action.slots["target_sku_id"] = sku
        self.action.receipts.append(ToolReceipt(
            **self.scope, tool_name="lookup_inventory", provenance="TOOL_VERIFIED",
            entity_refs=[sku], summary_facts=stock.model_dump(),
        ))
        self.verify(stock_status=stock.available_stock, requires_specialist_unlock=stock.requires_specialist_unlock)
        if not stock.available_stock:
            if stock.allocation_locked_stock and self.frame.condition_guard != "only_if_in_stock":
                return self.finish(_ERRORS["ALLOCATION_LOCKED_REQUIRES_R01"], "R01_HIGH_VALUE_APPROVAL")
            return self.finish("该规格目前无可用库存，未提交换货。")
        return self.quote("create_exchange_order", f'{order["order_id"]} 将换为{stock.title}。',
                          target_sku_id=sku, reason=slots.get("reason", "SIZE_EXCHANGE"))

    def address(self, order: dict, slots: dict) -> Action:
        oid = order["order_id"]
        if "new_phone_tail" in slots:
            self.action.buttons = [{"label": "转人工", "payload": "转人工"}]
            return self.finish("修改收货电话需要人工核实，本次未修改收货信息。")
        address = re.sub(r"(?:并?确认(?:修改|改址)?|吧)$", "", slots.get("new_address", "").strip())
        if address == order["shipping_address"]:
            return self.finish("这已经是当前收货地址，未重复提交。")
        match = re.match(r"(?:[^省]+省)?(北京|上海|广州|深圳|杭州|苏州|乌鲁木齐|拉萨|[^市]{2,7}(?=市))市?", address)
        if not match:
            return self.ask_address("请提供包含城市、街道和门牌号的新地址。")
        city = match[1]
        self.action.slots["new_city"] = city
        params = dict(new_city=city, new_address=address)
        data = self.call("modify_shipping_address", order_id=oid, **params, preview_only=True, idempotency_key="preview")
        if not data:
            return self.action
        fee = data["fee_cny"]
        self.verify(intercept_fee_cny=fee, can_modify_free=fee == 0)
        if fee and self.frame.condition_guard == "only_if_free_modification":
            return self.finish(f"改址需 ¥{fee:.2f}，按您的条件保留原地址。")
        if not re.search(r"(?:号|室|楼|幢|栋|弄|大厦|小区|公寓|村)", address[match.end():]):
            return self.ask_address(f"改到{city}预计收费 ¥{fee:.2f}。请补充含城市和门牌号的完整地址。")
        return self.quote("modify_shipping_address",
                          f'{oid} 将从{order["shipping_address"]}改寄至{address}，费用 ¥{fee:.2f}。', **params)

    def ask_address(self, prompt: str) -> Action:
        self.frame.local_slots.pop("new_address", None)
        return self.ask("new_address", prompt=prompt)

    def returns(self, order: dict, slots: dict) -> Action:
        oid = order["order_id"]
        if "reason" not in slots and not self.frame.derived_validation.get("pickup_only"):
            return self.ask("reason", prompt="请说明退货原因，例如开胶、破损或七天无理由。")
        if "return_method" not in slots:
            return self.ask("return_method", [
                {"entity_id": "pickup", "display_label": "上门取件"},
                {"entity_id": "self_ship", "display_label": "自行寄回"},
            ])
        pickup = {}
        text = "自行寄回"
        if slots["return_method"] == "pickup":
            if any(p.order_id == oid and p.status == "BOOKED" for p in self.executor.db.pickups.values()):
                return self.finish("该订单已有取件预约，未重复提交。如需更改预约，请转人工。")
            carrier = normalize_carrier_code(slots.get("carrier", ""))
            entry = self.frame.local_slots.get("carrier")
            if entry and carrier in {normalize_carrier_code(c) for c in entry.excluded_values}:
                carrier = None
            if not carrier:
                if entry:
                    entry.value = None
                return self.ask("carrier", [
                    {"entity_id": c, "display_label": label, "carrier": label}
                    for c, label in _CARRIERS.items()
                ])
            time = self.frame.local_slots.get("pickup_time_window")
            rejected = self.frame.pending_question and self.frame.pending_question.target_slot == "pickup_time_window"
            if not time or rejected or (time.excluded_values and time.value in (None, "不限")):
                if time:
                    time.value = None
                return self.ask("pickup_time_window", [
                    {"entity_id": key, "display_label": key} for key in _WINDOWS
                    if key != "不限" or not time or not time.excluded_values
                ])
            window = time.value or "不限"
            pickup = dict(carrier=carrier, time_window=_WINDOWS.get(window, window))
            self.action.slots.update(pickup)
            when = window if window == "不限" else pickup["time_window"]
            text = f'由{_CARRIERS[carrier]}上门取件，时间{when}，取件地址为{order["shipping_address"]}'
            if "reason" not in slots:
                return self.quote("book_return_pickup", f"{oid} 仅预约取件，不申请退款。{text}。", **pickup)
        elif slots["return_method"] != "self_ship":
            return self.ask("return_method")
        if "reason" not in slots:
            return self.ask("reason")
        data = self.call("calc_refundable_amount", order_id=oid, reason=slots["reason"])
        if not data:
            return self.action
        amount, fee = data["refundable_cash_cny"], data["return_freight_deduction_cny"]
        self.verify(refundable_amount_cny=amount, waive_return_freight=data["policy_free_freight"])
        if fee and self.frame.condition_guard == "only_if_free_freight":
            return self.finish(f"退货需扣运费 ¥{fee:.2f}，按您的条件未提交。")
        return self.quote("execute_refund", f'{oid} 因{slots["reason"]}退货，{text}。'
                          f"扣除运费 ¥{fee:.2f} 后预计退款 ¥{amount:.2f}。",
                          reason=slots["reason"], allow_duplicate_non_idempotent=False, pickup=pickup)

    def prepare(self, utterance: str = "") -> Action:
        frame = self.frame
        frame.derived_validation.pop("quote", None)
        flow = frame.flow_id
        if flow == "return_refund":
            if re.search(r"退款|退货(?!快递)|我要退", utterance):
                frame.derived_validation.pop("pickup_only", None)
            elif re.search(r"预约取件|上门取件|退货快递|约快递退回", utterance) and (
                frame.created_at_turn == self.env.turn_index or "预约" in utterance
            ):
                frame.derived_validation["pickup_only"] = True
        spec = _FLOWS.require(flow)
        clarification = self.resolve_reference(utterance)
        if clarification:
            return clarification
        slots = frame.positive_slot_values()
        oid = slots.get("order_id")
        pending = spec.unconfirmed_prefill_slots(frame)
        if pending:
            if pending[0] == "order_id":
                data = self.call("get_order_scoped", order_id=oid, include_warehouse_trace=False)
                if not data:
                    return self.action
                if flow == "exchange_item" and {"target_size", "target_color"} <= slots.keys():
                    return self.exchange(data["order"], slots, confirm_order=True)
            return self.ask(pending[0])
        if flow == "logistics_diagnosis" and (oid or slots.get("waybill_no")):
            return self.logistics(oid, slots.get("waybill_no"))
        if not oid:
            return self.choose_order()
        if flow == "refund_progress_inquiry":
            return self.progress(oid)

        data = self.call("get_order_scoped", order_id=oid, include_warehouse_trace=False)
        if not data:
            return self.action
        order = data["order"]
        status = order["status"]
        self.order_basis = {"sku_id": order["sku_id"], "status": status}
        if frame.condition_guard == "only_if_not_shipped" and status != "PAID_UNSHIPPED":
            return self.finish("订单已不在待发货状态，按您的条件未提交。")
        if flow == "cancel_existing_order":
            if status != "PAID_UNSHIPPED":
                return self.finish(f"订单{_STATUS[status]}，无法直接取消。")
            self.verify(can_direct_cancel=True)
            return self.quote("cancel_order", f'{oid} 将取消并退回实付 ¥{order["paid_amount"]:.2f}。',
                              reason=slots.get("cancel_reason", "USER_REQUESTED_CANCEL"))
        if flow == "modify_shipping_address":
            return self.address(order, slots)
        if flow == "price_protect_check":
            diff = round(order["paid_amount"] - order["current_store_price"], 2)
            if order["price_protection_claimed"]:
                return self.finish(_ERRORS["PRICE_PROTECTION_ALREADY_CLAIMED"])
            if order["paid_days_ago"] > 7 or diff <= 0 or status in {"CANCELLED", "REFUND_APPROVED", "REFUND_PROCESSING"}:
                return self.finish("订单不符合当前七天价保退差条件。")
            self.verify(price_diff_cny=diff, eligible_7d=True)
            return self.quote("claim_price_protection", f'{oid} 实付 ¥{order["paid_amount"]:.2f}，'
                              f'现价 ¥{order["current_store_price"]:.2f}，可申请退差 ¥{diff:.2f}。',
                              allow_duplicate_non_idempotent=False)
        if status != "DELIVERED":
            return self.finish(f"订单{_STATUS[status]}，无法新办退换货。")
        if flow == "exchange_item":
            return self.exchange(order, slots)
        return self.returns(order, slots)


def lookup(env: SessionEnvelope, executor: ScopedSandboxToolExecutor, order_id: str | None = None) -> Action:
    """List the authenticated customer's orders or inspect one without opening a flow."""
    turn = _Turn(env, executor)
    if order_id:
        data = turn.call("get_order_scoped", order_id=order_id)
        if not data:
            return turn.action
        order = data["order"]
        turn.action.slots["order_id"] = order_id
        if order["waybill_no"]:
            turn.action.slots["return_waybill"] = order["waybill_no"]
        if order_id in env.historical_completed_orders:
            env.historical_completed_orders.remove(order_id)
        env.historical_completed_orders.append(order_id)
        return turn.finish(f'{order_id} · {order["product_name"]}，{_STATUS[order["status"]]}。'
                           f'实付 ¥{order["paid_amount"]:.2f}，店铺现价 ¥{order["current_store_price"]:.2f}。')
    data = turn.call("list_user_orders")
    if not data:
        return turn.action
    return turn.finish("\n".join(
        f'{o["order_id"]} · {o["product_name"]} · {_STATUS[o["status"]]}' for o in data["orders"]
    ))


def prepare(env: SessionEnvelope, executor: ScopedSandboxToolExecutor, utterance: str = "") -> Action:
    return _Turn(env, executor).prepare(utterance)


def execute(env: SessionEnvelope, executor: ScopedSandboxToolExecutor, idempotency_key: str) -> Action:
    """Re-price against the scoped store after 2PC. Changed terms always need new consent."""
    turn = _Turn(env, executor)
    quote = turn.frame.derived_validation["quote"]
    approved = turn.frame.positive_slot_values()
    action = turn.prepare()
    if not action.requires_confirmation:
        return action
    if quote != turn.frame.derived_validation["quote"] or approved != turn.frame.positive_slot_values():
        action.reply = "订单信息已变化，请重新核对。" + action.reply
        return action
    action.requires_confirmation = False
    params = quote["params"].copy()
    pickup = params.pop("pickup", None)
    oid = turn.frame.local_slots["order_id"].value
    scope = dict(order_id=oid, idempotency_key=idempotency_key)
    result = turn.call(action.action_name, **scope, **params)
    if not result:
        return action
    match action.action_name:
        case "execute_refund":
            text = f'退款申请 {result["refund_id"]} 已受理，金额 ¥{result["amount_cny"]:.2f}，待清算。'
            if pickup:
                booking = turn.call("book_return_pickup", **scope, **pickup)
                if not booking:
                    action.reply = text + "取件尚未确认。" + action.reply
                    return action
                text += f'取件预约单为 {booking["pickup_id"]}。'
        case "book_return_pickup":
            text = f'已预约取件，预约单为 {result["pickup_id"]}。'
        case "create_exchange_order":
            text = f'已创建换货单 {result["exchange_id"]}，目标规格 {result["target_sku_id"]}。'
        case "modify_shipping_address":
            text = f'已更新收货地址，费用 ¥{result["fee_cny"]:.2f}，回执 {result["receipt_no"]}。'
        case "claim_price_protection":
            text = f'已申请价保退差 ¥{result["refund_diff_cny"]:.2f}，申请单 {result["claim_id"]}。'
        case "cancel_order":
            text = f'已取消订单，退款 ¥{result["refunded_amount_cny"]:.2f}，退款单 {result["refund_id"]}。'
        case "query_refund_progress":
            turn.verify(bank_channel_status=result["refunds"][-1]["clearing_status"])
            text = f'已提交清算催办，回执 {action.events[-1].receipt_no}。'
    return turn.finish(f"{oid} · {text}")
