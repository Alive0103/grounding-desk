"""One session, one sandbox. The reducer proposes changes, the gate authorizes writes."""

from __future__ import annotations

import json
import re
import time
from typing import Any

from pydantic import BaseModel, Field

from .actions import Action, execute, lookup, prepare
from .compiler import BUTTON_PREFIX, BaseDUCompiler, DeterministicHybridDUCompiler
from .compiler.du_compiler import WRITE_APPROVALS
from .concurrency.turn_coordinator import sanitize_dangling_tool_calls
from .contracts import (
    BusinessEvent, DialogueAction, DialogueCommand, DUCompilationResult, EscalationCode,
    FrameStatus, HumanWrapUpWriteback, PinnedCommitment, RepairType, SessionEnvelope,
    SessionOwnership, SlotPatch, ToolReceipt, WhisperCard,
)
from .engine.stack_reducer import StackReducer
from .handoff.escalation_engine import DECLARATIVE_ESCALATION_RULES, EscalationEngine
from .memory.output_auditor import OutputGroundingAuditor
from .memory.receipt_ledger import ReceiptLedgerManager
from .sandbox.domain_db import SandboxCommerceDB, normalize_carrier_code
from .sandbox.tools import ScopedSandboxToolExecutor

ORDER = re.compile(r"\bORD-[A-Z0-9_-]{3,24}\b", re.ASCII | re.I)
HUMAN = {SessionOwnership.QUEUING_HUMAN, SessionOwnership.HUMAN_ACTIVE}


class TurnResult(BaseModel):
    turn_index: int
    ownership: SessionOwnership
    reply_text: str = ""
    suppressed_reply: bool = False
    escalation_code: EscalationCode | None = None
    whisper_card: WhisperCard | None = None
    tool_receipts: list[ToolReceipt] = Field(default_factory=list)
    business_events: list[BusinessEvent] = Field(default_factory=list)
    active_slots: dict[str, Any] = Field(default_factory=dict)
    excluded_slots: dict[str, list[str]] = Field(default_factory=dict)
    commands: list[DialogueCommand] = Field(default_factory=list)
    patches: list[SlotPatch] = Field(default_factory=list)
    buttons: list[dict[str, str]] = Field(default_factory=list)
    audit_codes: list[str] = Field(default_factory=list)
    detected_repair_type: RepairType = RepairType.NONE
    compiler_backend: str = ""
    latency_ms: float = 0
    eou_wait_ms: float = 0


class GroundingDesk:
    supports_burst_coalescing = True

    def __init__(self, db: SandboxCommerceDB, authenticated_user_id: str = "usr_44810",
                 session_id: str = "demo", compiler: BaseDUCompiler | None = None):
        self.env = SessionEnvelope(session_id=session_id, authenticated_user_id=authenticated_user_id)
        self.tools = ScopedSandboxToolExecutor(db, default_session_id=session_id)
        self.compiler = compiler or DeterministicHybridDUCompiler()
        self.reducer = StackReducer()
        self.handoff = EscalationEngine()
        self.ledger = ReceiptLedgerManager(session_id=session_id)
        self.auditor = OutputGroundingAuditor()
        self.commitments: list[PinnedCommitment] = []
        self.history: list[dict] = []
        self.context: dict[str, Any] = {}
        self.unresolved = 0
        self.issued: set[str] = set()

    @property
    def ownership(self):
        return self.env.ownership

    @ownership.setter
    def ownership(self, value):
        self.env.ownership = value

    def apply_human_wrap_up(self, note: HumanWrapUpWriteback):
        version = self.env.state_version + 1
        if self.ownership == SessionOwnership.QUEUING_HUMAN:
            self.handoff.activate_human_agent(self.env, note.agent_staff_id)
        receipts = []
        sample = self.handoff.apply_wrap_up_writeback(self.env, receipts, self.commitments, note)
        for receipt in receipts:
            self.ledger.record_receipt(receipt)
        if self.env.frame_stack and self.env.frame_stack[-1].status == FrameStatus.COMPLETED:
            self.reducer.pop_frame_with_decay(self.env)
        self.env.state_version = version
        active = self.env.active_frame
        if active and active.pending_question:
            active.pending_question.bound_state_version = version
        self.context.clear()
        self.unresolved = 0
        return sample

    def _general(self, text: str, du: DUCompilationResult) -> Action:
        if any(c.pattern_id == "LEAVE_UNCHANGED" for c in du.commands):
            return Action("好的，本轮没有提交申请，订单保持原状。")
        if any(c.pattern_id == "NO_DRAFT" for c in du.commands):
            return Action("当前没有待提交的草稿，未更改任何订单。")
        if du.arq.attempted_acl_violation_fields:
            return Action("优惠和运费由平台规则核定，无法通过留言修改。")
        if du.arq.repair_type == RepairType.REMEDY_EXHAUSTED_PIVOT:
            return Action("已记录尝试过的操作。请提供设备型号和故障表现，我可以转接售后专员。")
        orders = list(dict.fromkeys(ORDER.findall(text.upper())))
        if len(orders) == 1:
            return lookup(self.env, self.tools, orders[0])
        if orders or re.search(r"哪些订单|所有订单|订单列表|我的订单|查订单", text):
            return lookup(self.env, self.tools)
        self.unresolved += 1
        if self.unresolved >= self.handoff.max_slot_retries:
            return Action(escalation_code="U02_CLARIFY_EXCEEDED")
        return Action("请告诉我要查的订单号，或选择需要办理的业务。", buttons=[
            {"label": label, "payload": label} for label in ("我的订单", "查退款进度", "转人工")
        ])

    def _resolve(self, text: str, du: DUCompilationResult, version: int) -> Action:
        env = self.env
        escalation = self.handoff.evaluate_rules(env, user_utterance=text, du_result=du)
        if escalation.should_escalate:
            return Action(escalation_code=escalation.escalation_code)
        if re.search(r"(?:专员|人工).*(?:单号|编号)", text):
            for r in reversed(self.ledger.receipts):
                if r.tool_name == "crm_human_wrap_up_writeback" and r.entity_refs:
                    return Action("专员核实的单据为 " + "、".join(r.entity_refs) + "。", [r])
        actions = {c.action for c in du.commands}
        if DialogueAction.CONFIRM_ACTION in actions:
            frame = env.active_frame
            pc = frame and frame.pending_confirmation
            consent = text.rstrip("。！!") in WRITE_APPROVALS or (
                text.startswith(BUTTON_PREFIX) and text in self.issued
                and json.loads(text[len(BUTTON_PREFIX):]).get("action") == "CONFIRM_ACTION"
            )
            if (not pc or pc.bound_state_version != env.state_version or not consent
                    or len(du.commands) != 1 or du.patches):
                if frame:
                    self.reducer.confirmation_gate.reject_confirmation(frame)
                return Action("本次没有提交，请重新核对办理信息后再明确确认。",
                              buttons=[{"label": "重新核对", "payload": "继续办理"}] if frame else [])
        orders = set(ORDER.findall(text.upper()))
        active = env.active_frame
        if len(orders) > 1:
            if active:
                self.reducer.confirmation_gate.reject_confirmation(active)
            return Action("请一次选择一笔订单办理，并说明具体需求。")
        if active and orders and actions == {DialogueAction.CONTINUE_FLOW}:
            old = active.local_slots.get("order_id")
            if re.search("订单状态|什么状态|详情|看.{0,30}状态|查.{0,30}状态|发货没", text):
                self.reducer.confirmation_gate.reject_confirmation(active)
                status = self._general(text, du)
                status.buttons.append({"label": "继续办理", "payload": "继续办理"})
                return status
            if old and old.confirmed and old.value not in orders:
                self.reducer.confirmation_gate.reject_confirmation(active)
                if re.search("查|看|价格|状态|详情|多少钱|发货没", text):
                    return self._general(text, du)
                # A new order starts with only this turn's facts, never the old reason or address.
                du.commands = [DialogueCommand(action=DialogueAction.START_FLOW, flow_id=active.flow_id)]
                for patch in du.patches:
                    patch.target_frame_id = None
                    patch.target_flow_id = active.flow_id
        if not actions or actions == {DialogueAction.TRIGGER_PATTERN}:
            if active and active.pending_confirmation:
                self.reducer.confirmation_gate.reject_confirmation(active)
            return self._general(text, du)

        result = self.reducer.reduce_turn(env, du, self.compiler.registry)
        env.state_version = version
        if result.escalation_code:
            return Action(escalation_code=result.escalation_code)
        if result.pop_results and not result.started_frames:
            return Action("已放弃当前草稿，没有更改订单。")
        if DialogueAction.REJECT_CONFIRM in actions:
            return Action("暂不提交。可以继续修改，或说「算了」放弃草稿。")
        frame = env.active_frame
        if not frame:
            return self._general(text, du)
        gate = self.reducer.confirmation_gate
        confirmed = result.confirmation_result
        if confirmed and confirmed.approved:
            action = execute(env, self.tools, confirmed.idempotency_key)
        else:
            gate.reject_confirmation(frame)
            action = prepare(env, self.tools, text)
        if action.requires_confirmation:
            pending = gate.issue_confirmation(env, frame, action.action_name,
                                              frame.positive_slot_values(), action.reply)
            action.buttons = [
                {"label": label, "payload": BUTTON_PREFIX + json.dumps({
                    "action": cmd, "frame_id": frame.frame_id, "confirm_id": pending.confirm_id,
                })}
                for label, cmd in (("确认提交", "CONFIRM_ACTION"), ("暂不提交", "REJECT_CONFIRM"))
            ]
        action.slots = {**frame.positive_slot_values(), **action.slots}
        if action.done:
            order = action.slots.get("order_id")
            verified = any(order in r.entity_refs and r.provenance == "TOOL_VERIFIED"
                           for r in action.receipts)
            outcome = self.reducer.pop_frame_with_decay(
                env, FrameStatus.COMPLETED if verified else FrameStatus.CANCELLED
            )
            if resumed := outcome.resumed_frame:
                if resumed.pending_question:
                    resumed.pending_question.bound_state_version = version
                title = self.compiler.registry.require(resumed.flow_id).title
                action.buttons.append({"label": f"继续{title}", "payload": "继续办理"})
        return action

    @staticmethod
    def _merge_packets(text: str, barge_in: bool) -> str:
        parts = text.split("；")
        last = parts[-1]
        if barge_in and len(parts) > 1:
            return last
        if re.match(r"(?:不对|说错|更正|改成|改为)", last):
            prefix = "，".join(parts[:-1])
            if ORDER.search(last):
                prefix = ORDER.sub("", prefix)
            if re.search("改到|改成|改为", last) and "地址" in prefix:
                prefix = re.sub(r"(?:改到|改成|改为|寄到|地址到)[^，。]+", "改地址", prefix)
            return prefix + "，" + last
        return "，".join(parts)

    def step(self, user_utterance: str, *, barge_in: bool = False,
             simulate_dangling_tool_call: str | None = None, duplicate_spam_count: int = 1,
             is_burst_packet: bool = False, modality: str = "TEXT") -> TurnResult:
        start = time.perf_counter()
        env = self.env
        text = user_utterance.strip()
        if self.ownership in HUMAN or (duplicate_spam_count > 1 and any(
            m.get("role") == "user" and m["content"] == text for m in self.history[-2:]
        )):
            return TurnResult(turn_index=env.turn_index, ownership=self.ownership, suppressed_reply=True)
        if BUTTON_PREFIX in text and text not in self.issued:
            raise ValueError("该按钮不属于当前轮次，请使用最新选项。")
        if simulate_dangling_tool_call:
            self.history.append({"role": "assistant", "tool_calls": [{"id": simulate_dangling_tool_call}]})
            sanitize_dangling_tool_calls(self.history)
        if barge_in and env.active_frame:
            self.reducer.confirmation_gate.reject_confirmation(env.active_frame)
        self.history.append({"role": "user", "content": text})
        env.turn_index += 1
        env.active_turn_epoch += 1
        version = env.state_version + 1
        # Join fragments before clause detection, including separated order references.
        utterance = self._merge_packets(text, barge_in) if is_burst_packet else text
        if text == "确认提交":
            utterance = "确认"
        du = self.compiler.compile(utterance, env)
        prior_frame = env.active_frame
        action = self._resolve(utterance, du, version)
        if action.receipts or action.slots:
            self.unresolved = 0
        for receipt in action.receipts:
            if receipt.tool_name != "crm_human_wrap_up_writeback":
                self.ledger.record_receipt(receipt)
        if "order_id" in action.slots and action.slots["order_id"] != self.context.get("order_id"):
            self.context.clear()
        self.context.update(action.slots)
        frame = env.active_frame or prior_frame
        excluded = {}
        if frame:
            for key, entry in frame.local_slots.items():
                if entry.excluded_values:
                    excluded[key] = [normalize_carrier_code(x) or x if key == "carrier" else x
                                     for x in entry.excluded_values]
        card = None
        if action.escalate:
            if env.active_frame:
                self.reducer.confirmation_gate.reject_confirmation(env.active_frame)
            explicit = ORDER.search(text)
            focus = explicit[0].upper() if explicit else self.context.get("order_id")
            extra = {k: self.context[k] for k in ("target_sku_id", "return_waybill", "new_city")
                     if k in self.context and self.context.get("order_id") == focus}
            ticket = self.handoff.initiate_handoff(
                env, self.ledger.receipts, self.commitments, action.escalation_code, self.history,
                focus_order=focus, details=extra,
            )
            card = ticket.whisper_card
            action.reply += DECLARATIVE_ESCALATION_RULES[action.escalation_code].customer_ack_template

        audit = self.auditor.audit(action.reply, action.receipts, self.commitments)
        if audit.fallback_triggered:
            action.buttons.clear()
            if env.active_frame:
                self.reducer.confirmation_gate.reject_confirmation(env.active_frame)
        self.issued = {b["payload"] for b in action.buttons}
        self.history.append({"role": "assistant", "content": audit.final_reply})
        env.state_version = version
        env.last_updated_ts = time.time()
        return TurnResult(
            turn_index=env.turn_index, ownership=env.ownership, reply_text=audit.final_reply,
            escalation_code=action.escalation_code, whisper_card=card,
            tool_receipts=action.receipts, business_events=action.events, active_slots=action.slots,
            excluded_slots=excluded, commands=du.commands, patches=du.patches, buttons=action.buttons,
            audit_codes=audit.violation_codes, detected_repair_type=du.arq.repair_type,
            compiler_backend=du.compiler_backend, latency_ms=round((time.perf_counter() - start) * 1000, 3)
        )
