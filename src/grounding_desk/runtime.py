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
    SessionOwnership, SlotPatch, ThreeFilterVerdict, ToolReceipt, UserLongTermPreference,
    WhisperCard,
)
from .engine.stack_reducer import StackReducer
from .handoff.escalation_engine import DECLARATIVE_ESCALATION_RULES, EscalationEngine
from .memory.admission_gate import LongTermMemoryAdmissionGate
from .memory.output_auditor import OutputGroundingAuditor
from .memory.receipt_ledger import ReceiptLedgerManager
from .sandbox.domain_db import SandboxCommerceDB, normalize_carrier_code
from .sandbox.tools import ScopedSandboxToolExecutor
from .storage.crash_reconciler import (
    DurableOperationLedger,
    DurableOperationRecord,
    OperationLedgerState,
    OperationReconciler,
    WriteStepSpec,
)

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
                 session_id: str = "demo", compiler: BaseDUCompiler | None = None,
                 durable_ledger: DurableOperationLedger | None = None):
        self.env = SessionEnvelope(session_id=session_id, authenticated_user_id=authenticated_user_id)
        self.tools = ScopedSandboxToolExecutor(db, default_session_id=session_id)
        self.compiler = compiler or DeterministicHybridDUCompiler()
        self.reducer = StackReducer()
        self.handoff = EscalationEngine()
        self.ledger = ReceiptLedgerManager(session_id=session_id)
        self.auditor = OutputGroundingAuditor()
        self.admission_gate = LongTermMemoryAdmissionGate()
        self.admitted_preferences: list[UserLongTermPreference] = []
        self.rejected_stale_memories: list[ThreeFilterVerdict] = []
        self.commitments: list[PinnedCommitment] = []
        self.history: list[dict] = []
        self.context: dict[str, Any] = {}
        self.unresolved = 0
        self.issued: set[str] = set()
        self.critical_write_locked: bool = False
        self._shielded_write_keys: set[str] = set()
        self.durable_ledger: DurableOperationLedger | None = durable_ledger
        self.in_flight_authorized_op: dict[str, Any] | None = None
        self._pending_delivery_wal_ops: list[DurableOperationRecord] = []

    def seed_stale_memories(self, memories: list[str]) -> None:
        """Filter candidate long-term memories through the 3-Filter + 5-Redline SoT Admission Gate."""
        for candidate in memories:
            verdict, pref = self.admission_gate.admit_preference(
                self.env.authenticated_user_id,
                self.env.session_id,
                candidate,
            )
            if verdict.admitted and pref is not None:
                self.admitted_preferences.append(pref)
            else:
                self.rejected_stale_memories.append(verdict)

    @staticmethod
    def _build_write_steps_from_quote(
        frame: Any,
        action_name: str,
        idempotency_key: str,
    ) -> list[WriteStepSpec]:
        quote = dict(frame.derived_validation.get("quote", {}))
        params = dict(quote.get("params", {}))
        pickup = params.pop("pickup", None)
        oid = frame.positive_slot_values().get("order_id")
        steps = [
            WriteStepSpec(
                action_name=action_name,
                order_id=oid,
                idempotency_key=idempotency_key,
                intended_params={"order_id": oid, **params} if oid else params,
            )
        ]
        if action_name == "execute_refund" and pickup:
            steps.append(
                WriteStepSpec(
                    action_name="book_return_pickup",
                    order_id=oid,
                    idempotency_key=idempotency_key,
                    intended_params={"order_id": oid, **pickup} if oid else dict(pickup),
                )
            )
        return steps

    def _execute_with_optional_wal(
        self,
        frame: Any,
        action_name: str,
        idempotency_key: str,
        state_version: int,
        pre_persisted_ops: list[DurableOperationRecord] | None = None,
    ) -> Action:
        """Execute a confirmed 2PC write and record WAL transitions when `durable_ledger` is attached."""
        wal_ops: list[DurableOperationRecord] = list(pre_persisted_ops or [])
        if self.durable_ledger is not None and not wal_ops:
            steps = self._build_write_steps_from_quote(frame, action_name, idempotency_key)
            wal_ops = self.durable_ledger.persist_intent_plan_sync(
                session_id=self.env.session_id,
                authenticated_user_id=self.env.authenticated_user_id,
                frame_id=frame.frame_id,
                state_version=state_version,
                writer_epoch=self.env.active_turn_epoch,
                steps=steps,
            )

        if self.durable_ledger is not None and wal_ops:
            wal_ops = [
                self.durable_ledger.transition_state_sync(
                    op.op_id, OperationLedgerState.DISPATCHED_UNCERTAIN
                )
                if op.status == OperationLedgerState.INTENT_PERSISTED
                else op
                for op in wal_ops
            ]

        action = execute(self.env, self.tools, idempotency_key)

        if self.durable_ledger is not None and wal_ops:
            if action.requires_confirmation:
                # Re-pricing detected mid-quote store change -> require fresh consent
                for op in wal_ops:
                    self.durable_ledger.transition_state_sync(
                        op.op_id,
                        OperationLedgerState.COMPENSATED_FAILED,
                        reply_text=action.reply,
                        error_detail="QUOTE_TERMS_CHANGED_RECONFIRM_REQUIRED",
                    )
                return action

            settled_ops: list[DurableOperationRecord] = []
            all_committed = True
            for op in wal_ops:
                matched_rcp = next(
                    (
                        r
                        for r in action.receipts
                        if r.tool_name == op.action_name
                        and r.idempotency_key == op.idempotency_key
                    ),
                    None,
                )
                matched_ev = next(
                    (
                        ev
                        for ev in action.events
                        if matched_rcp is not None and ev.receipt_no in matched_rcp.entity_refs
                    ),
                    action.events[0] if len(wal_ops) == 1 and action.events else None,
                )
                if matched_rcp is not None and matched_rcp.provenance == "TOOL_VERIFIED":
                    p_no = OperationReconciler._extract_provider_receipt_no(
                        op.action_name, matched_rcp, matched_ev
                    )
                    updated_op = self.durable_ledger.transition_state_sync(
                        op.op_id,
                        OperationLedgerState.PROVIDER_COMMITTED,
                        receipt=matched_rcp,
                        event=matched_ev,
                        provider_receipt_no=p_no,
                    )
                    settled_ops.append(updated_op)
                else:
                    all_committed = False
                    err_code = (
                        matched_rcp.error_code
                        if matched_rcp is not None and matched_rcp.error_code
                        else "WRITE_STEP_NOT_COMMITTED"
                    )
                    self.durable_ledger.transition_state_sync(
                        op.op_id,
                        OperationLedgerState.COMPENSATED_FAILED,
                        receipt=matched_rcp,
                        reply_text=action.reply,
                        error_detail=err_code,
                    )

            if all_committed and settled_ops:
                self._pending_delivery_wal_ops.extend(
                    self.durable_ledger.transition_state_sync(
                        op.op_id,
                        OperationLedgerState.SESSION_COMMITTED,
                        reply_text=action.reply,
                    )
                    for op in settled_ops
                )
        return action

    def authorize_in_flight_write(
        self,
        approval_utterance: str,
    ) -> list[DurableOperationRecord]:
        """Explicitly authorize and stage an active 2PC quote as an in-flight write operation.

        Strictly requires an explicit `WRITE_APPROVALS` token or issued `CONFIRM_ACTION` button
        payload. Weak backchannels (`"嗯"`, `"好"`, `"可以"`) or unquoted frames are rejected.
        """
        text = approval_utterance.strip().replace("\x00", "")
        btn_payload = (
            json.loads(text[len(BUTTON_PREFIX) :])
            if text.startswith(BUTTON_PREFIX) and text in self.issued
            else {}
        )
        is_explicit_consent = text.rstrip("。！!") in WRITE_APPROVALS or (
            bool(btn_payload)
            and btn_payload.get("sid") in (None, self.env.session_id)
            and btn_payload.get("action") == "CONFIRM_ACTION"
        )
        if not is_explicit_consent:
            raise ValueError("In-flight write requires explicit WRITE_APPROVALS or issued CONFIRM_ACTION button.")

        frame = self.env.active_frame
        if frame is None or frame.pending_confirmation is None:
            raise ValueError("No active 2PC PendingConfirmation available to authorize.")
        if frame.pending_confirmation.bound_state_version != self.env.state_version:
            raise ValueError("PendingConfirmation bound_state_version is stale.")

        verification = self.reducer.confirmation_gate.verify_and_consume_confirmation(
            self.env, frame
        )
        if not verification.approved or not verification.idempotency_key or not verification.consumed_confirmation:
            raise ValueError(f"2PC confirmation rejected: {verification.reason}")

        pc = verification.consumed_confirmation
        frame_oid = frame.positive_slot_values().get("order_id")
        wal_ops: list[DurableOperationRecord] = []
        if self.durable_ledger is not None:
            steps = self._build_write_steps_from_quote(frame, pc.action_name, verification.idempotency_key)
            wal_ops = self.durable_ledger.persist_intent_plan_sync(
                session_id=self.env.session_id,
                authenticated_user_id=self.env.authenticated_user_id,
                frame_id=frame.frame_id,
                state_version=self.env.state_version,
                writer_epoch=self.env.active_turn_epoch + 1,
                steps=steps,
            )
            wal_ops = [
                self.durable_ledger.transition_state_sync(
                    op.op_id, OperationLedgerState.DISPATCHED_UNCERTAIN
                )
                for op in wal_ops
            ]

        self.in_flight_authorized_op = {
            "frame_id": frame.frame_id,
            "order_id": frame_oid,
            "action_name": pc.action_name,
            "idempotency_key": verification.idempotency_key,
            "state_version": self.env.state_version,
            "wal_ops": wal_ops,
        }
        return wal_ops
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
        if re.search(r"(?:专员|人工).*(?:单号|编号)", text) and not re.search(
            r"转人工|转接|找人工|找真人", text
        ):
            for r in reversed(self.ledger.receipts):
                if r.tool_name == "crm_human_wrap_up_writeback" and r.entity_refs:
                    return Action("专员核实的单据为 " + "、".join(r.entity_refs) + "。", [r])
        escalation = self.handoff.evaluate_rules(env, user_utterance=text, du_result=du)
        if escalation.should_escalate:
            return Action(escalation_code=escalation.escalation_code)
        actions = {c.action for c in du.commands}
        if DialogueAction.CONFIRM_ACTION in actions:
            frame = env.active_frame
            pc = frame and frame.pending_confirmation
            btn_payload = (
                json.loads(text[len(BUTTON_PREFIX):])
                if text.startswith(BUTTON_PREFIX) and text in self.issued
                else {}
            )
            consent = text.rstrip("。！!") in WRITE_APPROVALS or (
                bool(btn_payload)
                and btn_payload.get("sid") in (None, env.session_id)
                and btn_payload.get("action") == "CONFIRM_ACTION"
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
        if confirmed and confirmed.approved and confirmed.consumed_confirmation:
            action = self._execute_with_optional_wal(
                frame,
                confirmed.consumed_confirmation.action_name,
                confirmed.idempotency_key,
                version,
            )
        else:
            gate.reject_confirmation(frame)
            action = prepare(env, self.tools, text)
        if action.requires_confirmation:
            pending = gate.issue_confirmation(env, frame, action.action_name,
                                              frame.positive_slot_values(), action.reply)
            action.buttons = [
                {"label": label, "payload": BUTTON_PREFIX + json.dumps({
                    "sid": env.session_id, "action": cmd, "frame_id": frame.frame_id, "confirm_id": pending.confirm_id,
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

    def _execute_shielded_in_flight_commit(
        self,
        interrupted_draft_order_id: str | None,
        version: int,
        extra_audit_codes: list[str],
    ) -> tuple[list[ToolReceipt], list[BusinessEvent]]:
        """Complete ONLY an already-authorized & persisted in-flight write under `critical_write_locked` shield.

        NEVER consumes or executes an unapproved `pending_confirmation` quote sitting in
        `AWAITING_CONFIRM`! If no explicit `WRITE_APPROVALS` authorization has been staged in
        `self.in_flight_authorized_op` (or persisted as `INTENT_PERSISTED` / `DISPATCHED_UNCERTAIN`
        in `self.durable_ledger`), returns zero side effects and leaves the order untouched.
        """
        env = self.env
        auth_op = self.in_flight_authorized_op

        # Check attached DurableOperationLedger if an authorized op was persisted prior to worker handoff
        if auth_op is None and self.durable_ledger is not None:
            incomplete = [
                op
                for op in self.durable_ledger.list_session_operations_sync(
                    env.session_id, only_incomplete=True
                )
                if op.status
                in (
                    OperationLedgerState.INTENT_PERSISTED,
                    OperationLedgerState.DISPATCHED_UNCERTAIN,
                )
            ]
            if incomplete:
                first_op = incomplete[0]
                auth_op = {
                    "frame_id": first_op.frame_id,
                    "order_id": first_op.order_id,
                    "action_name": first_op.action_name,
                    "idempotency_key": first_op.idempotency_key,
                    "state_version": first_op.state_version,
                    "wal_ops": incomplete,
                }

        if auth_op is None:
            # Frame is merely collecting slots or sitting in unapproved AWAITING_CONFIRM:
            # refuse to auto-execute any write, and clear unapproved confirmation on barge-in.
            if env.active_frame and env.active_frame.pending_confirmation is not None:
                self.reducer.confirmation_gate.reject_confirmation(env.active_frame)
            return [], []

        target_oid = auth_op.get("order_id")
        if interrupted_draft_order_id and target_oid and target_oid != interrupted_draft_order_id:
            return [], []

        frame = next(
            (f for f in env.frame_stack if f.frame_id == auth_op["frame_id"]),
            env.active_frame,
        )
        if frame is None:
            self.in_flight_authorized_op = None
            return [], []

        write_key = f"{auth_op['action_name']}:{target_oid or frame.frame_id}:{auth_op['idempotency_key']}"
        if write_key in self._shielded_write_keys:
            self.in_flight_authorized_op = None
            extra_audit_codes.append("DUPLICATE_IN_FLIGHT_WRITE_REJECTED")
            return [], []

        self.critical_write_locked = True
        self._shielded_write_keys.add(write_key)
        try:
            committed = self._execute_with_optional_wal(
                frame,
                auth_op["action_name"],
                auth_op["idempotency_key"],
                auth_op.get("state_version", version),
                pre_persisted_ops=auth_op.get("wal_ops"),
            )
            for rcp in committed.receipts:
                if rcp.tool_name != "crm_human_wrap_up_writeback":
                    self.ledger.record_receipt(rcp)
            if committed.done:
                verified = any(
                    (target_oid in r.entity_refs) and r.provenance == "TOOL_VERIFIED"
                    for r in committed.receipts
                )
                outcome = self.reducer.pop_frame_with_decay(
                    env, FrameStatus.COMPLETED if verified else FrameStatus.CANCELLED
                )
                if resumed := outcome.resumed_frame:
                    if resumed.pending_question:
                        resumed.pending_question.bound_state_version = version
            if committed.slots:
                self.context.update(committed.slots)
            self.history.append({"role": "assistant", "content": committed.reply})
            extra_audit_codes.append("CRITICAL_WRITE_SHIELDED_COMMIT")
            return committed.receipts, committed.events
        finally:
            self.in_flight_authorized_op = None
            self.critical_write_locked = False

    def step(self, user_utterance: str, *, barge_in: bool = False,
             interrupted_draft_order_id: str | None = None,
             critical_write_in_flight: bool = False,
             simulate_dangling_tool_call: str | None = None, duplicate_spam_count: int = 1,
             is_burst_packet: bool = False, expected_eou_bypass_0ms: bool = False,
             attachment_uri: str | None = None, modality: str = "TEXT") -> TurnResult:
        _ = (expected_eou_bypass_0ms, attachment_uri)
        start = time.perf_counter()
        env = self.env
        text = user_utterance.replace("\x00", "").strip()
        if self.ownership in HUMAN or (duplicate_spam_count > 1 and any(
            m.get("role") == "user" and m["content"] == text for m in self.history[-2:]
        )):
            return TurnResult(turn_index=env.turn_index, ownership=self.ownership, suppressed_reply=True)
        if BUTTON_PREFIX in text:
            if text not in self.issued or not text.startswith(BUTTON_PREFIX):
                raise ValueError("该按钮不属于当前轮次，请使用最新选项。")
            try:
                parsed_btn = json.loads(text[len(BUTTON_PREFIX):])
            except json.JSONDecodeError as exc:
                raise ValueError("无效的按钮载荷。") from exc
            if not isinstance(parsed_btn, dict) or parsed_btn.get("sid") not in (None, env.session_id):
                raise ValueError("该按钮不属于当前会话，请使用最新选项。")

        extra_audit_codes: list[str] = []
        shielded_receipts: list[ToolReceipt] = []
        shielded_events: list[BusinessEvent] = []

        if simulate_dangling_tool_call:
            self.history.append({"role": "assistant", "tool_calls": [{"id": simulate_dangling_tool_call}]})
            if sanitize_dangling_tool_calls(self.history) > 0:
                extra_audit_codes.append("DANGLING_TOOL_CALL_SANITIZED")

        version = env.state_version + 1
        if critical_write_in_flight:
            extra_audit_codes.append("CRITICAL_WRITE_SHIELD_ACTIVE")
            if barge_in:
                s_rcp, s_ev = self._execute_shielded_in_flight_commit(
                    interrupted_draft_order_id, version, extra_audit_codes
                )
                shielded_receipts.extend(s_rcp)
                shielded_events.extend(s_ev)
        elif barge_in:
            if env.active_frame:
                self.reducer.confirmation_gate.reject_confirmation(env.active_frame)
            if interrupted_draft_order_id:
                for frm in env.frame_stack:
                    if frm.positive_slot_values().get("order_id") == interrupted_draft_order_id:
                        self.reducer.confirmation_gate.reject_confirmation(frm)
                extra_audit_codes.append("BARGE_IN_DRAFT_ABORTED")

        self.history.append({"role": "user", "content": text})
        env.turn_index += 1
        env.active_turn_epoch += 1
        # Join fragments before clause detection, including separated order references.
        utterance = self._merge_packets(text, barge_in and not critical_write_in_flight) if is_burst_packet else text
        if text == "确认提交":
            utterance = "确认"
        du = self.compiler.compile(utterance, env)
        if du.arq.attempted_acl_violation_fields:
            extra_audit_codes.append("ACL_VIOLATION_BLOCKED")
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

        combined_receipts = [*shielded_receipts, *action.receipts]
        combined_events = [*shielded_events, *action.events]
        audit = self.auditor.audit(action.reply, combined_receipts, self.commitments)
        if audit.fallback_triggered:
            action.buttons.clear()
            if env.active_frame:
                self.reducer.confirmation_gate.reject_confirmation(env.active_frame)
        self.issued = {b["payload"] for b in action.buttons}
        self.history.append({"role": "assistant", "content": audit.final_reply})
        if self.durable_ledger is not None and self._pending_delivery_wal_ops:
            for op in self._pending_delivery_wal_ops:
                self.durable_ledger.transition_state_sync(
                    op.op_id,
                    OperationLedgerState.REPLY_DELIVERED,
                    reply_text=audit.final_reply,
                )
            self._pending_delivery_wal_ops.clear()
        env.state_version = version
        env.last_updated_ts = time.time()
        merged_audit_codes = list(dict.fromkeys([*extra_audit_codes, *audit.violation_codes]))
        return TurnResult(
            turn_index=env.turn_index, ownership=env.ownership, reply_text=audit.final_reply,
            escalation_code=action.escalation_code, whisper_card=card,
            tool_receipts=combined_receipts, business_events=combined_events, active_slots=action.slots,
            excluded_slots=excluded, commands=du.commands, patches=du.patches, buttons=action.buttons,
            audit_codes=merged_audit_codes, detected_repair_type=du.arq.repair_type,
            compiler_backend=du.compiler_backend, latency_ms=round((time.perf_counter() - start) * 1000, 3)
        )
