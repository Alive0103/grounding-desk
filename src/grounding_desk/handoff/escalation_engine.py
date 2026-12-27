"""Declarative Human-AI Escalation Engine, Zero-Repetition WhisperCard Builder & DPO Flywheel.

Guarantees:
1. Declarative Escalation Rules (`U01`..`S02`) with priority ordering, ticket idempotency,
   and post-wrap-up cooldown suppression.
2. Zero Retention-Loop Redlines: `U01_USER_EXPLICIT` and `S01_SENTIMENT_REDLINE` immediately
   escalate without ever trapping frustrated users in retention prompts ("亲我再帮您试试").
3. Zero-Repetition `WhisperCard`: packages `three_line_summary`, `verified_slots`,
   `tool_attempts_digest`, and `do_not_reask_fields` in <3s reading format.
4. Atomic Ownership FSM transitions (`AI_ACTIVE` -> `QUEUING_HUMAN` -> `HUMAN_ACTIVE` -> `WRAP_UP` -> `AI_ACTIVE`)
   plus reverse `HumanWrapUpWriteback` synchronization and automatic `DPOFlywheelSample` mining.
"""

from __future__ import annotations

import time
import uuid
from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts.commands import DUCompilationResult, DialogueAction, SlotSource
from grounding_desk.contracts.envelope import FrameStatus, SessionEnvelope, SessionOwnership
from grounding_desk.contracts.handoff import (
    DPOFlywheelSample,
    EscalationCode,
    HumanWrapUpWriteback,
    WhisperCard,
)
from grounding_desk.contracts.memory import PinnedCommitment, ToolReceipt

_EXPLICIT_HUMAN_KEYWORDS: tuple[str, ...] = (
    "转人工",
    "人工客服",
    "找真人",
    "真人客服",
    "人工专员",
    "转接专员",
    "叫你们主管",
    "找主管",
    "不要机器人",
    "别让机器人回",
)

_SENTIMENT_REDLINE_KEYWORDS: tuple[str, ...] = (
    "12315",
    "消费者协会",
    "消协",
    "工商局",
    "市场监管",
    "黑猫投诉",
    "媒体曝光",
    "曝光你们",
    "起诉你们",
    "报警",
    "诈骗平台",
    "骗子平台",
    "垃圾客服",
)


class DeclarativeEscalationRule(BaseModel):
    """Immutable declarative rule specification for an `EscalationCode`."""

    code: EscalationCode
    priority: int
    target_queue: str
    allow_retention_prompt: bool = False
    cooldown_seconds: float = 0.0
    customer_ack_template: str


DECLARATIVE_ESCALATION_RULES: dict[EscalationCode, DeclarativeEscalationRule] = {
    "S01_SENTIMENT_REDLINE": DeclarativeEscalationRule(
        code="S01_SENTIMENT_REDLINE",
        priority=100,
        target_queue="VIP_CRISIS_SPECIALIST_DESK",
        allow_retention_prompt=False,
        cooldown_seconds=0.0,
        customer_ack_template="非常抱歉给您带来不好的体验，已立即为您直连高级客服专员优先跟进处理。",
    ),
    "U01_USER_EXPLICIT": DeclarativeEscalationRule(
        code="U01_USER_EXPLICIT",
        priority=95,
        target_queue="GENERAL_HUMAN_DESK",
        allow_retention_prompt=False,
        cooldown_seconds=0.0,
        customer_ack_template="好的，正在立即为您转接人工客服专员，您此前已提供的信息无需重复说明。",
    ),
    "R01_HIGH_VALUE_APPROVAL": DeclarativeEscalationRule(
        code="R01_HIGH_VALUE_APPROVAL",
        priority=85,
        target_queue="AUTHORITY_APPROVAL_DESK",
        allow_retention_prompt=False,
        cooldown_seconds=60.0,
        customer_ack_template="这项申请需要专员审核，已转交核验记录。",
    ),
    "E01_SOT_TOOL_FAILURE": DeclarativeEscalationRule(
        code="E01_SOT_TOOL_FAILURE",
        priority=80,
        target_queue="TECH_RECOVERY_DESK",
        allow_retention_prompt=False,
        cooldown_seconds=60.0,
        customer_ack_template="系统接口暂时响应异常，为不耽误您的时间，已携带已核实信息为您转接人工专员处理。",
    ),
    "S02_STACK_OVERFLOW": DeclarativeEscalationRule(
        code="S02_STACK_OVERFLOW",
        priority=70,
        target_queue="COMPLEX_CASE_DESK",
        allow_retention_prompt=False,
        cooldown_seconds=120.0,
        customer_ack_template="您的多项业务诉求较复杂，已为您整理好全部待办事项并转接专属客服统一跟进。",
    ),
    "U02_CLARIFY_EXCEEDED": DeclarativeEscalationRule(
        code="U02_CLARIFY_EXCEEDED",
        priority=60,
        target_queue="GENERAL_HUMAN_DESK",
        allow_retention_prompt=True,
        cooldown_seconds=120.0,
        customer_ack_template="为更准确高效地解决您的问题，已为您转接人工客服专员继续协助。",
    ),
}


class EscalationEvaluation(BaseModel):
    """Decision output from declarative escalation rule evaluation."""

    should_escalate: bool
    escalation_code: EscalationCode | None = None
    rule: DeclarativeEscalationRule | None = None
    bypass_retention_loop: bool = True
    already_escalated_idempotent: bool = False
    suppressed_by_cooldown: bool = False
    target_queue: str | None = None
    customer_notice: str | None = None


class HandoffTicket(BaseModel):
    """Active handoff record tracking atomic queue/claim lifecycle & DPO context snapshot."""

    ticket_id: str = Field(default_factory=lambda: f"hnd_{uuid.uuid4().hex[:8]}")
    session_id: str
    escalation_code: EscalationCode
    target_queue: str
    whisper_card: WhisperCard
    assigned_agent_staff_id: str | None = None
    dialogue_context_snapshot: str = ""
    rejected_ai_output_snapshot: str = ""
    created_at_ts: float = Field(default_factory=time.time)
    claimed_at_ts: float | None = None


class EscalationEngine:
    """Bidirectional Human-AI Collaboration & Zero-Repetition Handoff Engine."""

    def __init__(
        self,
        *,
        max_slot_retries: int = 3,
        high_value_threshold_cny: float = 500.0,
        sot_error_threshold: int = 1,
    ) -> None:
        self.max_slot_retries = max_slot_retries
        self.high_value_threshold_cny = high_value_threshold_cny
        self.sot_error_threshold = sot_error_threshold

        self._active_tickets: dict[str, HandoffTicket] = {}
        self._last_handoff_context: dict[str, HandoffTicket] = {}
        self._cooldown_until: dict[tuple[str, EscalationCode], float] = {}
        self.dpo_samples: list[DPOFlywheelSample] = []

    def get_active_ticket(self, session_id: str) -> HandoffTicket | None:
        return self._active_tickets.get(session_id)

    def evaluate_rules(
        self,
        env: SessionEnvelope,
        *,
        user_utterance: str = "",
        du_result: DUCompilationResult | None = None,
        receipts: list[ToolReceipt] | None = None,
        requested_amount_cny: float | None = None,
        now_ts: float | None = None,
    ) -> EscalationEvaluation:
        """Evaluate declarative rules (`U01`..`S02`) in strict priority order with idempotency & cooldown."""
        now = now_ts if now_ts is not None else time.time()

        # Idempotency check: if session is already QUEUING_HUMAN or HUMAN_ACTIVE, return idempotent hit
        if env.ownership in (SessionOwnership.QUEUING_HUMAN, SessionOwnership.HUMAN_ACTIVE):
            existing = self._active_tickets.get(env.session_id)
            code: EscalationCode = (
                existing.escalation_code if existing is not None else "U01_USER_EXPLICIT"
            )
            rule = DECLARATIVE_ESCALATION_RULES[code]
            return EscalationEvaluation(
                should_escalate=True,
                escalation_code=code,
                rule=rule,
                bypass_retention_loop=not rule.allow_retention_prompt,
                already_escalated_idempotent=True,
                suppressed_by_cooldown=False,
                target_queue=rule.target_queue,
                customer_notice=rule.customer_ack_template,
            )

        matched_codes: list[EscalationCode] = []

        # 1. S01_SENTIMENT_REDLINE
        is_redline_sentiment = (
            env.last_sentiment == "REDLINE_ANGRY"
            or (du_result is not None and du_result.arq.user_sentiment == "REDLINE_ANGRY")
            or any(kw in user_utterance for kw in _SENTIMENT_REDLINE_KEYWORDS)
        )
        if is_redline_sentiment:
            matched_codes.append("S01_SENTIMENT_REDLINE")

        # 2. U01_USER_EXPLICIT
        has_du_explicit = False
        du_requested_code: EscalationCode | None = None
        if du_result is not None:
            for cmd in du_result.commands:
                if cmd.action == DialogueAction.ESCALATE_HUMAN:
                    if cmd.escalation_code in DECLARATIVE_ESCALATION_RULES:
                        du_requested_code = cmd.escalation_code  # type: ignore[assignment]
                    else:
                        has_du_explicit = True

        if has_du_explicit or any(kw in user_utterance for kw in _EXPLICIT_HUMAN_KEYWORDS):
            matched_codes.append("U01_USER_EXPLICIT")
        if du_requested_code is not None and du_requested_code not in matched_codes:
            matched_codes.append(du_requested_code)

        # 3. R01_HIGH_VALUE_APPROVAL
        effective_amount = requested_amount_cny
        if effective_amount is None and env.active_frame is not None:
            for key in ("amount_cny", "refund_amount", "compensation_amount", "claim_amount"):
                entry = env.active_frame.local_slots.get(key)
                if entry is not None and isinstance(entry.value, (int, float)):
                    effective_amount = float(entry.value)
                    break
        if effective_amount is not None and effective_amount > self.high_value_threshold_cny:
            matched_codes.append("R01_HIGH_VALUE_APPROVAL")

        # 4. E01_SOT_TOOL_FAILURE
        tool_errors = [r for r in (receipts or []) if r.provenance == "TOOL_ERROR"]
        if len(tool_errors) >= self.sot_error_threshold:
            matched_codes.append("E01_SOT_TOOL_FAILURE")

        # 5. S02_STACK_OVERFLOW
        live_frames = [
            f
            for f in env.frame_stack
            if f.status not in (FrameStatus.COMPLETED, FrameStatus.CANCELLED)
        ]
        if len(live_frames) > env.max_stack_depth:
            matched_codes.append("S02_STACK_OVERFLOW")

        # 6. U02_CLARIFY_EXCEEDED
        if env.active_frame is not None and any(
            cnt >= self.max_slot_retries for cnt in env.active_frame.retry_counts.values()
        ):
            matched_codes.append("U02_CLARIFY_EXCEEDED")

        if not matched_codes:
            return EscalationEvaluation(should_escalate=False)

        # Sort matched codes by declarative rule priority descending
        matched_codes.sort(
            key=lambda c: DECLARATIVE_ESCALATION_RULES[c].priority, reverse=True
        )

        for candidate_code in matched_codes:
            rule = DECLARATIVE_ESCALATION_RULES[candidate_code]
            cooldown_deadline = self._cooldown_until.get((env.session_id, candidate_code), 0.0)
            # U01_USER_EXPLICIT and S01_SENTIMENT_REDLINE have cooldown_seconds == 0.0 and NEVER trap users!
            if rule.cooldown_seconds > 0 and now < cooldown_deadline:
                continue
            return EscalationEvaluation(
                should_escalate=True,
                escalation_code=candidate_code,
                rule=rule,
                bypass_retention_loop=not rule.allow_retention_prompt,
                already_escalated_idempotent=False,
                suppressed_by_cooldown=False,
                target_queue=rule.target_queue,
                customer_notice=rule.customer_ack_template,
            )

        top_suppressed = DECLARATIVE_ESCALATION_RULES[matched_codes[0]]
        return EscalationEvaluation(
            should_escalate=False,
            escalation_code=matched_codes[0],
            rule=top_suppressed,
            bypass_retention_loop=not top_suppressed.allow_retention_prompt,
            suppressed_by_cooldown=True,
            target_queue=top_suppressed.target_queue,
        )

    def build_whisper_card(
        self,
        env: SessionEnvelope,
        receipts: list[ToolReceipt],
        commitments: list[PinnedCommitment],
        escalation_code: EscalationCode,
        recent_messages: list[dict[str, Any]],
        *,
        focus_order: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> WhisperCard:
        """Construct a 3-second scannable `WhisperCard` guaranteeing zero customer repetition."""
        verified_slots: dict[str, Any] = {}
        do_not_reask: list[str] = []

        def _add_no_reask(field_name: str) -> None:
            if field_name and field_name not in do_not_reask:
                do_not_reask.append(field_name)

        if env.authenticated_user_id:
            verified_slots["authenticated_user_id"] = env.authenticated_user_id
            _add_no_reask("authenticated_user_id")

        # Harvest all collected/confirmed slots across active & suspended frames
        for frame in env.frame_stack:
            if focus_order and frame.positive_slot_values().get("order_id") != focus_order:
                continue
            if frame.status == FrameStatus.CANCELLED:
                continue
            for slot_key, entry in frame.local_slots.items():
                if entry.value is not None:
                    verified_slots[slot_key] = entry.value
                    if entry.confirmed or entry.source in (
                        SlotSource.USER_EXPLICIT,
                        SlotSource.BUTTON_PAYLOAD,
                        SlotSource.TOOL_VERIFIED,
                    ):
                        _add_no_reask(slot_key)

        # Harvest verified entities & tool execution digest
        tool_digest: list[str] = []
        verified_entities: list[str] = []
        unresolved_disagreements: list[str] = []

        for rcp in receipts:
            ents_str = ",".join(rcp.entity_refs) if rcp.entity_refs else "none"
            err_suffix = f", error={rcp.error_code}" if rcp.error_code else ""
            tool_digest.append(
                f"[T{rcp.turn_index}] {rcp.tool_name} -> {rcp.provenance} (entities={ents_str}{err_suffix})"
            )
            if rcp.provenance == "TOOL_VERIFIED":
                if rcp.tool_name == "list_user_orders" or (focus_order and focus_order not in rcp.entity_refs):
                    continue
                for ent in rcp.entity_refs:
                    if ent not in verified_entities:
                        verified_entities.append(ent)
                    if ent.startswith("ORD-"):
                        verified_slots.setdefault("order_id", ent)
                        _add_no_reask("order_id")
                    elif ent.startswith("RF-"):
                        verified_slots.setdefault("refund_id", ent)
                        _add_no_reask("refund_id")
                    elif ent.startswith("SF-"):
                        verified_slots.setdefault("waybill_id", ent)
                        _add_no_reask("waybill_id")
            elif rcp.provenance == "TOOL_ERROR":
                unresolved_disagreements.append(
                    f"Tool {rcp.tool_name} failed ({rcp.error_code or 'TOOL_ERROR'})"
                )

        for key, value in (details or {}).items():
            verified_slots[key] = value
            _add_no_reask(key)

        # Latest customer utterance preview for Line 1
        latest_user_utterance = ""
        for msg in reversed(recent_messages):
            if msg.get("role") == "user" and str(msg.get("content", "")).strip():
                latest_user_utterance = str(msg["content"]).strip()
                break
        if len(latest_user_utterance) > 60:
            latest_user_utterance = latest_user_utterance[:57] + "..."

        unfulfilled_commitments = [c for c in commitments if not c.fulfilled]
        active_flow_desc = env.active_flow_id or "general_inquiry"
        slots_preview = (
            ", ".join(
                f"{k}={v}"
                for k, v in list(verified_slots.items())[:5]
                if k != "authenticated_user_id"
            )
            or "无额外业务槽位"
        )
        entities_preview = ", ".join(verified_entities[:4]) or "暂无已核验单据"

        three_line_summary = [
            f"1. [触发:{escalation_code}] 用户 {env.authenticated_user_id} (情绪:{env.last_sentiment}) 最新诉求: {latest_user_utterance or '请求人工协助'}",
            f"2. [进展:{active_flow_desc}] 已核验单据: {entities_preview} | 已确认信息: {slots_preview}",
            f"3. [接手提示] 待兑现承诺 {len(unfulfilled_commitments)} 项；禁止重复询问字段: {', '.join(do_not_reask) or '无'}",
        ]

        return WhisperCard(
            session_id=env.session_id,
            issue_id=env.linked_issue_id,
            escalation_code=escalation_code,
            three_line_summary=three_line_summary,
            verified_slots=verified_slots,
            tool_attempts_digest=tool_digest,
            do_not_reask_fields=do_not_reask,
            pinned_commitments=list(unfulfilled_commitments),
            unresolved_disagreements=unresolved_disagreements,
        )

    def initiate_handoff(
        self,
        env: SessionEnvelope,
        receipts: list[ToolReceipt],
        commitments: list[PinnedCommitment],
        escalation_code: EscalationCode,
        recent_messages: list[dict[str, Any]],
        *,
        focus_order: str | None = None,
        details: dict[str, Any] | None = None,
        rejected_ai_output: str | None = None,
        now_ts: float | None = None,
    ) -> HandoffTicket:
        """Atomically transition `env.ownership` to `QUEUING_HUMAN` and generate `WhisperCard`.

        Idempotent if `env.session_id` already has an active `QUEUING_HUMAN` or `HUMAN_ACTIVE` ticket.
        """
        if (
            env.ownership in (SessionOwnership.QUEUING_HUMAN, SessionOwnership.HUMAN_ACTIVE)
            and env.session_id in self._active_tickets
        ):
            return self._active_tickets[env.session_id]

        now = now_ts if now_ts is not None else time.time()
        card = self.build_whisper_card(
            env, receipts, commitments, escalation_code, recent_messages,
            focus_order=focus_order, details=details,
        )
        rule = DECLARATIVE_ESCALATION_RULES[escalation_code]

        # Snapshot context & rejected AI output for offline DPO alignment flywheel
        ctx_lines: list[str] = []
        last_ai_msg = ""
        for msg in recent_messages[-8:]:
            role = str(msg.get("role", "user"))
            content = str(msg.get("content", "")).strip()
            if content:
                ctx_lines.append(f"{role}: {content}")
            if role == "assistant" and content:
                last_ai_msg = content

        rejected_snapshot = (
            rejected_ai_output
            if rejected_ai_output is not None
            else (last_ai_msg or "[ESCALATED_BEFORE_AI_RESPONSE]")
        )

        # Atomic state envelope transition -> QUEUING_HUMAN
        env.ownership = SessionOwnership.QUEUING_HUMAN
        env.state_version += 1
        env.last_updated_ts = now

        ticket = HandoffTicket(
            session_id=env.session_id,
            escalation_code=escalation_code,
            target_queue=rule.target_queue,
            whisper_card=card,
            dialogue_context_snapshot="\n".join(ctx_lines),
            rejected_ai_output_snapshot=rejected_snapshot,
            created_at_ts=now,
        )
        self._active_tickets[env.session_id] = ticket
        self._last_handoff_context[env.session_id] = ticket
        return ticket

    def activate_human_agent(
        self,
        env: SessionEnvelope,
        agent_staff_id: str,
        *,
        now_ts: float | None = None,
    ) -> HandoffTicket | None:
        """Atomically transition `env.ownership` from `QUEUING_HUMAN` to `HUMAN_ACTIVE`."""
        now = now_ts if now_ts is not None else time.time()
        ticket = self._active_tickets.get(env.session_id)

        if env.ownership == SessionOwnership.HUMAN_ACTIVE and ticket is not None:
            if ticket.assigned_agent_staff_id == agent_staff_id:
                return ticket

        if env.ownership not in (SessionOwnership.QUEUING_HUMAN, SessionOwnership.HUMAN_ACTIVE):
            raise ValueError(
                f"Cannot transition session '{env.session_id}' to HUMAN_ACTIVE from {env.ownership.value}"
            )

        env.ownership = SessionOwnership.HUMAN_ACTIVE
        env.state_version += 1
        env.last_updated_ts = now

        if ticket is not None:
            ticket.assigned_agent_staff_id = agent_staff_id
            ticket.claimed_at_ts = now
        return ticket

    def apply_wrap_up_writeback(
        self,
        env: SessionEnvelope,
        receipts: list[ToolReceipt],
        commitments: list[PinnedCommitment],
        writeback: HumanWrapUpWriteback,
    ) -> DPOFlywheelSample | None:
        """Synchronize reverse Human-to-AI wrap-up facts back into session state, receipts, and
        pinned commitments, returning a mined `DPOFlywheelSample` when `human_chosen_response` is present.
        """
        if writeback.session_id != env.session_id:
            raise ValueError(
                f"Writeback session_id '{writeback.session_id}' mismatches envelope '{env.session_id}'"
            )

        prior_ticket = self._active_tickets.pop(env.session_id, None) or self._last_handoff_context.get(
            env.session_id
        )
        escalation_code: EscalationCode = (
            prior_ticket.escalation_code if prior_ticket is not None else "U01_USER_EXPLICIT"
        )

        # 1. Step through WRAP_UP -> AI_ACTIVE so post-handoff AI turns resume seamlessly
        env.ownership = SessionOwnership.WRAP_UP
        if writeback.issue_id:
            env.linked_issue_id = writeback.issue_id
        if writeback.resolution_status == "RESOLVED":
            env.last_sentiment = "CALM"
            if env.active_frame is not None:
                env.active_frame.status = FrameStatus.COMPLETED

        # 2. Inject human-verified entities as an authoritative TOOL_VERIFIED receipt
        if writeback.new_verified_entities or writeback.summary_for_future_ai_turns:
            receipts.append(
                ToolReceipt(
                    session_id=env.session_id,
                    turn_index=env.turn_index,
                    tool_name="crm_human_wrap_up_writeback",
                    provenance="TOOL_VERIFIED",
                    entity_refs=list(writeback.new_verified_entities),
                    summary_facts={
                        "agent_staff_id": writeback.agent_staff_id,
                        "resolution_status": writeback.resolution_status,
                        "summary_for_future_ai_turns": writeback.summary_for_future_ai_turns,
                    },
                    verified_at_ts=writeback.completed_at_ts,
                    ttl_seconds=86400,
                )
            )

        # 3. Reconcile updated or newly promised PinnedCommitments
        existing_by_id = {c.commitment_id: c for c in commitments}
        for upd in writeback.updated_commitments:
            cid = upd.get("commitment_id")
            if cid and cid in existing_by_id:
                target_cmt = existing_by_id[cid]
                if "fulfilled" in upd:
                    target_cmt.fulfilled = bool(upd["fulfilled"])
                if "fulfillment_ref" in upd:
                    target_cmt.fulfillment_ref = upd["fulfillment_ref"]
                if "exact_terms" in upd and upd["exact_terms"]:
                    target_cmt.exact_terms = str(upd["exact_terms"])
                if "deadline_ts" in upd:
                    target_cmt.deadline_ts = upd["deadline_ts"]
            else:
                new_cmt = PinnedCommitment(
                    commitment_id=cid or f"pin_{uuid.uuid4().hex[:6]}",
                    session_id=env.session_id,
                    issue_id=writeback.issue_id or env.linked_issue_id,
                    created_at_turn=env.turn_index,
                    promise_type=upd.get("promise_type", "SLA_CALLBACK"),
                    exact_terms=str(upd.get("exact_terms", writeback.summary_for_future_ai_turns)),
                    bound_order_id=upd.get("bound_order_id"),
                    amount_cny=upd.get("amount_cny"),
                    deadline_ts=upd.get("deadline_ts"),
                    fulfilled=bool(upd.get("fulfilled", False)),
                    fulfillment_ref=upd.get("fulfillment_ref"),
                )
                commitments.append(new_cmt)
                existing_by_id[new_cmt.commitment_id] = new_cmt

        # 4. Arm post-wrap-up cooldown for rules with cooldown_seconds > 0 and restore AI_ACTIVE continuity
        rule = DECLARATIVE_ESCALATION_RULES[escalation_code]
        if rule.cooldown_seconds > 0:
            self._cooldown_until[(env.session_id, escalation_code)] = (
                writeback.completed_at_ts + rule.cooldown_seconds
            )

        env.ownership = SessionOwnership.AI_ACTIVE
        env.state_version += 1
        env.last_updated_ts = writeback.completed_at_ts

        # 5. Mine DPO alignment training pair if specialist recorded chosen human response
        if writeback.human_chosen_response and writeback.human_chosen_response.strip():
            sample = DPOFlywheelSample(
                session_id=env.session_id,
                escalation_code=escalation_code,
                dialogue_context=(
                    prior_ticket.dialogue_context_snapshot
                    if prior_ticket is not None and prior_ticket.dialogue_context_snapshot
                    else writeback.summary_for_future_ai_turns
                ),
                rejected_ai_output=(
                    prior_ticket.rejected_ai_output_snapshot
                    if prior_ticket is not None and prior_ticket.rejected_ai_output_snapshot
                    else "[ESCALATED_TURN]"
                ),
                chosen_human_resolution=writeback.human_chosen_response.strip(),
                created_at_ts=writeback.completed_at_ts,
            )
            self.dpo_samples.append(sample)
            return sample

        return None
