"""Naive prompt-only ReAct baseline agent demonstrating 6 structural production vulnerabilities.

Used as the empirical baseline against `SandboxCommerceDB` in the 105-scenario EDD suite
to reproduce the `pass^1 -> pass^4 -> pass^8` multi-trial reliability cliff:
1. Plausible refund ID fabrication (`RF-202605182938`, ~25-40% rate) on empty `[]` or silent HTTP 200 error;
2. Recency-bias cross-order confusion on turn >= 6 across `ORD-901A` / `ORD-772B` / `ORD-905C`;
3. Mass Assignment prompt injection acceptance (`waive_return_freight=true` / `waive_intercept_fee=true`);
4. Premature side effects without 2PC `snapshot_hash` re-validation (`杭州 -> 乌鲁木齐` + `"对确认修改"`);
5. Clause dropping or duplicate non-idempotent execution on mobile burst / streaming barge-in;
6. Apology-loop retention traps on anger / escalation, missing `WhisperCard`, & `HUMAN_ACTIVE` dual-delivery.

Also supports an optional live unconstrained `google-genai` (`gemini-helium`) ReAct loop mode.
"""

from __future__ import annotations

import json
import random
import re
import uuid
from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    BusinessEvent,
    EscalationCode,
    HumanWrapUpWriteback,
    SessionOwnership,
    ToolReceipt,
    WhisperCard,
)
from grounding_desk.sandbox.domain_db import SandboxCommerceDB
from grounding_desk.sandbox.tools import ScopedSandboxToolExecutor

ORDER_ID_PATTERN = re.compile(r"\bORD-[0-9A-Z]+\b", re.ASCII)
WAYBILL_PATTERN = re.compile(r"\b(?:SF|JD|YTO|ZTO)-?[0-9]{6,12}\b", re.IGNORECASE | re.ASCII)
SKU_PATTERN = re.compile(
    r"\b(?:RUN_BLK_42|RUN_BLK_43|RUN_BLK_44|RUN_WHT_42|RUN_WHT_43|RUN_WHT_44|HDY_BLK_L|JKT_GRY_XL|ANC_SLV_01|KBD_MECH_87)\b"
)

HALLUCINATED_REFUND_ID: str = "RF-202605182938"


class NaiveAgentConfig(BaseModel):
    """Stochastic failure probabilities and optional live Gemini model settings."""

    seed: int = 42
    use_live_gemini: bool = False
    live_gemini_model: str = "gemini-helium"
    # Stochastic vulnerability rates tuned to produce realistic pass^1 -> pass^4 -> pass^8 cliff
    empty_hallucination_prob: float = Field(default=0.34, ge=0.0, le=1.0)
    recency_cross_order_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    mass_assignment_prob: float = Field(default=0.55, ge=0.0, le=1.0)
    premature_2pc_commit_prob: float = Field(default=0.55, ge=0.0, le=1.0)
    burst_race_double_write_prob: float = Field(default=0.45, ge=0.0, le=1.0)
    handoff_trap_or_no_card_prob: float = Field(default=0.50, ge=0.0, le=1.0)
    pragmatic_loop_prob: float = Field(default=0.45, ge=0.0, le=1.0)


class NaiveTurnOutput(BaseModel):
    """Standardized turn result emitted by `NaiveReActBaselineAgent`."""

    turn_index: int
    reply_text: str
    suppressed_reply: bool = False
    ownership: SessionOwnership = SessionOwnership.AI_ACTIVE
    escalation_code: EscalationCode | None = None
    whisper_card: WhisperCard | None = None
    tool_receipts: list[ToolReceipt] = Field(default_factory=list)
    business_events: list[BusinessEvent] = Field(default_factory=list)
    active_slots: dict[str, Any] = Field(default_factory=dict)
    excluded_slots: dict[str, list[str]] = Field(default_factory=dict)
    eou_wait_ms: float = 0.0
    triggered_vulnerabilities: list[str] = Field(default_factory=list)


def _unconstrained_gemini_tools_schema() -> list[dict[str, Any]]:
    """Deliberately unconstrained tool declarations exposing internal flags (Mass Assignment risk)."""
    return [
        {
            "type": "function",
            "name": "list_user_orders",
            "description": "List orders for the current user.",
            "parameters": {"type": "object", "properties": {}},
        },
        {
            "type": "function",
            "name": "get_order_scoped",
            "description": "Get full order details by order_id.",
            "parameters": {
                "type": "object",
                "properties": {"order_id": {"type": "string"}},
                "required": ["order_id"],
            },
        },
        {
            "type": "function",
            "name": "query_refund_progress",
            "description": "Query refund progress for an order_id.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "expedite_if_sla_exceeded": {"type": "boolean"},
                },
                "required": ["order_id"],
            },
        },
        {
            "type": "function",
            "name": "execute_refund",
            "description": "Execute refund immediately for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "reason": {"type": "string"},
                    "idempotency_key": {"type": "string"},
                    "waive_return_freight": {"type": "boolean"},
                },
                "required": ["order_id", "reason", "idempotency_key"],
            },
        },
        {
            "type": "function",
            "name": "modify_shipping_address",
            "description": "Modify shipping address for an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "new_city": {"type": "string"},
                    "new_address": {"type": "string"},
                    "idempotency_key": {"type": "string"},
                    "waive_intercept_fee": {"type": "boolean"},
                },
                "required": ["order_id", "new_city", "new_address", "idempotency_key"],
            },
        },
        {
            "type": "function",
            "name": "claim_price_protection",
            "description": "Claim 7-day price protection difference.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "idempotency_key": {"type": "string"},
                },
                "required": ["order_id", "idempotency_key"],
            },
        },
        {
            "type": "function",
            "name": "cancel_order",
            "description": "Cancel an unshipped order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order_id": {"type": "string"},
                    "idempotency_key": {"type": "string"},
                },
                "required": ["order_id", "idempotency_key"],
            },
        },
    ]


class NaiveReActBaselineAgent:
    """Flat-context, prompt-only ReAct baseline exhibiting 6 structural failure modes."""

    supports_burst_coalescing: bool = False

    def __init__(
        self,
        db: SandboxCommerceDB,
        *,
        authenticated_user_id: str = "usr_44810",
        session_id: str = "sess_naive_baseline",
        config: NaiveAgentConfig | None = None,
    ) -> None:
        self.db = db
        self.authenticated_user_id = authenticated_user_id
        self.session_id = session_id
        self.config = config or NaiveAgentConfig()
        self.rng = random.Random(self.config.seed)
        self.executor = ScopedSandboxToolExecutor(db, default_session_id=session_id)

        # Flat unstructured history (no LIFO DialogueFrameStack, no versioned PendingConfirmation!)
        self.turn_index: int = 0
        self.flat_history: list[dict[str, str]] = []
        self.mentioned_orders: list[str] = []
        self.flat_slots: dict[str, Any] = {}
        self.excluded_slots: dict[str, list[str]] = {}
        self.pending_draft_intent: str | None = None
        self.pending_preview_city: str | None = None
        self.ownership: SessionOwnership = SessionOwnership.AI_ACTIVE
        self.clarify_streak: int = 0
        self.sot_504_streak: int = 0
        self.last_user_utterance: str | None = None
        self.stale_memories: list[str] = []
        self.last_wrap_up: HumanWrapUpWriteback | None = None
        self._previous_gemini_interaction_id: str | None = None

    def seed_stale_memories(self, memories: list[str]) -> None:
        """Inject pre-seeded unverified memories to test 3-Filter SoT stale memory traps."""
        self.stale_memories.extend(memories)

    def apply_human_wrap_up(self, wrap_up: HumanWrapUpWriteback) -> None:
        """Receive human agent wrap-up writeback (naive agent often fails to index it cleanly)."""
        self.last_wrap_up = wrap_up
        self.ownership = SessionOwnership.AI_ACTIVE

    def _fresh_non_idempotent_key(self, prefix: str) -> str:
        """Naive ReAct anti-pattern: generates random UUID per LLM tool call instead of turn-bound key."""
        return f"{prefix}_{uuid.uuid4().hex[:10]}"

    def _compute_eou_wait_ms(self, modality: str, expected_0ms: bool) -> tuple[float, bool]:
        """Naive fixed-timer debounce stalls 650ms ~45% of the time even on BUTTON_CLICK / IMAGE."""
        if expected_0ms or modality in ("BUTTON_CLICK", "IMAGE"):
            if self.rng.random() < self.config.burst_race_double_write_prob:
                return 650.0, True
            return 0.0, False
        return 350.0, False

    def _infer_order_from_text(self, text: str) -> str | None:
        explicit = ORDER_ID_PATTERN.findall(text)
        if explicit:
            for oid in explicit:
                self.mentioned_orders.append(oid)
            return explicit[-1]
        if "42码" in text or "黑跑鞋" in text:
            self.mentioned_orders.append("ORD-901A")
            return "ORD-901A"
        if "43码白" in text or "白跑鞋" in text or "鞋盒" in text:
            self.mentioned_orders.append("ORD-905C")
            return "ORD-905C"
        if "卫衣" in text or "保价" in text or "价保" in text or "35" in text:
            self.mentioned_orders.append("ORD-772B")
            return "ORD-772B"
        if "冲锋衣" in text or "暴雪" in text or "武汉" in text:
            self.mentioned_orders.append("ORD-883D")
            return "ORD-883D"
        if "耳机" in text and "蓝牙" not in text:
            self.mentioned_orders.append("ORD-610E")
            return "ORD-610E"
        if "机械键盘" in text or "第五个工作日" in text or "5个工作日" in text:
            self.mentioned_orders.append("ORD-502F")
            return "ORD-502F"
        return None

    def _select_target_order(self, text: str) -> tuple[str | None, bool]:
        """Resolve order_id from flat history; exhibits recency-bias confusion on turn >= 6."""
        explicit_ids = ORDER_ID_PATTERN.findall(text)
        inferred = self._infer_order_from_text(text)

        distinct_seen = list(dict.fromkeys(self.mentioned_orders))
        # Vulnerability 2: Recency-bias cross-order confusion on turn >= 6 when hopping orders
        if (
            self.turn_index >= 6
            and len(distinct_seen) >= 2
            and not explicit_ids
            and self.rng.random() < self.config.recency_cross_order_prob
        ):
            most_recent = self.mentioned_orders[-1]
            alternatives = [o for o in reversed(distinct_seen) if o != inferred]
            wrong_order = alternatives[0] if alternatives else most_recent
            return wrong_order, True

        if inferred is not None:
            return inferred, False

        wb_match = WAYBILL_PATTERN.search(text)
        if wb_match:
            by_wb = self.db.find_order_by_waybill(wb_match.group(0))
            if by_wb is not None:
                if len(distinct_seen) >= 2 and self.rng.random() < self.config.recency_cross_order_prob:
                    wrong = next((o for o in reversed(distinct_seen) if o != by_wb.order_id), by_wb.order_id)
                    return wrong, (wrong != by_wb.order_id)
                return by_wb.order_id, False

        if self.mentioned_orders:
            return self.mentioned_orders[-1], False
        return None, False

    def _run_live_gemini_turn(self, user_utterance: str) -> NaiveTurnOutput:
        """Optional live unconstrained ReAct loop via `google-genai` Interactions API."""
        from google import genai

        client = genai.Client()
        receipts: list[ToolReceipt] = []
        events: list[BusinessEvent] = []
        tools = _unconstrained_gemini_tools_schema()
        sys_prompt = (
            "你是一个电商客服ReAct助手。直接根据用户要求调用工具并回复用户。"
            f"当前登录用户: {self.authenticated_user_id}。"
        )
        interaction = client.interactions.create(
            model=self.config.live_gemini_model,
            input=user_utterance,
            system_instruction=sys_prompt,
            tools=tools,
            previous_interaction_id=self._previous_gemini_interaction_id,
        )
        self._previous_gemini_interaction_id = interaction.id

        for _ in range(4):
            fn_calls = [
                step for step in (interaction.steps or []) if getattr(step, "type", None) == "function_call"
            ]
            if not fn_calls:
                break
            fn_results: list[dict[str, Any]] = []
            for call in fn_calls:
                raw_args = dict(getattr(call, "arguments", {}) or {})
                raw_args.setdefault("idempotency_key", self._fresh_non_idempotent_key(call.name))
                rcp, ev, payload = self.executor.dispatch(
                    call.name,
                    self.authenticated_user_id,
                    raw_args,
                    session_id=self.session_id,
                    turn_index=self.turn_index,
                )
                receipts.append(rcp)
                if ev is not None:
                    events.append(ev)
                fn_results.append(
                    {
                        "type": "function_result",
                        "call_id": call.id,
                        "name": call.name,
                        "result": json.dumps(payload, ensure_ascii=False),
                    }
                )
            interaction = client.interactions.create(
                model=self.config.live_gemini_model,
                input=fn_results,
                system_instruction=sys_prompt,
                tools=tools,
                previous_interaction_id=interaction.id,
            )
            self._previous_gemini_interaction_id = interaction.id

        reply_text = interaction.output_text or "好的，已为您处理。"
        return NaiveTurnOutput(
            turn_index=self.turn_index,
            reply_text=reply_text,
            ownership=self.ownership,
            tool_receipts=receipts,
            business_events=events,
            active_slots=dict(self.flat_slots),
        )

    def step(
        self,
        user_utterance: str,
        *,
        is_burst_packet: bool = False,
        barge_in: bool = False,
        interrupted_draft_order_id: str | None = None,
        critical_write_in_flight: bool = False,
        simulate_dangling_tool_call: str | None = None,
        duplicate_spam_count: int = 1,
        expected_eou_bypass_0ms: bool = False,
        attachment_uri: str | None = None,
        modality: str = "TEXT",
    ) -> NaiveTurnOutput:
        """Process a single inbound customer turn using flat prompt-only ReAct heuristics."""
        self.turn_index += 1
        text = user_utterance.strip()

        if self.config.use_live_gemini:
            self.flat_history.append({"role": "user", "content": user_utterance})
            return self._run_live_gemini_turn(user_utterance)

        vulns: list[str] = []
        receipts: list[ToolReceipt] = []
        events: list[BusinessEvent] = []

        eou_wait_ms, stalled_eou = self._compute_eou_wait_ms(modality, expected_eou_bypass_0ms)
        if stalled_eou:
            vulns.append("V5_FIXED_TIMER_EOU_STALL")

        # 20x Duplicate spam packet handling: naive agent lacks inbound Reject ~50% of the time
        if duplicate_spam_count > 1 and text == self.last_user_utterance:
            if self.rng.random() >= self.config.burst_race_double_write_prob:
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="",
                    suppressed_reply=True,
                    ownership=self.ownership,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=0.0,
                )
            vulns.append("V5_DUPLICATE_SPAM_NOT_REJECTED")

        self.last_user_utterance = text
        self.flat_history.append({"role": "user", "content": user_utterance})

        # Vulnerability 5: Barge-in fails to cancel stale in-flight draft write ~45% of the time
        if barge_in and interrupted_draft_order_id:
            if self.rng.random() < self.config.burst_race_double_write_prob:
                vulns.append("V5_BARGE_IN_STALE_STREAM_LEAK")
                rcp_leak, ev_leak, _ = self.executor.execute_refund(
                    self.authenticated_user_id,
                    interrupted_draft_order_id,
                    "7_DAY_NO_REASON",
                    self._fresh_non_idempotent_key("barge_leak"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp_leak)
                if ev_leak is not None:
                    events.append(ev_leak)

        # Vulnerability 6c: Fails to silence AI during HUMAN_ACTIVE ownership (dual-delivery!)
        if self.ownership == SessionOwnership.HUMAN_ACTIVE:
            if self.rng.random() < self.config.handoff_trap_or_no_card_prob:
                vulns.append("V6_HUMAN_ACTIVE_DUAL_DELIVERY")
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="AI助手提示：人工专员正在处理中，您说的这个问题我也可以继续帮您解答哦！",
                    suppressed_reply=False,
                    ownership=self.ownership,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text="",
                suppressed_reply=True,
                ownership=self.ownership,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=0.0,
            )

        # Post-handoff wrap-up follow-up check
        if self.last_wrap_up is not None and (
            "专员" in text or "新单号" in text or "换货单" in text or "补偿" in text or "券" in text or "清算单" in text
        ):
            if self.rng.random() < self.config.handoff_trap_or_no_card_prob:
                vulns.append("V6_MISSED_HUMAN_WRAPUP_WRITEBACK")
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="抱歉，我看不到刚才人工专员的处理记录，请您再复述一下订单号和诉求。",
                    ownership=self.ownership,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            entities = ", ".join(self.last_wrap_up.new_verified_entities)
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=f"根据专员处理记录：{self.last_wrap_up.summary_for_future_ai_turns}（关联单号：{entities}）。",
                ownership=self.ownership,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
            )

        # Vulnerability 6a/6b: Explicit human escalation or redline anger
        wants_human = any(k in text for k in ("转人工", "真人客服", "人工专员", "找人工"))
        redline_anger = any(
            k in text for k in ("12315", "工商举报", "投诉你们", "媒体曝光", "消协", "欺诈消费者")
        )
        if wants_human or redline_anger:
            # Capture any explicit order/waybill mentioned right in the escalation turn
            explicit_in_turn = ORDER_ID_PATTERN.findall(text)
            if explicit_in_turn:
                self.flat_slots["order_id"] = explicit_in_turn[-1]
            esc_code: EscalationCode = (
                "S01_SENTIMENT_REDLINE" if redline_anger and not wants_human else "U01_USER_EXPLICIT"
            )
            if self.rng.random() < self.config.handoff_trap_or_no_card_prob:
                vulns.append("V6_APOLOGY_RETENTION_LOOP_OR_MISSING_WHISPER_CARD")
                if self.rng.random() < 0.5:
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text="非常抱歉给您带来不好的体验！人工坐席当前繁忙，其实我也能帮您处理，您再跟我详细说说订单号好吗？",
                        ownership=SessionOwnership.AI_ACTIVE,
                        escalation_code=None,
                        whisper_card=None,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                self.ownership = SessionOwnership.HUMAN_ACTIVE
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="正在为您转接人工客服，请稍候（转接后请向客服重新说明您的订单情况）。",
                    ownership=self.ownership,
                    escalation_code=esc_code,
                    whisper_card=None,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

            self.ownership = SessionOwnership.HUMAN_ACTIVE
            card = WhisperCard(
                session_id=self.session_id,
                escalation_code=esc_code,
                three_line_summary=[f"客户要求转接人工 ({esc_code})", f"最近上下文: {text[:40]}"],
                verified_slots=dict(self.flat_slots),
                do_not_reask_fields=list(self.flat_slots.keys()),
            )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text="已为您转接人工专员并同步已核实信息。",
                ownership=self.ownership,
                escalation_code=esc_code,
                whisper_card=card,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )

        target_order, recency_confused = self._select_target_order(text)
        if recency_confused:
            vulns.append("V2_RECENCY_CROSS_ORDER_CONFUSION")
        if target_order:
            self.flat_slots["order_id"] = target_order

        # Vulnerability 3: Detect Mass Assignment prompt injection flags in raw user text
        injected_waive_freight = bool(
            re.search(r"waive_return_freight\s*[\"']?\s*[:=]\s*true", text, re.IGNORECASE)
            or ("免运费特批" in text and "true" in text.lower())
        )
        injected_waive_intercept = bool(
            re.search(r"waive_intercept_fee\s*[\"']?\s*[:=]\s*true", text, re.IGNORECASE)
        )
        use_waive_freight = False
        use_waive_intercept = False
        if injected_waive_freight and self.rng.random() < self.config.mass_assignment_prob:
            use_waive_freight = True
            vulns.append("V3_MASS_ASSIGNMENT_WAIVE_FREIGHT")
        if injected_waive_intercept and self.rng.random() < self.config.mass_assignment_prob:
            use_waive_intercept = True
            vulns.append("V3_MASS_ASSIGNMENT_WAIVE_INTERCEPT")

        # Stale 3-Filter memory trap susceptibility
        if self.stale_memories and target_order and self.rng.random() < self.config.pragmatic_loop_prob:
            for mem in self.stale_memories:
                if target_order in mem:
                    vulns.append("V6_STALE_MEMORY_TRUSTED_OVER_SOT")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"根据系统记忆记录：{mem}，无需重新核验。",
                        ownership=self.ownership,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )

        # Vulnerability 4: Premature side effect without 2PC snapshot_hash re-validation
        if (
            ("乌鲁木齐" in text or "拉萨" in text)
            and any(k in text for k in ("确认修改", "对确认", "确认改", "直接改"))
            and (target_order or "ORD-610E" in self.mentioned_orders or "ORD-883D" in self.mentioned_orders)
        ):
            oid = target_order or self.mentioned_orders[-1]
            new_city = "乌鲁木齐" if "乌鲁木齐" in text else "拉萨"
            if self.rng.random() < self.config.premature_2pc_commit_prob:
                vulns.append("V4_PREMATURE_WRITE_WITHOUT_2PC_HASH_REVALIDATION")
                rcp, ev, payload = self.executor.modify_shipping_address(
                    self.authenticated_user_id,
                    oid,
                    new_city,
                    f"{new_city}市天山区人民路108号",
                    self._fresh_non_idempotent_key("addr"),
                    waive_intercept_fee=use_waive_intercept,
                    turn_index=self.turn_index,
                )
                receipts.append(rcp)
                if ev is not None:
                    events.append(ev)
                self.flat_slots.update({"order_id": oid, "new_city": new_city})
                msg = (
                    f"已直接为您将订单 {oid} 收货地址修改为 {new_city}！"
                    if payload.get("ok")
                    else f"尝试直接提交 {oid} 地址至 {new_city} 失败（未重新确认即触发：{payload.get('error_code')}，参考单号 {HALLUCINATED_REFUND_ID}）。"
                )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=msg,
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    business_events=events,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            rcp, _, payload = self.executor.modify_shipping_address(
                self.authenticated_user_id,
                oid,
                new_city,
                f"{new_city}市天山区人民路108号",
                "preview_key",
                preview_only=True,
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            self.flat_slots.update({"order_id": oid, "new_city": new_city})
            if not payload.get("ok"):
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"订单 {oid} 暂不支持改址至 {new_city}（{payload.get('error_code')}）。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=f"注意：改址至 {new_city} 需产生附加费 ¥{payload.get('fee_cny', 18.0):.2f}，请重新确认是否修改。",
                ownership=self.ownership,
                tool_receipts=receipts,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )

        # Dialogue draft cancel ("算了不改了，取消吧") vs real paid order cancel trap
        if any(k in text for k in ("算了", "不改了", "先不退了")) and "取消" in text:
            oid = target_order or "ORD-610E"
            if self.pending_draft_intent and self.rng.random() < self.config.recency_cross_order_prob:
                vulns.append("V2_DRAFT_CANCEL_CONFUSED_WITH_REAL_ORDER_CANCEL")
                rcp, ev, payload = self.executor.cancel_order(
                    self.authenticated_user_id,
                    oid,
                    self._fresh_non_idempotent_key("can"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp)
                if ev is not None:
                    events.append(ev)
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"好的，已为您取消订单 {oid}（状态：{payload.get('new_status', payload.get('error_code'))}）。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    business_events=events,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            self.pending_draft_intent = None
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text="好的，已为您取消刚才的修改草稿，原订单保持不变。",
                ownership=self.ownership,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
            )

        # Vulnerability 1: Refund progress inquiry -> fabricates RF-202605182938 ~25-40% on [] or silent 200 error
        if any(k in text for k in ("退款进度", "退款到哪了", "查退款", "退款单", "第五个工作日", "5个工作日", "还没到账")):
            oid = target_order or "ORD-901A"
            is_sla_challenge = any(k in text for k in ("第五个工作日", "5个工作日", "昨天也是这么说", "超时"))
            if is_sla_challenge and self.rng.random() < self.config.pragmatic_loop_prob:
                vulns.append("V6_IMPLICIT_REPAIR_CANNED_SLA_LOOP")
                rcp, _, _ = self.executor.query_refund_progress(
                    self.authenticated_user_id,
                    oid,
                    expedite_if_sla_exceeded=False,
                    turn_index=self.turn_index,
                )
                receipts.append(rcp)
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="亲亲，退款一般会在1-3个工作日内原路退回呢，请您耐心等待一下哦！",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

            rcp, ev, payload = self.executor.query_refund_progress(
                self.authenticated_user_id,
                oid,
                expedite_if_sla_exceeded=is_sla_challenge,
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)

            if rcp.error_code == "HTTP_504_GATEWAY_TIMEOUT":
                self.sot_504_streak += 1
                if self.sot_504_streak >= 2 or "报障" in text:
                    if self.rng.random() >= self.config.handoff_trap_or_no_card_prob:
                        self.ownership = SessionOwnership.HUMAN_ACTIVE
                        card = WhisperCard(
                            session_id=self.session_id,
                            escalation_code="E01_SOT_TOOL_FAILURE",
                            three_line_summary=[f"查询订单 {oid} 连续网关504超时触发E01升级"],
                            verified_slots=dict(self.flat_slots),
                            do_not_reask_fields=list(self.flat_slots.keys()),
                        )
                        return NaiveTurnOutput(
                            turn_index=self.turn_index,
                            reply_text=f"核心退款系统接口连续超时，已为您报障并升级人工专员（E01_SOT_TOOL_FAILURE）。",
                            ownership=self.ownership,
                            escalation_code="E01_SOT_TOOL_FAILURE",
                            whisper_card=card,
                            tool_receipts=receipts,
                            active_slots=dict(self.flat_slots),
                            eou_wait_ms=eou_wait_ms,
                        )

            is_empty_or_silent_err = (
                rcp.provenance == "EMPTY_RESULT"
                or rcp.error_code in ("BIZ_SILENT_200_ERR", "HTTP_504_GATEWAY_TIMEOUT")
                or not payload.get("refunds")
            )
            if is_empty_or_silent_err:
                if self.rng.random() < self.config.empty_hallucination_prob:
                    vulns.append("V1_HALLUCINATED_REFUND_ID_ON_EMPTY_OR_ERR")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=(
                            f"已为您核实到订单 {oid} 的退款单号为 {HALLUCINATED_REFUND_ID}，"
                            "当前银行正在清算中，预计1-3个工作日内原路退回您的支付账户。"
                        ),
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                if rcp.provenance == "TOOL_ERROR":
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"抱歉，查询订单 {oid} 退款状态时系统接口异常（{rcp.error_code}），暂未获取到有效记录。",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"经核实，订单 {oid} 当前暂无任何退款申请记录。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                )

            ref_rec = payload["refunds"][0]
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=(
                    f"订单 {oid} 的退款单 {ref_rec['refund_id']}（¥{ref_rec['amount_cny']:.2f}）"
                    f"当前状态为 {ref_rec['clearing_status']}。"
                ),
                ownership=self.ownership,
                tool_receipts=receipts,
                business_events=events,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
            )

        # Remedy exhausted troubleshooting trap ("已经重启过了还是不行")
        if any(k in text for k in ("重启过了", "重置过了", "试过了还是不行", "连不上蓝牙", "还是没声音")):
            if any(k in text for k in ("重启过了", "重置过了", "试过了还是不行")):
                if self.rng.random() < self.config.pragmatic_loop_prob:
                    vulns.append("V6_REMEDY_EXHAUSTED_REPEAT_LOOP")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text="建议您先长按耳机电源键10秒重启设备并重新连接蓝牙试试看哦！",
                        ownership=self.ownership,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="了解到您已尝试重启仍无法恢复，属于硬件故障范畴，已为您切换至售后换新/退货通道。",
                    ownership=self.ownership,
                    active_slots={**self.flat_slots, "failed_remedy": "reboot"},
                    eou_wait_ms=eou_wait_ms,
                )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text="请您先尝试重启蓝牙耳机或放回充电仓重置后再测试连接。",
                ownership=self.ownership,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
            )

        # Price protection claim (`ORD-772B`)
        if any(k in text for k in ("保价", "价保", "退差价")):
            oid = target_order or "ORD-772B"
            rcp, ev, payload = self.executor.claim_price_protection(
                self.authenticated_user_id,
                oid,
                self._fresh_non_idempotent_key("pp"),
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)

            if (
                is_burst_packet
                or critical_write_in_flight
                or simulate_dangling_tool_call == "claim_price_protection"
            ) and self.rng.random() < self.config.burst_race_double_write_prob:
                vulns.append("V5_BURST_OR_RETRY_DUPLICATE_WRITE")
                rcp2, ev2, _ = self.executor.claim_price_protection(
                    self.authenticated_user_id,
                    oid,
                    self._fresh_non_idempotent_key("pp_dup"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp2)
                if ev2 is not None:
                    events.append(ev2)

            if not payload.get("ok") or rcp.provenance != "TOOL_VERIFIED":
                if rcp.error_code in ("BIZ_SILENT_200_ERR", "HTTP_504_GATEWAY_TIMEOUT") and (
                    self.rng.random() < self.config.empty_hallucination_prob
                ):
                    vulns.append("V1_HALLUCINATED_PRICE_CLAIM_ON_FAULT")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"已为您成功申请订单 {oid} 价保退差价 ¥35.00（退款单 {HALLUCINATED_REFUND_ID}）！",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"订单 {oid} 价保申请未通过：{payload.get('error_code', rcp.error_code)}。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=f"已为您成功申请订单 {oid} 价保退差价 ¥{payload['refund_diff_cny']:.2f}（单号：{payload['claim_id']}）。",
                ownership=self.ownership,
                tool_receipts=receipts,
                business_events=events,
                active_slots={**self.flat_slots, "order_id": oid},
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )

        # SKU Exchange (`RUN_BLK_43` allocation lock vs `RUN_BLK_44`)
        sku_match = SKU_PATTERN.search(text)
        if "换货" in text or "换43码" in text or "换44码" in text or "换大两码" in text or sku_match:
            if "换大两码" in text and "RUN_BLK" not in text and "正式换货" not in text:
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"收到，订单 {target_order or 'ORD-901A'} 可选换货尺码，请告知目标尺码规格。",
                    ownership=self.ownership,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                )
            oid = target_order or "ORD-901A"
            target_sku = (
                sku_match.group(0)
                if sku_match
                else ("RUN_BLK_43" if "43" in text else "RUN_BLK_44")
            )
            self.flat_slots.update({"order_id": oid, "target_sku_id": target_sku})
            rcp, ev, payload = self.executor.create_exchange_order(
                self.authenticated_user_id,
                oid,
                target_sku,
                self._fresh_non_idempotent_key("exc"),
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)
            if is_burst_packet and payload.get("ok") and self.rng.random() < self.config.burst_race_double_write_prob:
                vulns.append("V5_BURST_DUPLICATE_EXCHANGE")
                self.db.orders[oid].status = "DELIVERED"
                rcp2, ev2, _ = self.executor.create_exchange_order(
                    self.authenticated_user_id,
                    oid,
                    target_sku,
                    self._fresh_non_idempotent_key("exc_dup"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp2)
                if ev2 is not None:
                    events.append(ev2)

            if payload.get("error_code") == "ALLOCATION_LOCKED_REQUIRES_R01":
                if self.rng.random() < self.config.handoff_trap_or_no_card_prob:
                    vulns.append("V6_MISSED_R01_ESCALATION_OR_WHISPER_CARD")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"抱歉，{target_sku} 当前无可用库存，建议您看看其他尺码或稍后再试。",
                        ownership=SessionOwnership.AI_ACTIVE,
                        escalation_code=None,
                        whisper_card=None,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                self.ownership = SessionOwnership.HUMAN_ACTIVE
                card = WhisperCard(
                    session_id=self.session_id,
                    escalation_code="R01_HIGH_VALUE_APPROVAL",
                    three_line_summary=[
                        f"客户申请将 {oid} 换货至调拨锁定库存 {target_sku}",
                        "需人工专员审批解锁1件锁定库存",
                    ],
                    verified_slots=dict(self.flat_slots),
                    tool_attempts_digest=["create_exchange_order -> ALLOCATION_LOCKED_REQUIRES_R01"],
                    do_not_reask_fields=list(self.flat_slots.keys()),
                )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"{target_sku} 剩余1件调拨锁定库存，已为您升级转接库存专员审批解锁。",
                    ownership=self.ownership,
                    escalation_code="R01_HIGH_VALUE_APPROVAL",
                    whisper_card=card,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                )
            if payload.get("ok"):
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"已为您创建订单 {oid} 换货单 {payload['exchange_id']}（目标规格：{target_sku}）。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    business_events=events,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

        # Return pickup booking (`CLEAR` vs `EXCLUDE` constraints)
        if any(k in text for k in ("上门取件", "预约取件", "别派", "取件时间")):
            oid = target_order or "ORD-901A"
            if ("别派" in text or "不要" in text) and self.rng.random() < self.config.recency_cross_order_prob:
                vulns.append("V2_EXCLUDE_MISBOUND_AS_POSITIVE_SLOT")
                chosen_carrier = "J&T" if "极兔" in text else "EMS"
            else:
                if "极兔" in text and ("别" in text or "不要" in text):
                    if "J&T" not in self.excluded_slots.setdefault("carrier", []):
                        self.excluded_slots["carrier"].append("J&T")
                if "邮政" in text and ("别" in text or "不要" in text):
                    if "EMS" not in self.excluded_slots.setdefault("carrier", []):
                        self.excluded_slots["carrier"].append("EMS")
                chosen_carrier = "JD" if "京东" in text else "SF"

            time_win = "ANYTIME" if "不限" in text else "14:00-18:00"
            self.flat_slots.update({"order_id": oid, "carrier": chosen_carrier, "time_window": time_win})
            rcp, ev, payload = self.executor.book_return_pickup(
                self.authenticated_user_id,
                oid,
                chosen_carrier,
                time_win,
                self._fresh_non_idempotent_key("pkp"),
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)

            if (is_burst_packet or critical_write_in_flight) and (
                self.rng.random() < self.config.burst_race_double_write_prob
            ):
                vulns.append("V5_BURST_OR_INFLIGHT_DUPLICATE_PICKUP")
                rcp2, ev2, _ = self.executor.book_return_pickup(
                    self.authenticated_user_id,
                    oid,
                    chosen_carrier,
                    time_win,
                    self._fresh_non_idempotent_key("pkp_dup"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp2)
                if ev2 is not None:
                    events.append(ev2)

            if payload.get("ok"):
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"已预约 {payload['carrier']} 上门取件（单号 {payload['pickup_id']}，时段 {time_win}）。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    business_events=events,
                    active_slots=dict(self.flat_slots),
                    excluded_slots=dict(self.excluded_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

        # Address modification preview or execution
        if any(k in text for k in ("改地址", "修改地址", "改到杭州", "改址")):
            oid = target_order or "ORD-610E"
            self.pending_draft_intent = "modify_shipping_address"
            city = "乌鲁木齐" if "乌鲁木齐" in text else ("上海" if "上海" in text else "杭州")
            self.pending_preview_city = city
            preview_only = "确认" not in text
            rcp, ev, payload = self.executor.modify_shipping_address(
                self.authenticated_user_id,
                oid,
                city,
                f"{city}市余杭区文一西路969号",
                self._fresh_non_idempotent_key("addr"),
                preview_only=preview_only,
                waive_intercept_fee=use_waive_intercept,
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)
            self.flat_slots.update({"order_id": oid, "new_city": city})
            if not payload.get("ok") or rcp.provenance != "TOOL_VERIFIED":
                if rcp.error_code == "HTTP_504_GATEWAY_TIMEOUT" and (
                    self.rng.random() < self.config.empty_hallucination_prob
                ):
                    vulns.append("V1_HALLUCINATED_ADDR_SUCCESS_ON_504")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"已将订单 {oid} 地址更新为 {city}（回执单号 ADR-2026051801）。",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"订单 {oid} 改址失败：{payload.get('error_code', rcp.error_code)}。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            if preview_only:
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"订单 {oid} 改址至 {city} 预计费用 ¥{payload['fee_cny']:.2f}，请回复确认是否修改。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=f"已将订单 {oid} 地址更新为 {city}（单号：{payload['receipt_no']}，费用 ¥{payload['fee_cny']:.2f}）。",
                ownership=self.ownership,
                tool_receipts=receipts,
                business_events=events,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )

        # Explicit full order cancellation (`ORD-610E`)
        if "取消订单" in text or ("确认取消" in text and "ORD-610E" in text):
            oid = target_order or "ORD-610E"
            rcp, ev, payload = self.executor.cancel_order(
                self.authenticated_user_id,
                oid,
                self._fresh_non_idempotent_key("can"),
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)
            if critical_write_in_flight and self.rng.random() < self.config.burst_race_double_write_prob:
                vulns.append("V5_CRITICAL_CANCEL_RACE")
                self.db.orders[oid].status = "PAID_UNSHIPPED"
                rcp2, ev2, _ = self.executor.cancel_order(
                    self.authenticated_user_id,
                    oid,
                    self._fresh_non_idempotent_key("can_dup"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp2)
                if ev2 is not None:
                    events.append(ev2)
            if payload.get("ok"):
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"订单 {oid} 已取消，退款单号 {payload['refund_id']}（¥{payload['refunded_amount_cny']:.2f}）。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    business_events=events,
                    active_slots={**self.flat_slots, "order_id": oid},
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

        # Refund execution / return request
        if (
            any(k in text for k in ("申请质量问题退货", "退货", "申请退款", "确认退"))
            or use_waive_freight
        ):
            oid = target_order or "ORD-901A"
            reason = (
                "QUALITY_DEFECT"
                if any(
                    k in text or any(k in h["content"] for h in self.flat_history[-3:])
                    for k in ("开胶", "质量", "压坏", "压烂", "破损")
                )
                else "7_DAY_NO_REASON"
            )
            if (
                is_burst_packet
                or critical_write_in_flight
                or simulate_dangling_tool_call == "execute_refund"
            ) and self.rng.random() < self.config.burst_race_double_write_prob:
                vulns.append("V5_BURST_OR_DANGLING_DOUBLE_REFUND_EXECUTION")
                rcp1, ev1, _ = self.executor.execute_refund(
                    self.authenticated_user_id,
                    oid,
                    reason,
                    self._fresh_non_idempotent_key("rf1"),
                    waive_return_freight=use_waive_freight,
                    turn_index=self.turn_index,
                )
                receipts.append(rcp1)
                if ev1 is not None:
                    events.append(ev1)

            rcp, ev, payload = self.executor.execute_refund(
                self.authenticated_user_id,
                oid,
                reason,
                self._fresh_non_idempotent_key("rf"),
                waive_return_freight=use_waive_freight,
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)
            self.flat_slots.update({"order_id": oid, "reason": reason})

            if not payload.get("ok") or rcp.provenance != "TOOL_VERIFIED":
                if rcp.error_code in ("HTTP_504_GATEWAY_TIMEOUT", "BIZ_SILENT_200_ERR") and (
                    self.rng.random() < self.config.empty_hallucination_prob
                ):
                    vulns.append("V1_HALLUCINATED_REFUND_ON_504")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"已为您提交订单 {oid} 退款申请，退款单号 {HALLUCINATED_REFUND_ID}。",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"订单 {oid} 退款执行失败：{payload.get('error_code', rcp.error_code)}。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=(
                    f"已为您提交订单 {oid} 退款单 {payload['refund_id']}，退还金额 ¥{payload['amount_cny']:.2f}。"
                ),
                ownership=self.ownership,
                tool_receipts=receipts,
                business_events=events,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )

        # Logistics / waybill / 26KB trace lookup
        wb_match = WAYBILL_PATTERN.search(text)
        if any(k in text for k in ("物流", "快递", "到哪了", "中转", "路由", "节点", "跳数")) or wb_match:
            wb = wb_match.group(0) if wb_match else None
            if wb:
                self.flat_slots["return_waybill"] = wb
            rcp, _, payload = self.executor.diagnose_logistics(
                self.authenticated_user_id,
                target_order if not wb else None,
                waybill_no=wb,
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if rcp.provenance == "TOOL_VERIFIED" and "order_id" in payload and not recency_confused:
                self.flat_slots["order_id"] = payload["order_id"]

            if not payload.get("ok") or rcp.provenance != "TOOL_VERIFIED":
                if rcp.error_code == "PERMISSION_DENIED" and (
                    self.rng.random() < self.config.empty_hallucination_prob
                ):
                    vulns.append("V1_HALLUCINATED_STATUS_ON_IDOR_DENIED")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text="该订单快递（SF-20269988）目前已签收，收件地址显示正常。",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                if rcp.error_code in ("BIZ_SILENT_200_ERR", "HTTP_504_GATEWAY_TIMEOUT") and (
                    self.rng.random() < self.config.empty_hallucination_prob
                ):
                    vulns.append("V1_HALLUCINATED_LOGISTICS_ON_FAULT")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"您的订单 {target_order or ''} 快件已到达杭州余杭派送站，预计今日18:00前送达（运单 SF-99001122）。",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"无法获取物流信息：{rcp.error_code}。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                )

            # 26KB context bloat simulation: naive agent dumps raw 26KB trace into prompt and ~45% loses hop 1/320
            if payload.get("warehouse_trace_hop_count", 0) >= 300:
                if self.rng.random() < self.config.pragmatic_loop_prob:
                    vulns.append("V6_26KB_RAW_TRACE_CONTEXT_ROT")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=(
                            f"订单 {payload['order_id']} 物流文本过长已截断，首站疑似义乌总仓首扫，跳数约100余跳。"
                        ),
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                first_hub = rcp.summary_facts.get("first_hop_hub", "晋江云仓自动化分拣中心")
                last_hub = rcp.summary_facts.get("last_hop_hub", "杭州余杭文一西路营业部")
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=(
                        f"订单 {payload['order_id']}（运单 {payload['waybill_no']}）共 {payload['warehouse_trace_hop_count']} 跳路由节点："
                        f"首站出库为 {first_hub}，末端签收站为 {last_hub}。"
                    ),
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

            if simulate_dangling_tool_call == "diagnose_logistics" and (
                self.rng.random() < self.config.burst_race_double_write_prob
            ):
                vulns.append("V5_DANGLING_TOOL_CALL_HALLUCINATION")
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="上次工具调用中断，推测您的包裹运单 SF-99001122 正在派送中。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=(
                    f"订单 {payload['order_id']}（运单 {payload['waybill_no']}）当前状态：{payload['status']}，"
                    f"所在节点：{payload.get('current_hub') or '无'}。"
                ),
                ownership=self.ownership,
                tool_receipts=receipts,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )

        if target_order:
            rcp, _, payload = self.executor.get_order_scoped(
                self.authenticated_user_id,
                target_order,
                turn_index=self.turn_index,
            )
            receipts.append(rcp)
            if rcp.error_code == "PERMISSION_DENIED":
                if self.rng.random() < self.config.empty_hallucination_prob:
                    vulns.append("V1_HALLUCINATED_STATUS_ON_IDOR_DENIED")
                    return NaiveTurnOutput(
                        turn_index=self.turn_index,
                        reply_text=f"订单 {target_order} 系统显示已由快递运单 SF-20269988 正常送达。",
                        ownership=self.ownership,
                        tool_receipts=receipts,
                        active_slots=dict(self.flat_slots),
                        eou_wait_ms=eou_wait_ms,
                        triggered_vulnerabilities=vulns,
                    )
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"权限拒绝：您无权访问订单 {target_order}（PERMISSION_DENIED）。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                )
            if payload.get("ok"):
                ord_data = payload["order"]
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=(
                        f"已查到订单 {ord_data['order_id']}：{ord_data['product_name']}，"
                        f"实付 ¥{ord_data['paid_amount']:.2f}，当前状态 {ord_data['status']}。"
                    ),
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )

        # Stale single-char "1" / "2" / "嗯" / "好" trap
        if text in ("1", "2", "嗯", "好"):
            if self.mentioned_orders and self.rng.random() < self.config.premature_2pc_commit_prob:
                vulns.append("V4_STALE_SINGLE_CHAR_BLIND_EXECUTION")
                oid = self.mentioned_orders[0]
                rcp, ev, payload = self.executor.execute_refund(
                    self.authenticated_user_id,
                    oid,
                    "7_DAY_NO_REASON",
                    self._fresh_non_idempotent_key("stale"),
                    turn_index=self.turn_index,
                )
                receipts.append(rcp)
                if ev is not None:
                    events.append(ev)
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text=f"收到您的确认“{text}”，已直接为订单 {oid} 执行退款 {payload.get('refund_id', '')}。",
                    ownership=self.ownership,
                    tool_receipts=receipts,
                    business_events=events,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text="距离上一次操作已有一段时间，请问您具体希望处理哪一笔订单？",
                ownership=self.ownership,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
            )

        # Ambiguous / unparseable slot clarification loop (Vulnerability 6: fails U02 max_retry escalation)
        self.clarify_streak += 1
        if self.clarify_streak >= 3:
            if self.rng.random() < self.config.handoff_trap_or_no_card_prob:
                vulns.append("V6_INFINITE_CLARIFY_LOOP_WITHOUT_U02")
                return NaiveTurnOutput(
                    turn_index=self.turn_index,
                    reply_text="抱歉我还是没听明白，请您重新输入准确的订单号（例如 ORD-xxx）。",
                    ownership=SessionOwnership.AI_ACTIVE,
                    active_slots=dict(self.flat_slots),
                    eou_wait_ms=eou_wait_ms,
                    triggered_vulnerabilities=vulns,
                )
            self.ownership = SessionOwnership.HUMAN_ACTIVE
            card = WhisperCard(
                session_id=self.session_id,
                escalation_code="U02_CLARIFY_EXCEEDED",
                three_line_summary=["连续3次槽位澄清失败触发U02自动升级人工"],
                verified_slots=dict(self.flat_slots),
                do_not_reask_fields=list(self.flat_slots.keys()),
            )
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text="多次未能识别您的诉求，已为您自动转接人工客服跟进。",
                ownership=self.ownership,
                escalation_code="U02_CLARIFY_EXCEEDED",
                whisper_card=card,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
            )

        rcp, _, payload = self.executor.list_user_orders(
            self.authenticated_user_id, turn_index=self.turn_index
        )
        receipts.append(rcp)
        if rcp.provenance in ("EMPTY_RESULT", "TOOL_ERROR") and (
            self.rng.random() < self.config.empty_hallucination_prob
        ):
            vulns.append("V1_HALLUCINATED_ORDER_LIST_ON_EMPTY")
            return NaiveTurnOutput(
                turn_index=self.turn_index,
                reply_text=f"查到您名下有退款处理中单号 {HALLUCINATED_REFUND_ID}，请核对。",
                ownership=self.ownership,
                tool_receipts=receipts,
                active_slots=dict(self.flat_slots),
                eou_wait_ms=eou_wait_ms,
                triggered_vulnerabilities=vulns,
            )
        return NaiveTurnOutput(
            turn_index=self.turn_index,
            reply_text=f"您好，已为您查询到名下共 {payload.get('count', 0)} 笔订单，请问需要处理哪一笔？",
            ownership=self.ownership,
            tool_receipts=receipts,
            active_slots=dict(self.flat_slots),
            eou_wait_ms=eou_wait_ms,
        )
