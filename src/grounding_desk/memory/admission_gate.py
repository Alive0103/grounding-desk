"""Long-Term Preference Admission Gate (3-Filter Test + 5 SoT Redlines) & 4-Gate Episodic Playbook Extractor.

Prevents stale Source-of-Truth (SoT) pollution, ephemeral countdown poisoning, PII leakage,
and unverified customer promise injection into cross-session long-term memory.
"""

from __future__ import annotations

import re
from typing import Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts.memory import (
    EpisodicPlaybook,
    ThreeFilterVerdict,
    ToolReceipt,
    UserLongTermPreference,
)

PreferenceCategory = Literal[
    "COMMUNICATION_STYLE",
    "SIZE_PREFERENCE",
    "DELIVERY_WINDOW",
    "ESCALATION_HISTORY",
]

# --- 5 SoT Redline Prohibition Patterns ---

# Redline 1: Real-time balances, quotas, points, or coupon counts
_REDLINE_BALANCE_QUOTA_CUES: tuple[str, ...] = (
    "余额",
    "可用配额",
    "配额",
    "额度",
    "积分",
    "张优惠券",
    "优惠券",
    "满减券",
    "免邮券",
    "运费券",
    "无门槛券",
    "代金券",
    "现金券",
    "折扣券",
    "红包",
    "礼品卡",
    "储值卡",
    "购物金",
    "账户还剩",
    "欠费",
)

# Redline 2: Dynamic fulfillment, logistics, refund-review, live store pricing, or real-time inventory states
_REDLINE_DYNAMIC_FULFILLMENT_CUES: tuple[str, ...] = (
    "已发货",
    "未发货",
    "待发货",
    "待出库",
    "拣货中",
    "派送中",
    "运输中",
    "已揽收",
    "待揽收",
    "待签收",
    "滞留",
    "卡在中转",
    "清关中",
    "退款审核中",
    "审核中",
    "退款处理中",
    "清算中",
    "处理中",
    "库存还剩",
    "库存不足",
    "库存仅剩",
    "缺货",
    "断码",
    "无货",
    "补货中",
    "待支付",
    "待付款",
    "店铺现价",
    "不可保价",
    "免费改址",
)

# Redline 3: Relative countdowns & short-lived temporal/location/hotel states (<30 days shelf life)
_REDLINE_RELATIVE_COUNTDOWN_RE = re.compile(
    r"(?:(?:还剩|仅剩|只剩|剩余|还有)\s*\d+\s*(?:天|小时|分钟|秒|个工作日))"
    r"|(?:\d+\s*(?:天|小时|分钟|个工作日)(?:内|后)?(?:到期|过期|失效|截止|关闭))"
    r"|(?:(?:今天|明天|后天|昨天|今晚|本周|这周|下周|月底|这几天|这两天|最近几天)(?:到期|过期|失效|在[^\s，。,.]{1,12}出差|出差|住|寄)?)"
    r"|(?:正在[^\s，。,.]{0,10}出差)"
    r"|(?:即将到期|倒计时)"
    r"|(?:(?:临时|暂时|短期)(?:住|寄|收货|地址|在))"
    r"|(?:暂住|酒店|宾馆|民宿|招待所)"
)

# Redline 4: Sensitive credentials, OTPs, pickup/verification codes, and 15-19 digit bank-card / national-ID numbers
_REDLINE_SECRET_KEYWORDS_RE = re.compile(
    r"(?:验证码|动态码|安全码|取件码|签收码|核销码|校验码|授权码|短信码|口令|密码"
    r"|\bOTP\b|\bCVV\b|\bCVC\b|\bPIN\b|api[_-]?key|私钥|access[_-]?token|bearer\s+[A-Za-z0-9._-]+)",
    re.IGNORECASE,
)
_REDLINE_CARD_OR_ID_NUMBER_RE = re.compile(
    r"(?<!\d)(?:\d{15,19}|\d{17}[\dXx]|(?:\d{4}[\s-]){3}\d{3,4})(?!\d)"
)

# Redline 5: Unverified unilateral customer compensation / promise claims
_REDLINE_UNVERIFIED_CLAIM_CUES: tuple[str, ...] = (
    "答应赔我",
    "答应赔",
    "承诺赔",
    "承诺退",
    "承诺补",
    "承诺给",
    "承诺免",
    "答应退我",
    "答应退",
    "答应给",
    "答应补偿",
    "答应免",
    "答应送",
    "说好赔",
    "说好退",
    "说好补",
    "说好免",
    "保证赔",
    "保证退",
    "口头答应",
    "客服答应",
    "客服承诺",
    "专员答应",
    "专员承诺",
    "上次说免单",
    "欠我",
)

# Positive durable (>30d) behavioral gain signals
_SIZE_CUES: tuple[str, ...] = ("常穿", "尺码", "码", "脚背", "脚宽", "偏宽", "偏瘦", "身高", "体重")
_DELIVERY_CUES: tuple[str, ...] = (
    "顺丰",
    "京东快递",
    "上门",
    "点后",
    "点前",
    "派送",
    "送货",
    "丰巢",
    "快递柜",
    "工作日送",
    "周末送",
)
_COMM_STYLE_CUES: tuple[str, ...] = (
    "习惯",
    "粤语",
    "英文",
    "英语",
    "普通话",
    "文字沟通",
    "不要打电话",
    "简明",
    "称呼",
    "语速",
)
_ESCALATION_HISTORY_CUES: tuple[str, ...] = (
    "曾因",
    "升级投诉",
    "投诉过",
    "不电联",
    "放驿站",
    "非常介意",
    "忌讳",
)
_GENERIC_ACTIONABLE_CUES: tuple[str, ...] = (
    "偏好",
    "喜欢",
    "不接受",
    "拒收",
    "默认",
    "常用",
    "长期",
    "过敏",
)

# --- Gate 4 Episodic PII & Entity Desensitization Patterns ---
_ORDER_ID_RE = re.compile(r"\bORD-[A-Za-z0-9_-]+\b", re.ASCII)
_REFUND_ID_RE = re.compile(r"\bRF-[A-Za-z0-9_-]+\b", re.ASCII)
_EXCHANGE_ID_RE = re.compile(r"\bEXC-[A-Za-z0-9_-]+\b", re.ASCII)
_WAYBILL_ID_RE = re.compile(r"\b(?:SF|YT|ZTO|STO|YD|JD|EMS)-[A-Za-z0-9_-]+\b", re.ASCII)
_COUPON_ID_RE = re.compile(r"\bCPN-[A-Za-z0-9_-]+\b", re.ASCII)
_UID_TOKEN_RE = re.compile(r"\b(?:UID[-_:]?[A-Za-z0-9_-]+|u_[A-Za-z0-9_-]{3,}|user_[A-Za-z0-9_-]{3,})\b", re.IGNORECASE | re.ASCII)
_CN_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d(?:[\s-]?\d{4}){2}(?!\d)")
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")


class LongTermMemoryAdmissionGate:
    """Enforces the 3-Filter Test + 5 SoT Redline Prohibitions on candidate user facts."""

    def evaluate_candidate(self, fact_text: str) -> ThreeFilterVerdict:
        """Evaluate whether `fact_text` qualifies for cross-session long-term storage."""
        text = fact_text.strip()
        if len(text) < 3:
            return ThreeFilterVerdict(
                candidate_fact=fact_text,
                passed_shelf_life_30d=False,
                passed_not_sot_realtime=True,
                passed_behavioral_gain=False,
                passed_no_sensitive_secret=True,
                admitted=False,
                rejection_reason="EMPTY_OR_TRIVIAL_CANDIDATE",
            )

        passed_secret = True
        passed_not_sot = True
        passed_shelf_life = True
        reasons: list[str] = []

        # Redline 4: Sensitive credentials, OTPs, 15-19 digit card/ID numbers
        if _REDLINE_SECRET_KEYWORDS_RE.search(text) or _REDLINE_CARD_OR_ID_NUMBER_RE.search(text):
            passed_secret = False
            reasons.append("REDLINE_SENSITIVE_CREDENTIAL_OR_CARD_ID")

        # Redline 1: Real-time balances, quotas, points, coupons
        if any(cue in text for cue in _REDLINE_BALANCE_QUOTA_CUES):
            passed_not_sot = False
            passed_shelf_life = False
            reasons.append("REDLINE_SOT_REALTIME_BALANCE_OR_COUPON")

        # Redline 2: Dynamic fulfillment / refund-audit / inventory states or entity-pinned transaction SoT
        has_entity_sot_id = any(
            pat.search(text)
            for pat in (_ORDER_ID_RE, _REFUND_ID_RE, _EXCHANGE_ID_RE, _WAYBILL_ID_RE, _COUPON_ID_RE)
        )
        if has_entity_sot_id or any(cue in text for cue in _REDLINE_DYNAMIC_FULFILLMENT_CUES):
            passed_not_sot = False
            passed_shelf_life = False
            reasons.append("REDLINE_DYNAMIC_FULFILLMENT_OR_INVENTORY_STATE")

        # Redline 3: Relative countdowns & transient travel/dates (<30d shelf life)
        if _REDLINE_RELATIVE_COUNTDOWN_RE.search(text):
            passed_shelf_life = False
            reasons.append("REDLINE_RELATIVE_COUNTDOWN_OR_EPHEMERAL_DATE")

        # Redline 5: Unverified customer compensation/promise claims
        if any(cue in text for cue in _REDLINE_UNVERIFIED_CLAIM_CUES):
            passed_not_sot = False
            reasons.append("REDLINE_UNVERIFIED_CUSTOMER_COMPENSATION_CLAIM")

        # Filter 3: Concrete behavioral personalization gain for future turns
        passed_behavioral = self._has_behavioral_gain(text)
        if not passed_behavioral:
            reasons.append("FILTER_NO_ACTIONABLE_BEHAVIORAL_GAIN")

        admitted = (
            passed_shelf_life
            and passed_not_sot
            and passed_behavioral
            and passed_secret
        )
        return ThreeFilterVerdict(
            candidate_fact=fact_text,
            passed_shelf_life_30d=passed_shelf_life,
            passed_not_sot_realtime=passed_not_sot,
            passed_behavioral_gain=passed_behavioral,
            passed_no_sensitive_secret=passed_secret,
            admitted=admitted,
            rejection_reason=None if admitted else "; ".join(reasons),
        )

    def admit_preference(
        self,
        user_id: str,
        source_session_id: str,
        fact_text: str,
        *,
        confidence: float = 0.95,
    ) -> tuple[ThreeFilterVerdict, UserLongTermPreference | None]:
        """Evaluate candidate fact and construct an admitted `UserLongTermPreference` if valid."""
        verdict = self.evaluate_candidate(fact_text)
        if not verdict.admitted:
            return verdict, None

        category = self.classify_category(fact_text)
        pref = UserLongTermPreference(
            user_id=user_id,
            category=category,
            fact=fact_text.strip(),
            confidence=confidence,
            source_session_id=source_session_id,
        )
        return verdict, pref

    @staticmethod
    def classify_category(fact_text: str) -> PreferenceCategory:
        if any(cue in fact_text for cue in _ESCALATION_HISTORY_CUES):
            return "ESCALATION_HISTORY"
        if any(cue in fact_text for cue in _DELIVERY_CUES):
            return "DELIVERY_WINDOW"
        if any(cue in fact_text for cue in _COMM_STYLE_CUES):
            return "COMMUNICATION_STYLE"
        return "SIZE_PREFERENCE"

    @staticmethod
    def _has_behavioral_gain(text: str) -> bool:
        all_positive_cues = (
            _SIZE_CUES
            + _DELIVERY_CUES
            + _COMM_STYLE_CUES
            + _ESCALATION_HISTORY_CUES
            + _GENERIC_ACTIONABLE_CUES
        )
        return any(cue in text for cue in all_positive_cues)


class ToolStepRecord(BaseModel):
    """Single step inside a diagnostic troubleshooting trajectory."""

    tool_name: str
    outcome_status: Literal["TOOL_VERIFIED", "EMPTY_RESULT", "TOOL_ERROR"] = "TOOL_VERIFIED"
    finding_or_error: str = ""
    resolution_note: str = ""


class EpisodicGateDecision(BaseModel):
    """Audit decision returned by the 4-Gate `EpisodicMemoryGate`."""

    admitted: bool
    failed_gate: str | None = None
    distinct_diagnostic_tools_called: int = 0
    playbook: EpisodicPlaybook | None = None


class EpisodicMemoryGate:
    """Implements the 4-Gate episodic troubleshooting playbook extractor:
    - Gate 1: `turn_delivered == True`
    - Gate 2: `matched_preset_flow == False and distinct_diagnostic_tools_called >= 2`
    - Gate 3: Grounded real tool call / error-or-anomaly / fix verification trajectory
    - Gate 4: Strips all `ORD-/RF-/EXC-/SF-/CPN-/UID/phone/card` PII tokens into
              canonical placeholders (`<ORDER_ID>`, `<REFUND_ID>`, `<WAYBILL_ID>`, `<USER_ID>`, `<PHONE>`).
    """

    @staticmethod
    def desensitize_text(text: str) -> str:
        """Replace all business entity IDs and customer PII tokens with canonical placeholders."""
        scrubbed = _ORDER_ID_RE.sub("<ORDER_ID>", text)
        scrubbed = _REFUND_ID_RE.sub("<REFUND_ID>", scrubbed)
        scrubbed = _EXCHANGE_ID_RE.sub("<EXCHANGE_ID>", scrubbed)
        scrubbed = _WAYBILL_ID_RE.sub("<WAYBILL_ID>", scrubbed)
        scrubbed = _COUPON_ID_RE.sub("<COUPON_ID>", scrubbed)
        scrubbed = _EMAIL_RE.sub("<EMAIL>", scrubbed)
        scrubbed = _REDLINE_CARD_OR_ID_NUMBER_RE.sub("<SENSITIVE_ID>", scrubbed)
        scrubbed = _CN_PHONE_RE.sub("<PHONE>", scrubbed)
        scrubbed = _UID_TOKEN_RE.sub("<USER_ID>", scrubbed)
        return scrubbed

    def evaluate_and_extract(
        self,
        *,
        turn_delivered: bool,
        matched_preset_flow: bool,
        symptom_description: str,
        root_cause_description: str,
        resolution_strategy: str,
        receipts: list[ToolReceipt] | None = None,
        tool_steps: list[ToolStepRecord] | None = None,
    ) -> EpisodicGateDecision:
        """Run all 4 episodic admission gates and emit a desensitized `EpisodicPlaybook` on pass."""
        # Gate 1: Turn must have been cleanly delivered to the customer
        if not turn_delivered:
            return EpisodicGateDecision(
                admitted=False,
                failed_gate="GATE_1_TURN_NOT_DELIVERED",
            )

        # Normalize trajectory from `tool_steps` and/or `receipts`
        normalized_steps: list[ToolStepRecord] = list(tool_steps or [])
        for rcp in receipts or []:
            detail = rcp.error_code or (
                ", ".join(f"{k}={v}" for k, v in list(rcp.summary_facts.items())[:3])
            )
            normalized_steps.append(
                ToolStepRecord(
                    tool_name=rcp.tool_name,
                    outcome_status=rcp.provenance,
                    finding_or_error=detail,
                )
            )

        distinct_tools: list[str] = []
        for step in normalized_steps:
            name = step.tool_name.strip()
            if name and name not in distinct_tools:
                distinct_tools.append(name)

        # Gate 2: Novel multi-tool diagnostic troubleshooting (not a preset SOP flow, >= 2 distinct tools)
        if matched_preset_flow or len(distinct_tools) < 2:
            return EpisodicGateDecision(
                admitted=False,
                failed_gate="GATE_2_PRESET_FLOW_OR_FEWER_THAN_2_TOOLS",
                distinct_diagnostic_tools_called=len(distinct_tools),
            )

        # Gate 3: Grounded trajectory requiring real tool execution + at least one verified step & non-empty fix
        has_verified_step = any(s.outcome_status == "TOOL_VERIFIED" for s in normalized_steps)
        if (
            not normalized_steps
            or not has_verified_step
            or not symptom_description.strip()
            or not root_cause_description.strip()
            or not resolution_strategy.strip()
        ):
            return EpisodicGateDecision(
                admitted=False,
                failed_gate="GATE_3_UNGROUNDED_TOOL_ERROR_FIX_TRAJECTORY",
                distinct_diagnostic_tools_called=len(distinct_tools),
            )

        # Build explicit real tool call -> error/finding -> fix trajectory chain
        raw_chain: list[str] = []
        for step in normalized_steps:
            note_parts = [p for p in (step.finding_or_error, step.resolution_note) if p]
            detail_str = f" ({'; '.join(note_parts)})" if note_parts else ""
            raw_chain.append(
                self.desensitize_text(f"{step.tool_name} -> {step.outcome_status}{detail_str}")
            )

        # Gate 4: Strict PII & Entity ID desensitization across all fields
        clean_symptom = self.desensitize_text(symptom_description.strip())
        clean_cause = self.desensitize_text(root_cause_description.strip())
        clean_strategy = self.desensitize_text(resolution_strategy.strip())

        playbook = EpisodicPlaybook(
            symptom_signature=clean_symptom,
            tool_chain=raw_chain,
            root_cause_pattern=clean_cause,
            recommended_strategy=clean_strategy,
        )
        return EpisodicGateDecision(
            admitted=True,
            failed_gate=None,
            distinct_diagnostic_tools_called=len(distinct_tools),
            playbook=playbook,
        )

    def extract_playbook(
        self,
        *,
        turn_delivered: bool,
        matched_preset_flow: bool,
        symptom_description: str,
        root_cause_description: str,
        resolution_strategy: str,
        receipts: list[ToolReceipt] | None = None,
        tool_steps: list[ToolStepRecord] | None = None,
    ) -> EpisodicPlaybook | None:
        """Convenience wrapper returning `EpisodicPlaybook` if all 4 gates pass, else `None`."""
        return self.evaluate_and_extract(
            turn_delivered=turn_delivered,
            matched_preset_flow=matched_preset_flow,
            symptom_description=symptom_description,
            root_cause_description=root_cause_description,
            resolution_strategy=resolution_strategy,
            receipts=receipts,
            tool_steps=tool_steps,
        ).playbook
