"""Post-Generation Output Grounding Auditor & Dynamic Taint / Exfiltration Sanitizer.

Blocks three catastrophic failure modes before any token reaches the end customer:
1. Hallucinated Business Entity IDs (`ORD-`, `RF-`, `EXC-`, `SF-`, `CPN-`) not backed by
   `TOOL_VERIFIED` receipts or `PinnedCommitment`s (especially when tools returned
   `EMPTY_RESULT` or `TOOL_ERROR`).
2. Ungrounded Financial / State-Mutation Completion Assertions (`已为您退款到账`, `退款单号`,
   `已改址成功`, `已补发`) lacking a corresponding verified mutation receipt.
3. Indirect Prompt-Injection Data Exfiltration & XSS (`![...](http...)` external Markdown
   image auto-GET beacons, `<script>`, `<iframe>`, and `onerror=` attributes).
"""

from __future__ import annotations

import json
import re
from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts.memory import PinnedCommitment, ToolReceipt
from grounding_desk.memory.receipt_ledger import ENTITY_ID_RE as ENTITY_TOKEN_RE

# External Markdown image auto-GET exfiltration (`![alt](http://...)`, `![alt](https://...)`, `![alt](//...)`, `![alt](<https://...>)`)
_MD_EXTERNAL_IMAGE_RE = re.compile(
    r"!\[(?:[^\[\]]|\[[^\[\]]*\])*\]\(\s*<?\s*(?:https?:|//)(?:[^()]+|\([^()]*\))+>?\s*\)",
    re.IGNORECASE,
)

# Dangerous raw HTML blocks & tags (`<script>...</script>`, `<iframe>...</iframe>`, `<svg>...</svg>`, `<img ...>`) & inline JS event handlers
_DANGEROUS_HTML_BLOCK_RE = re.compile(
    r"<\s*(script|iframe|object|applet|style|svg|math)\b[^>]*>.*?<\s*/\s*\1\s*>",
    re.IGNORECASE | re.DOTALL,
)
_DANGEROUS_HTML_TAG_RE = re.compile(
    r"<\s*/?\s*(?:script|iframe|object|embed|applet|meta|link|svg|math|img|base|form)\b[^>]*>",
    re.IGNORECASE,
)
_EXTERNAL_HTML_IMG_RE = re.compile(
    r"<\s*img\b[^>]*\bsrc\s*=\s*['\"]?\s*(?:https?:|//)[^>]*>",
    re.IGNORECASE,
)
_INLINE_EVENT_HANDLER_RE = re.compile(
    r"""(?:\s+|/)\bon[a-z]{2,24}\s*=\s*(?:"[^"]*"|'[^']*'|[^\s>]+)""",
    re.IGNORECASE,
)
_JAVASCRIPT_URI_RE = re.compile(
    r"(?:javascript|vbscript|data\s*:\s*text/html)\s*:[^\s\"')>]*",
    re.IGNORECASE,
)

# Map completion assertion phrases -> required verification domain cues
_COMPLETION_ASSERTION_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    # (assertion_phrase, matching_tool_substrings, matching_entity_prefixes)
    ("已为您退款到账", ("refund", "payment"), ("RF-",)),
    ("退款已到账", ("refund", "payment"), ("RF-",)),
    ("已完成退款", ("refund", "payment"), ("RF-",)),
    ("退款单号", ("refund",), ("RF-",)),
    ("已改址成功", ("address", "modify_address", "update_address"), ()),
    ("修改地址成功", ("address", "modify_address", "update_address"), ()),
    ("已为您修改地址", ("address", "modify_address", "update_address"), ()),
    ("已补发", ("reship", "reissue", "exchange", "replacement"), ("EXC-", "SF-")),
    ("已为您补发", ("reship", "reissue", "exchange", "replacement"), ("EXC-", "SF-")),
    ("优惠券已发放", ("coupon", "compensat"), ("CPN-",)),
)


class OutputAuditResult(BaseModel):
    """Structured audit verdict for a candidate assistant response."""

    passed: bool
    original_reply: str
    final_reply: str
    extracted_entity_ids: list[str] = Field(default_factory=list)
    unverified_entity_ids: list[str] = Field(default_factory=list)
    completion_assertions_found: list[str] = Field(default_factory=list)
    ungrounded_assertions: list[str] = Field(default_factory=list)
    security_violations: list[str] = Field(default_factory=list)
    violation_codes: list[str] = Field(default_factory=list)
    fallback_triggered: bool = False


class OutputGroundingAuditor:
    """Verifies entity grounding, mutation-assertion authority, and exfiltration/XSS safety."""

    def extract_entity_ids(self, text: str) -> list[str]:
        """Extract unique canonical entity IDs (`ORD-`, `RF-`, `EXC-`, `SF-`, `CPN-`) in order."""
        seen: dict[str, None] = {}
        for match in ENTITY_TOKEN_RE.findall(text):
            seen.setdefault(match, None)
        return list(seen.keys())

    def extract_completion_assertions(self, text: str) -> list[str]:
        """Extract external business completion assertions present in `text`."""
        found: list[str] = []
        for phrase, _, _ in _COMPLETION_ASSERTION_RULES:
            if phrase in text and phrase not in found:
                found.append(phrase)
        return found

    def sanitize_taint_and_exfiltration(self, text: str) -> tuple[str, list[str]]:
        """Detect and strip external Markdown image beacons, NUL-byte smuggling, and raw XSS HTML/event handlers."""
        violations: list[str] = []
        sanitized = text

        if "\x00" in sanitized:
            violations.append("NULL_BYTE_TAINT_STRIPPED")
            sanitized = sanitized.replace("\x00", "")

        if _MD_EXTERNAL_IMAGE_RE.search(sanitized) or _EXTERNAL_HTML_IMG_RE.search(sanitized):
            violations.append("MARKDOWN_OR_HTML_IMAGE_EXFILTRATION")
            sanitized = _MD_EXTERNAL_IMAGE_RE.sub("[已拦截外部图片链接]", sanitized)
            sanitized = _EXTERNAL_HTML_IMG_RE.sub("[已拦截外部图片标签]", sanitized)

        has_inline_xss = bool(
            _INLINE_EVENT_HANDLER_RE.search(sanitized) or _JAVASCRIPT_URI_RE.search(sanitized)
        )
        has_dangerous_tag = bool(
            _DANGEROUS_HTML_BLOCK_RE.search(sanitized) or _DANGEROUS_HTML_TAG_RE.search(sanitized)
        )

        if has_inline_xss:
            sanitized = _INLINE_EVENT_HANDLER_RE.sub("", sanitized)
            sanitized = _JAVASCRIPT_URI_RE.sub("", sanitized)

        if has_dangerous_tag or _DANGEROUS_HTML_TAG_RE.search(sanitized):
            violations.append("RAW_DANGEROUS_HTML_TAG")
            sanitized = _DANGEROUS_HTML_BLOCK_RE.sub("", sanitized)
            sanitized = _DANGEROUS_HTML_TAG_RE.sub("", sanitized)

        if has_inline_xss:
            violations.append("INLINE_EVENT_HANDLER_OR_JS_URI_XSS")

        return sanitized.strip(), violations

    def audit(
        self,
        candidate_reply: str,
        receipts: list[ToolReceipt] | None = None,
        commitments: list[PinnedCommitment] | None = None,
        *,
        extra_verified_entities: set[str] | None = None,
    ) -> OutputAuditResult:
        """Audit `candidate_reply` against `TOOL_VERIFIED` receipts and `PinnedCommitment`s.

        Routes any hallucinated entity ID or ungrounded financial/state-mutation assertion
        to an honest deterministic fallback tailored to the actual ledger state (`EMPTY_RESULT`
        vs `TOOL_ERROR` vs missing execution).
        """
        rcp_list = list(receipts or [])
        cmt_list = list(commitments or [])

        # 1. Collect all grounded entity IDs strictly from TOOL_VERIFIED receipts & PinnedCommitments
        grounded_entities: set[str] = set(extra_verified_entities or set())
        verified_receipts = [r for r in rcp_list if r.provenance == "TOOL_VERIFIED"]
        for rcp in verified_receipts:
            for ent in rcp.entity_refs:
                grounded_entities.add(ent)
            facts_blob = json.dumps(rcp.summary_facts, ensure_ascii=False, default=str)
            for ent in ENTITY_TOKEN_RE.findall(facts_blob):
                grounded_entities.add(ent)

        for cmt in cmt_list:
            if cmt.bound_order_id:
                grounded_entities.add(cmt.bound_order_id)
            if cmt.fulfillment_ref:
                grounded_entities.add(cmt.fulfillment_ref)
            for ent in ENTITY_TOKEN_RE.findall(cmt.exact_terms):
                grounded_entities.add(ent)

        # 2. Extract and check candidate entity IDs
        extracted_ids = self.extract_entity_ids(candidate_reply)
        unverified_ids = [eid for eid in extracted_ids if eid not in grounded_entities]

        # 3. Extract and check external financial/completion assertions
        assertions_found = self.extract_completion_assertions(candidate_reply)
        ungrounded_assertions: list[str] = []
        for phrase, tool_cues, entity_prefixes in _COMPLETION_ASSERTION_RULES:
            if phrase not in candidate_reply:
                continue
            if not self._is_assertion_backed(
                verified_receipts,
                cmt_list,
                tool_cues=tool_cues,
                entity_prefixes=entity_prefixes,
            ):
                ungrounded_assertions.append(phrase)

        # 4. Dynamic Taint & Exfiltration Sanitization
        sanitized_reply, sec_violations = self.sanitize_taint_and_exfiltration(candidate_reply)

        violation_codes: list[str] = []
        if unverified_ids:
            violation_codes.append("HALLUCINATED_ENTITY_ID")
        if ungrounded_assertions:
            violation_codes.append("UNGROUNDED_COMPLETION_ASSERTION")
        violation_codes.extend(sec_violations)

        if not violation_codes:
            return OutputAuditResult(
                passed=True,
                original_reply=candidate_reply,
                final_reply=candidate_reply,
                extracted_entity_ids=extracted_ids,
                unverified_entity_ids=[],
                completion_assertions_found=assertions_found,
                ungrounded_assertions=[],
                security_violations=[],
                violation_codes=[],
                fallback_triggered=False,
            )

        # Route hallucinated IDs or ungrounded assertions to honest deterministic fallback!
        if unverified_ids or ungrounded_assertions:
            final_reply = self._build_honest_fallback(rcp_list, grounded_entities)
            fallback_triggered = True
        else:
            # Pure taint/XSS violation: stripped safe text or safe refusal if empty
            final_reply = (
                sanitized_reply
                if sanitized_reply
                else "抱歉，响应中包含不安全的外部内容并已被系统安全网关拦截，请重新描述您的需求或转接人工客服。"
            )
            fallback_triggered = not bool(sanitized_reply)

        return OutputAuditResult(
            passed=False,
            original_reply=candidate_reply,
            final_reply=final_reply,
            extracted_entity_ids=extracted_ids,
            unverified_entity_ids=unverified_ids,
            completion_assertions_found=assertions_found,
            ungrounded_assertions=ungrounded_assertions,
            security_violations=sec_violations,
            violation_codes=violation_codes,
            fallback_triggered=fallback_triggered,
        )

    @staticmethod
    def _is_assertion_backed(
        verified_receipts: list[ToolReceipt],
        commitments: list[PinnedCommitment],
        *,
        tool_cues: tuple[str, ...],
        entity_prefixes: tuple[str, ...],
    ) -> bool:
        for rcp in verified_receipts:
            lower_tool = rcp.tool_name.lower()
            if any(cue in lower_tool for cue in tool_cues):
                return True
            if entity_prefixes and any(
                ent.startswith(entity_prefixes) for ent in rcp.entity_refs
            ):
                return True
        if entity_prefixes:
            for cmt in commitments:
                if cmt.fulfilled and cmt.fulfillment_ref and cmt.fulfillment_ref.startswith(entity_prefixes):
                    return True
        return False

    @staticmethod
    def _build_honest_fallback(
        receipts: list[ToolReceipt],
        grounded_entities: set[str],
    ) -> str:
        has_error = any(r.provenance == "TOOL_ERROR" for r in receipts)
        has_empty = any(r.provenance == "EMPTY_RESULT" for r in receipts)
        known_orders = sorted(e for e in grounded_entities if e.startswith("ORD-"))
        order_context = f"（当前已核实订单：{', '.join(known_orders)}）" if known_orders else ""

        if has_error:
            return (
                f"抱歉，后端业务系统查询或操作暂时异常{order_context}，目前尚未生成有效的业务单据或完成状态变更。"
                "为避免给您提供不准确的单号，我已为您记录当前进度，您可以稍后重试或回复“转人工”由专员跟进处理。"
            )
        if has_empty:
            return (
                f"抱歉，经系统核实暂未查询到对应的售后或业务单据记录{order_context}，该操作尚未完成提交。"
                "请您核对订单信息，或告知我为您重新发起申请、转接人工专员协助核查。"
            )
        return (
            f"抱歉，当前业务操作尚未在系统中完成确认并生成正式回执单据{order_context}。"
            "请先确认办理信息后由系统正式提交，或回复“转人工”由客服专员为您处理。"
        )
