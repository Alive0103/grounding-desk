"""Session Prefix Freezing & Priority Knapsack Token-Budget Context Compiler.

Enforces two production LLM context invariants:
1. 100% Deterministic Session Prefix Freezing:
   Strips dynamic wall-clock timestamps from system + flow specifications and locks
   the frozen prefix hash per session (`envelope.frozen_system_prefix_hash`) so KV prompt
   cache hits remain 100% stable across multi-turn conversations.
2. Strict Priority Knapsack Token Allocator (`max_token_budget`):
   (P0) Frozen System Prefix
   (P1) Active & Suspended `DialogueFrameStack` signatures + ALL unfulfilled `PinnedCommitment`s
        (NEVER summarized away!)
   (P2) Verified `ToolReceipt` projections
   (P3) Latest verbatim conversation window
   (P4) Non-destructive `SummaryOverlay` for older turns
   (P5) Admitted `UserLongTermPreference`s
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts.envelope import DialogueFrame, FrameStatus, SessionEnvelope
from grounding_desk.contracts.memory import (
    PinnedCommitment,
    SummaryOverlay,
    ToolReceipt,
    UserLongTermPreference,
)

_CJK_CHAR_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")

# Strips accidental dynamic ISO-8601 / wall-clock timestamps injected into system instructions
_DYNAMIC_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T\s]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_DYNAMIC_EPOCH_LINE_RE = re.compile(
    r"(?im)^[ \t]*(?:current_time|now_ts|server_time|timestamp|当前时间)\s*[:=].*$"
)


def estimate_tokens(text: str) -> int:
    """Deterministic mixed CJK/ASCII token estimator (~1 token per CJK char, ~1 per 4 ASCII chars)."""
    if not text:
        return 0
    cjk_count = len(_CJK_CHAR_RE.findall(text))
    non_cjk = max(0, len(text) - cjk_count)
    return max(1, cjk_count + math.ceil(non_cjk / 4))


def sanitize_static_prefix(raw_prefix: str) -> str:
    """Remove volatile timestamps/clock lines so the frozen system prefix is 100% deterministic."""
    cleaned = _DYNAMIC_EPOCH_LINE_RE.sub("", raw_prefix)
    cleaned = _DYNAMIC_ISO_TS_RE.sub("<STATIC_CLOCK_OMITTED_FROM_FROZEN_PREFIX>", cleaned)
    # Normalize trailing blank lines deterministically
    lines = [line.rstrip() for line in cleaned.strip().splitlines()]
    return "\n".join(lines).strip()


class CompiledContext(BaseModel):
    """Auditable, token-budgeted prompt assembly output from `ContextCompiler`."""

    session_id: str
    cache_prefix_hash: str
    frozen_system_prefix: str
    sections: dict[str, str] = Field(default_factory=dict)
    rendered_prompt: str
    max_token_budget: int
    total_estimated_tokens: int
    section_token_estimates: dict[str, int] = Field(default_factory=dict)
    remaining_token_budget: int
    pinned_commitments_included: list[str] = Field(default_factory=list)
    verbatim_messages_included: int = 0
    compacted_message_count: int = 0
    dropped_counts: dict[str, int] = Field(default_factory=dict)
    audit_trace: list[str] = Field(default_factory=list)


class ContextCompiler:
    """Deterministic KV-cache-friendly context compiler with Priority Knapsack allocation."""

    def __init__(self, default_system_instruction: str | None = None) -> None:
        self.default_system_instruction = (
            default_system_instruction
            or (
                "You are Grounding-Desk Customer Service Runtime. "
                "Never fabricate order/refund/waybill IDs or declare external mutations complete "
                "without an authoritative TOOL_VERIFIED receipt. Honor all pinned commitments."
            )
        )
        self._frozen_session_prefixes: dict[str, tuple[str, str]] = {}

    def freeze_session_prefix(
        self,
        session_id: str,
        *,
        system_instruction: str | None = None,
        flow_specifications: list[dict[str, Any]] | dict[str, Any] | str | None = None,
        envelope: SessionEnvelope | None = None,
    ) -> tuple[str, str]:
        """Compute and lock the frozen system + flow specification prefix for `session_id`.

        Once frozen for a session, subsequent calls ALWAYS return the exact locked prefix
        and SHA-256 hash so multi-turn prompt caching never invalidates.
        """
        if session_id in self._frozen_session_prefixes:
            frozen_text, prefix_hash = self._frozen_session_prefixes[session_id]
            if envelope is not None and envelope.frozen_system_prefix_hash != prefix_hash:
                envelope.frozen_system_prefix_hash = prefix_hash
            return frozen_text, prefix_hash

        base_sys = sanitize_static_prefix(
            system_instruction if system_instruction is not None else self.default_system_instruction
        )
        if flow_specifications is None:
            flow_block = "FLOW_SPECS: []"
        elif isinstance(flow_specifications, str):
            flow_block = f"FLOW_SPECS:\n{sanitize_static_prefix(flow_specifications)}"
        else:
            canonical_flows = json.dumps(
                flow_specifications,
                sort_keys=True,
                ensure_ascii=False,
                separators=(",", ":"),
            )
            flow_block = f"FLOW_SPECS:\n{sanitize_static_prefix(canonical_flows)}"

        frozen_text = f"=== [P0: FROZEN_SYSTEM_PREFIX] ===\n{base_sys}\n{flow_block}"
        prefix_hash = hashlib.sha256(frozen_text.encode("utf-8")).hexdigest()[:24]
        self._frozen_session_prefixes[session_id] = (frozen_text, prefix_hash)
        if envelope is not None:
            envelope.frozen_system_prefix_hash = prefix_hash
        return frozen_text, prefix_hash

    def compile(
        self,
        envelope: SessionEnvelope,
        *,
        max_token_budget: int = 4096,
        system_instruction: str | None = None,
        flow_specifications: list[dict[str, Any]] | dict[str, Any] | str | None = None,
        commitments: list[PinnedCommitment] | None = None,
        receipts: list[ToolReceipt] | None = None,
        messages: list[dict[str, Any]] | None = None,
        summary_overlay: SummaryOverlay | None = None,
        preferences: list[UserLongTermPreference] | None = None,
    ) -> CompiledContext:
        """Compile prompt context strictly following P0 -> P1 -> P2 -> P3 -> P4 -> P5 priority."""
        if max_token_budget <= 0:
            raise ValueError("max_token_budget must be strictly positive")

        audit_trace: list[str] = []
        sections: dict[str, str] = {}
        section_tokens: dict[str, int] = {}
        dropped_counts: dict[str, int] = {
            "P1_FRAMES": 0,
            "P2_TOOL_RECEIPTS": 0,
            "P3_OLDER_VERBATIM_MESSAGES": 0,
            "P4_SUMMARY_OVERLAY": 0,
            "P5_LONG_TERM_PREFERENCES": 0,
        }

        # --- P0: Frozen System + Flow Spec Prefix ---
        frozen_prefix, prefix_hash = self.freeze_session_prefix(
            envelope.session_id,
            system_instruction=system_instruction,
            flow_specifications=flow_specifications,
            envelope=envelope,
        )
        p0_tokens = estimate_tokens(frozen_prefix)
        sections["P0_FROZEN_PREFIX"] = frozen_prefix
        section_tokens["P0_FROZEN_PREFIX"] = p0_tokens
        remaining = max_token_budget - p0_tokens
        audit_trace.append(
            f"P0_FROZEN_PREFIX locked (hash={prefix_hash}, tokens={p0_tokens}, rem={remaining})"
        )

        # --- P1: Active & Suspended DialogueFrameStack + ALL Unfulfilled PinnedCommitments ---
        unfulfilled_commitments = [c for c in (commitments or []) if not c.fulfilled]
        included_commitment_ids: list[str] = []
        p1_lines: list[str] = ["=== [P1: PINNED_COMMITMENTS_AND_FRAME_STACK] ==="]

        # Unfulfilled commitments are NEVER summarized away — always placed at the top of P1!
        for c in unfulfilled_commitments:
            amount_part = f" | amount=¥{c.amount_cny:.2f}" if c.amount_cny is not None else ""
            order_part = f" | order={c.bound_order_id}" if c.bound_order_id else ""
            p1_lines.append(
                f"PINNED_COMMITMENT[{c.commitment_id} | {c.promise_type}{order_part}{amount_part}]: {c.exact_terms}"
            )
            included_commitment_ids.append(c.commitment_id)

        # Active frames first, then AWAITING_CONFIRM, then SUSPENDED (LIFO order)
        ordered_frames: list[DialogueFrame] = [
            f
            for f in reversed(envelope.frame_stack)
            if f.status in (FrameStatus.ACTIVE, FrameStatus.AWAITING_CONFIRM, FrameStatus.SUSPENDED)
        ]
        header_and_commitments_text = "\n".join(p1_lines)
        current_p1_text = header_and_commitments_text
        for frame in ordered_frames:
            sig_line = f"FRAME: {frame.compact_signature()}"
            candidate_p1 = f"{current_p1_text}\n{sig_line}"
            if estimate_tokens(candidate_p1) <= max(remaining, estimate_tokens(header_and_commitments_text)):
                current_p1_text = candidate_p1
            else:
                dropped_counts["P1_FRAMES"] += 1

        p1_tokens = estimate_tokens(current_p1_text)
        sections["P1_STATE_AND_COMMITMENTS"] = current_p1_text
        section_tokens["P1_STATE_AND_COMMITMENTS"] = p1_tokens
        remaining = max(0, remaining - p1_tokens)
        audit_trace.append(
            f"P1_STATE_AND_COMMITMENTS allocated (unfulfilled_commitments={len(included_commitment_ids)}, "
            f"frames={len(ordered_frames) - dropped_counts['P1_FRAMES']}, tokens={p1_tokens}, rem={remaining})"
        )

        # --- P2: Verified ToolReceipt Projections ---
        all_receipts = list(receipts or [])
        # Prioritize TOOL_VERIFIED newest-first, followed by recent EMPTY_RESULT/TOOL_ERROR status cues
        verified_rcps = [r for r in reversed(all_receipts) if r.provenance == "TOOL_VERIFIED"]
        non_verified_rcps = [r for r in reversed(all_receipts) if r.provenance != "TOOL_VERIFIED"]
        ordered_rcps = verified_rcps + non_verified_rcps

        if ordered_rcps and remaining > 0:
            p2_header = "=== [P2: VERIFIED_TOOL_RECEIPTS] ==="
            kept_rcp_lines: list[str] = []
            for rcp in ordered_rcps:
                facts_compact = json.dumps(
                    rcp.summary_facts, ensure_ascii=False, separators=(",", ":"), default=str
                )
                artifact_note = f" | uri={rcp.artifact_uri}" if rcp.artifact_uri else ""
                ents_note = f" | entities={','.join(rcp.entity_refs)}" if rcp.entity_refs else ""
                err_note = f" | err={rcp.error_code}" if rcp.error_code else ""
                line = (
                    f"RECEIPT[{rcp.receipt_id} | {rcp.tool_name} | {rcp.provenance}"
                    f"{ents_note}{artifact_note}{err_note}]: {facts_compact}"
                )
                candidate_p2 = "\n".join([p2_header, *kept_rcp_lines, line])
                if estimate_tokens(candidate_p2) <= remaining:
                    kept_rcp_lines.append(line)
                else:
                    dropped_counts["P2_TOOL_RECEIPTS"] += 1

            if kept_rcp_lines:
                p2_text = "\n".join([p2_header, *kept_rcp_lines])
                p2_tokens = estimate_tokens(p2_text)
                sections["P2_TOOL_RECEIPTS"] = p2_text
                section_tokens["P2_TOOL_RECEIPTS"] = p2_tokens
                remaining = max(0, remaining - p2_tokens)
                audit_trace.append(
                    f"P2_TOOL_RECEIPTS allocated (kept={len(kept_rcp_lines)}, "
                    f"dropped={dropped_counts['P2_TOOL_RECEIPTS']}, tokens={p2_tokens}, rem={remaining})"
                )
            else:
                audit_trace.append(
                    f"P2_TOOL_RECEIPTS skipped due to budget (dropped={dropped_counts['P2_TOOL_RECEIPTS']})"
                )

        # --- P3: Latest Verbatim Conversation Window (non-destructive on raw `messages`) ---
        raw_msgs = list(messages or [])
        verbatim_included = 0
        compacted_msg_count = 0
        if raw_msgs:
            p3_header = "=== [P3: RECENT_VERBATIM_WINDOW] ==="
            selected_reversed: list[str] = []
            for msg in reversed(raw_msgs):
                role = str(msg.get("role", "user")).upper()
                content = str(msg.get("content", ""))
                tc_note = ""
                if msg.get("tool_calls"):
                    tc_note = f" [tool_calls={len(msg['tool_calls'])}]"
                if msg.get("tool_call_id"):
                    tc_note = f" [tool_call_id={msg['tool_call_id']}]"
                formatted = f"{role}{tc_note}: {content}"
                candidate_p3 = "\n".join([p3_header, *reversed(selected_reversed), formatted])
                if remaining > 0 and estimate_tokens(candidate_p3) <= remaining:
                    selected_reversed.append(formatted)
                else:
                    dropped_counts["P3_OLDER_VERBATIM_MESSAGES"] += 1

            verbatim_included = len(selected_reversed)
            compacted_msg_count = len(raw_msgs) - verbatim_included
            if selected_reversed:
                chronological_lines = list(reversed(selected_reversed))
                p3_text = "\n".join([p3_header, *chronological_lines])
                p3_tokens = estimate_tokens(p3_text)
                sections["P3_VERBATIM_WINDOW"] = p3_text
                section_tokens["P3_VERBATIM_WINDOW"] = p3_tokens
                remaining = max(0, remaining - p3_tokens)
                audit_trace.append(
                    f"P3_VERBATIM_WINDOW allocated (kept={verbatim_included}, "
                    f"older_compacted={compacted_msg_count}, tokens={p3_tokens}, rem={remaining})"
                )
            else:
                audit_trace.append(
                    f"P3_VERBATIM_WINDOW exhausted budget (older_compacted={compacted_msg_count})"
                )

        # --- P4: Non-Destructive SummaryOverlay for Older Turns ---
        if summary_overlay is not None and summary_overlay.overlay_summary.strip():
            p4_candidate = (
                f"=== [P4: SUMMARY_OVERLAY (up_to_turn={summary_overlay.covered_up_to_turn})] ===\n"
                f"{summary_overlay.overlay_summary.strip()}"
            )
            p4_tokens = estimate_tokens(p4_candidate)
            if p4_tokens <= remaining:
                sections["P4_SUMMARY_OVERLAY"] = p4_candidate
                section_tokens["P4_SUMMARY_OVERLAY"] = p4_tokens
                remaining = max(0, remaining - p4_tokens)
                audit_trace.append(
                    f"P4_SUMMARY_OVERLAY allocated (tokens={p4_tokens}, rem={remaining})"
                )
            else:
                dropped_counts["P4_SUMMARY_OVERLAY"] = 1
                audit_trace.append(
                    f"P4_SUMMARY_OVERLAY dropped (needed={p4_tokens}, rem={remaining})"
                )

        # --- P5: Admitted UserLongTermPreferences ---
        prefs = sorted(
            list(preferences or []),
            key=lambda p: (p.confidence, p.updated_at_ts),
            reverse=True,
        )
        if prefs:
            p5_header = "=== [P5: USER_LONG_TERM_PREFERENCES] ==="
            kept_pref_lines: list[str] = []
            for pref in prefs:
                line = f"- [{pref.category}] {pref.fact}"
                candidate_p5 = "\n".join([p5_header, *kept_pref_lines, line])
                if remaining > 0 and estimate_tokens(candidate_p5) <= remaining:
                    kept_pref_lines.append(line)
                else:
                    dropped_counts["P5_LONG_TERM_PREFERENCES"] += 1

            if kept_pref_lines:
                p5_text = "\n".join([p5_header, *kept_pref_lines])
                p5_tokens = estimate_tokens(p5_text)
                sections["P5_USER_PREFERENCES"] = p5_text
                section_tokens["P5_USER_PREFERENCES"] = p5_tokens
                remaining = max(0, remaining - p5_tokens)
                audit_trace.append(
                    f"P5_USER_PREFERENCES allocated (kept={len(kept_pref_lines)}, "
                    f"dropped={dropped_counts['P5_LONG_TERM_PREFERENCES']}, tokens={p5_tokens}, rem={remaining})"
                )
            else:
                audit_trace.append(
                    f"P5_USER_PREFERENCES dropped due to budget (dropped={dropped_counts['P5_LONG_TERM_PREFERENCES']})"
                )

        # Assemble final rendered prompt in deterministic cache-friendly order (P0 always prefix!)
        ordered_section_keys = (
            "P0_FROZEN_PREFIX",
            "P1_STATE_AND_COMMITMENTS",
            "P2_TOOL_RECEIPTS",
            "P4_SUMMARY_OVERLAY",
            "P5_USER_PREFERENCES",
            "P3_VERBATIM_WINDOW",
        )
        rendered_blocks = [sections[k] for k in ordered_section_keys if k in sections]
        rendered_prompt = "\n\n".join(rendered_blocks)
        total_tokens = sum(section_tokens.values())

        return CompiledContext(
            session_id=envelope.session_id,
            cache_prefix_hash=prefix_hash,
            frozen_system_prefix=frozen_prefix,
            sections=sections,
            rendered_prompt=rendered_prompt,
            max_token_budget=max_token_budget,
            total_estimated_tokens=total_tokens,
            section_token_estimates=section_tokens,
            remaining_token_budget=max(0, max_token_budget - total_tokens),
            pinned_commitments_included=included_commitment_ids,
            verbatim_messages_included=verbatim_included,
            compacted_message_count=compacted_msg_count,
            dropped_counts=dropped_counts,
            audit_trace=audit_trace,
        )
