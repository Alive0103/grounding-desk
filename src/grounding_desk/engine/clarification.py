"""Four-Quadrant Clarification Policy, Exclusion-Aware Disambiguation & Retry Escalation.

Balances conversational friction against operational risk across four quadrants:
- Q1 (`DIRECT_PROCEED`): High-confidence unambiguous grounding + low-risk action (or verified slot)
- Q2 (`BINARY_SLOT_CONFIRM`): Single candidate / unconfirmed `HISTORICAL_PREFILL` on high-risk flow
- Q3 (`DISAMBIGUATION_CARD`): >= 2 valid candidates after filtering `excluded_values` (+ `__REJECT_ALL__`)
- Q4 (`OPEN_SLOT_PROMPT`): 0 valid candidates (empty or all candidates excluded)

Enforces per-slot `max_retry` limits, escalating with `U02_CLARIFY_EXCEEDED` when exceeded.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from enum import Enum
from typing import Any, TypeVar
from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    CandidateOption,
    ConstraintAwareSlotEntry,
    DialogueFrame,
    EscalationCode,
    PendingQuestion,
    SessionEnvelope,
    SlotSource,
)
from grounding_desk.engine.flow_registry import FlowSpec, SlotSpec

REJECT_ALL_ENTITY_ID = "__REJECT_ALL__"
REJECT_ALL_LABEL = "以上都不是 / 查询其他订单"

T = TypeVar("T")


class ClarificationQuadrant(str, Enum):
    """Four-quadrant uncertainty x action-risk decision outcome."""

    Q1_DIRECT_PROCEED = "Q1_DIRECT_PROCEED"
    Q2_BINARY_SLOT_CONFIRM = "Q2_BINARY_SLOT_CONFIRM"
    Q3_DISAMBIGUATION_CARD = "Q3_DISAMBIGUATION_CARD"
    Q4_OPEN_SLOT_PROMPT = "Q4_OPEN_SLOT_PROMPT"


class ClarificationDecision(BaseModel):
    """Structured decision produced by `ClarificationPolicy`."""

    quadrant: ClarificationQuadrant
    should_ask_user: bool
    should_escalate: bool = False
    escalation_code: EscalationCode | None = None
    pending_question: PendingQuestion | None = None
    selected_value: Any | None = None
    retry_count_after: int = 0
    rationale: str = ""


class ClarificationPolicy:
    """Exclusion-aware 4-quadrant clarification and disambiguation engine."""

    def __init__(
        self,
        high_confidence_threshold: float = 0.85,
        question_ttl_seconds: float = 600.0,
    ) -> None:
        self.high_confidence_threshold = high_confidence_threshold
        self.question_ttl_seconds = question_ttl_seconds

    @staticmethod
    def _extract_candidate_tokens(item: Any) -> set[str]:
        """Extract comparable identifiers from a candidate (CandidateOption, dict, or scalar)."""
        tokens: set[str] = set()
        if isinstance(item, CandidateOption):
            tokens.add(item.entity_id.strip())
            for meta_val in item.metadata.values():
                if isinstance(meta_val, (str, int, float)):
                    tokens.add(str(meta_val).strip())
        elif isinstance(item, dict):
            for key in ("entity_id", "id", "value", "order_id", "carrier"):
                if key in item and item[key] is not None:
                    tokens.add(str(item[key]).strip())
        else:
            tokens.add(str(item).strip())
        return {t for t in tokens if t}

    def select_valid_candidates(
        self,
        all_candidates: Sequence[T],
        slot_entry: ConstraintAwareSlotEntry | None,
    ) -> list[T]:
        """Filter candidate list against `slot_entry.excluded_values` and `failed_remedies`.

        Preserves the exact element type (`CandidateOption`, `dict`, or `str`) and ordering
        of `all_candidates` while stripping any item matching negative constraints or
        pre-existing `__REJECT_ALL__` sentinels.
        """
        excluded: set[str] = set()
        if slot_entry is not None:
            excluded.update(x.strip() for x in slot_entry.excluded_values if x.strip())
            excluded.update(x.strip() for x in slot_entry.failed_remedies if x.strip())

        valid: list[T] = []
        for item in all_candidates:
            tokens = self._extract_candidate_tokens(item)
            if REJECT_ALL_ENTITY_ID in tokens:
                continue
            if excluded and (tokens & excluded):
                continue
            # Also check substring match on CandidateOption display_label for excluded brands/windows
            if excluded and isinstance(item, CandidateOption):
                if any(ex in item.display_label for ex in excluded):
                    continue
            valid.append(item)
        return valid

    def build_disambiguation_options(
        self,
        valid_candidates: Sequence[CandidateOption | dict[str, Any] | str],
        max_options: int = 4,
    ) -> list[CandidateOption]:
        """Convert valid domain candidates into numbered options + mandatory `__REJECT_ALL__`."""
        options: list[CandidateOption] = []
        for idx, item in enumerate(list(valid_candidates)[:max_options], start=1):
            key = str(idx)
            if isinstance(item, CandidateOption):
                label = item.display_label
                if not label.startswith(f"{key}."):
                    label = f"{key}. {label.lstrip('0123456789. ')}"
                options.append(
                    CandidateOption(
                        option_key=key,
                        entity_id=item.entity_id,
                        display_label=label,
                        metadata=dict(item.metadata),
                    )
                )
            elif isinstance(item, dict):
                eid = str(item.get("entity_id") or item.get("id") or item.get("value") or key)
                raw_label = str(item.get("display_label") or item.get("label") or eid)
                options.append(
                    CandidateOption(
                        option_key=key,
                        entity_id=eid,
                        display_label=f"{key}. {raw_label}",
                        metadata={
                            k: v
                            for k, v in item.items()
                            if k not in {"entity_id", "display_label"}
                        },
                    )
                )
            else:
                eid = str(item).strip()
                options.append(
                    CandidateOption(
                        option_key=key,
                        entity_id=eid,
                        display_label=f"{key}. {eid}",
                    )
                )

        # Mandatory negative exit option preventing forced false-choice traps
        options.append(
            CandidateOption(
                option_key="NONE",
                entity_id=REJECT_ALL_ENTITY_ID,
                display_label=REJECT_ALL_LABEL,
            )
        )
        return options

    def decide(
        self,
        env: SessionEnvelope,
        frame: DialogueFrame,
        flow_spec: FlowSpec,
        slot_spec: SlotSpec,
        candidates: Sequence[CandidateOption | dict[str, Any] | str] | None = None,
        *,
        now_ts: float | None = None,
    ) -> ClarificationDecision:
        """Evaluate the 4-quadrant grounding decision for `slot_spec` on `frame`.

        Automatically attaches the generated `PendingQuestion` onto `frame.pending_question`,
        increments `frame.retry_counts[slot_spec.name]` when asking the user, and escalates
        with `U02_CLARIFY_EXCEEDED` once `retry_counts[slot_spec.name] >= slot_spec.max_retry`.
        """
        now = now_ts if now_ts is not None else time.time()
        entry = frame.local_slots.get(slot_spec.name)
        valid_candidates = self.select_valid_candidates(candidates or [], entry)

        # Check if slot already holds a valid, non-rejected positive value
        has_positive_value = (
            entry is not None
            and entry.value is not None
            and entry.value != REJECT_ALL_ENTITY_ID
            and slot_spec.validate_value(entry.value)
        )

        if has_positive_value and entry is not None:
            needs_confirm = (
                entry.source == SlotSource.HISTORICAL_PREFILL and not entry.confirmed
            ) or (
                flow_spec.is_high_risk_write
                and not entry.confirmed
                and entry.confidence < self.high_confidence_threshold
            )
            if not needs_confirm:
                return ClarificationDecision(
                    quadrant=ClarificationQuadrant.Q1_DIRECT_PROCEED,
                    should_ask_user=False,
                    selected_value=entry.value,
                    retry_count_after=frame.retry_counts.get(slot_spec.name, 0),
                    rationale="Slot has verified/high-confidence positive grounding.",
                )

            # Quadrant 2: High-risk write or HISTORICAL_PREFILL requires binary confirmation
            return self._issue_question_or_escalate(
                env=env,
                frame=frame,
                slot_spec=slot_spec,
                quadrant=ClarificationQuadrant.Q2_BINARY_SLOT_CONFIRM,
                prompt_type="BINARY_SLOT_CONFIRM",
                prompt_text=(
                    f"请确认「{slot_spec.description}」是否为 {entry.value}？"
                    "（回复“确认/是的”继续，或直接输入新信息）"
                ),
                options=[],
                selected_value=entry.value,
                now=now,
                rationale=(
                    "Historical prefill or medium-confidence value on high-risk flow "
                    "requires explicit binary confirmation."
                ),
            )

        # No current positive value — inspect surviving valid_candidates
        if len(valid_candidates) == 1:
            sole = valid_candidates[0]
            sole_id = (
                sole.entity_id
                if isinstance(sole, CandidateOption)
                else (
                    str(sole.get("entity_id") or sole.get("value"))
                    if isinstance(sole, dict)
                    else str(sole)
                )
            )
            if not flow_spec.is_high_risk_write:
                # Quadrant 1: Unique valid candidate on low-risk read flow -> auto-ground
                return ClarificationDecision(
                    quadrant=ClarificationQuadrant.Q1_DIRECT_PROCEED,
                    should_ask_user=False,
                    selected_value=sole_id,
                    retry_count_after=frame.retry_counts.get(slot_spec.name, 0),
                    rationale="Single valid candidate after exclusions on low-risk read flow.",
                )

            # Quadrant 2: Unique candidate on high-risk write flow -> confirm before binding
            frame.local_slots[slot_spec.name] = ConstraintAwareSlotEntry(
                value=sole_id,
                excluded_values=list(entry.excluded_values) if entry else [],
                failed_remedies=list(entry.failed_remedies) if entry else [],
                source=SlotSource.HISTORICAL_PREFILL,
                confidence=0.8,
                confirmed=False,
                updated_at_version=env.state_version,
            )
            return self._issue_question_or_escalate(
                env=env,
                frame=frame,
                slot_spec=slot_spec,
                quadrant=ClarificationQuadrant.Q2_BINARY_SLOT_CONFIRM,
                prompt_type="BINARY_SLOT_CONFIRM",
                prompt_text=f"为您匹配到唯一候选项 {sole_id}（{slot_spec.description}），请确认是否办理该项？",
                options=[],
                selected_value=sole_id,
                now=now,
                rationale="Single surviving candidate on high-risk write flow requires confirmation.",
            )

        if len(valid_candidates) >= 2:
            # Quadrant 3: Multiple competing valid candidates -> Disambiguation card + __REJECT_ALL__
            options = self.build_disambiguation_options(valid_candidates)
            return self._issue_question_or_escalate(
                env=env,
                frame=frame,
                slot_spec=slot_spec,
                quadrant=ClarificationQuadrant.Q3_DISAMBIGUATION_CARD,
                prompt_type="DISAMBIGUATION",
                prompt_text=f"请选择您要办理的「{slot_spec.description}」：",
                options=options,
                selected_value=None,
                now=now,
                rationale=f"Multiple ({len(valid_candidates)}) valid candidates require disambiguation.",
            )

        # Quadrant 4: Zero valid candidates -> Open slot prompt
        enum_hint = (
            f"（可选值：{' / '.join(slot_spec.enum_values)}）"
            if slot_spec.enum_values
            else ""
        )
        return self._issue_question_or_escalate(
            env=env,
            frame=frame,
            slot_spec=slot_spec,
            quadrant=ClarificationQuadrant.Q4_OPEN_SLOT_PROMPT,
            prompt_type="OPEN_SLOT",
            prompt_text=f"请提供您的「{slot_spec.description}」{enum_hint}：",
            options=[],
            selected_value=None,
            now=now,
            rationale="Zero valid candidates remain; prompting open slot collection.",
        )

    def _issue_question_or_escalate(
        self,
        *,
        env: SessionEnvelope,
        frame: DialogueFrame,
        slot_spec: SlotSpec,
        quadrant: ClarificationQuadrant,
        prompt_type: Any,
        prompt_text: str,
        options: list[CandidateOption],
        selected_value: Any | None,
        now: float,
        rationale: str,
    ) -> ClarificationDecision:
        current_retries = frame.retry_counts.get(slot_spec.name, 0)
        if current_retries >= slot_spec.max_retry:
            frame.pending_question = None
            return ClarificationDecision(
                quadrant=quadrant,
                should_ask_user=False,
                should_escalate=True,
                escalation_code="U02_CLARIFY_EXCEEDED",
                pending_question=None,
                selected_value=None,
                retry_count_after=current_retries,
                rationale=(
                    f"Slot {slot_spec.name!r} exceeded max_retry={slot_spec.max_retry} "
                    f"(attempts={current_retries}); escalating to human specialist."
                ),
            )

        new_retry = current_retries + 1
        frame.retry_counts[slot_spec.name] = new_retry
        pq = PendingQuestion(
            target_slot=slot_spec.name,
            prompt_type=prompt_type,
            prompt_text=prompt_text,
            options=options,
            bound_state_version=env.state_version,
            expires_at_ts=now + self.question_ttl_seconds,
        )
        frame.pending_question = pq
        return ClarificationDecision(
            quadrant=quadrant,
            should_ask_user=True,
            should_escalate=False,
            escalation_code=None,
            pending_question=pq,
            selected_value=selected_value,
            retry_count_after=new_retry,
            rationale=rationale,
        )
