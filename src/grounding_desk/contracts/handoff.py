"""Bidirectional Human-AI Collaboration Contracts: Zero-Repetition WhisperCard & DPO Flywheel."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts.memory import PinnedCommitment

EscalationCode = Literal[
    "U01_USER_EXPLICIT",        # Customer explicitly asked for a human agent (no retention trap!)
    "U02_CLARIFY_EXCEEDED",     # Slot clarification / correction exceeded per-slot max_retry
    "S01_SENTIMENT_REDLINE",    # Redline anger or regulatory/media complaint keywords
    "E01_SOT_TOOL_FAILURE",     # Authoritative business tool timed out or returned corrupt state
    "R01_HIGH_VALUE_APPROVAL",  # Amount or inventory lock exceeds AI autonomous authority
    "S02_STACK_OVERFLOW",       # DialogueFrameStack exceeded max_stack_depth
]


class WhisperCard(BaseModel):
    """3-second scannable handoff card delivered to human agents to guarantee zero repetition."""

    card_id: str = Field(default_factory=lambda: f"wsp_{uuid.uuid4().hex[:8]}")
    session_id: str
    issue_id: str | None = None
    escalation_code: EscalationCode
    three_line_summary: list[str] = Field(min_length=1, max_length=3)
    verified_slots: dict[str, Any] = Field(default_factory=dict)
    tool_attempts_digest: list[str] = Field(default_factory=list)
    do_not_reask_fields: list[str] = Field(default_factory=list)
    pinned_commitments: list[PinnedCommitment] = Field(default_factory=list)
    unresolved_disagreements: list[str] = Field(default_factory=list)
    created_at_ts: float = Field(default_factory=time.time)


class HumanWrapUpWriteback(BaseModel):
    """Reverse Human-to-AI writeback ensuring post-handoff AI continuity."""

    session_id: str
    issue_id: str | None = None
    agent_staff_id: str
    resolution_status: Literal["RESOLVED", "FOLLOW_UP_PENDING", "POLICY_DECLINED"]
    new_verified_entities: list[str] = Field(default_factory=list)
    updated_commitments: list[dict[str, Any]] = Field(default_factory=list)
    summary_for_future_ai_turns: str
    human_chosen_response: str | None = None
    completed_at_ts: float = Field(default_factory=time.time)


class DPOFlywheelSample(BaseModel):
    """Offline alignment training pair mined automatically from human-takeover sessions."""

    sample_id: str = Field(default_factory=lambda: f"dpo_{uuid.uuid4().hex[:8]}")
    session_id: str
    escalation_code: EscalationCode
    dialogue_context: str
    rejected_ai_output: str
    chosen_human_resolution: str
    created_at_ts: float = Field(default_factory=time.time)
