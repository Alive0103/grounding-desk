"""Four-Layer Session State Envelope & LIFO DialogueFrameStack contracts.

Core Invariant:
`active_frame` and `active_flow_id` are STRICTLY read-only computed properties derived
from `frame_stack` — never persisted as independent mutable fields that can drift.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field, computed_field

from grounding_desk.contracts.commands import SlotSource


class SessionOwnership(str, Enum):
    """L1 Session Lifecycle & Seat Ownership FSM."""

    AI_ACTIVE = "AI_ACTIVE"
    IDLE_SUSPENDED = "IDLE_SUSPENDED"
    QUEUING_HUMAN = "QUEUING_HUMAN"
    HUMAN_ACTIVE = "HUMAN_ACTIVE"
    WRAP_UP = "WRAP_UP"
    CLOSED = "CLOSED"


class FrameStatus(str, Enum):
    """Lifecycle states of an isolated task frame inside `frame_stack`."""

    ACTIVE = "ACTIVE"
    SUSPENDED = "SUSPENDED"
    AWAITING_CONFIRM = "AWAITING_CONFIRM"
    DORMANT = "DORMANT"          # Demoted after >8 turns of digression
    COMPLETED = "COMPLETED"
    CANCELLED = "CANCELLED"


class ConstraintAwareSlotEntry(BaseModel):
    """Slot state supporting positive values, negative exclusion sets, and failed remedies."""

    value: Any | None = None
    excluded_values: list[str] = Field(default_factory=list)
    failed_remedies: list[str] = Field(default_factory=list)
    source: SlotSource = SlotSource.MODEL_EXTRACTED
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    confirmed: bool = False
    updated_at_version: int = 1
    evidence_span: str | None = None

    def add_exclusion(self, item: str) -> None:
        norm = str(item).strip()
        if norm and norm not in self.excluded_values:
            self.excluded_values.append(norm)
        if self.value is not None and str(self.value).strip() == norm:
            self.value = None
            self.confirmed = False


class CandidateOption(BaseModel):
    """Disambiguation option card item with mandatory negative exit support."""

    option_key: str        # e.g. "1", "2", "NONE"
    entity_id: str         # e.g. "ORD-901A" or "__REJECT_ALL__"
    display_label: str     # e.g. "1. 竞速跑鞋 42码黑 (实付 ¥499 · 昨日签收)"
    metadata: dict[str, Any] = Field(default_factory=dict)


class PendingQuestion(BaseModel):
    """Version-bound pending prompt preventing stale single-character reply collisions."""

    question_id: str = Field(default_factory=lambda: f"q_{uuid.uuid4().hex[:6]}")
    target_slot: str
    prompt_type: Literal["OPEN_SLOT", "DISAMBIGUATION", "BINARY_SLOT_CONFIRM", "RESUME_PROBE"]
    prompt_text: str = ""
    options: list[CandidateOption] = Field(default_factory=list)
    bound_state_version: int
    expires_at_ts: float = Field(default_factory=lambda: time.time() + 600.0)

    def is_valid_for(self, current_version: int, now_ts: float | None = None) -> bool:
        now = now_ts or time.time()
        return self.bound_state_version == current_version and now <= self.expires_at_ts


class PendingConfirmation(BaseModel):
    """Two-Phase Transactional Confirmation Gate with SHA-256 parameter fingerprint lock."""

    confirm_id: str = Field(default_factory=lambda: f"cfm_{uuid.uuid4().hex[:6]}")
    action_name: str
    payload_preview: dict[str, Any]
    summary_text: str = ""
    snapshot_hash: str
    idempotency_key: str
    bound_state_version: int
    expires_at_ts: float = Field(default_factory=lambda: time.time() + 180.0)

    @staticmethod
    def compute_hash(action_name: str, slots_dict: dict[str, Any]) -> str:
        canonical = json.dumps(
            {"action": action_name, "slots": slots_dict},
            sort_keys=True,
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]

    def is_unexpired(self, now_ts: float | None = None) -> bool:
        return (now_ts or time.time()) <= self.expires_at_ts


class DialogueFrame(BaseModel):
    """Isolated task execution frame addressed by unique `frame_id` (never `flow_id`)."""

    frame_id: str = Field(default_factory=lambda: f"frm_{uuid.uuid4().hex[:6]}")
    flow_id: str
    step_id: str = "COLLECTING_SLOTS"
    status: FrameStatus = FrameStatus.ACTIVE
    local_slots: dict[str, ConstraintAwareSlotEntry] = Field(default_factory=dict)
    derived_validation: dict[str, Any] = Field(default_factory=dict)
    retry_counts: dict[str, int] = Field(default_factory=dict)
    condition_guard: str | None = None
    created_at_turn: int = 0
    last_active_turn: int = 0
    pending_question: PendingQuestion | None = None
    pending_confirmation: PendingConfirmation | None = None

    def positive_slot_values(self) -> dict[str, Any]:
        return {
            k: entry.value
            for k, entry in self.local_slots.items()
            if entry.value is not None
        }

    def compact_signature(self, missing_slots: list[str] | None = None) -> str:
        kv = ", ".join(
            f"{k}={v.value}" for k, v in self.local_slots.items() if v.value is not None
        )
        awaiting = ",".join(missing_slots or []) or self.step_id
        return f"[{self.status.value} {self.frame_id} | {self.flow_id} | {kv or 'empty'} | awaiting={awaiting}]"


class SessionEnvelope(BaseModel):
    """Stateless serializable session snapshot protected by atomic version + epoch CAS."""

    session_id: str
    tenant_id: str = "default"
    authenticated_user_id: str
    linked_issue_id: str | None = None
    channel: str = "app_im"
    ownership: SessionOwnership = SessionOwnership.AI_ACTIVE
    state_version: int = 1
    active_turn_epoch: int = 0
    turn_index: int = 0
    max_stack_depth: int = 5
    last_sentiment: Literal["CALM", "IMPATIENT", "FRUSTRATED", "REDLINE_ANGRY"] = "CALM"
    historical_completed_orders: list[str] = Field(default_factory=list)
    frame_stack: list[DialogueFrame] = Field(default_factory=list)
    dormant_frames: list[DialogueFrame] = Field(default_factory=list)
    frozen_system_prefix_hash: str | None = None
    last_updated_ts: float = Field(default_factory=time.time)

    @computed_field
    @property
    def active_frame(self) -> DialogueFrame | None:
        for frame in reversed(self.frame_stack):
            if frame.status in (FrameStatus.ACTIVE, FrameStatus.AWAITING_CONFIRM):
                return frame
        return None

    @computed_field
    @property
    def active_flow_id(self) -> str | None:
        af = self.active_frame
        return af.flow_id if af else None
