"""L4 Context & Multi-Tier Memory Contracts: Receipt Ledger, Commitment Pinning & Admission Gates."""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts.authority import PromiseType

ReceiptProvenance = Literal["TOOL_VERIFIED", "EMPTY_RESULT", "TOOL_ERROR"]


class ToolReceipt(BaseModel):
    """Authoritative tool execution record preventing hallucinated order/refund IDs."""

    receipt_id: str = Field(default_factory=lambda: f"rcp_{uuid.uuid4().hex[:8]}")
    session_id: str
    turn_index: int = 0
    tool_name: str
    provenance: ReceiptProvenance
    entity_refs: list[str] = Field(default_factory=list)
    summary_facts: dict[str, Any] = Field(default_factory=dict)
    artifact_uri: str | None = None
    raw_byte_size: int = 0
    idempotency_key: str | None = None
    error_code: str | None = None
    verified_at_ts: float = Field(default_factory=time.time)
    ttl_seconds: int = 60

    def is_fresh(self, now_ts: float | None = None) -> bool:
        return ((now_ts or time.time()) - self.verified_at_ts) <= self.ttl_seconds


class PinnedCommitment(BaseModel):
    """Top-pinned customer service promise immune to lossy rolling context compaction."""

    commitment_id: str = Field(default_factory=lambda: f"pin_{uuid.uuid4().hex[:6]}")
    session_id: str
    issue_id: str | None = None
    created_at_turn: int
    promise_type: PromiseType
    exact_terms: str
    bound_order_id: str | None = None
    amount_cny: float | None = None
    deadline_ts: float | None = None
    fulfilled: bool = False
    fulfillment_ref: str | None = None


class SummaryOverlay(BaseModel):
    """Non-destructive rolling compaction overlay (raw DB messages remain intact)."""

    session_id: str
    covered_up_to_turn: int
    overlay_summary: str
    original_token_estimate: int
    compressed_token_estimate: int
    created_at_ts: float = Field(default_factory=time.time)


class ThreeFilterVerdict(BaseModel):
    """Audit decision of the 3-Filter Long-Term Memory Admission Gate."""

    candidate_fact: str
    passed_shelf_life_30d: bool
    passed_not_sot_realtime: bool
    passed_behavioral_gain: bool
    passed_no_sensitive_secret: bool = True
    admitted: bool
    rejection_reason: str | None = None


class UserLongTermPreference(BaseModel):
    """Admitted stable user preference (never real-time SoT balances or order statuses)."""

    pref_id: str = Field(default_factory=lambda: f"prf_{uuid.uuid4().hex[:6]}")
    user_id: str
    category: Literal["COMMUNICATION_STYLE", "SIZE_PREFERENCE", "DELIVERY_WINDOW", "ESCALATION_HISTORY"]
    fact: str
    confidence: float = 0.95
    source_session_id: str
    updated_at_ts: float = Field(default_factory=time.time)
    version: int = 1


class EpisodicPlaybook(BaseModel):
    """Desensitized multi-tool troubleshooting trajectory admitted through 4 write gates."""

    playbook_id: str = Field(default_factory=lambda: f"ep_{uuid.uuid4().hex[:6]}")
    symptom_signature: str
    tool_chain: list[str]
    root_cause_pattern: str
    recommended_strategy: str
    created_at_ts: float = Field(default_factory=time.time)
