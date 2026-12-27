"""Abstract storage interfaces, CAS fencing errors, and storage record models.

Defines the 3-Fence Atomic Compare-And-Swap (CAS) contract protecting conversational
state transitions against:
1. Human takeover race conditions (`ERR_OWNED_BY_HUMAN`)
2. Superseded turn worker epochs (`ERR_SUPERSEDED_EPOCH`)
3. Optimistic state version conflicts (`ERR_VERSION_CONFLICT`)
4. Expired or evicted session state (`ERR_SESSION_EXPIRED`)
"""

from __future__ import annotations

import time
import uuid
from abc import ABC, abstractmethod
from types import TracebackType
from typing import Any, Literal, Self

from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    BusinessEvent,
    DPOFlywheelSample,
    PinnedCommitment,
    ServiceIssue,
    SessionEnvelope,
    SessionOwnership,
    SummaryOverlay,
    ToolReceipt,
    UserLongTermPreference,
    WhisperCard,
)

CASRejectReason = Literal[
    "ERR_OWNED_BY_HUMAN",
    "ERR_SUPERSEDED_EPOCH",
    "ERR_VERSION_CONFLICT",
    "ERR_SESSION_EXPIRED",
]

MessageRole = Literal["user", "assistant", "tool", "human_agent"]
PreferenceDeltaOp = Literal["UPSERT", "DELETE"]


class StaleSessionCommitError(Exception):
    """Raised when an atomic session CAS commit fails any concurrency or seat fence."""

    def __init__(
        self,
        reason: CASRejectReason | str,
        message: str | None = None,
        *,
        session_id: str | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.reason: str = reason
        self.session_id: str | None = session_id
        self.details: dict[str, Any] = details or {}
        detail_suffix = f" (session_id={session_id})" if session_id else ""
        super().__init__(message or f"Session CAS commit rejected [{reason}]{detail_suffix}")


class StoredMessage(BaseModel):
    """Persisted chat transcript row supporting burst cursor batching and multimodal attachments."""

    row_id: int
    msg_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:10]}")
    session_id: str
    role: MessageRole
    content: str
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)
    tool_call_id: str | None = None
    created_at_ts: float = Field(default_factory=time.time)


class TurnBatchPayload(BaseModel):
    """Aggregated unanswered user burst utterances after the latest assistant or human reply."""

    formatted_text: str
    raw_texts: list[str] = Field(default_factory=list)
    attachments: list[dict[str, Any]] = Field(default_factory=list)
    source_message_ids: list[str] = Field(default_factory=list)


class SessionEventRecord(BaseModel):
    """Immutable state-transition audit record in `dialogue_session_events`."""

    event_id: int
    session_id: str
    state_version: int
    turn_epoch: int
    event_type: str
    commands_payload: list[dict[str, Any]] = Field(default_factory=list)
    envelope_snapshot: SessionEnvelope
    created_at_ts: float = Field(default_factory=time.time)


class PreferenceWalEntry(BaseModel):
    """Single append-only delta entry inside `preference_delta_wal`."""

    seq: int
    user_id: str
    op: PreferenceDeltaOp = "UPSERT"
    preference: UserLongTermPreference
    created_at_ts: float = Field(default_factory=time.time)


class PreferenceCompactionState(BaseModel):
    """Diagnostic & worker view combining compacted materialized snapshot and pending WAL deltas."""

    user_id: str
    watermark_seq: int = 0
    compaction_version: int = 0
    compacted_preferences: list[UserLongTermPreference] = Field(default_factory=list)
    uncompacted_deltas: list[PreferenceWalEntry] = Field(default_factory=list)
    max_wal_seq: int = 0


def build_turn_batch_payload(user_messages: list[StoredMessage]) -> TurnBatchPayload:
    """Format unanswered burst user messages with relative `+Xs` offsets and merged attachments."""
    if not user_messages:
        return TurnBatchPayload(
            formatted_text="",
            raw_texts=[],
            attachments=[],
            source_message_ids=[],
        )

    base_ts = user_messages[0].created_at_ts
    formatted_lines: list[str] = []
    raw_texts: list[str] = []
    merged_attachments: list[dict[str, Any]] = []
    source_ids: list[str] = []

    for idx, msg in enumerate(user_messages, start=1):
        delta_sec = max(0.0, msg.created_at_ts - base_ts)
        formatted_lines.append(f"[分句#{idx} +{delta_sec:.1f}s] {msg.content}")
        raw_texts.append(msg.content)
        if msg.attachments:
            merged_attachments.extend(msg.attachments)
        source_ids.append(msg.msg_id)

    return TurnBatchPayload(
        formatted_text="\n".join(formatted_lines),
        raw_texts=raw_texts,
        attachments=merged_attachments,
        source_message_ids=source_ids,
    )


def fold_preference_deltas(
    base_preferences: list[UserLongTermPreference],
    deltas: list[PreferenceWalEntry],
) -> list[UserLongTermPreference]:
    """Fold ordered WAL deltas onto materialized compacted preferences (LSM read-your-writes merge).

    Preferences are keyed semantically by `category` so newer user updates in the same
    category cleanly supersede older entries while incrementing the logical preference version.
    """
    by_category: dict[str, UserLongTermPreference] = {
        pref.category: pref.model_copy(deep=True) for pref in base_preferences
    }

    for entry in sorted(deltas, key=lambda item: item.seq):
        cat = entry.preference.category
        if entry.op == "DELETE":
            by_category.pop(cat, None)
            continue

        incoming = entry.preference.model_copy(deep=True)
        existing = by_category.get(cat)
        if existing is not None and incoming.version <= existing.version:
            incoming.version = existing.version + 1
        by_category[cat] = incoming

    return list(by_category.values())


class AbstractSessionStore(ABC):
    """Unified async CAS session, message, authority ledger, and LSM preference store."""

    async def __aenter__(self) -> Self:
        await self.initialize()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        await self.close()

    @abstractmethod
    async def initialize(self) -> None:
        """Initialize connections, schemas, scripts, or indexes."""

    @abstractmethod
    async def close(self) -> None:
        """Release underlying connections cleanly."""

    # ------------------------------------------------------------------
    # L1 Session Envelope & 3-Fence Atomic CAS
    # ------------------------------------------------------------------

    @abstractmethod
    async def get_envelope(self, session_id: str) -> SessionEnvelope | None:
        """Return the latest committed `SessionEnvelope`, or `None` if absent/expired."""

    @abstractmethod
    async def get_or_create_envelope(
        self,
        session_id: str,
        authenticated_user_id: str,
        tenant_id: str = "default",
        channel: str = "app_im",
    ) -> SessionEnvelope:
        """Return a live envelope or create version 1 for a previously unused ID.

        An evicted session with retained events raises StaleSessionCommitError
        (ERR_SESSION_EXPIRED). Use a fresh ID for a new conversation or a fork.
        """

    @abstractmethod
    async def bump_turn_epoch(self, session_id: str) -> int:
        """Atomically increment `active_turn_epoch` in the hot store and return the new epoch."""

    @abstractmethod
    async def set_ownership_atomic(
        self,
        session_id: str,
        ownership: SessionOwnership,
    ) -> SessionEnvelope:
        """Atomically transition seat ownership (e.g. `HUMAN_ACTIVE`) in the hot store."""

    @abstractmethod
    async def commit_envelope_cas(
        self,
        expected_version: int,
        writer_epoch: int,
        envelope: SessionEnvelope,
        event_type: str = "STATE_TRANSITION",
        commands_audit: list[dict[str, Any]] | None = None,
    ) -> None:
        """Atomically commit `envelope` enforcing all 3 CAS fences and appending an event row.

        Fences checked in strict priority order:
        0. Session existence: raises `StaleSessionCommitError("ERR_SESSION_EXPIRED")` if missing.
        1. Seat ownership: if stored ownership == `HUMAN_ACTIVE` and `event_type != "HUMAN_WRAP_UP"`,
           raises `StaleSessionCommitError("ERR_OWNED_BY_HUMAN")`.
        2. Turn epoch: if `writer_epoch < current.active_turn_epoch`,
           raises `StaleSessionCommitError("ERR_SUPERSEDED_EPOCH")`.
        3. State version: if `current.state_version != expected_version`,
           raises `StaleSessionCommitError("ERR_VERSION_CONFLICT")`.
        """

    @abstractmethod
    async def list_session_events(self, session_id: str) -> list[SessionEventRecord]:
        """List all immutable `SessionEventRecord`s for `session_id` ordered by `state_version`."""

    @abstractmethod
    async def get_session_event(
        self,
        session_id: str,
        state_version: int,
    ) -> SessionEventRecord | None:
        """Fetch a single `SessionEventRecord` at `(session_id, state_version)`."""

    @abstractmethod
    async def create_forked_envelope(
        self,
        envelope: SessionEnvelope,
        source_session_id: str,
        source_version: int,
    ) -> SessionEnvelope:
        """Persist a fork and its audit event under an unused session ID.

        A live target raises ValueError. An evicted target with retained events
        raises StaleSessionCommitError (ERR_SESSION_EXPIRED).
        """

    # ------------------------------------------------------------------
    # Transcript & Burst-Safe Unanswered Turn Claiming
    # ------------------------------------------------------------------

    @abstractmethod
    async def append_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        msg_id: str | None = None,
        created_at_ts: float | None = None,
    ) -> StoredMessage:
        """Append a chat message to the durable session transcript (idempotent by `msg_id`)."""

    @abstractmethod
    async def list_messages(self, session_id: str) -> list[StoredMessage]:
        """List all persisted messages for `session_id` ordered by `row_id ASC`."""

    @abstractmethod
    async def claim_unanswered_turn_batch(self, session_id: str) -> TurnBatchPayload:
        """Extract all `user` messages after the last `assistant` or `human_agent` cursor."""

    # ------------------------------------------------------------------
    # Receipt Ledger, Authority Objects, Handoff & Artifacts
    # ------------------------------------------------------------------

    @abstractmethod
    async def save_receipt(self, receipt: ToolReceipt) -> None:
        """Persist or upsert an authoritative `ToolReceipt`."""

    @abstractmethod
    async def list_receipts(self, session_id: str) -> list[ToolReceipt]:
        """Return all `ToolReceipt` records for `session_id` in chronological order."""

    @abstractmethod
    async def save_pinned_commitment(self, commitment: PinnedCommitment) -> None:
        """Persist or upsert a top-pinned customer service commitment."""

    @abstractmethod
    async def list_pinned_commitments(self, session_id: str) -> list[PinnedCommitment]:
        """Return all `PinnedCommitment` records for `session_id`."""

    @abstractmethod
    async def update_commitment_fulfillment(
        self,
        session_id: str,
        commitment_id: str,
        fulfilled: bool,
        ref: str | None = None,
    ) -> PinnedCommitment | None:
        """Mark a pinned commitment fulfilled/unfulfilled with an optional receipt reference."""

    @abstractmethod
    async def save_service_issue(self, issue: ServiceIssue) -> None:
        """Persist or upsert a cross-session `ServiceIssue`."""

    @abstractmethod
    async def get_service_issue(self, issue_id: str) -> ServiceIssue | None:
        """Fetch a `ServiceIssue` by `issue_id`."""

    @abstractmethod
    async def list_open_issues_for_user(self, customer_uid: str) -> list[ServiceIssue]:
        """List unresolved/unclosed `ServiceIssue` records for `customer_uid`."""

    @abstractmethod
    async def save_business_event(self, event: BusinessEvent) -> None:
        """Persist an authoritative external `BusinessEvent`."""

    @abstractmethod
    async def list_business_events(
        self,
        session_id: str | None = None,
        issue_id: str | None = None,
    ) -> list[BusinessEvent]:
        """List `BusinessEvent` records filtered optionally by `session_id` and/or `issue_id`."""

    @abstractmethod
    async def save_whisper_card(self, card: WhisperCard) -> None:
        """Persist a zero-repetition human handoff `WhisperCard`."""

    @abstractmethod
    async def get_latest_whisper_card(self, session_id: str) -> WhisperCard | None:
        """Fetch the most recent `WhisperCard` for `session_id`."""

    @abstractmethod
    async def save_dpo_sample(self, sample: DPOFlywheelSample) -> None:
        """Persist an alignment `DPOFlywheelSample` mined from human takeover."""

    @abstractmethod
    async def list_dpo_samples(
        self,
        session_id: str | None = None,
    ) -> list[DPOFlywheelSample]:
        """List persisted `DPOFlywheelSample` records."""

    @abstractmethod
    async def save_artifact(self, uri: str, raw_json: str) -> None:
        """Store raw oversized tool output JSON at `uri` for lazy inspection."""

    @abstractmethod
    async def get_artifact(self, uri: str) -> str | None:
        """Retrieve raw JSON payload stored at `uri`, or `None` if missing."""

    @abstractmethod
    async def save_summary_overlay(self, overlay: SummaryOverlay) -> None:
        """Persist a non-destructive rolling compaction `SummaryOverlay`."""

    @abstractmethod
    async def get_latest_summary_overlay(self, session_id: str) -> SummaryOverlay | None:
        """Return the highest-turn `SummaryOverlay` for `session_id`."""

    # ------------------------------------------------------------------
    # LSM-Tree Read-Your-Writes User Preference Store
    # ------------------------------------------------------------------

    @abstractmethod
    async def append_preference_wal_delta(
        self,
        preference: UserLongTermPreference,
        op: PreferenceDeltaOp = "UPSERT",
    ) -> int:
        """Append a preference mutation to `preference_delta_wal` and return its `seq`."""

    @abstractmethod
    async def get_preference_compaction_state(
        self,
        user_id: str,
    ) -> PreferenceCompactionState:
        """Inspect compacted `watermark_seq`, `compaction_version`, and pending WAL deltas."""

    @abstractmethod
    async def compact_preference_deltas_cas(
        self,
        user_id: str,
        expected_version: int | None = None,
        new_watermark_seq: int | None = None,
        compacted_preferences: list[UserLongTermPreference] | None = None,
    ) -> bool:
        """CAS-commit compacted preferences advancing `watermark_seq` without losing newer WAL edits."""

    @abstractmethod
    async def read_merged_user_preferences(
        self,
        user_id: str,
    ) -> list[UserLongTermPreference]:
        """Merge materialized compacted table + uncompacted WAL (`seq > watermark_seq`) in 0ms."""
