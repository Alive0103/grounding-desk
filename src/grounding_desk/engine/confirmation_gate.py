"""Two-Phase Transactional Confirmation Gate (2PC) for High-Risk Write Actions.

Locks a SHA-256 parameter fingerprint (`snapshot_hash`), version-bound idempotency key,
and strict 180-second TTL onto the active `DialogueFrame` before any irreversible write
tool may execute.
"""

from __future__ import annotations

import time
from typing import Any, Literal
from pydantic import BaseModel

from grounding_desk.contracts import (
    DialogueFrame,
    FrameStatus,
    PendingConfirmation,
    SessionEnvelope,
)


class ConfirmationVerificationResult(BaseModel):
    """Outcome of verifying and consuming an active PendingConfirmation gate."""

    approved: bool
    reason: Literal[
        "APPROVED",
        "MISSING_CONFIRMATION",
        "WRONG_FRAME_STATUS",
        "EXPIRED_TTL",
        "HASH_MISMATCH",
    ]
    consumed_confirmation: PendingConfirmation | None = None
    idempotency_key: str | None = None


class TransactionalConfirmationGate:
    """Issues and atomically verifies/consumes SHA-256 locked 2PC confirmations."""

    def __init__(self, ttl_seconds: float = 180.0) -> None:
        self.ttl_seconds = ttl_seconds

    def issue_confirmation(
        self,
        env: SessionEnvelope,
        frame: DialogueFrame,
        action_name: str,
        payload_preview: dict[str, Any],
        summary_text: str,
        *,
        now_ts: float | None = None,
    ) -> PendingConfirmation:
        """Transition `frame` into `AWAITING_CONFIRM` with a locked parameter hash and TTL."""
        now = now_ts if now_ts is not None else time.time()
        snapshot_hash = PendingConfirmation.compute_hash(
            action_name,
            frame.positive_slot_values(),
        )
        idempotency_key = (
            f"{action_name}:{env.session_id}:{frame.frame_id}:v{env.state_version}"
        )
        confirmation = PendingConfirmation(
            action_name=action_name,
            payload_preview=dict(payload_preview),
            summary_text=summary_text,
            snapshot_hash=snapshot_hash,
            idempotency_key=idempotency_key,
            bound_state_version=env.state_version,
            expires_at_ts=now + self.ttl_seconds,
        )
        frame.pending_confirmation = confirmation
        frame.pending_question = None
        frame.status = FrameStatus.AWAITING_CONFIRM
        frame.step_id = "AWAITING_CONFIRM"
        return confirmation

    def verify_and_consume_confirmation(
        self,
        env: SessionEnvelope,
        frame: DialogueFrame,
        now_ts: float | None = None,
    ) -> ConfirmationVerificationResult:
        """Verify TTL + SHA-256 parameter fingerprint and atomically consume the gate."""
        _ = env  # Signature carries SessionEnvelope for transactional audit context
        pc = frame.pending_confirmation
        if pc is None:
            return ConfirmationVerificationResult(
                approved=False,
                reason="MISSING_CONFIRMATION",
            )

        if frame.status != FrameStatus.AWAITING_CONFIRM:
            frame.pending_confirmation = None
            return ConfirmationVerificationResult(
                approved=False,
                reason="WRONG_FRAME_STATUS",
            )

        if not pc.is_unexpired(now_ts):
            frame.pending_confirmation = None
            frame.status = FrameStatus.ACTIVE
            frame.step_id = "COLLECTING_SLOTS"
            return ConfirmationVerificationResult(
                approved=False,
                reason="EXPIRED_TTL",
            )

        live_hash = PendingConfirmation.compute_hash(
            pc.action_name,
            frame.positive_slot_values(),
        )
        if live_hash != pc.snapshot_hash:
            frame.pending_confirmation = None
            frame.status = FrameStatus.ACTIVE
            frame.step_id = "COLLECTING_SLOTS"
            return ConfirmationVerificationResult(
                approved=False,
                reason="HASH_MISMATCH",
            )

        # Single-use consumption prevents double-execution replay
        frame.pending_confirmation = None
        frame.status = FrameStatus.ACTIVE
        frame.step_id = "READY_TO_EXECUTE"
        return ConfirmationVerificationResult(
            approved=True,
            reason="APPROVED",
            consumed_confirmation=pc,
            idempotency_key=pc.idempotency_key,
        )

    def reject_confirmation(self, frame: DialogueFrame) -> None:
        """Decline an active PendingConfirmation and revert the frame to ACTIVE."""
        frame.pending_confirmation = None
        if frame.status == FrameStatus.AWAITING_CONFIRM:
            frame.status = FrameStatus.ACTIVE
        frame.step_id = "COLLECTING_SLOTS"
