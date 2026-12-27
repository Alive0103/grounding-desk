"""Three First-Class Business Responsibility Objects.

Separates problem identity, handling commitments, and authoritative business events
from ephemeral chat session IDs across multi-party platforms (Consumer, Merchant,
Courier, Platform Agent, Specialist).
"""

from __future__ import annotations

import time
import uuid
from typing import Any, Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts.pragmatics import GroundingStage

PartyRole = Literal[
    "CONSUMER",
    "MERCHANT",
    "COURIER",
    "PLATFORM_AI",
    "HUMAN_AGENT",
    "SPECIALIST_ARBITER",
]

PromiseType = Literal[
    "COMPENSATION_COUPON",
    "FEE_WAIVER",
    "SLA_CALLBACK",
    "PRICE_DIFF",
    "PRIORITY_EXCHANGE",
    "AUDIT_FEEDBACK",
]

SourceSystem = Literal[
    "ORDER_CORE",
    "AFTER_SALES",
    "PAYMENT_GATEWAY",
    "LOGISTICS_HUB",
    "INVENTORY_LOCK",
    "COUPON_CENTER",
    "CRM_HUMAN_DESK",
]


class ServiceIssue(BaseModel):
    """First-class problem record spanning multiple sessions, channels, and handlers."""

    issue_id: str = Field(default_factory=lambda: f"ISS-{uuid.uuid4().hex[:8].upper()}")
    customer_uid: str
    title: str
    primary_order_id: str | None = None
    affected_sku_ids: list[str] = Field(default_factory=list)
    involved_parties: list[PartyRole] = Field(default_factory=lambda: ["CONSUMER", "PLATFORM_AI"])
    current_owner: PartyRole = "PLATFORM_AI"
    awaiting_party: PartyRole | None = None
    grounding_stage: GroundingStage = GroundingStage.RECEIVED
    status: Literal[
        "OPEN",
        "AWAITING_CUSTOMER_INFO",
        "AWAITING_CONFIRMATION",
        "AWAITING_HUMAN_SPECIALIST",
        "EXECUTED_PENDING_SETTLEMENT",
        "RESOLVED",
        "CLOSED",
    ] = "OPEN"
    linked_session_ids: list[str] = Field(default_factory=list)
    evidence_uris: list[str] = Field(default_factory=list)
    unresolved_disagreements: list[str] = Field(default_factory=list)
    created_at_ts: float = Field(default_factory=time.time)
    updated_at_ts: float = Field(default_factory=time.time)


class HandlingCommitment(BaseModel):
    """Explicit service promise tracked independently of chat summarization.

    Distinguishes 'promised audit feedback by 18:00' from 'promised refund approval'.
    """

    commitment_id: str = Field(default_factory=lambda: f"CMP-{uuid.uuid4().hex[:6].upper()}")
    issue_id: str | None = None
    session_id: str
    created_at_turn: int
    promise_type: PromiseType
    exact_terms: str
    promisor: PartyRole = "PLATFORM_AI"
    bound_order_id: str | None = None
    amount_cny: float | None = None
    deadline_ts: float | None = None
    fulfilled: bool = False
    fulfillment_receipt_id: str | None = None
    created_at_ts: float = Field(default_factory=time.time)

    def is_overdue(self, now_ts: float | None = None) -> bool:
        if self.fulfilled or self.deadline_ts is None:
            return False
        return (now_ts or time.time()) > self.deadline_ts


class BusinessEvent(BaseModel):
    """Authoritative mutation or receipt emitted by external business systems.

    A conversational response may explain progress, but cannot declare an external
    state transition completed without a corresponding BusinessEvent.
    """

    event_id: str = Field(default_factory=lambda: f"BEV-{uuid.uuid4().hex[:8].upper()}")
    issue_id: str | None = None
    session_id: str
    order_id: str | None = None
    source_system: SourceSystem
    event_type: str
    actor: PartyRole
    authority_basis: str = Field(description="Policy rule ID or specialist approval code")
    receipt_no: str
    payload: dict[str, Any] = Field(default_factory=dict)
    occurred_at_ts: float = Field(default_factory=time.time)
