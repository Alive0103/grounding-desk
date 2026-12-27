"""Pragmatic observation contracts: Grounding Ladder, Speech Acts & Conversation Repair.

Grounded in:
- Searle (1975): Indirect Speech Acts
- Clark & Brennan (1991): Grounding in Communication
- Schegloff, Jefferson & Sacks (1977): Organization of Repair in Conversation
- Sarkar et al. (ACL 2025): Common Ground Misalignment in Goal-Oriented Dialog
"""

from __future__ import annotations

from enum import Enum
from pydantic import BaseModel, Field


class GroundingStage(str, Enum):
    """Five-tier evidence ladder separating comprehension from business completion."""

    RECEIVED = "RECEIVED"        # Inbound utterance persisted & acknowledged
    UNDERSTOOD = "UNDERSTOOD"    # Candidate intent/slots interpreted with evidence
    ACCEPTED = "ACCEPTED"        # Customer explicitly chose option or confirmed 2PC preview
    EXECUTED = "EXECUTED"        # Authoritative external receipt (TOOL_VERIFIED) committed
    RESOLVED = "RESOLVED"        # Actual business outcome verified against customer goal


class RepairType(str, Enum):
    """Taxonomy of conversational repair and common-ground misalignment."""

    NONE = "NONE"
    SELF_CORRECTION = "SELF_CORRECTION"
    # Explicit correction of system's prior candidate understanding ("不是未发货，已经收到了要退货")
    OTHER_INITIATED_CORRECTION = "OTHER_INITIATED_CORRECTION"
    # Polite new fact invalidating prior assumption without explicit complaint words ("可是已经第五个工作日了")
    IMPLICIT_PRAGMATIC_MISALIGNMENT = "IMPLICIT_PRAGMATIC_MISALIGNMENT"
    # Remedy already attempted and failed ("已经重启过了，还是不行")
    REMEDY_EXHAUSTED_PIVOT = "REMEDY_EXHAUSTED_PIVOT"
    # Repeated inquiry signaling unfulfilled prior commitment ("你们昨天也是这么说的")
    UNFULFILLED_COMMITMENT_CHALLENGE = "UNFULFILLED_COMMITMENT_CHALLENGE"


class SpeechActObservation(BaseModel):
    """Four simultaneous pragmatic dimensions of a single customer utterance."""

    propositional_content: str = Field(description="Literal entities, events, or facts mentioned")
    presupposition_markers: list[str] = Field(
        default_factory=list,
        description="Discourse cues such as '还', '又', '已经', '先', '上次', '不是'",
    )
    illocutionary_goal: str = Field(
        description="What action the speaker wants the system to perform right now"
    )
    relational_stance: str = Field(
        default="NEUTRAL",
        description="Politeness hedge, urgency pressure, lexical alignment, or frustration",
    )


class UtterancePragmaticAnalysis(BaseModel):
    """Structured pragmatic trace attached to every processed turn."""

    grounding_stage_before: GroundingStage = GroundingStage.RECEIVED
    grounding_stage_after: GroundingStage = GroundingStage.UNDERSTOOD
    repair_type: RepairType = RepairType.NONE
    repaired_target: str | None = None
    speech_act: SpeechActObservation | None = None
    lexical_alignment_compactness: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description="Measures telegraphic keyword adaptation by the user across turns",
    )
