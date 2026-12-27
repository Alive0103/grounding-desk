"""Public exports for Grounding-Desk Human-AI handoff, WhisperCard & DPO alignment flywheel."""

from grounding_desk.handoff.escalation_engine import (
    DECLARATIVE_ESCALATION_RULES,
    DeclarativeEscalationRule,
    EscalationEngine,
    EscalationEvaluation,
    HandoffTicket,
)

__all__ = [
    "DECLARATIVE_ESCALATION_RULES",
    "DeclarativeEscalationRule",
    "EscalationEngine",
    "EscalationEvaluation",
    "HandoffTicket",
]
