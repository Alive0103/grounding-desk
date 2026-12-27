"""Public exports for the Grounding-Desk deterministic DST & frame-stack engine."""

from grounding_desk.engine.clarification import (
    REJECT_ALL_ENTITY_ID,
    REJECT_ALL_LABEL,
    ClarificationDecision,
    ClarificationPolicy,
    ClarificationQuadrant,
)
from grounding_desk.engine.confirmation_gate import (
    ConfirmationVerificationResult,
    TransactionalConfirmationGate,
)
from grounding_desk.engine.flow_registry import (
    FlowRegistry,
    FlowSpec,
    SlotSpec,
    build_default_flow_registry,
)
from grounding_desk.engine.stack_reducer import (
    ConflictingPatchError,
    PatchApplicationResult,
    PopDecayResult,
    SlotAclViolationError,
    StackOverflowEscalation,
    StackReducer,
    TurnReductionResult,
)

__all__ = [
    "ClarificationDecision",
    "ClarificationPolicy",
    "ClarificationQuadrant",
    "ConflictingPatchError",
    "ConfirmationVerificationResult",
    "FlowRegistry",
    "FlowSpec",
    "PatchApplicationResult",
    "PopDecayResult",
    "REJECT_ALL_ENTITY_ID",
    "REJECT_ALL_LABEL",
    "SlotAclViolationError",
    "SlotSpec",
    "StackOverflowEscalation",
    "StackReducer",
    "TransactionalConfirmationGate",
    "TurnReductionResult",
    "build_default_flow_registry",
]
