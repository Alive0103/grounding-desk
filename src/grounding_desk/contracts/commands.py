"""Neuro-Symbolic Dialogue Understanding (DU) Command AST, Incremental SlotPatch & ACLs.

Prevents Mass Assignment vulnerabilities via SlotAcl separation (`USER_COLLECTIBLE`
vs `ENGINE_ONLY`) and separates dialogue-draft cancellation (`ABANDON_DRAFT`) from
business order cancellation (`StartFlow('cancel_order')`).
"""

from __future__ import annotations

from enum import Enum
from typing import Any, Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts.pragmatics import RepairType, UtterancePragmaticAnalysis


class SlotAcl(str, Enum):
    """Slot writability access control domain."""

    USER_COLLECTIBLE = "USER_COLLECTIBLE"  # Exposed to DU compiler & structured UI cards
    ENGINE_ONLY = "ENGINE_ONLY"            # Physically hidden from LLM; set only by tools/rules


class SlotSource(str, Enum):
    """Provenance of a slot value for downstream trust & confirmation policies."""

    USER_EXPLICIT = "USER_EXPLICIT"
    BUTTON_PAYLOAD = "BUTTON_PAYLOAD"
    MODEL_EXTRACTED = "MODEL_EXTRACTED"
    TOOL_VERIFIED = "TOOL_VERIFIED"
    HISTORICAL_PREFILL = "HISTORICAL_PREFILL"  # Must default confirmed=False!


class PatchOp(str, Enum):
    """Algebraic slot mutation operators."""

    SET = "SET"          # Initial population of an empty slot
    CORRECT = "CORRECT"  # Overwrite existing value + cascade-invalidate derived state
    CLEAR = "CLEAR"      # Release positive constraint ("时间段不限了")
    EXCLUDE = "EXCLUDE"  # Add to negative exclusion set ("别派极兔和邮政")
    CONFIRM = "CONFIRM"  # Explicitly affirm an unconfirmed candidate value
    MARK_FAILED_REMEDY = "MARK_FAILED_REMEDY"  # Record tried-and-failed step ("重启过了没用")


class DialogueAction(str, Enum):
    """Discrete stack control actions emitted by the DU semantic compiler."""

    START_FLOW = "START_FLOW"
    CONTINUE_FLOW = "CONTINUE_FLOW"
    FOCUS_FRAME = "FOCUS_FRAME"          # Out-of-order Bubble-Up of a suspended frame!
    ABANDON_DRAFT = "ABANDON_DRAFT"      # Cancel active draft frame ONLY (zero DB side effect)
    TRIGGER_PATTERN = "TRIGGER_PATTERN"  # Empathy, policy Q&A, chitchat, honest empty notice
    ESCALATE_HUMAN = "ESCALATE_HUMAN"
    INSPECT_ARTIFACT = "INSPECT_ARTIFACT"
    CONFIRM_ACTION = "CONFIRM_ACTION"    # Affirm active PendingConfirmation gate
    REJECT_CONFIRM = "REJECT_CONFIRM"    # Decline active PendingConfirmation gate


class SlotPatch(BaseModel):
    """Incremental, auditable slot mutation unit."""

    target_frame_id: str | None = Field(
        default=None,
        description="Explicit frame_id (enables Bubble-Up); None targets active/newly-started frame",
    )
    target_flow_id: str | None = Field(
        default=None,
        description="Optional flow_id anchor when paired with START_FLOW in the same turn",
    )
    slot_key: str
    op: PatchOp
    value: Any = None
    source: SlotSource = SlotSource.MODEL_EXTRACTED
    confidence: float = Field(default=0.95, ge=0.0, le=1.0)
    evidence_span: str | None = None


class DialogueCommand(BaseModel):
    """Single discrete instruction inside the compiled command sequence."""

    action: DialogueAction
    flow_id: str | None = None
    target_frame_id: str | None = None
    pattern_id: str | None = None
    pattern_topic: str | None = None
    escalation_code: str | None = None
    # Preserves cross-clause conditional guards ("要是已经发货了就算了别折腾拦截了")
    condition_guard: str | None = None
    artifact_uri: str | None = None
    json_path: str | None = None


class ARQCheckpoint(BaseModel):
    """Attentive Reasoning Query (Parlant-style) pre-decision structured compliance check."""

    active_guidelines_matched: list[str] = Field(default_factory=list)
    has_implicit_repair: bool = False
    repair_type: RepairType = RepairType.NONE
    is_dialogue_draft_cancel_only: bool = Field(
        default=False,
        description="True when '算了/取消吧' aborts current chat draft rather than a real paid order",
    )
    attempted_acl_violation_fields: list[str] = Field(
        default_factory=list,
        description="Populated if prompt injection attempts to write ENGINE_ONLY slots",
    )
    requires_sot_revalidation: bool = False
    user_sentiment: Literal["CALM", "IMPATIENT", "FRUSTRATED", "REDLINE_ANGRY"] = "CALM"


class DUCompilationResult(BaseModel):
    """Output envelope of the Neuro-Symbolic Dialogue Understanding compiler."""

    arq: ARQCheckpoint = Field(default_factory=ARQCheckpoint)
    commands: list[DialogueCommand] = Field(default_factory=list)
    patches: list[SlotPatch] = Field(default_factory=list)
    pragmatics: UtterancePragmaticAnalysis | None = None
    compiler_backend: str = "hybrid"
    latency_ms: float = 0.0
    raw_model_output: str | None = None
