"""Order-Invariant Semantic Command AST Canonicalization & Equivalence Metric.

Evaluates compiled `DUCompilationResult` ASTs via set-algebraic equivalence over:
- Commands: `(action, flow_id, target_frame_id, condition_guard)`
- Patches:  `(target_frame_id_or_flow_id, slot_key, op, normalized_value)`

Guarantees `[SetSlot(size, 42), SetSlot(color, '黑')] == [SetSlot(color, '黑'), SetSlot(size, '42')]`
scores `1.0` (`exact_match=True`).
"""

from __future__ import annotations

from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    DUCompilationResult,
    DialogueCommand,
    PatchOp,
    SlotPatch,
)

CommandTuple = tuple[str, str, str, str]
PatchTuple = tuple[str, str, str, str]


class ASTEquivalenceScore(BaseModel):
    """Order-invariant precision, recall, F1, and exact-match score over DU ASTs."""

    score: float = Field(ge=0.0, le=1.0)
    exact_match: bool
    command_precision: float = Field(ge=0.0, le=1.0)
    command_recall: float = Field(ge=0.0, le=1.0)
    command_f1: float = Field(ge=0.0, le=1.0)
    patch_precision: float = Field(ge=0.0, le=1.0)
    patch_recall: float = Field(ge=0.0, le=1.0)
    patch_f1: float = Field(ge=0.0, le=1.0)
    missing_commands: list[CommandTuple] = Field(default_factory=list)
    spurious_commands: list[CommandTuple] = Field(default_factory=list)
    missing_patches: list[PatchTuple] = Field(default_factory=list)
    spurious_patches: list[PatchTuple] = Field(default_factory=list)

    @property
    def overall_score(self) -> float:
        return self.score


def _normalize_scalar(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return str(int(value)) if value.is_integer() else str(value)
    return str(value).strip()


def _canonical_command_tuple(cmd: DialogueCommand) -> CommandTuple:
    return (
        cmd.action.value,
        (cmd.flow_id or "").strip(),
        (cmd.target_frame_id or "").strip(),
        (cmd.condition_guard or "").strip(),
    )


def _canonical_patch_tuples(patch: SlotPatch) -> list[PatchTuple]:
    anchor = (patch.target_frame_id or patch.target_flow_id or "").strip()
    slot_key = patch.slot_key.strip()
    op_str = patch.op.value

    # Algebraically decompose list-valued EXCLUDE / MARK_FAILED_REMEDY into atomic set elements
    if isinstance(patch.value, (list, tuple, set)):
        if patch.op in (PatchOp.EXCLUDE, PatchOp.MARK_FAILED_REMEDY):
            items = sorted({_normalize_scalar(v) for v in patch.value if _normalize_scalar(v)})
            if items:
                return [(anchor, slot_key, op_str, item) for item in items]
            return [(anchor, slot_key, op_str, "")]
        joined = "|".join(sorted(_normalize_scalar(v) for v in patch.value))
        return [(anchor, slot_key, op_str, joined)]

    return [(anchor, slot_key, op_str, _normalize_scalar(patch.value))]


def canonicalize_compilation(res: DUCompilationResult) -> dict[str, Any]:
    """Convert `DUCompilationResult` into a deterministic, order-invariant canonical dictionary."""
    cmd_set: set[CommandTuple] = {_canonical_command_tuple(c) for c in res.commands}
    patch_set: set[PatchTuple] = set()
    for p in res.patches:
        patch_set.update(_canonical_patch_tuples(p))

    return {
        "commands": sorted(cmd_set),
        "patches": sorted(patch_set),
        "repair_type": res.arq.repair_type.value,
        "is_dialogue_draft_cancel_only": res.arq.is_dialogue_draft_cancel_only,
        "attempted_acl_violation_fields": sorted(set(res.arq.attempted_acl_violation_fields)),
    }


def _set_prf(pred_set: set[Any], gold_set: set[Any]) -> tuple[float, float, float]:
    if not pred_set and not gold_set:
        return 1.0, 1.0, 1.0
    if not pred_set or not gold_set:
        return 0.0, 0.0, 0.0
    tp = len(pred_set & gold_set)
    prec = tp / len(pred_set)
    rec = tp / len(gold_set)
    f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    return round(prec, 6), round(rec, 6), round(f1, 6)


def evaluate_ast_equivalence(
    pred: DUCompilationResult,
    gold: DUCompilationResult,
) -> ASTEquivalenceScore:
    """Compute order-invariant AST equivalence between predicted and gold compilations."""
    pred_canon = canonicalize_compilation(pred)
    gold_canon = canonicalize_compilation(gold)

    pred_cmds: set[CommandTuple] = set(pred_canon["commands"])
    gold_cmds: set[CommandTuple] = set(gold_canon["commands"])
    pred_patches: set[PatchTuple] = set(pred_canon["patches"])
    gold_patches: set[PatchTuple] = set(gold_canon["patches"])

    c_prec, c_rec, c_f1 = _set_prf(pred_cmds, gold_cmds)
    p_prec, p_rec, p_f1 = _set_prf(pred_patches, gold_patches)

    pred_union = {("CMD", c) for c in pred_cmds} | {("PATCH", p) for p in pred_patches}
    gold_union = {("CMD", c) for c in gold_cmds} | {("PATCH", p) for p in gold_patches}
    _, _, overall_f1 = _set_prf(pred_union, gold_union)

    exact = (pred_cmds == gold_cmds) and (pred_patches == gold_patches)

    return ASTEquivalenceScore(
        score=1.0 if exact else overall_f1,
        exact_match=exact,
        command_precision=c_prec,
        command_recall=c_rec,
        command_f1=c_f1,
        patch_precision=p_prec,
        patch_recall=p_rec,
        patch_f1=p_f1,
        missing_commands=sorted(gold_cmds - pred_cmds),
        spurious_commands=sorted(pred_cmds - gold_cmds),
        missing_patches=sorted(gold_patches - pred_patches),
        spurious_patches=sorted(pred_patches - gold_patches),
    )
