"""Deterministic LIFO DialogueFrameStack Reducer & Algebraic SlotPatch Engine.

Enforces core DST invariants:
1. `env.active_frame` is strictly derived from `env.frame_stack`; concurrent instances
   of the same `flow_id` have distinct `frame_id`s and isolated `local_slots`.
2. `push_frame` suspends the prior active frame, immediately clears its `pending_question`,
   applies historical order inheritance (`HISTORICAL_PREFILL`, `confirmed=False`) when
   starting a high-risk write flow without an explicit `order_id`, and raises
   `StackOverflowEscalation` (`S02_STACK_OVERFLOW`) when `len(frame_stack) >= max_stack_depth`.
3. `focus_frame_bubble_up` non-destructively moves a `SUSPENDED` or `DORMANT` frame to the
   top of `frame_stack` as `ACTIVE` with zero data loss.
4. `pop_frame_with_decay` applies the 3-tier turn-distance x sentiment decay policy
   (`<=3`, `4..8`, `>8` turns).
5. `apply_patches` enforces `SlotAcl`, rejects conflicting ops on `(frame_id, slot_key)`
   in one turn, cascades `derived_validation` invalidation on `CORRECT`/`CLEAR`, preserves
   cumulative `excluded_values` on `EXCLUDE`, and breaks `AWAITING_CONFIRM` 2PC locks
   whenever `PendingConfirmation.compute_hash` changes.
6. `wake_from_idle_suspended` transitions `IDLE_SUSPENDED -> AI_ACTIVE` and forcefully
   expires all `pending_confirmation` and stale `pending_question` objects.
"""

from __future__ import annotations

from collections.abc import Sequence
import time
from typing import Any, Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    CandidateOption,
    ConstraintAwareSlotEntry,
    DUCompilationResult,
    DialogueAction,
    DialogueFrame,
    EscalationCode,
    FrameStatus,
    PatchOp,
    PendingConfirmation,
    PendingQuestion,
    SessionEnvelope,
    SessionOwnership,
    SlotPatch,
    SlotSource,
)
from grounding_desk.engine.confirmation_gate import (
    ConfirmationVerificationResult,
    TransactionalConfirmationGate,
)
from grounding_desk.engine.flow_registry import FlowRegistry


class StackOverflowEscalation(RuntimeError):
    """Raised when pushing a new frame would exceed `env.max_stack_depth`."""

    def __init__(
        self,
        attempted_flow_id: str,
        max_depth: int,
        escalation_code: EscalationCode = "S02_STACK_OVERFLOW",
    ) -> None:
        self.attempted_flow_id = attempted_flow_id
        self.max_depth = max_depth
        self.escalation_code: EscalationCode = escalation_code
        super().__init__(
            f"[{escalation_code}] Cannot push flow {attempted_flow_id!r}: "
            f"frame_stack reached max_stack_depth={max_depth}."
        )


class ConflictingPatchError(ValueError):
    """Raised in strict mode when two conflicting SlotPatches target the same (frame_id, slot_key)."""


class SlotAclViolationError(PermissionError):
    """Raised in strict mode when a non-TOOL_VERIFIED patch targets an ENGINE_ONLY slot."""


class PopDecayResult(BaseModel):
    """Summary of popping the top frame and applying digression decay to underlying frames."""

    popped_frame: DialogueFrame | None = None
    resumed_frame: DialogueFrame | None = None
    demoted_frames: list[DialogueFrame] = Field(default_factory=list)
    resume_action: Literal[
        "EMPTY_STACK",
        "AUTO_RESUMED",
        "SOFT_PROBE",
        "RESUME_PROBE",
        "DEMOTED_DORMANT",
    ] = "EMPTY_STACK"


class PatchApplicationResult(BaseModel):
    """Audit report of applying a turn's batch of SlotPatches."""

    applied_patches: list[SlotPatch] = Field(default_factory=list)
    rejected_conflicts: list[SlotPatch] = Field(default_factory=list)
    rejected_acl: list[SlotPatch] = Field(default_factory=list)
    unmatched_patches: list[SlotPatch] = Field(default_factory=list)
    confirmation_invalidated_frame_ids: list[str] = Field(default_factory=list)


class TurnReductionResult(BaseModel):
    """Aggregate result of reducing a full `DUCompilationResult` against `SessionEnvelope`."""

    started_frames: list[DialogueFrame] = Field(default_factory=list)
    focused_frame: DialogueFrame | None = None
    pop_results: list[PopDecayResult] = Field(default_factory=list)
    patch_result: PatchApplicationResult = Field(default_factory=PatchApplicationResult)
    confirmation_result: ConfirmationVerificationResult | None = None
    escalation_code: EscalationCode | None = None


def _normalize_compare_val(value: Any) -> str:
    if value is None:
        return ""
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, float) and value.is_integer():
        return str(int(value))
    return str(value).strip()


class StackReducer:
    """Pure deterministic state machine reducer over `SessionEnvelope.frame_stack`."""

    def __init__(
        self,
        confirmation_gate: TransactionalConfirmationGate | None = None,
    ) -> None:
        self.confirmation_gate = confirmation_gate or TransactionalConfirmationGate()

    def wake_from_idle_suspended(self, env: SessionEnvelope) -> bool:
        """Transition `IDLE_SUSPENDED -> AI_ACTIVE` and purge stale 2PC/question locks."""
        if env.ownership != SessionOwnership.IDLE_SUSPENDED:
            return False

        env.ownership = SessionOwnership.AI_ACTIVE
        env.state_version += 1
        env.last_updated_ts = time.time()

        for frame in (*env.frame_stack, *env.dormant_frames):
            frame.pending_confirmation = None
            frame.pending_question = None
            if frame.status == FrameStatus.AWAITING_CONFIRM:
                frame.status = FrameStatus.ACTIVE
                frame.step_id = "COLLECTING_SLOTS"
        return True

    def push_frame(
        self,
        env: SessionEnvelope,
        flow_id: str,
        registry: FlowRegistry | None = None,
        *,
        condition_guard: str | None = None,
        has_explicit_order_id: bool = False,
    ) -> DialogueFrame:
        """Push a new `ACTIVE` frame onto `env.frame_stack`.

        Suspends any prior active frame, immediately clears its `pending_question`,
        enforces `max_stack_depth`, and applies the Historical Order Inheritance Safety
        Rule (`source=HISTORICAL_PREFILL, confirmed=False`) when starting a high-risk
        write flow without an explicit `order_id`.
        """
        if len(env.frame_stack) >= env.max_stack_depth:
            raise StackOverflowEscalation(
                attempted_flow_id=flow_id,
                max_depth=env.max_stack_depth,
            )

        for prior in env.frame_stack:
            if prior.status in (FrameStatus.ACTIVE, FrameStatus.AWAITING_CONFIRM):
                prior.status = FrameStatus.SUSPENDED
                prior.pending_question = None
                prior.pending_confirmation = None

        env.state_version += 1
        new_frame = DialogueFrame(
            flow_id=flow_id,
            step_id="COLLECTING_SLOTS",
            status=FrameStatus.ACTIVE,
            condition_guard=condition_guard,
            created_at_turn=env.turn_index,
            last_active_turn=env.turn_index,
        )

        # Historical order inheritance safety rule
        flow_spec = registry.get(flow_id) if registry is not None else None
        if (
            flow_spec is not None
            and flow_spec.is_high_risk_write
            and "order_id" in flow_spec.slots
            and not has_explicit_order_id
            and env.historical_completed_orders
        ):
            latest_order_id = env.historical_completed_orders[-1]
            new_frame.local_slots["order_id"] = ConstraintAwareSlotEntry(
                value=latest_order_id,
                source=SlotSource.HISTORICAL_PREFILL,
                confidence=0.75,
                confirmed=False,
                updated_at_version=env.state_version,
            )

        env.frame_stack.append(new_frame)
        env.last_updated_ts = time.time()
        return new_frame

    def focus_frame_bubble_up(
        self,
        env: SessionEnvelope,
        target_frame_id: str,
    ) -> DialogueFrame:
        """Non-destructively promote a `SUSPENDED` or `DORMANT` frame to top as `ACTIVE`."""
        current_active = env.active_frame
        if current_active is not None and current_active.frame_id == target_frame_id:
            current_active.last_active_turn = env.turn_index
            return current_active

        target: DialogueFrame | None = None
        for idx, frame in enumerate(env.frame_stack):
            if frame.frame_id == target_frame_id:
                target = env.frame_stack.pop(idx)
                break

        if target is None:
            for idx, frame in enumerate(env.dormant_frames):
                if frame.frame_id == target_frame_id:
                    if len(env.frame_stack) >= env.max_stack_depth:
                        raise StackOverflowEscalation(
                            attempted_flow_id=frame.flow_id,
                            max_depth=env.max_stack_depth,
                        )
                    target = env.dormant_frames.pop(idx)
                    break

        if target is None:
            raise KeyError(
                f"Frame {target_frame_id!r} not found in frame_stack or dormant_frames."
            )

        # Suspend previous active top frame(s) non-destructively (preserving all local_slots)
        for frame in env.frame_stack:
            if frame.status in (FrameStatus.ACTIVE, FrameStatus.AWAITING_CONFIRM):
                frame.status = FrameStatus.SUSPENDED
                frame.pending_question = None
                frame.pending_confirmation = None

        env.state_version += 1
        target.status = FrameStatus.ACTIVE
        target.pending_question = None
        target.pending_confirmation = None
        target.last_active_turn = env.turn_index
        env.frame_stack.append(target)
        env.last_updated_ts = time.time()
        return target

    def pop_frame_with_decay(
        self,
        env: SessionEnvelope,
        status: FrameStatus = FrameStatus.COMPLETED,
    ) -> PopDecayResult:
        """Pop the finished top frame and apply turn-distance x sentiment decay to suspended frames."""
        if not env.frame_stack:
            return PopDecayResult(resume_action="EMPTY_STACK")

        popped = env.frame_stack.pop()
        popped.status = status
        popped.pending_question = None
        popped.pending_confirmation = None

        # Record completed order_id for future historical order inheritance
        if status == FrameStatus.COMPLETED:
            order_entry = popped.local_slots.get("order_id")
            if order_entry is not None and isinstance(order_entry.value, str) and order_entry.value:
                oid = order_entry.value.strip()
                if oid in env.historical_completed_orders:
                    env.historical_completed_orders.remove(oid)
                env.historical_completed_orders.append(oid)

        env.state_version += 1
        env.last_updated_ts = time.time()

        demoted: list[DialogueFrame] = []
        is_distressed = env.last_sentiment in ("FRUSTRATED", "REDLINE_ANGRY")

        while env.frame_stack:
            candidate = env.frame_stack[-1]
            delta_turns = max(0, env.turn_index - candidate.last_active_turn)

            if delta_turns <= 3:
                candidate.status = FrameStatus.ACTIVE
                candidate.last_active_turn = env.turn_index
                candidate.pending_confirmation = None
                if not is_distressed:
                    candidate.pending_question = None
                    return PopDecayResult(
                        popped_frame=popped,
                        resumed_frame=candidate,
                        demoted_frames=demoted,
                        resume_action="AUTO_RESUMED",
                    )
                # Frustrated/redline user within <=3 turns -> gentle soft-probe
                candidate.pending_question = PendingQuestion(
                    target_slot="__resume__",
                    prompt_type="RESUME_PROBE",
                    prompt_text=f"刚才暂停的业务（{candidate.flow_id}）还需要继续为您办理吗？",
                    options=[
                        CandidateOption(
                            option_key="1",
                            entity_id="RESUME",
                            display_label="1. 继续办理",
                        ),
                        CandidateOption(
                            option_key="NONE",
                            entity_id="__REJECT_ALL__",
                            display_label="暂不办理",
                        ),
                    ],
                    bound_state_version=env.state_version,
                )
                return PopDecayResult(
                    popped_frame=popped,
                    resumed_frame=candidate,
                    demoted_frames=demoted,
                    resume_action="SOFT_PROBE",
                )

            if 4 <= delta_turns <= 8:
                if not is_distressed:
                    candidate.status = FrameStatus.ACTIVE
                    candidate.pending_confirmation = None
                    candidate.pending_question = PendingQuestion(
                        target_slot="__resume__",
                        prompt_type="RESUME_PROBE",
                        prompt_text=(
                            f"您前面还有一项未完成的业务（{candidate.flow_id}），"
                            "请问是否继续处理？"
                        ),
                        options=[
                            CandidateOption(
                                option_key="1",
                                entity_id="RESUME",
                                display_label="1. 继续处理",
                            ),
                            CandidateOption(
                                option_key="NONE",
                                entity_id="__REJECT_ALL__",
                                display_label="暂不处理",
                            ),
                        ],
                        bound_state_version=env.state_version,
                    )
                    return PopDecayResult(
                        popped_frame=popped,
                        resumed_frame=candidate,
                        demoted_frames=demoted,
                        resume_action="RESUME_PROBE",
                    )
                # Distressed user at 4..8 turns -> demote to dormant without nagging
                stale = env.frame_stack.pop()
                stale.status = FrameStatus.DORMANT
                stale.pending_question = None
                stale.pending_confirmation = None
                env.dormant_frames.append(stale)
                demoted.append(stale)
                continue

            # delta_turns > 8 -> silently demote to dormant_frames
            stale = env.frame_stack.pop()
            stale.status = FrameStatus.DORMANT
            stale.pending_question = None
            stale.pending_confirmation = None
            env.dormant_frames.append(stale)
            demoted.append(stale)

        return PopDecayResult(
            popped_frame=popped,
            resumed_frame=None,
            demoted_frames=demoted,
            resume_action="DEMOTED_DORMANT" if demoted else "EMPTY_STACK",
        )

    def _resolve_target_frame(
        self,
        env: SessionEnvelope,
        patch: SlotPatch,
    ) -> DialogueFrame | None:
        if patch.target_frame_id is not None:
            for frame in reversed(env.frame_stack):
                if frame.frame_id == patch.target_frame_id:
                    return frame
            return None
        if patch.target_flow_id is not None:
            for frame in reversed(env.frame_stack):
                if frame.flow_id == patch.target_flow_id:
                    return frame
        return env.active_frame

    def apply_patches(
        self,
        env: SessionEnvelope,
        patches: Sequence[SlotPatch],
        registry: FlowRegistry,
        *,
        strict: bool = True,
    ) -> PatchApplicationResult:
        """Apply incremental SlotPatches with ACL enforcement, conflict rejection & 2PC hash guard.

        Args:
            env: Current mutable `SessionEnvelope`.
            patches: Sequence of `SlotPatch` operations for this turn.
            registry: `FlowRegistry` defining `SlotAcl` boundaries.
            strict: If True (default), raises `ConflictingPatchError` on conflicting ops
                targeting the same `(frame_id, slot_key)` in one turn and raises
                `SlotAclViolationError` if a non-`TOOL_VERIFIED` patch targets an
                `ENGINE_ONLY` slot. If False, records rejected patches in the returned
                `PatchApplicationResult` without mutating those slots.
        """
        report = PatchApplicationResult()
        if not patches:
            return report

        # Step 1: Resolve frames and enforce SlotAcl (`ENGINE_ONLY` requires `TOOL_VERIFIED`)
        resolved_pairs: list[tuple[DialogueFrame, SlotPatch]] = []
        for patch in patches:
            frame = self._resolve_target_frame(env, patch)
            if frame is None:
                report.unmatched_patches.append(patch)
                continue

            if registry.is_engine_only_slot(patch.slot_key, frame.flow_id):
                if patch.source != SlotSource.TOOL_VERIFIED:
                    report.rejected_acl.append(patch)
                    if strict:
                        raise SlotAclViolationError(
                            f"ACL violation: slot {patch.slot_key!r} on flow {frame.flow_id!r} "
                            f"is ENGINE_ONLY and cannot be written by source={patch.source.value!r}."
                        )
                    continue

            resolved_pairs.append((frame, patch))

        # Step 2: Detect conflicting operations on the same (frame_id, slot_key) in one turn
        grouped: dict[tuple[str, str], list[tuple[DialogueFrame, SlotPatch]]] = {}
        for frame, patch in resolved_pairs:
            grouped.setdefault((frame.frame_id, patch.slot_key), []).append((frame, patch))

        accepted_pairs: list[tuple[DialogueFrame, SlotPatch]] = []
        for (frame_id, slot_key), group in grouped.items():
            if len(group) == 1:
                accepted_pairs.append(group[0])
                continue

            ops = {p.op for _, p in group}
            # A choice and distinct negative constraints can coexist in one utterance.
            if ops in ({PatchOp.SET, PatchOp.EXCLUDE}, {PatchOp.CORRECT, PatchOp.EXCLUDE}):
                choices = [p for _, p in group if p.op != PatchOp.EXCLUDE]
                excluded = [p for _, p in group if p.op == PatchOp.EXCLUDE]
                values = {str(p.value) for p in choices}
                if len(values) == 1 and not values.intersection(str(p.value) for p in excluded):
                    accepted_pairs.extend((frame, p) for p in [*excluded, choices[0]])
                    continue
            has_conflict = False
            if len(ops) > 1:
                has_conflict = True
            else:
                only_op = next(iter(ops))
                if only_op in (PatchOp.EXCLUDE, PatchOp.MARK_FAILED_REMEDY):
                    has_conflict = False
                else:
                    norm_vals = {_normalize_compare_val(p.value) for _, p in group}
                    if len(norm_vals) > 1:
                        has_conflict = True

            if has_conflict:
                for _, p in group:
                    report.rejected_conflicts.append(p)
                if strict:
                    ops_desc = ", ".join(f"{p.op.value}({p.value!r})" for _, p in group)
                    raise ConflictingPatchError(
                        f"Conflicting SlotPatches on ({frame_id}, {slot_key!r}) in one turn: {ops_desc}"
                    )
                continue

            if next(iter(ops)) in (PatchOp.EXCLUDE, PatchOp.MARK_FAILED_REMEDY):
                accepted_pairs.extend(group)
            else:
                # Identical idempotent duplicate
                accepted_pairs.append(group[0])

        if not accepted_pairs:
            return report

        # Step 3: Apply accepted patches & enforce cascade invalidation + 2PC snapshot_hash guard
        env.state_version += 1
        env.last_updated_ts = time.time()

        for frame, patch in accepted_pairs:
            flow_spec = registry.get(frame.flow_id)
            was_awaiting_confirm = (
                frame.status == FrameStatus.AWAITING_CONFIRM
                or frame.pending_confirmation is not None
            )

            entry = frame.local_slots.get(patch.slot_key)
            if entry is None:
                entry = ConstraintAwareSlotEntry(
                    source=patch.source,
                    confidence=patch.confidence,
                    updated_at_version=env.state_version,
                )

            if patch.op == PatchOp.SET:
                if patch.value == "__REJECT_ALL__":
                    # Rejecting disambiguation options clears unconfirmed prefill without setting sentinel
                    if entry.value is not None and not entry.confirmed:
                        entry.value = None
                else:
                    entry.value = patch.value
                    entry.source = patch.source
                    entry.confidence = patch.confidence
                    entry.evidence_span = patch.evidence_span
                    entry.confirmed = (
                        False
                        if patch.source == SlotSource.HISTORICAL_PREFILL
                        else (
                            patch.source
                            in (
                                SlotSource.USER_EXPLICIT,
                                SlotSource.BUTTON_PAYLOAD,
                                SlotSource.TOOL_VERIFIED,
                            )
                            or patch.confidence >= 0.85
                        )
                    )
                    norm_v = str(patch.value).strip()
                    if norm_v in entry.excluded_values:
                        entry.excluded_values.remove(norm_v)
                entry.updated_at_version = env.state_version

            elif patch.op == PatchOp.CORRECT:
                entry.value = patch.value
                entry.source = patch.source
                entry.confidence = patch.confidence
                entry.evidence_span = patch.evidence_span
                entry.confirmed = patch.source != SlotSource.HISTORICAL_PREFILL
                entry.updated_at_version = env.state_version
                # Cascade-invalidate derived validation and stale tool-computed ENGINE_ONLY values
                frame.derived_validation.clear()
                if flow_spec is not None:
                    for eng_slot in flow_spec.engine_only_slots():
                        frame.local_slots.pop(eng_slot, None)

            elif patch.op == PatchOp.CLEAR:
                entry.value = None
                entry.confirmed = False
                entry.updated_at_version = env.state_version
                frame.derived_validation.clear()
                if flow_spec is not None:
                    for eng_slot in flow_spec.engine_only_slots():
                        frame.local_slots.pop(eng_slot, None)

            elif patch.op == PatchOp.EXCLUDE:
                prior_val = entry.value
                if isinstance(patch.value, (list, tuple, set)):
                    for item in patch.value:
                        entry.add_exclusion(str(item))
                elif patch.value is not None:
                    entry.add_exclusion(str(patch.value))
                entry.updated_at_version = env.state_version
                if prior_val is not None and entry.value is None:
                    frame.derived_validation.clear()

            elif patch.op == PatchOp.CONFIRM:
                if entry.value is None and patch.value is not None:
                    entry.value = patch.value
                entry.confirmed = True
                entry.updated_at_version = env.state_version

            elif patch.op == PatchOp.MARK_FAILED_REMEDY:
                items = (
                    list(patch.value)
                    if isinstance(patch.value, (list, tuple, set))
                    else ([patch.value] if patch.value is not None else [])
                )
                for raw_item in items:
                    rem = str(raw_item).strip()
                    if rem and rem not in entry.failed_remedies:
                        entry.failed_remedies.append(rem)
                entry.updated_at_version = env.state_version

            frame.local_slots[patch.slot_key] = entry
            frame.last_active_turn = env.turn_index
            report.applied_patches.append(patch)

            # Clear satisfied pending_question if not __REJECT_ALL__
            if (
                frame.pending_question is not None
                and frame.pending_question.target_slot == patch.slot_key
                and patch.op in (PatchOp.SET, PatchOp.CORRECT, PatchOp.CONFIRM, PatchOp.CLEAR)
                and patch.value != "__REJECT_ALL__"
            ):
                frame.pending_question = None

            # Critical 2PC guard: recompute PendingConfirmation.compute_hash on any mutation op
            if (
                was_awaiting_confirm
                and frame.pending_confirmation is not None
                and patch.op in (PatchOp.SET, PatchOp.CORRECT, PatchOp.CLEAR, PatchOp.EXCLUDE)
            ):
                new_hash = PendingConfirmation.compute_hash(
                    frame.pending_confirmation.action_name,
                    frame.positive_slot_values(),
                )
                if new_hash != frame.pending_confirmation.snapshot_hash:
                    frame.pending_confirmation = None
                    frame.status = FrameStatus.ACTIVE
                    frame.step_id = "COLLECTING_SLOTS"
                    if frame.frame_id not in report.confirmation_invalidated_frame_ids:
                        report.confirmation_invalidated_frame_ids.append(frame.frame_id)

        return report

    def reduce_turn(
        self,
        env: SessionEnvelope,
        compilation: DUCompilationResult,
        registry: FlowRegistry,
        *,
        strict_patches: bool = False,
        now_ts: float | None = None,
    ) -> TurnReductionResult:
        """Execute compiled `DialogueCommand`s and `SlotPatch`es in deterministic order."""
        result = TurnReductionResult()
        if env.ownership == SessionOwnership.IDLE_SUSPENDED:
            self.wake_from_idle_suspended(env)

        env.last_sentiment = compilation.arq.user_sentiment

        # Pre-check which new flows carry an explicit order_id patch in this turn
        explicit_order_flows: set[str] = {
            p.target_flow_id
            for p in compilation.patches
            if p.slot_key == "order_id"
            and p.op in (PatchOp.SET, PatchOp.CORRECT)
            and p.value not in (None, "__REJECT_ALL__")
            and p.target_flow_id is not None
        }
        has_unscoped_order_id = any(
            p.slot_key == "order_id"
            and p.op in (PatchOp.SET, PatchOp.CORRECT)
            and p.value not in (None, "__REJECT_ALL__")
            and p.target_flow_id is None
            and p.target_frame_id is None
            for p in compilation.patches
        )

        for cmd in compilation.commands:
            if cmd.action == DialogueAction.ESCALATE_HUMAN:
                env.ownership = SessionOwnership.QUEUING_HUMAN
                result.escalation_code = (cmd.escalation_code or "U01_USER_EXPLICIT")  # type: ignore[assignment]
                return result

            if cmd.action == DialogueAction.START_FLOW and cmd.flow_id:
                if registry.get(cmd.flow_id) is None:
                    continue
                has_explicit = (cmd.flow_id in explicit_order_flows) or has_unscoped_order_id
                try:
                    started = self.push_frame(
                        env,
                        cmd.flow_id,
                        registry,
                        condition_guard=cmd.condition_guard,
                        has_explicit_order_id=has_explicit,
                    )
                    result.started_frames.append(started)
                except StackOverflowEscalation as exc:
                    env.ownership = SessionOwnership.QUEUING_HUMAN
                    result.escalation_code = exc.escalation_code
                    return result

            elif cmd.action == DialogueAction.FOCUS_FRAME and cmd.target_frame_id:
                try:
                    result.focused_frame = self.focus_frame_bubble_up(env, cmd.target_frame_id)
                except StackOverflowEscalation as exc:
                    env.ownership = SessionOwnership.QUEUING_HUMAN
                    result.escalation_code = exc.escalation_code
                    return result

            elif cmd.action == DialogueAction.ABANDON_DRAFT:
                if cmd.target_frame_id and (
                    env.active_frame is None or env.active_frame.frame_id != cmd.target_frame_id
                ):
                    self.focus_frame_bubble_up(env, cmd.target_frame_id)
                pop_res = self.pop_frame_with_decay(env, status=FrameStatus.CANCELLED)
                result.pop_results.append(pop_res)

            elif cmd.action == DialogueAction.REJECT_CONFIRM:
                af = env.active_frame
                if af is not None:
                    self.confirmation_gate.reject_confirmation(af)

        # Apply slot patches BEFORE checking CONFIRM_ACTION so any same-turn edit invalidates 2PC!
        if compilation.patches:
            result.patch_result = self.apply_patches(
                env,
                compilation.patches,
                registry,
                strict=strict_patches,
            )

        for cmd in compilation.commands:
            if cmd.action == DialogueAction.CONFIRM_ACTION:
                af = env.active_frame
                if af is not None:
                    result.confirmation_result = (
                        self.confirmation_gate.verify_and_consume_confirmation(
                            env,
                            af,
                            now_ts=now_ts,
                        )
                    )

        return result
