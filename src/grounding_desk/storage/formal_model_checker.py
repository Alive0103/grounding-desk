"""Exhaustive BFS Finite-State Model Checker for Grounding-Desk's Concurrency & WAL Protocol.

Mechanically explores 100% of reachable state interleavings across:
  - 2PC `snapshot_hash` quoting, mid-flow repricing (`TX09` / `TX13`), stale capability buttons,
    and weak affirmation (`"嗯"` / `"可以"`) vs. explicit `WRITE_APPROVALS`;
  - Customer `barge_in` turn epoch cancellation (`active_turn_epoch` Fence 2) against both
    unconfirmed quotes and pre-authorized WAL-persisted writes;
  - 4-cut-point OS process crashes (`CUT_1..CUT_4`), concurrent `ERR_VERSION_CONFLICT` CAS
    contention (Fence 3), `CUT_4` client retries, and `OperationReconciler` recovery;
  - Human specialist escalation (`AI_ACTIVE -> QUEUING_HUMAN -> HUMAN_ACTIVE`, Fence 1) and
    non-cancelable `critical_immediate=True` `AtomicHumanWrapUp`.

Verifies 5 formal invariants (`INV_1`..`INV_5`, four safety + one liveness) across every
reachable state, and supports injecting 5 protocol bug mutations to synthesize minimal
shortest-path counterexample traces.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum
import time
from typing import Literal
from pydantic import BaseModel, Field

OwnershipLiteral = Literal["AI_ACTIVE", "QUEUING_HUMAN", "HUMAN_ACTIVE"]
WALStatusLiteral = Literal[
    "NONE",
    "INTENT_LOGGED",
    "PROVIDER_COMMITTED",
    "SESSION_COMMITTED",
    "REPLY_DELIVERED",
]


class ProtocolInvariant(str, Enum):
    """Formal safety and liveness properties verified by the exhaustive BFS model checker."""

    INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT = "INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT"
    INV_2_AT_MOST_ONCE_EXTERNAL_EFFECT = "INV_2_AT_MOST_ONCE_EXTERNAL_EFFECT"
    INV_3_NO_ORPHAN_SESSION_COMMIT = "INV_3_NO_ORPHAN_SESSION_COMMIT"
    INV_4_STRICT_HUMAN_FENCE_SILENCE = "INV_4_STRICT_HUMAN_FENCE_SILENCE"
    INV_5_LIVENESS_EVENTUAL_CONVERGENCE = "INV_5_LIVENESS_EVENTUAL_CONVERGENCE"


class ProtocolBugMutation(str, Enum):
    """Injected protocol defects used to prove counterexample sensitivity."""

    WEAK_AFFIRMATION_AUTHORIZES_WRITE = "WEAK_AFFIRMATION_AUTHORIZES_WRITE"
    BARGE_IN_COMMITS_UNAPPROVED_QUOTE = "BARGE_IN_COMMITS_UNAPPROVED_QUOTE"
    MARK_SESSION_COMMITTED_ON_CAS_CONFLICT = "MARK_SESSION_COMMITTED_ON_CAS_CONFLICT"
    NON_IDEMPOTENT_PROVIDER_RETRY = "NON_IDEMPOTENT_PROVIDER_RETRY"
    STALE_SNAPSHOT_HASH_ACCEPTED = "STALE_SNAPSHOT_HASH_ACCEPTED"
    HUMAN_ACTIVE_AI_REPLY_LEAK = "HUMAN_ACTIVE_AI_REPLY_LEAK"


@dataclass(frozen=True)
class ProtocolModelState:
    """Hashable finite-state tuple representing volatile turn memory + durable WAL + provider + DB."""

    ownership: OwnershipLiteral = "AI_ACTIVE"
    state_version: int = 0
    turn_epoch: int = 0
    quote_rev: int = 0
    awaiting_confirm: bool = False
    explicitly_approved_revs: tuple[int, ...] = ()
    latest_valid_approved_rev: int = 0
    wal_status: WALStatusLiteral = "NONE"
    wal_quote_rev: int = 0
    provider_executions: tuple[int, ...] = ()
    session_folded_revs: tuple[int, ...] = ()
    crashes_used: int = 0
    process_crashed: bool = False
    human_cycle_used: bool = False
    human_wrapped_up: bool = False
    cas_conflict_used: bool = False
    ai_emitted_under_human_fence: bool = False


class CounterexampleStep(BaseModel):
    """One transition step in a minimal shortest-path BFS counterexample trace."""

    step_index: int
    action: str
    resulting_state_summary: str


class ModelCheckReport(BaseModel):
    """Exhaustive BFS state-space verification summary."""

    passed: bool
    bug_mutation: str | None = None
    violated_invariant: str | None = None
    violation_detail: str | None = None
    reachable_states_explored: int
    transitions_explored: int
    liveness_obligations_verified: int
    elapsed_ms: float
    invariants_checked: list[str] = Field(
        default_factory=lambda: [inv.value for inv in ProtocolInvariant]
    )
    counterexample_trace: list[CounterexampleStep] = Field(default_factory=list)


def _summarize_state(s: ProtocolModelState) -> str:
    return (
        f"own={s.ownership} v={s.state_version} ep={s.turn_epoch} "
        f"quote=q{s.quote_rev}(await={int(s.awaiting_confirm)}) "
        f"approved={list(s.explicitly_approved_revs)} "
        f"wal={s.wal_status}(q{s.wal_quote_rev}) "
        f"provider={list(s.provider_executions)} "
        f"folded={list(s.session_folded_revs)} "
        f"crashed={int(s.process_crashed)}"
    )


def _check_safety_invariants(
    s: ProtocolModelState,
) -> tuple[ProtocolInvariant, str] | None:
    # INV_4: Zero AI outward actions or writes while ownership is in HUMAN
    if s.ai_emitted_under_human_fence:
        return (
            ProtocolInvariant.INV_4_STRICT_HUMAN_FENCE_SILENCE,
            f"AI turn mutated state or emitted reply while ownership={s.ownership}",
        )

    # INV_2: At-most-once external provider side effect per transaction
    if len(s.provider_executions) > 1:
        return (
            ProtocolInvariant.INV_2_AT_MOST_ONCE_EXTERNAL_EFFECT,
            f"Duplicate external provider executions recorded: {list(s.provider_executions)}",
        )

    # INV_1: Every external provider execution must correspond to the latest explicitly approved quote
    for executed_rev in s.provider_executions:
        if executed_rev == 0 or executed_rev not in s.explicitly_approved_revs:
            return (
                ProtocolInvariant.INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT,
                f"Provider executed quote q{executed_rev} without explicit 2PC consent "
                f"(approved={list(s.explicitly_approved_revs)})",
            )
        if executed_rev != s.latest_valid_approved_rev:
            return (
                ProtocolInvariant.INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT,
                f"Provider executed stale/invalidated quote q{executed_rev} "
                f"(latest valid approved=q{s.latest_valid_approved_rev}, active quote=q{s.quote_rev})",
            )

    # INV_3: SESSION_COMMITTED / REPLY_DELIVERED requires provider receipt folded into session state
    if s.wal_status in ("SESSION_COMMITTED", "REPLY_DELIVERED"):
        if s.wal_quote_rev not in s.provider_executions or s.wal_quote_rev not in s.session_folded_revs:
            return (
                ProtocolInvariant.INV_3_NO_ORPHAN_SESSION_COMMIT,
                f"WAL marked {s.wal_status}(q{s.wal_quote_rev}) while "
                f"provider={list(s.provider_executions)}, session_folded={list(s.session_folded_revs)}",
            )

    return None


def _next_transitions(
    s: ProtocolModelState,
    *,
    max_quote_revisions: int,
    max_epoch_advances: int,
    max_crashes: int,
    mutation: ProtocolBugMutation | None,
    crash_free_recovery_only: bool = False,
) -> list[tuple[str, ProtocolModelState]]:
    out: list[tuple[str, ProtocolModelState]] = []

    # 1. Recovery / Restart after OS process crash (wipes volatile awaiting_confirm if unlogged)
    if s.process_crashed:
        restarted = ProtocolModelState(
            ownership=s.ownership,
            state_version=s.state_version,
            turn_epoch=s.turn_epoch,
            quote_rev=s.quote_rev,
            awaiting_confirm=s.awaiting_confirm and s.wal_status == "NONE",
            explicitly_approved_revs=s.explicitly_approved_revs,
            latest_valid_approved_rev=s.latest_valid_approved_rev,
            wal_status=s.wal_status,
            wal_quote_rev=s.wal_quote_rev,
            provider_executions=s.provider_executions,
            session_folded_revs=s.session_folded_revs,
            crashes_used=s.crashes_used,
            process_crashed=False,
            human_cycle_used=s.human_cycle_used,
            human_wrapped_up=s.human_wrapped_up,
            cas_conflict_used=s.cas_conflict_used,
        )
        out.append(("OSProcessRestart_LoadDurableSQLite", restarted))
        return out

    # If checking liveness convergence only, restrict to deterministic reconciler / completion steps
    if crash_free_recovery_only:
        if s.ownership == "QUEUING_HUMAN":
            out.append((
                "SpecialistAcceptHandoff(HUMAN_ACTIVE)",
                ProtocolModelState(**{**s.__dict__, "ownership": "HUMAN_ACTIVE"}),
            ))
            return out
        if s.ownership == "HUMAN_ACTIVE":
            out.append((
                "AtomicHumanWrapUp(critical_immediate=True -> AI_ACTIVE)",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "ownership": "AI_ACTIVE",
                        "state_version": s.state_version + 1,
                        "human_wrapped_up": True,
                    }
                ),
            ))
            return out
        if s.wal_status == "INTENT_LOGGED":
            new_execs = (
                s.provider_executions
                if (
                    mutation != ProtocolBugMutation.NON_IDEMPOTENT_PROVIDER_RETRY
                    and s.wal_quote_rev in s.provider_executions
                )
                else (*s.provider_executions, s.wal_quote_rev)
            )
            out.append((
                f"Reconciler_DispatchProvider(idempotency_key=q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "wal_status": "PROVIDER_COMMITTED",
                        "provider_executions": new_execs,
                    }
                ),
            ))
            return out
        if s.wal_status == "PROVIDER_COMMITTED":
            folded = (
                s.session_folded_revs
                if s.wal_quote_rev in s.session_folded_revs
                else (*s.session_folded_revs, s.wal_quote_rev)
            )
            out.append((
                f"Reconciler_FoldReceiptIntoSessionCAS(q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "state_version": s.state_version + 1,
                        "awaiting_confirm": False,
                        "wal_status": "SESSION_COMMITTED",
                        "session_folded_revs": folded,
                    }
                ),
            ))
            return out
        if s.wal_status == "SESSION_COMMITTED":
            out.append((
                f"Reconciler_DeliverGroundedReply(q{s.wal_quote_rev})",
                ProtocolModelState(**{**s.__dict__, "wal_status": "REPLY_DELIVERED"}),
            ))
            return out
        return out

    # 2. Human Escalation & Atomic Wrap-Up (Fence 1)
    if s.ownership == "AI_ACTIVE" and not s.human_cycle_used and s.wal_status == "NONE":
        out.append((
            "EscalateToHuman(U01/R01 -> QUEUING_HUMAN)",
            ProtocolModelState(
                **{
                    **s.__dict__,
                    "ownership": "QUEUING_HUMAN",
                    "state_version": s.state_version + 1,
                    "human_cycle_used": True,
                }
            ),
        ))

    if s.ownership == "QUEUING_HUMAN":
        # Customer message during QUEUING_HUMAN is suppressed (Fence 1: 0 state_version bump, 0 AI reply)
        out.append(("CustomerTurnDuringQueuingHuman_Fence1Suppressed", s))
        out.append((
            "SpecialistAcceptHandoff(HUMAN_ACTIVE)",
            ProtocolModelState(**{**s.__dict__, "ownership": "HUMAN_ACTIVE"}),
        ))
        return out

    if s.ownership == "HUMAN_ACTIVE":
        if mutation == ProtocolBugMutation.HUMAN_ACTIVE_AI_REPLY_LEAK:
            out.append((
                "CustomerTurnDuringHumanActive_BUG_AIReplyLeak",
                ProtocolModelState(**{**s.__dict__, "ai_emitted_under_human_fence": True}),
            ))
        else:
            # Customer turn during HUMAN_ACTIVE is strictly suppressed (0 state mutation, 0 HTTP 500)
            out.append(("CustomerTurnDuringHumanActive_Fence1Suppressed", s))
        # AtomicHumanWrapUp acquires critical_immediate=True and transitions cleanly to AI_ACTIVE
        out.append((
            "AtomicHumanWrapUp(critical_immediate=True -> AI_ACTIVE)",
            ProtocolModelState(
                **{
                    **s.__dict__,
                    "ownership": "AI_ACTIVE",
                    "state_version": s.state_version + 1,
                    "human_wrapped_up": True,
                }
            ),
        ))
        return out

    # --- Below: ownership == "AI_ACTIVE" ---

    # 3. Issue initial 2PC quote or reprice on mid-flow destination/store-price change
    if s.wal_status == "NONE" and s.quote_rev < max_quote_revisions:
        next_q = s.quote_rev + 1
        label = (
            f"Issue2PCQuote(q{next_q}, snapshot_hash=h{next_q})"
            if s.quote_rev == 0
            else f"MidFlowTermsChanged_BustSnapshotAndReprice(q{s.quote_rev}->q{next_q})"
        )
        out.append((
            label,
            ProtocolModelState(
                **{
                    **s.__dict__,
                    "state_version": s.state_version + 1,
                    "quote_rev": next_q,
                    "awaiting_confirm": True,
                    # Repricing invalidates any prior unexecuted approval!
                    "latest_valid_approved_rev": 0,
                }
            ),
        ))

    # 4. Weak Affirmation ("嗯" / "可以") on active quote
    if s.awaiting_confirm and s.wal_status == "NONE":
        if mutation == ProtocolBugMutation.WEAK_AFFIRMATION_AUTHORIZES_WRITE:
            out.append((
                f"WeakAffirmation_BUG_LogsWALIntent(q{s.quote_rev})",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "wal_status": "INTENT_LOGGED",
                        "wal_quote_rev": s.quote_rev,
                    }
                ),
            ))
        else:
            # Hardened policy: refreshes/re-checks quote without granting write authorization
            out.append((f"WeakAffirmation_RefreshQuoteOnly(q{s.quote_rev})", s))

    # 5. Stale button replay for older quote revision (q1 after repricing to q2)
    if s.awaiting_confirm and s.wal_status == "NONE" and s.quote_rev > 1:
        stale_rev = s.quote_rev - 1
        if mutation == ProtocolBugMutation.STALE_SNAPSHOT_HASH_ACCEPTED:
            out.append((
                f"ClickStaleConfirmButton_BUG_Accepted(q{stale_rev} while active=q{s.quote_rev})",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "explicitly_approved_revs": tuple(
                            sorted({*s.explicitly_approved_revs, stale_rev})
                        ),
                        "wal_status": "INTENT_LOGGED",
                        "wal_quote_rev": stale_rev,
                    }
                ),
            ))
        else:
            out.append((f"ClickStaleConfirmButton_Rejected409(q{stale_rev})", s))

    # 6. Explicit 2PC Consent ("确认提交" or matching (sid, v, hash) CONFIRM_ACTION button)
    if s.awaiting_confirm and s.wal_status == "NONE" and s.quote_rev > 0:
        approved_set = tuple(sorted({*s.explicitly_approved_revs, s.quote_rev}))
        out.append((
            f"Explicit2PCConsent_LogWALIntent(q{s.quote_rev})",
            ProtocolModelState(
                **{
                    **s.__dict__,
                    "explicitly_approved_revs": approved_set,
                    "latest_valid_approved_rev": s.quote_rev,
                    "wal_status": "INTENT_LOGGED",
                    "wal_quote_rev": s.quote_rev,
                }
            ),
        ))

    # 7. Customer Barge-In / Status Query Detour (advances turn_epoch Fence 2)
    if s.turn_epoch < max_epoch_advances:
        if s.awaiting_confirm and s.wal_status == "NONE":
            if mutation == ProtocolBugMutation.BARGE_IN_COMMITS_UNAPPROVED_QUOTE:
                out.append((
                    f"BargeInStatusDetour_BUG_ShieldedCommitConsumesUnapprovedQuote(q{s.quote_rev})",
                    ProtocolModelState(
                        **{
                            **s.__dict__,
                            "turn_epoch": s.turn_epoch + 1,
                            "awaiting_confirm": False,
                            "provider_executions": (*s.provider_executions, s.quote_rev),
                            "session_folded_revs": (*s.session_folded_revs, s.quote_rev),
                        }
                    ),
                ))
            else:
                out.append((
                    "BargeInStatusDetour_PreservesUnconfirmedDraftZeroWrites",
                    ProtocolModelState(
                        **{
                            **s.__dict__,
                            "turn_epoch": s.turn_epoch + 1,
                        }
                    ),
                ))
        elif s.wal_status in ("INTENT_LOGGED", "PROVIDER_COMMITTED"):
            # Pre-authorized WAL operation survives epoch bump via shielded commit / reconciler
            out.append((
                f"BargeInDuringAuthorizedWAL_EpochBumpPreservesWAL(q{s.wal_quote_rev})",
                ProtocolModelState(**{**s.__dict__, "turn_epoch": s.turn_epoch + 1}),
            ))

    # 8. WAL Step 1 -> Step 2: Dispatch to external provider (CUT_1 crash before, CUT_2 crash after)
    if s.wal_status == "INTENT_LOGGED":
        if s.crashes_used < max_crashes:
            out.append((
                f"Crash_CUT_1_BeforeProviderDispatch(q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{**s.__dict__, "crashes_used": s.crashes_used + 1, "process_crashed": True}
                ),
            ))

        already_done = s.wal_quote_rev in s.provider_executions
        new_execs = (
            s.provider_executions
            if (mutation != ProtocolBugMutation.NON_IDEMPOTENT_PROVIDER_RETRY and already_done)
            else (*s.provider_executions, s.wal_quote_rev)
        )
        out.append((
            f"ProviderAcceptWrite(idempotency_key=q{s.wal_quote_rev})",
            ProtocolModelState(
                **{
                    **s.__dict__,
                    "wal_status": "PROVIDER_COMMITTED",
                    "provider_executions": new_execs,
                }
            ),
        ))

        # CUT_2 subtle race: provider accepted external side effect right before process died,
        # so WAL on disk is still INTENT_LOGGED while provider already holds receipt for idempotency_key!
        if s.crashes_used < max_crashes and not already_done:
            out.append((
                f"Crash_CUT_2_AfterProviderAcceptBeforeWALUpdate(q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "provider_executions": (*s.provider_executions, s.wal_quote_rev),
                        "crashes_used": s.crashes_used + 1,
                        "process_crashed": True,
                    }
                ),
            ))

    # 9. WAL Step 2 -> Step 3: Session CAS Commit (with optional CUT_3 crash & CAS version conflict)
    if s.wal_status == "PROVIDER_COMMITTED":
        if s.crashes_used < max_crashes:
            out.append((
                f"Crash_CUT_3_BeforeSessionCASCommit(q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{**s.__dict__, "crashes_used": s.crashes_used + 1, "process_crashed": True}
                ),
            ))

        # Concurrent CAS version conflict simulation (ERR_VERSION_CONFLICT)
        if not s.cas_conflict_used:
            if mutation == ProtocolBugMutation.MARK_SESSION_COMMITTED_ON_CAS_CONFLICT:
                out.append((
                    f"SessionCASConflict_BUG_MarkedSessionCommittedWithoutFold(q{s.wal_quote_rev})",
                    ProtocolModelState(
                        **{
                            **s.__dict__,
                            "state_version": s.state_version + 1,
                            "cas_conflict_used": True,
                            "wal_status": "SESSION_COMMITTED",
                        }
                    ),
                ))
            else:
                out.append((
                    f"SessionCASConflict_KeepProviderCommittedForReconcile(q{s.wal_quote_rev})",
                    ProtocolModelState(
                        **{
                            **s.__dict__,
                            "state_version": s.state_version + 1,
                            "cas_conflict_used": True,
                            "wal_status": "PROVIDER_COMMITTED",
                        }
                    ),
                ))

        folded = (
            s.session_folded_revs
            if s.wal_quote_rev in s.session_folded_revs
            else (*s.session_folded_revs, s.wal_quote_rev)
        )
        out.append((
            f"SessionCASCommitSuccess_FoldReceipt(q{s.wal_quote_rev})",
            ProtocolModelState(
                **{
                    **s.__dict__,
                    "state_version": s.state_version + 1,
                    "awaiting_confirm": False,
                    "wal_status": "SESSION_COMMITTED",
                    "session_folded_revs": folded,
                }
            ),
        ))

    # 10. WAL Step 3 -> Step 4: Outward Reply Delivery & CUT_4 Post-Commit Crash + Client Retry
    if s.wal_status == "SESSION_COMMITTED":
        if s.crashes_used < max_crashes:
            out.append((
                f"Crash_CUT_4_AfterSessionCommitBeforeReply(q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{**s.__dict__, "crashes_used": s.crashes_used + 1, "process_crashed": True}
                ),
            ))

        # Client retry arriving after CUT_4 when reply was lost in transit
        if mutation == ProtocolBugMutation.NON_IDEMPOTENT_PROVIDER_RETRY:
            out.append((
                f"ClientRetryAfterCut4_BUG_ReExecutesProvider(q{s.wal_quote_rev})",
                ProtocolModelState(
                    **{
                        **s.__dict__,
                        "provider_executions": (*s.provider_executions, s.wal_quote_rev),
                        "wal_status": "REPLY_DELIVERED",
                    }
                ),
            ))
        else:
            out.append((
                f"ClientRetryAfterCut4_IdempotentCachedReceiptReply(q{s.wal_quote_rev})",
                ProtocolModelState(**{**s.__dict__, "wal_status": "REPLY_DELIVERED"}),
            ))

        out.append((
            f"DeliverGroundedReply(q{s.wal_quote_rev})",
            ProtocolModelState(**{**s.__dict__, "wal_status": "REPLY_DELIVERED"}),
        ))

    # 11. Duplicate client retry after REPLY_DELIVERED (must always be a zero-write idempotent replay)
    if s.wal_status == "REPLY_DELIVERED":
        out.append((f"DuplicateClientRetryAfterDelivery_NoOp(q{s.wal_quote_rev})", s))

    return out


def _verify_liveness_from_state(
    start: ProtocolModelState,
    *,
    max_quote_revisions: int,
    max_epoch_advances: int,
    max_crashes: int,
    mutation: ProtocolBugMutation | None,
    max_steps: int = 16,
) -> tuple[bool, str]:
    """Verify INV_5: finite crash-free recovery from `start` converges to quiescent consistency."""
    curr = start
    for _ in range(max_steps):
        if (
            not curr.process_crashed
            and curr.ownership == "AI_ACTIVE"
            and curr.wal_status in ("NONE", "REPLY_DELIVERED")
        ):
            if curr.wal_status == "REPLY_DELIVERED":
                if curr.provider_executions != (curr.wal_quote_rev,) or curr.session_folded_revs != (
                    curr.wal_quote_rev,
                ):
                    return (
                        False,
                        f"Converged to REPLY_DELIVERED with mismatched state: {_summarize_state(curr)}",
                    )
            return True, ""

        steps = _next_transitions(
            curr,
            max_quote_revisions=max_quote_revisions,
            max_epoch_advances=max_epoch_advances,
            max_crashes=max_crashes,
            mutation=mutation,
            crash_free_recovery_only=True,
        )
        if not steps:
            return False, f"Deadlocked during recovery at {_summarize_state(curr)}"
        _, curr = steps[0]

    return False, f"Failed to converge within {max_steps} recovery steps from {_summarize_state(start)}"


def _reconstruct_trace(
    target: ProtocolModelState,
    parent_map: dict[ProtocolModelState, tuple[ProtocolModelState | None, str]],
) -> list[CounterexampleStep]:
    rev_items: list[tuple[str, ProtocolModelState]] = []
    curr: ProtocolModelState | None = target
    while curr is not None:
        parent_info = parent_map.get(curr)
        if parent_info is None:
            break
        prev, action = parent_info
        if prev is not None:
            rev_items.append((action, curr))
        curr = prev
    rev_items.reverse()
    return [
        CounterexampleStep(
            step_index=idx + 1,
            action=act,
            resulting_state_summary=_summarize_state(st),
        )
        for idx, (act, st) in enumerate(rev_items)
    ]


def run_exhaustive_protocol_model_check(
    *,
    max_quote_revisions: int = 2,
    max_epoch_advances: int = 2,
    max_crashes: int = 2,
    bug_mutation: ProtocolBugMutation | None = None,
) -> ModelCheckReport:
    """Exhaustively explore the reachable protocol state graph via BFS and check INV_1..INV_5."""
    t0 = time.perf_counter()
    init = ProtocolModelState()
    queue: deque[ProtocolModelState] = deque([init])
    parent_map: dict[ProtocolModelState, tuple[ProtocolModelState | None, str]] = {
        init: (None, "INIT")
    }
    transitions_explored = 0
    liveness_checked = 0

    while queue:
        state = queue.popleft()

        safety_err = _check_safety_invariants(state)
        if safety_err is not None:
            inv, detail = safety_err
            return ModelCheckReport(
                passed=False,
                bug_mutation=bug_mutation.value if bug_mutation else None,
                violated_invariant=inv.value,
                violation_detail=detail,
                reachable_states_explored=len(parent_map),
                transitions_explored=transitions_explored,
                liveness_obligations_verified=liveness_checked,
                elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                counterexample_trace=_reconstruct_trace(state, parent_map),
            )

        for action_name, nxt in _next_transitions(
            state,
            max_quote_revisions=max_quote_revisions,
            max_epoch_advances=max_epoch_advances,
            max_crashes=max_crashes,
            mutation=bug_mutation,
        ):
            transitions_explored += 1
            if nxt not in parent_map:
                parent_map[nxt] = (state, action_name)
                queue.append(nxt)

    # Phase 2: After all safety invariants (INV_1..INV_4) hold across 100% of reachable states,
    # verify INV_5 liveness convergence from every non-quiescent reachable state.
    for state in parent_map:
        if (
            state.process_crashed
            or state.ownership != "AI_ACTIVE"
            or state.wal_status in ("INTENT_LOGGED", "PROVIDER_COMMITTED", "SESSION_COMMITTED")
        ):
            live_ok, live_detail = _verify_liveness_from_state(
                state,
                max_quote_revisions=max_quote_revisions,
                max_epoch_advances=max_epoch_advances,
                max_crashes=max_crashes,
                mutation=bug_mutation,
            )
            liveness_checked += 1
            if not live_ok:
                return ModelCheckReport(
                    passed=False,
                    bug_mutation=bug_mutation.value if bug_mutation else None,
                    violated_invariant=ProtocolInvariant.INV_5_LIVENESS_EVENTUAL_CONVERGENCE.value,
                    violation_detail=live_detail,
                    reachable_states_explored=len(parent_map),
                    transitions_explored=transitions_explored,
                    liveness_obligations_verified=liveness_checked,
                    elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    counterexample_trace=_reconstruct_trace(state, parent_map),
                )

    return ModelCheckReport(
        passed=True,
        bug_mutation=bug_mutation.value if bug_mutation else None,
        reachable_states_explored=len(parent_map),
        transitions_explored=transitions_explored,
        liveness_obligations_verified=liveness_checked,
        elapsed_ms=round((time.perf_counter() - t0) * 1000.0, 2),
    )
