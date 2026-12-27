"""Exhaustive BFS state-space model checking tests & mutation counterexample proofs."""

from __future__ import annotations

import pytest

from grounding_desk.storage.formal_model_checker import (
    ProtocolBugMutation,
    ProtocolInvariant,
    run_exhaustive_protocol_model_check,
)


def test_hardened_protocol_passes_exhaustive_bfs_model_check() -> None:
    report = run_exhaustive_protocol_model_check(
        max_quote_revisions=2,
        max_epoch_advances=2,
        max_crashes=2,
    )
    assert report.passed is True
    assert report.violated_invariant is None
    assert report.counterexample_trace == []
    assert report.reachable_states_explored >= 400
    assert report.transitions_explored >= 800
    assert report.liveness_obligations_verified >= 300


def test_hardened_protocol_passes_deeper_4x4x4_horizon() -> None:
    report = run_exhaustive_protocol_model_check(
        max_quote_revisions=4,
        max_epoch_advances=4,
        max_crashes=4,
    )
    assert report.passed is True
    assert report.reachable_states_explored >= 2500
    assert report.transitions_explored >= 5000
    assert report.liveness_obligations_verified >= 2000


@pytest.mark.parametrize(
    ("mutation", "expected_invariant"),
    [
        (
            ProtocolBugMutation.WEAK_AFFIRMATION_AUTHORIZES_WRITE,
            ProtocolInvariant.INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT,
        ),
        (
            ProtocolBugMutation.BARGE_IN_COMMITS_UNAPPROVED_QUOTE,
            ProtocolInvariant.INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT,
        ),
        (
            ProtocolBugMutation.STALE_SNAPSHOT_HASH_ACCEPTED,
            ProtocolInvariant.INV_1_ZERO_UNAUTHORIZED_PROVIDER_EFFECT,
        ),
        (
            ProtocolBugMutation.MARK_SESSION_COMMITTED_ON_CAS_CONFLICT,
            ProtocolInvariant.INV_3_NO_ORPHAN_SESSION_COMMIT,
        ),
        (
            ProtocolBugMutation.NON_IDEMPOTENT_PROVIDER_RETRY,
            ProtocolInvariant.INV_2_AT_MOST_ONCE_EXTERNAL_EFFECT,
        ),
        (
            ProtocolBugMutation.HUMAN_ACTIVE_AI_REPLY_LEAK,
            ProtocolInvariant.INV_4_STRICT_HUMAN_FENCE_SILENCE,
        ),
    ],
)
def test_model_checker_synthesizes_minimal_counterexample_for_each_protocol_bug(
    mutation: ProtocolBugMutation,
    expected_invariant: ProtocolInvariant,
) -> None:
    report = run_exhaustive_protocol_model_check(bug_mutation=mutation)
    assert report.passed is False
    assert report.bug_mutation == mutation.value
    assert report.violated_invariant == expected_invariant.value
    assert len(report.counterexample_trace) >= 2
    assert len(report.counterexample_trace) <= 6
