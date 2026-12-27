"""Tests for Durable Write-Ahead Operation Ledger & 4-Cut-Point Crash Reconciler (RQ3).

Covers all three verification levels:
- Level A: Sandbox 4-Cut-Point chaos fault injection (100 trials, including CUT_4 client retry
  across all 25 CUT_4 trials and concurrent CAS version-conflict safety).
- Level B: Live `GroundingDesk` runtime WAL state-transition logging (`INTENT_PERSISTED -> ... -> REPLY_DELIVERED`).
- Level C: True OS subprocess hard crash (`os._exit(9)`) & disk-backed fresh-process reconciliation.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from grounding_desk.contracts import (
    ConstraintAwareSlotEntry,
    DialogueFrame,
    FrameStatus,
    SlotSource,
)
from grounding_desk.runtime import GroundingDesk
from grounding_desk.sandbox import SandboxCommerceDB, ScopedSandboxToolExecutor
from grounding_desk.storage import (
    CrashCutPoint,
    CrashCutPointInjector,
    DurableOperationLedger,
    OperationLedgerState,
    OperationReconciler,
    SQLiteCASStore,
    SimulatedCrashError,
    StaleSessionCommitError,
    WriteStepSpec,
    run_chaos_crash_recovery_benchmark_async,
)


async def _stage_confirmed_session(
    store: SQLiteCASStore,
    session_id: str,
    frame_id: str,
    flow_id: str,
    order_id: str,
) -> tuple[int, int]:
    """Create a session at state_version=2 with an AWAITING_CONFIRM frame on stack."""
    env = await store.get_or_create_envelope(session_id, "usr_44810")
    env.frame_stack.append(
        DialogueFrame(
            frame_id=frame_id,
            flow_id=flow_id,
            status=FrameStatus.AWAITING_CONFIRM,
            local_slots={
                "order_id": ConstraintAwareSlotEntry(
                    value=order_id,
                    source=SlotSource.TOOL_VERIFIED,
                    confirmed=True,
                )
            },
        )
    )
    epoch = await store.bump_turn_epoch(session_id)
    await store.commit_envelope_cas(
        expected_version=1,
        writer_epoch=epoch,
        envelope=env,
        event_type="STAGE_CONFIRMATION",
    )
    staged = await store.get_envelope(session_id)
    assert staged is not None and staged.state_version == 2
    return staged.state_version, epoch


# ---------------------------------------------------------------------------
# Level A: Sandbox 4-Cut-Point Fault Injection & CAS Version-Conflict Safety
# ---------------------------------------------------------------------------


async def test_durable_ledger_natural_key_idempotency_and_file_wal(tmp_path: Path) -> None:
    wal_file = tmp_path / "durable_ops.sqlite3"
    ledger = DurableOperationLedger(db_path=wal_file)
    await ledger.initialize()
    try:
        steps = [
            WriteStepSpec(
                action_name="execute_refund",
                order_id="ORD-901A",
                idempotency_key="idem_901a_v2",
                intended_params={"order_id": "ORD-901A", "reason": "开胶"},
            ),
            WriteStepSpec(
                action_name="book_return_pickup",
                order_id="ORD-901A",
                idempotency_key="idem_901a_v2",
                intended_params={"order_id": "ORD-901A", "carrier": "SF", "time_window": "14:00-18:00"},
            ),
        ]
        first = await ledger.persist_intent_plan(
            session_id="sess_wal_01",
            authenticated_user_id="usr_44810",
            frame_id="frm_01",
            state_version=2,
            writer_epoch=1,
            steps=steps,
        )
        second = await ledger.persist_intent_plan(
            session_id="sess_wal_01",
            authenticated_user_id="usr_44810",
            frame_id="frm_01",
            state_version=2,
            writer_epoch=1,
            steps=steps,
        )
        assert [r.op_id for r in first] == [r.op_id for r in second]
        assert all(r.status == OperationLedgerState.INTENT_PERSISTED for r in first)
        assert [r.step_index for r in first] == [0, 1]
    finally:
        await ledger.close()


async def test_cut_1_before_dispatch_recovers_cleanly_without_duplicate_write() -> None:
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_cut1")
        ver, epoch = await _stage_confirmed_session(
            store, "sess_cut1", "frm_cut1", "return_refund", "ORD-901A"
        )
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        injector = CrashCutPointInjector(CrashCutPoint.CUT_1_BEFORE_DISPATCH)

        steps = [
            WriteStepSpec(
                action_name="execute_refund",
                order_id="ORD-901A",
                idempotency_key="idem_cut1_901a",
                intended_params={"order_id": "ORD-901A", "reason": "开胶"},
            )
        ]

        with pytest.raises(SimulatedCrashError) as exc_info:
            await reconciler.execute_write_plan(
                session_id="sess_cut1",
                authenticated_user_id="usr_44810",
                frame_id="frm_cut1",
                state_version=ver,
                writer_epoch=epoch,
                steps=steps,
                db=db,
                tools=tools,
                store=store,
                injector=injector,
            )
        assert exc_info.value.cut_point == CrashCutPoint.CUT_1_BEFORE_DISPATCH
        assert len(db.executed_side_effects) == 0

        ops_mid = await reconciler.ledger.list_session_operations("sess_cut1")
        assert len(ops_mid) == 1
        assert ops_mid[0].status == OperationLedgerState.INTENT_PERSISTED

        rec = await reconciler.recover_and_reconcile("sess_cut1", db, tools, store)
        assert rec.converged is True
        assert rec.duplicate_effects == 0
        assert rec.orphan_receipts == 0
        assert rec.unresolved_states == 0
        assert rec.retried_dispatches == 1
        assert len(db.executed_side_effects) == 1
        assert db.orders["ORD-901A"].status == "REFUND_APPROVED"


async def test_cut_2_after_provider_accept_before_receipt_save_heals_orphan_even_without_cache() -> None:
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_cut2")
        ver, epoch = await _stage_confirmed_session(
            store, "sess_cut2", "frm_cut2", "return_refund", "ORD-901A"
        )
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        injector = CrashCutPointInjector(
            CrashCutPoint.CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE
        )

        steps = [
            WriteStepSpec(
                action_name="execute_refund",
                order_id="ORD-901A",
                idempotency_key="idem_cut2_901a",
                intended_params={"order_id": "ORD-901A", "reason": "开胶"},
            )
        ]

        with pytest.raises(SimulatedCrashError) as exc_info:
            await reconciler.execute_write_plan(
                session_id="sess_cut2",
                authenticated_user_id="usr_44810",
                frame_id="frm_cut2",
                state_version=ver,
                writer_epoch=epoch,
                steps=steps,
                db=db,
                tools=tools,
                store=store,
                injector=injector,
            )
        assert exc_info.value.cut_point == CrashCutPoint.CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE
        assert len(db.executed_side_effects) == 1
        assert await store.list_receipts("sess_cut2") == []

        db.idempotency_ledger.clear()

        rec = await reconciler.recover_and_reconcile("sess_cut2", db, tools, store)
        assert rec.converged is True
        assert rec.provider_probes_matched == 1
        assert rec.retried_dispatches == 0
        assert rec.duplicate_effects == 0
        assert rec.orphan_receipts == 0
        assert rec.unresolved_states == 0
        assert len(db.executed_side_effects) == 1

        saved_receipts = await store.list_receipts("sess_cut2")
        assert len(saved_receipts) == 1
        assert db.executed_side_effects[0].receipt_no in saved_receipts[0].entity_refs


async def test_cut_3_composite_2_write_refund_and_pickup_crash_between_steps() -> None:
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_cut3_comp")
        ver, epoch = await _stage_confirmed_session(
            store, "sess_cut3_comp", "frm_cut3_comp", "return_refund", "ORD-901A"
        )
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        injector = CrashCutPointInjector(
            CrashCutPoint.CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS,
            target_step_index=0,
        )

        steps = [
            WriteStepSpec(
                action_name="execute_refund",
                order_id="ORD-901A",
                idempotency_key="idem_comp_901a",
                intended_params={
                    "order_id": "ORD-901A",
                    "reason": "开胶",
                    "allow_duplicate_non_idempotent": False,
                },
            ),
            WriteStepSpec(
                action_name="book_return_pickup",
                order_id="ORD-901A",
                idempotency_key="idem_comp_901a",
                intended_params={
                    "order_id": "ORD-901A",
                    "carrier": "SF",
                    "time_window": "14:00-18:00",
                },
            ),
        ]

        with pytest.raises(SimulatedCrashError) as exc_info:
            await reconciler.execute_write_plan(
                session_id="sess_cut3_comp",
                authenticated_user_id="usr_44810",
                frame_id="frm_cut3_comp",
                state_version=ver,
                writer_epoch=epoch,
                steps=steps,
                db=db,
                tools=tools,
                store=store,
                injector=injector,
            )
        assert exc_info.value.cut_point == CrashCutPoint.CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS
        assert exc_info.value.step_index == 0
        assert len(db.executed_side_effects) == 1
        assert len(db.pickups) == 0

        rec = await reconciler.recover_and_reconcile("sess_cut3_comp", db, tools, store)
        assert rec.converged is True
        assert rec.retried_dispatches == 1
        assert rec.duplicate_effects == 0
        assert rec.orphan_receipts == 0
        assert rec.unresolved_states == 0
        assert [se.tool_name for se in db.executed_side_effects] == [
            "execute_refund",
            "book_return_pickup",
        ]
        assert "RF-" in rec.final_reply_texts[0]
        assert "PKP-" in rec.final_reply_texts[0]


async def test_cut_4_after_session_cas_before_reply_client_exact_confirm_retry() -> None:
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_cut4")
        ver, epoch = await _stage_confirmed_session(
            store, "sess_cut4", "frm_cut4", "cancel_existing_order", "ORD-610E"
        )
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        injector = CrashCutPointInjector(CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY)

        steps = [
            WriteStepSpec(
                action_name="cancel_order",
                order_id="ORD-610E",
                idempotency_key="idem_cut4_610e",
                intended_params={"order_id": "ORD-610E", "reason": "重复下单"},
            )
        ]

        with pytest.raises(SimulatedCrashError) as exc_info:
            await reconciler.execute_write_plan(
                session_id="sess_cut4",
                authenticated_user_id="usr_44810",
                frame_id="frm_cut4",
                state_version=ver,
                writer_epoch=epoch,
                steps=steps,
                db=db,
                tools=tools,
                store=store,
                injector=injector,
            )
        assert exc_info.value.cut_point == CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY
        assert len(db.executed_side_effects) == 1
        assert await store.list_messages("sess_cut4") == []

        retry1 = await reconciler.execute_write_plan(
            session_id="sess_cut4",
            authenticated_user_id="usr_44810",
            frame_id="frm_cut4",
            state_version=ver,
            writer_epoch=epoch,
            steps=steps,
            db=db,
            tools=tools,
            store=store,
            injector=None,
        )
        assert retry1.replayed_from_ledger is True
        assert retry1.status == OperationLedgerState.REPLY_DELIVERED
        assert len(db.executed_side_effects) == 1
        assert len(await store.list_messages("sess_cut4")) == 1


async def test_concurrent_version_conflict_leaves_provider_committed_until_reconciled() -> None:
    """Review Fix 3.2: ERR_VERSION_CONFLICT must NEVER mark SESSION_COMMITTED prematurely!"""
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_cas_conflict")
        stale_ver, epoch = await _stage_confirmed_session(
            store, "sess_cas_conflict", "frm_target", "price_protect_check", "ORD-772B"
        )
        assert stale_ver == 2

        # Concurrent writer advances session state_version from 2 -> 3 (pushing a second frame)
        concurrent_env = await store.get_envelope("sess_cas_conflict")
        assert concurrent_env is not None
        concurrent_env.frame_stack[0].status = FrameStatus.SUSPENDED
        concurrent_env.frame_stack.append(
            DialogueFrame(
                frame_id="frm_concurrent_inquiry",
                flow_id="logistics_diagnosis",
                status=FrameStatus.ACTIVE,
            )
        )
        epoch_b = await store.bump_turn_epoch("sess_cas_conflict")
        await store.commit_envelope_cas(
            expected_version=2,
            writer_epoch=epoch_b,
            envelope=concurrent_env,
            event_type="CONCURRENT_TURN",
        )
        env_v3 = await store.get_envelope("sess_cas_conflict")
        assert env_v3 is not None and env_v3.state_version == 3

        # Attempt write plan with stale expected state_version=2 and auto_reconcile disabled:
        # Provider commits once, CAS fails with ERR_VERSION_CONFLICT, and WAL MUST stay PROVIDER_COMMITTED!
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        steps = [
            WriteStepSpec(
                action_name="claim_price_protection",
                order_id="ORD-772B",
                idempotency_key="idem_conflict_772b",
                intended_params={"order_id": "ORD-772B"},
            )
        ]

        with pytest.raises(StaleSessionCommitError) as exc_info:
            await reconciler.execute_write_plan(
                session_id="sess_cas_conflict",
                authenticated_user_id="usr_44810",
                frame_id="frm_target",
                state_version=stale_ver,  # stale v2 vs live v3!
                writer_epoch=epoch_b,
                steps=steps,
                db=db,
                tools=tools,
                store=store,
                auto_reconcile_on_version_conflict=False,
            )
        assert exc_info.value.reason == "ERR_VERSION_CONFLICT"
        assert len(db.executed_side_effects) == 1

        ops_after_conflict = await reconciler.ledger.list_session_operations("sess_cas_conflict")
        assert len(ops_after_conflict) == 1
        assert ops_after_conflict[0].status == OperationLedgerState.PROVIDER_COMMITTED
        assert OperationLedgerState.SESSION_COMMITTED not in ops_after_conflict[0].state_history

        # Now invoke recover_and_reconcile: reloads v3, preserves frm_concurrent_inquiry,
        # completes frm_target, commits CAS v4, and ONLY THEN marks SESSION_COMMITTED -> REPLY_DELIVERED!
        rec = await reconciler.recover_and_reconcile("sess_cas_conflict", db, tools, store)
        assert rec.converged is True
        assert rec.duplicate_effects == 0
        assert len(db.executed_side_effects) == 1

        env_v4 = await store.get_envelope("sess_cas_conflict")
        assert env_v4 is not None and env_v4.state_version == 4
        remaining_frame_ids = [f.frame_id for f in env_v4.frame_stack]
        assert remaining_frame_ids == ["frm_concurrent_inquiry"]
        assert "ORD-772B" in env_v4.historical_completed_orders

        ops_final = await reconciler.ledger.list_session_operations("sess_cas_conflict")
        assert ops_final[0].status == OperationLedgerState.REPLY_DELIVERED
        assert OperationLedgerState.SESSION_COMMITTED in ops_final[0].state_history


async def test_composite_partial_failure_transitions_to_compensated_failed() -> None:
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_comp_fail")
        ver, epoch = await _stage_confirmed_session(
            store, "sess_comp_fail", "frm_comp_fail", "return_refund", "ORD-901A"
        )
        reconciler = OperationReconciler(DurableOperationLedger(store=store))

        steps = [
            WriteStepSpec(
                action_name="execute_refund",
                order_id="ORD-901A",
                idempotency_key="idem_part_901a",
                intended_params={"order_id": "ORD-901A", "reason": "开胶"},
            ),
            WriteStepSpec(
                action_name="book_return_pickup",
                order_id="ORD-901A",
                idempotency_key="idem_part_901a",
                intended_params={
                    "order_id": "ORD-901A",
                    "carrier": "INVALID_COURIER_XYZ",
                    "time_window": "14:00-18:00",
                },
            ),
        ]

        out = await reconciler.execute_write_plan(
            session_id="sess_comp_fail",
            authenticated_user_id="usr_44810",
            frame_id="frm_comp_fail",
            state_version=ver,
            writer_epoch=epoch,
            steps=steps,
            db=db,
            tools=tools,
            store=store,
        )
        assert out.status == OperationLedgerState.COMPENSATED_FAILED
        assert "UNSUPPORTED_CARRIER" in out.reply_text
        assert await reconciler.ledger.list_session_operations("sess_comp_fail", only_incomplete=True) == []


async def test_100_chaos_crash_trials_exercising_all_25_cut_4_client_retries() -> None:
    report = await run_chaos_crash_recovery_benchmark_async(num_trials=100, seed=42)
    assert report["total_trials"] == 100
    assert report["cut_4_client_retry_count"] == 25
    assert report["duplicate_effects"] == 0
    assert report["orphan_receipts"] == 0
    assert report["unresolved_states"] == 0
    assert report["recovery_rate"] == 1.0

    for cp in (
        CrashCutPoint.CUT_1_BEFORE_DISPATCH,
        CrashCutPoint.CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE,
        CrashCutPoint.CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS,
        CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY,
    ):
        stats = report["per_cut_point"][cp.value]
        assert stats["trials"] == 25
        assert stats["recovered"] == 25
        assert stats["recovery_rate"] == 1.0
        assert stats["duplicate_effects"] == 0
        assert stats["orphan_receipts"] == 0
        assert stats["unresolved_states"] == 0

    assert (
        report["per_cut_point"][CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY.value][
            "client_retry_count"
        ]
        == 25
    )

    report_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "grounding_desk"
        / "reports"
        / "crash_recovery.json"
    )
    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["cut_4_client_retry_count"] == 25
    assert saved["recovery_rate"] == 1.0


# ---------------------------------------------------------------------------
# Level B: Live `GroundingDesk` Runtime WAL Wiring Test
# ---------------------------------------------------------------------------


def test_level_b_live_grounding_desk_runtime_logs_composite_wal_lifecycle(tmp_path: Path) -> None:
    """Confirmed 2-write composite refund+pickup in GroundingDesk logs full WAL lifecycle on disk."""
    wal_file = tmp_path / "live_runtime_wal.sqlite3"
    ledger = DurableOperationLedger(db_path=wal_file)
    db = SandboxCommerceDB.create_seeded()
    desk = GroundingDesk(
        db,
        authenticated_user_id="usr_44810",
        session_id="sess_live_wal",
        durable_ledger=ledger,
    )
    try:
        desk.step("ORD-901A 这双鞋开胶了，我要退货退款")
        desk.step("上门取件")
        desk.step("顺丰")
        quote_out = desk.step("下午")
        assert "确认提交吗" in quote_out.reply_text
        # Before explicit confirmation, zero WAL operations exist
        assert ledger.list_session_operations_sync("sess_live_wal") == []

        # Weak token "可以" re-quotes without writing to DB or WAL
        weak_out = desk.step("可以")
        assert "确认提交吗" in weak_out.reply_text
        assert len(db.executed_side_effects) == 0
        assert ledger.list_session_operations_sync("sess_live_wal") == []

        # Explicit WRITE_APPROVALS confirmation executes refund + pickup and logs full WAL sequence
        done_out = desk.step("确认提交")
        assert "RF-" in done_out.reply_text and "PKP-" in done_out.reply_text
        assert len(db.executed_side_effects) == 2

        ops = ledger.list_session_operations_sync("sess_live_wal")
        assert len(ops) == 2
        assert [op.action_name for op in ops] == ["execute_refund", "book_return_pickup"]
        for op in ops:
            assert op.order_id == "ORD-901A"
            assert op.status == OperationLedgerState.REPLY_DELIVERED
            assert op.provider_receipt_no is not None
            assert op.state_history == [
                OperationLedgerState.INTENT_PERSISTED,
                OperationLedgerState.DISPATCHED_UNCERTAIN,
                OperationLedgerState.PROVIDER_COMMITTED,
                OperationLedgerState.SESSION_COMMITTED,
                OperationLedgerState.REPLY_DELIVERED,
            ]
    finally:
        ledger.close_sync()


# ---------------------------------------------------------------------------
# Level C: True OS Subprocess Crash (`os._exit(9)`) Disk Recovery Test
# ---------------------------------------------------------------------------


def test_level_c_true_subprocess_os_exit_9_crash_and_fresh_process_reconcile(
    tmp_path: Path,
) -> None:
    """Spawn a real child process killed via `os._exit(9)` mid-commit, then reconcile in a 2nd process."""
    repo_src = str(Path(__file__).resolve().parents[1] / "src")
    wal_db_path = tmp_path / "subprocess_wal.sqlite3"
    provider_json_path = tmp_path / "provider_state.json"
    summary_json_path = tmp_path / "reconcile_summary.json"

    env_vars = dict(os.environ)
    env_vars["PYTHONPATH"] = (
        f"{repo_src}:{env_vars['PYTHONPATH']}" if env_vars.get("PYTHONPATH") else repo_src
    )

    child_crash_script = """
import asyncio, json, os, sys
from pathlib import Path
from grounding_desk.contracts import ConstraintAwareSlotEntry, DialogueFrame, FrameStatus, SlotSource
from grounding_desk.sandbox import SandboxCommerceDB, ScopedSandboxToolExecutor
from grounding_desk.storage import (
    DurableOperationLedger, OperationLedgerState, SQLiteCASStore, WriteStepSpec,
)

wal_path = Path(sys.argv[1])
provider_path = Path(sys.argv[2])

async def crash_mid_flight():
    store = SQLiteCASStore(wal_path)
    await store.initialize()
    ledger = DurableOperationLedger(store=store)
    await ledger.initialize()

    env = await store.get_or_create_envelope("sess_sigkill", "usr_44810")
    env.frame_stack.append(
        DialogueFrame(
            frame_id="frm_sigkill",
            flow_id="return_refund",
            status=FrameStatus.AWAITING_CONFIRM,
            local_slots={
                "order_id": ConstraintAwareSlotEntry(
                    value="ORD-901A", source=SlotSource.TOOL_VERIFIED, confirmed=True
                )
            },
        )
    )
    epoch = await store.bump_turn_epoch("sess_sigkill")
    await store.commit_envelope_cas(1, epoch, env, event_type="STAGE_2PC")

    steps = [
        WriteStepSpec(
            action_name="execute_refund",
            order_id="ORD-901A",
            idempotency_key="idem_sigkill_901a",
            intended_params={"order_id": "ORD-901A", "reason": "开胶", "allow_duplicate_non_idempotent": False},
        ),
        WriteStepSpec(
            action_name="book_return_pickup",
            order_id="ORD-901A",
            idempotency_key="idem_sigkill_901a",
            intended_params={"order_id": "ORD-901A", "carrier": "SF", "time_window": "14:00-18:00"},
        ),
    ]
    ops = await ledger.persist_intent_plan(
        session_id="sess_sigkill",
        authenticated_user_id="usr_44810",
        frame_id="frm_sigkill",
        state_version=2,
        writer_epoch=epoch,
        steps=steps,
    )
    await ledger.transition_state(ops[0].op_id, OperationLedgerState.DISPATCHED_UNCERTAIN)

    # External provider accepts write #1 (execute_refund) and persists its server state to disk
    db = SandboxCommerceDB.create_seeded()
    tools = ScopedSandboxToolExecutor(db, default_session_id="sess_sigkill")
    tools.dispatch(
        "execute_refund",
        "usr_44810",
        {"order_id": "ORD-901A", "reason": "开胶", "idempotency_key": "idem_sigkill_901a"},
        session_id="sess_sigkill",
        turn_index=2,
    )
    provider_path.write_text(json.dumps(db.snapshot_dict(), ensure_ascii=False), encoding="utf-8")

    # Hard kernel exit BEFORE saving ToolReceipt, BEFORE write #2 pickup, BEFORE SessionEnvelope CAS!
    os._exit(9)

asyncio.run(crash_mid_flight())
"""

    crashed_proc = subprocess.run(
        [sys.executable, "-c", child_crash_script, str(wal_db_path), str(provider_json_path)],
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert crashed_proc.returncode == 9, f"Unexpected stderr: {crashed_proc.stderr}"
    assert wal_db_path.is_file()
    assert provider_json_path.is_file()

    # Boot a SECOND completely fresh OS process to recover from disk WAL + provider snapshot
    recovery_script = """
import asyncio, json, sys
from pathlib import Path
from grounding_desk.sandbox import SandboxCommerceDB, ScopedSandboxToolExecutor
from grounding_desk.storage import DurableOperationLedger, OperationReconciler, SQLiteCASStore

wal_path = Path(sys.argv[1])
provider_path = Path(sys.argv[2])
summary_path = Path(sys.argv[3])

async def recover():
    db = SandboxCommerceDB.model_validate(json.loads(provider_path.read_text(encoding="utf-8")))
    # Even clear transient HTTP idempotency cache to simulate provider restart!
    db.idempotency_ledger.clear()
    tools = ScopedSandboxToolExecutor(db, default_session_id="sess_sigkill")

    async with SQLiteCASStore(wal_path) as store:
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        res = await reconciler.recover_and_reconcile("sess_sigkill", db, tools, store)
        env = await store.get_envelope("sess_sigkill")
        receipts = await store.list_receipts("sess_sigkill")
        ops = await reconciler.ledger.list_session_operations("sess_sigkill")
        out = {
            "converged": res.converged,
            "duplicate_effects": res.duplicate_effects,
            "orphan_receipts": res.orphan_receipts,
            "unresolved_states": res.unresolved_states,
            "provider_probes_matched": res.provider_probes_matched,
            "retried_dispatches": res.retried_dispatches,
            "side_effects": [se.tool_name for se in db.executed_side_effects],
            "any_duplicate_flag": any(se.is_duplicate_for_target for se in db.executed_side_effects),
            "final_state_version": env.state_version if env else None,
            "active_frame_cleared": (env.active_frame is None) if env else False,
            "stored_receipt_count": len(receipts),
            "op_statuses": [op.status.value for op in ops],
            "reply": res.final_reply_texts[0] if res.final_reply_texts else "",
        }
        summary_path.write_text(json.dumps(out, ensure_ascii=False), encoding="utf-8")

asyncio.run(recover())
"""

    rec_proc = subprocess.run(
        [
            sys.executable,
            "-c",
            recovery_script,
            str(wal_db_path),
            str(provider_json_path),
            str(summary_json_path),
        ],
        env=env_vars,
        capture_output=True,
        text=True,
        timeout=15,
    )
    assert rec_proc.returncode == 0, f"Recovery process failed: {rec_proc.stderr}"
    summary = json.loads(summary_json_path.read_text(encoding="utf-8"))
    assert summary["converged"] is True
    assert summary["duplicate_effects"] == 0
    assert summary["orphan_receipts"] == 0
    assert summary["unresolved_states"] == 0
    assert summary["provider_probes_matched"] == 1
    assert summary["retried_dispatches"] == 1
    assert summary["side_effects"] == ["execute_refund", "book_return_pickup"]
    assert summary["any_duplicate_flag"] is False
    assert summary["final_state_version"] == 3
    assert summary["active_frame_cleared"] is True
    assert summary["stored_receipt_count"] == 2
    assert summary["op_statuses"] == ["REPLY_DELIVERED", "REPLY_DELIVERED"]
    assert "RF-" in summary["reply"] and "PKP-" in summary["reply"]
