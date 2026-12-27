"""Tests for Durable Write-Ahead Operation Ledger & 4-Cut-Point Crash Reconciler (RQ3)."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from grounding_desk.contracts import (
    ConstraintAwareSlotEntry,
    DialogueFrame,
    FrameStatus,
    SlotSource,
)
from grounding_desk.sandbox import SandboxCommerceDB, ScopedSandboxToolExecutor
from grounding_desk.storage import (
    CrashCutPoint,
    CrashCutPointInjector,
    DurableOperationLedger,
    OperationLedgerState,
    OperationReconciler,
    SQLiteCASStore,
    SimulatedCrashError,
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

        # Provider DB ALREADY committed the refund, while session store has 0 receipts!
        assert len(db.executed_side_effects) == 1
        assert await store.list_receipts("sess_cut2") == []
        ops_mid = await reconciler.ledger.list_session_operations("sess_cut2")
        assert ops_mid[0].status == OperationLedgerState.DISPATCHED_UNCERTAIN

        # Wipe in-memory idempotency cache to verify reconciler still probes provider domain records!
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
    """Crash right after write #1 (execute_refund receipt saved) before write #2 (book_return_pickup)."""
    async with SQLiteCASStore(":memory:") as store:
        db = SandboxCommerceDB.create_seeded()
        tools = ScopedSandboxToolExecutor(db, default_session_id="sess_cut3_comp")
        ver, epoch = await _stage_confirmed_session(
            store, "sess_cut3_comp", "frm_cut3_comp", "return_refund", "ORD-901A"
        )
        reconciler = OperationReconciler(DurableOperationLedger(store=store))
        injector = CrashCutPointInjector(
            CrashCutPoint.CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS,
            target_step_index=0,  # Crash right between refund (step 0) and pickup (step 1)!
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

        # Step 0 refund committed, step 1 pickup not yet dispatched, session CAS still at v2
        assert len(db.executed_side_effects) == 1
        assert db.executed_side_effects[0].tool_name == "execute_refund"
        assert len(db.pickups) == 0
        env_mid = await store.get_envelope("sess_cut3_comp")
        assert env_mid is not None and env_mid.state_version == 2
        assert env_mid.active_frame is not None

        # Reconcile: keeps refund #1 without duplicating, executes pickup #2 once, commits CAS v3!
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
        assert len(rec.final_reply_texts) == 1
        assert "RF-" in rec.final_reply_texts[0]
        assert "PKP-" in rec.final_reply_texts[0]

        env_final = await store.get_envelope("sess_cut3_comp")
        assert env_final is not None and env_final.state_version == 3
        assert env_final.active_frame is None


async def test_cut_4_after_session_cas_before_reply_client_exact_confirm_retry() -> None:
    """Crash after SessionEnvelope CAS commit before reply reaches client; client retries exact turn."""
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

        # Everything in DB and SessionEnvelope CAS is already committed (v3), WAL at SESSION_COMMITTED
        assert len(db.executed_side_effects) == 1
        env_mid = await store.get_envelope("sess_cut4")
        assert env_mid is not None and env_mid.state_version == 3
        ops_mid = await reconciler.ledger.list_session_operations("sess_cut4")
        assert ops_mid[0].status == OperationLedgerState.SESSION_COMMITTED
        assert await store.list_messages("sess_cut4") == []

        # Client retries the exact same "确认提交" confirmation plan!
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
        assert "ORD-610E" in retry1.reply_text
        assert "RF-" in retry1.reply_text
        assert len(db.executed_side_effects) == 1

        # Second identical retry is also an instant idempotent replay with 1 persisted assistant message
        retry2 = await reconciler.execute_write_plan(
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
        assert retry2.replayed_from_ledger is True
        assert retry2.reply_text == retry1.reply_text
        assert len(db.executed_side_effects) == 1
        assert len(await store.list_messages("sess_cut4")) == 1


async def test_composite_partial_failure_transitions_to_compensated_failed() -> None:
    """Step 1 (execute_refund) succeeds while Step 2 (book_return_pickup) hits unsupported carrier."""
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

        incomplete = await reconciler.ledger.list_session_operations(
            "sess_comp_fail", only_incomplete=True
        )
        assert incomplete == []


async def test_100_chaos_crash_trials_and_saved_report_invariants() -> None:
    report = await run_chaos_crash_recovery_benchmark_async(num_trials=100, seed=42)
    assert report["total_trials"] == 100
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

    report_path = (
        Path(__file__).resolve().parents[1]
        / "src"
        / "grounding_desk"
        / "reports"
        / "crash_recovery.json"
    )
    assert report_path.is_file()
    saved = json.loads(report_path.read_text(encoding="utf-8"))
    assert saved["total_trials"] == 100
    assert saved["duplicate_effects"] == 0
    assert saved["orphan_receipts"] == 0
    assert saved["unresolved_states"] == 0
    assert saved["recovery_rate"] == 1.0
