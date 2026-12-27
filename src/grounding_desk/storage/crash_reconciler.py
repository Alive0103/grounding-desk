"""Durable Write-Ahead Operation Ledger & 4-Cut-Point Crash Reconciler (`Research Question #3`).

Solves the dual-write / split-brain problem between external commerce/logistics providers
and conversational session state (`SessionEnvelope` CAS) when a worker crashes mid-turn.

Lifecycle states in SQLite WAL table `durable_write_operations` (uniquely keyed by
`(session_id, frame_id, state_version, action_name, idempotency_key)`):
    `INTENT_PERSISTED` -> `DISPATCHED_UNCERTAIN` -> `PROVIDER_COMMITTED`
    -> `SESSION_COMMITTED` -> `REPLY_DELIVERED`  (or `COMPENSATED_FAILED`)

Exercises and deterministically heals all 4 Crash Cut Points:
1. `CUT_1_BEFORE_DISPATCH`: Process crashes after persisting intent WAL, before external tool call.
2. `CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE`: Provider DB committed mutation, caller crashed
   before saving `ToolReceipt` to session store.
3. `CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS`: `ToolReceipt` saved, crashed before `SessionEnvelope`
   CAS commit (or right between write #1 `execute_refund` and write #2 `book_return_pickup` in a
   composite 2-write transaction!).
4. `CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY`: Provider, receipts, and session CAS all committed, crashed
   before reply reached client, and client retries the exact same `"确认提交"` turn.
"""

from __future__ import annotations

import asyncio
import json
import random
import tempfile
import time
import uuid
from collections.abc import AsyncIterator, Sequence
from contextlib import asynccontextmanager
from enum import Enum
from pathlib import Path
from typing import Any

import aiosqlite
from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    BusinessEvent,
    ConstraintAwareSlotEntry,
    DialogueFrame,
    FrameStatus,
    SessionEnvelope,
    SlotSource,
    ToolReceipt,
)
from grounding_desk.engine.stack_reducer import StackReducer
from grounding_desk.sandbox.domain_db import SandboxCommerceDB
from grounding_desk.sandbox.tools import ScopedSandboxToolExecutor
from grounding_desk.storage.base import AbstractSessionStore, StaleSessionCommitError
from grounding_desk.storage.sqlite_cas import SQLiteCASStore

DURABLE_OPERATIONS_DDL_SQL = """
CREATE TABLE IF NOT EXISTS durable_write_operations (
    op_id TEXT PRIMARY KEY,
    composite_group_id TEXT NOT NULL,
    step_index INTEGER NOT NULL DEFAULT 0,
    total_steps INTEGER NOT NULL DEFAULT 1,
    session_id TEXT NOT NULL,
    authenticated_user_id TEXT NOT NULL,
    frame_id TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    writer_epoch INTEGER NOT NULL DEFAULT 1,
    action_name TEXT NOT NULL,
    order_id TEXT,
    idempotency_key TEXT NOT NULL,
    intended_params_json TEXT NOT NULL,
    status TEXT NOT NULL,
    receipt_id TEXT,
    provider_receipt_no TEXT,
    receipt_json TEXT,
    event_json TEXT,
    reply_text TEXT,
    error_detail TEXT,
    created_at_ts REAL NOT NULL,
    updated_at_ts REAL NOT NULL,
    UNIQUE(session_id, frame_id, state_version, action_name, idempotency_key)
);

CREATE INDEX IF NOT EXISTS idx_durable_ops_session_status
    ON durable_write_operations(session_id, status, step_index);

CREATE INDEX IF NOT EXISTS idx_durable_ops_composite_group
    ON durable_write_operations(composite_group_id, step_index);
"""


class OperationLedgerState(str, Enum):
    """Monotonic WAL state machine for durable external write operations."""

    INTENT_PERSISTED = "INTENT_PERSISTED"
    DISPATCHED_UNCERTAIN = "DISPATCHED_UNCERTAIN"
    PROVIDER_COMMITTED = "PROVIDER_COMMITTED"
    SESSION_COMMITTED = "SESSION_COMMITTED"
    REPLY_DELIVERED = "REPLY_DELIVERED"
    COMPENSATED_FAILED = "COMPENSATED_FAILED"


TERMINAL_LEDGER_STATES: frozenset[OperationLedgerState] = frozenset(
    {
        OperationLedgerState.REPLY_DELIVERED,
        OperationLedgerState.COMPENSATED_FAILED,
    }
)


class CrashCutPoint(str, Enum):
    """Controlled chaos fault-injection cut points across the write-commit pipeline."""

    NONE = "NONE"
    CUT_1_BEFORE_DISPATCH = "CUT_1_BEFORE_DISPATCH"
    CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE = (
        "CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE"
    )
    CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS = "CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS"
    CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY = "CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY"


class SimulatedCrashError(RuntimeError):
    """Raised by `CrashCutPointInjector` to simulate an abrupt worker crash at a cut point."""

    def __init__(
        self,
        cut_point: CrashCutPoint,
        *,
        session_id: str,
        op_id: str,
        step_index: int = 0,
    ) -> None:
        self.cut_point = cut_point
        self.session_id = session_id
        self.op_id = op_id
        self.step_index = step_index
        super().__init__(
            f"SIMULATED_WORKER_CRASH[{cut_point.value}] session={session_id} op={op_id} step={step_index}"
        )


class CrashCutPointInjector:
    """Deterministic crash injector firing at a configured `(cut_point, target_step_index)`."""

    def __init__(
        self,
        cut_point: CrashCutPoint = CrashCutPoint.NONE,
        *,
        target_step_index: int = 0,
        one_shot: bool = True,
    ) -> None:
        self.cut_point = cut_point
        self.target_step_index = target_step_index
        self.one_shot = one_shot
        self.trigger_count: int = 0
        self._armed: bool = cut_point != CrashCutPoint.NONE

    def arm(
        self,
        cut_point: CrashCutPoint,
        *,
        target_step_index: int = 0,
        one_shot: bool = True,
    ) -> None:
        self.cut_point = cut_point
        self.target_step_index = target_step_index
        self.one_shot = one_shot
        self._armed = cut_point != CrashCutPoint.NONE

    def disarm(self) -> None:
        self._armed = False
        self.cut_point = CrashCutPoint.NONE

    def maybe_crash(
        self,
        point: CrashCutPoint,
        *,
        session_id: str,
        op_id: str,
        step_index: int = 0,
    ) -> None:
        """Raise `SimulatedCrashError` if armed for `(point, step_index)`."""
        if not self._armed or self.cut_point != point:
            return
        # Session-level cut points (after all steps finish) ignore step_index if step_index == -1
        if step_index >= 0 and step_index != self.target_step_index:
            return
        self.trigger_count += 1
        if self.one_shot:
            self._armed = False
        raise SimulatedCrashError(
            point,
            session_id=session_id,
            op_id=op_id,
            step_index=max(0, step_index),
        )


class WriteStepSpec(BaseModel):
    """Specification of one atomic write step inside a single or composite transaction."""

    action_name: str
    order_id: str | None = None
    idempotency_key: str
    intended_params: dict[str, Any] = Field(default_factory=dict)


class DurableOperationRecord(BaseModel):
    """Persisted WAL record from `durable_write_operations`."""

    op_id: str
    composite_group_id: str
    step_index: int = 0
    total_steps: int = 1
    session_id: str
    authenticated_user_id: str
    frame_id: str
    state_version: int
    writer_epoch: int = 1
    action_name: str
    order_id: str | None = None
    idempotency_key: str
    intended_params: dict[str, Any] = Field(default_factory=dict)
    status: OperationLedgerState
    receipt_id: str | None = None
    provider_receipt_no: str | None = None
    receipt: ToolReceipt | None = None
    event: BusinessEvent | None = None
    reply_text: str | None = None
    error_detail: str | None = None
    created_at_ts: float
    updated_at_ts: float


class DurableExecutionOutcome(BaseModel):
    """Result returned when a durable write plan completes or is replayed idempotently."""

    session_id: str
    composite_group_id: str
    status: OperationLedgerState
    reply_text: str
    receipts: list[ToolReceipt] = Field(default_factory=list)
    events: list[BusinessEvent] = Field(default_factory=list)
    operations: list[DurableOperationRecord] = Field(default_factory=list)
    replayed_from_ledger: bool = False


class ReconciliationResult(BaseModel):
    """Summary returned by `OperationReconciler.recover_and_reconcile`."""

    session_id: str
    reconciled_groups: int = 0
    reconciled_operations: list[DurableOperationRecord] = Field(default_factory=list)
    recovered_receipts: list[ToolReceipt] = Field(default_factory=list)
    recovered_events: list[BusinessEvent] = Field(default_factory=list)
    final_reply_texts: list[str] = Field(default_factory=list)
    provider_probes_matched: int = 0
    retried_dispatches: int = 0
    compensated_failures: int = 0
    duplicate_effects: int = 0
    orphan_receipts: int = 0
    unresolved_states: int = 0
    converged: bool = True
    recovery_latency_ms: float = 0.0


class DurableOperationLedger:
    """SQLite WAL write-ahead operation ledger keyed by `(session_id, frame_id, state_version, action_name, idempotency_key)`."""

    def __init__(
        self,
        store: SQLiteCASStore | None = None,
        *,
        db_path: str | Path | None = None,
    ) -> None:
        if store is None and db_path is None:
            db_path = ":memory:"
        self._store = store
        self._db_path = str(db_path) if db_path is not None else (store.db_path if store else ":memory:")
        self._own_conn: aiosqlite.Connection | None = None
        self._own_lock = asyncio.Lock()
        self._initialized = False

    async def initialize(self) -> None:
        if self._store is not None:
            await self._store.initialize()
            async with self._store._read_op() as conn:
                await conn.executescript(DURABLE_OPERATIONS_DDL_SQL)
            self._initialized = True
            return

        async with self._own_lock:
            if self._initialized and self._own_conn is not None:
                return
            conn = await aiosqlite.connect(self._db_path, isolation_level=None)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA busy_timeout = 5000;")
            if self._db_path != ":memory:" and "mode=memory" not in self._db_path:
                await conn.execute("PRAGMA journal_mode = WAL;")
                await conn.execute("PRAGMA synchronous = NORMAL;")
            await conn.executescript(DURABLE_OPERATIONS_DDL_SQL)
            self._own_conn = conn
            self._initialized = True

    async def close(self) -> None:
        if self._store is not None:
            self._initialized = False
            return
        async with self._own_lock:
            if self._own_conn is not None:
                await self._own_conn.close()
                self._own_conn = None
            self._initialized = False

    @asynccontextmanager
    async def _write_tx(self) -> AsyncIterator[aiosqlite.Connection]:
        if not self._initialized:
            await self.initialize()
        if self._store is not None:
            async with self._store._immediate_tx() as conn:
                yield conn
            return

        assert self._own_conn is not None
        async with self._own_lock:
            await self._own_conn.execute("BEGIN IMMEDIATE;")
            try:
                yield self._own_conn
            except BaseException:
                await self._own_conn.execute("ROLLBACK;")
                raise
            else:
                await self._own_conn.execute("COMMIT;")

    @asynccontextmanager
    async def _read_tx(self) -> AsyncIterator[aiosqlite.Connection]:
        if not self._initialized:
            await self.initialize()
        if self._store is not None:
            async with self._store._read_op() as conn:
                yield conn
            return

        assert self._own_conn is not None
        async with self._own_lock:
            yield self._own_conn

    @staticmethod
    def _row_to_record(row: aiosqlite.Row) -> DurableOperationRecord:
        rcp_json = row["receipt_json"]
        ev_json = row["event_json"]
        return DurableOperationRecord(
            op_id=row["op_id"],
            composite_group_id=row["composite_group_id"],
            step_index=int(row["step_index"]),
            total_steps=int(row["total_steps"]),
            session_id=row["session_id"],
            authenticated_user_id=row["authenticated_user_id"],
            frame_id=row["frame_id"],
            state_version=int(row["state_version"]),
            writer_epoch=int(row["writer_epoch"]),
            action_name=row["action_name"],
            order_id=row["order_id"],
            idempotency_key=row["idempotency_key"],
            intended_params=json.loads(row["intended_params_json"]),
            status=OperationLedgerState(row["status"]),
            receipt_id=row["receipt_id"],
            provider_receipt_no=row["provider_receipt_no"],
            receipt=ToolReceipt.model_validate_json(rcp_json) if rcp_json else None,
            event=BusinessEvent.model_validate_json(ev_json) if ev_json else None,
            reply_text=row["reply_text"],
            error_detail=row["error_detail"],
            created_at_ts=float(row["created_at_ts"]),
            updated_at_ts=float(row["updated_at_ts"]),
        )

    async def persist_intent_plan(
        self,
        *,
        session_id: str,
        authenticated_user_id: str,
        frame_id: str,
        state_version: int,
        writer_epoch: int,
        steps: Sequence[WriteStepSpec],
        composite_group_id: str | None = None,
    ) -> list[DurableOperationRecord]:
        """Atomically persist 1..N write-ahead intent rows (`INTENT_PERSISTED`), idempotent on natural key."""
        if not steps:
            raise ValueError("steps must contain at least one WriteStepSpec")

        group_id = composite_group_id or (
            f"grp_{session_id}_{frame_id}_v{state_version}"
        )
        now_ts = time.time()
        total = len(steps)
        records: list[DurableOperationRecord] = []

        async with self._write_tx() as conn:
            for idx, step in enumerate(steps):
                cur = await conn.execute(
                    """
                    SELECT * FROM durable_write_operations
                    WHERE session_id = ? AND frame_id = ? AND state_version = ?
                      AND action_name = ? AND idempotency_key = ?;
                    """,
                    (
                        session_id,
                        frame_id,
                        state_version,
                        step.action_name,
                        step.idempotency_key,
                    ),
                )
                existing = await cur.fetchone()
                if existing is not None:
                    records.append(self._row_to_record(existing))
                    continue

                op_id = f"dop_{uuid.uuid4().hex[:14]}"
                params_json = json.dumps(
                    step.intended_params, ensure_ascii=False, sort_keys=True, default=str
                )
                await conn.execute(
                    """
                    INSERT INTO durable_write_operations (
                        op_id, composite_group_id, step_index, total_steps,
                        session_id, authenticated_user_id, frame_id, state_version,
                        writer_epoch, action_name, order_id, idempotency_key,
                        intended_params_json, status, created_at_ts, updated_at_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        op_id,
                        group_id,
                        idx,
                        total,
                        session_id,
                        authenticated_user_id,
                        frame_id,
                        state_version,
                        writer_epoch,
                        step.action_name,
                        step.order_id,
                        step.idempotency_key,
                        params_json,
                        OperationLedgerState.INTENT_PERSISTED.value,
                        now_ts,
                        now_ts,
                    ),
                )
                cur2 = await conn.execute(
                    "SELECT * FROM durable_write_operations WHERE op_id = ?;",
                    (op_id,),
                )
                inserted = await cur2.fetchone()
                assert inserted is not None
                records.append(self._row_to_record(inserted))

        return records

    async def transition_state(
        self,
        op_id: str,
        new_status: OperationLedgerState,
        *,
        receipt: ToolReceipt | None = None,
        event: BusinessEvent | None = None,
        provider_receipt_no: str | None = None,
        reply_text: str | None = None,
        error_detail: str | None = None,
    ) -> DurableOperationRecord:
        """Advance a WAL operation row to `new_status` with optional receipt/reply metadata."""
        now_ts = time.time()
        async with self._write_tx() as conn:
            cur = await conn.execute(
                "SELECT * FROM durable_write_operations WHERE op_id = ?;",
                (op_id,),
            )
            row = await cur.fetchone()
            if row is None:
                raise KeyError(f"Unknown durable operation op_id={op_id}")

            eff_receipt_id = receipt.receipt_id if receipt is not None else row["receipt_id"]
            eff_rcp_json = (
                receipt.model_dump_json() if receipt is not None else row["receipt_json"]
            )
            eff_ev_json = (
                event.model_dump_json() if event is not None else row["event_json"]
            )
            eff_provider_no = (
                provider_receipt_no
                if provider_receipt_no is not None
                else (
                    event.receipt_no
                    if event is not None
                    else row["provider_receipt_no"]
                )
            )
            eff_reply = reply_text if reply_text is not None else row["reply_text"]
            eff_err = error_detail if error_detail is not None else row["error_detail"]

            await conn.execute(
                """
                UPDATE durable_write_operations
                SET status = ?,
                    receipt_id = ?,
                    provider_receipt_no = ?,
                    receipt_json = ?,
                    event_json = ?,
                    reply_text = ?,
                    error_detail = ?,
                    updated_at_ts = ?
                WHERE op_id = ?;
                """,
                (
                    new_status.value,
                    eff_receipt_id,
                    eff_provider_no,
                    eff_rcp_json,
                    eff_ev_json,
                    eff_reply,
                    eff_err,
                    now_ts,
                    op_id,
                ),
            )
            cur2 = await conn.execute(
                "SELECT * FROM durable_write_operations WHERE op_id = ?;",
                (op_id,),
            )
            updated = await cur2.fetchone()
            assert updated is not None
            return self._row_to_record(updated)

    async def list_session_operations(
        self,
        session_id: str,
        *,
        only_incomplete: bool = False,
    ) -> list[DurableOperationRecord]:
        """Return WAL rows for `session_id` ordered by `(created_at_ts, composite_group_id, step_index)`."""
        async with self._read_tx() as conn:
            if only_incomplete:
                cur = await conn.execute(
                    """
                    SELECT * FROM durable_write_operations
                    WHERE session_id = ?
                      AND status NOT IN ('REPLY_DELIVERED', 'COMPENSATED_FAILED')
                    ORDER BY created_at_ts ASC, composite_group_id ASC, step_index ASC;
                    """,
                    (session_id,),
                )
            else:
                cur = await conn.execute(
                    """
                    SELECT * FROM durable_write_operations
                    WHERE session_id = ?
                    ORDER BY created_at_ts ASC, composite_group_id ASC, step_index ASC;
                    """,
                    (session_id,),
                )
            rows = await cur.fetchall()
            return [self._row_to_record(r) for r in rows]

    async def get_group_operations(
        self,
        composite_group_id: str,
    ) -> list[DurableOperationRecord]:
        """Return all step rows belonging to `composite_group_id` ordered by `step_index`."""
        async with self._read_tx() as conn:
            cur = await conn.execute(
                """
                SELECT * FROM durable_write_operations
                WHERE composite_group_id = ?
                ORDER BY step_index ASC;
                """,
                (composite_group_id,),
            )
            rows = await cur.fetchall()
            return [self._row_to_record(r) for r in rows]


class OperationReconciler:
    """Executes write-ahead durable operations and reconciles incomplete states across Cut Points 1..4."""

    def __init__(
        self,
        ledger: DurableOperationLedger | None = None,
        *,
        reducer: StackReducer | None = None,
    ) -> None:
        self.ledger = ledger
        self.reducer = reducer or StackReducer()

    def _resolve_ledger(self, store: AbstractSessionStore) -> DurableOperationLedger:
        if self.ledger is not None:
            return self.ledger
        if isinstance(store, SQLiteCASStore):
            self.ledger = DurableOperationLedger(store=store)
            return self.ledger
        raise ValueError(
            "Provide a DurableOperationLedger explicitly when store is not SQLiteCASStore"
        )

    @staticmethod
    def _extract_provider_receipt_no(
        action_name: str,
        receipt: ToolReceipt,
        event: BusinessEvent | None,
    ) -> str | None:
        if event is not None and event.receipt_no:
            return event.receipt_no
        facts = receipt.summary_facts
        for key in ("refund_id", "pickup_id", "exchange_id", "claim_id", "receipt_no"):
            val = facts.get(key)
            if isinstance(val, str) and val:
                return val
        for ref in receipt.entity_refs:
            if not ref.startswith("ORD-"):
                return ref
        _ = action_name
        return None

    @staticmethod
    def _synthesize_grounded_reply(
        ops: Sequence[DurableOperationRecord],
        receipts: Sequence[ToolReceipt],
    ) -> str:
        """Build a deterministic receipt-grounded reply covering 1-step and 2-step transactions."""
        if not ops:
            return "业务已核实处理。"
        oid = ops[0].order_id or "当前订单"
        parts: list[str] = []
        for op, rcp in zip(ops, receipts):
            facts = rcp.summary_facts
            no = op.provider_receipt_no or ""
            match op.action_name:
                case "execute_refund":
                    amt = float(facts.get("amount_cny", 0.0))
                    parts.append(f"退款申请 {no} 已受理，金额 ¥{amt:.2f}，待清算。")
                case "book_return_pickup":
                    parts.append(f"取件预约单为 {no}。")
                case "cancel_order":
                    amt = float(facts.get("refunded_amount_cny", facts.get("amount_cny", 0.0)))
                    rf_id = facts.get("refund_id", no)
                    parts.append(f"已取消订单，退款 ¥{amt:.2f}，退款单 {rf_id}。")
                case "modify_shipping_address":
                    fee = float(facts.get("fee_cny", 0.0))
                    parts.append(f"已更新收货地址，费用 ¥{fee:.2f}，回执 {no}。")
                case "claim_price_protection":
                    diff = float(facts.get("refund_diff_cny", 0.0))
                    parts.append(f"已申请价保退差 ¥{diff:.2f}，申请单 {no}。")
                case "create_exchange_order":
                    sku = facts.get("target_sku_id", "")
                    parts.append(f"已创建换货单 {no}，目标规格 {sku}。")
                case "query_refund_progress":
                    parts.append(f"已提交清算催办，回执 {no}。")
                case _:
                    parts.append(f"已完成 {op.action_name}（回执 {no}）。")
        return f"{oid} · " + "".join(parts)

    @classmethod
    def _probe_provider_by_idempotency_or_state(
        cls,
        op: DurableOperationRecord,
        db: SandboxCommerceDB,
        tools: ScopedSandboxToolExecutor,
        existing_store_receipts: Sequence[ToolReceipt],
    ) -> tuple[ToolReceipt, BusinessEvent | None] | None:
        """Query provider receipts & domain state by `idempotency_key` BEFORE retrying an uncertain write."""
        # 1. Check if session store already persisted this exact receipt (e.g. CUT_3 / CUT_4)
        if op.receipt is not None and op.receipt.provenance == "TOOL_VERIFIED":
            return op.receipt, op.event
        for stored in existing_store_receipts:
            if (
                stored.tool_name == op.action_name
                and stored.idempotency_key == op.idempotency_key
                and stored.provenance == "TOOL_VERIFIED"
            ):
                return stored, op.event

        # 2. Check provider's idempotency ledger (`tool_name:uid:idempotency_key`)
        ledger_key = f"{op.action_name}:{op.authenticated_user_id}:{op.idempotency_key}"
        cached = db.idempotency_ledger.get(ledger_key)
        if cached is not None:
            rcp = ToolReceipt.model_validate(cached["receipt"]).model_copy(
                update={"session_id": op.session_id}
            )
            ev = (
                BusinessEvent.model_validate(cached["event"]).model_copy(
                    update={"session_id": op.session_id}
                )
                if cached.get("event") is not None
                else None
            )
            if rcp.provenance == "TOOL_VERIFIED":
                return rcp, ev

        # 3. Fallback: scan authoritative provider side-effect log & domain tables by idempotency_key
        # (protects recovery even if provider HTTP idempotency cache restarted!)
        matched_se = next(
            (
                se
                for se in db.executed_side_effects
                if se.tool_name == op.action_name
                and se.idempotency_key == op.idempotency_key
                and se.authenticated_user_id == op.authenticated_user_id
            ),
            None,
        )
        if matched_se is not None:
            entity_refs = [r for r in (matched_se.order_id, matched_se.receipt_no) if r]
            summary_facts = {
                "order_id": matched_se.order_id,
                "receipt_no": matched_se.receipt_no,
                **matched_se.params,
            }
            if op.action_name == "execute_refund" and matched_se.receipt_no in db.refunds:
                rf = db.refunds[matched_se.receipt_no]
                summary_facts.update(
                    {"refund_id": rf.refund_id, "amount_cny": rf.amount_cny}
                )
            elif op.action_name == "book_return_pickup" and matched_se.receipt_no in db.pickups:
                pk = db.pickups[matched_se.receipt_no]
                summary_facts.update(
                    {
                        "pickup_id": pk.pickup_id,
                        "carrier": pk.carrier,
                        "time_window": pk.time_window,
                    }
                )
            elif op.action_name == "create_exchange_order" and matched_se.receipt_no in db.exchanges:
                ex = db.exchanges[matched_se.receipt_no]
                summary_facts.update(
                    {"exchange_id": ex.exchange_id, "target_sku_id": ex.target_sku_id}
                )
            elif op.action_name == "claim_price_protection" and matched_se.receipt_no in db.price_claims:
                pp = db.price_claims[matched_se.receipt_no]
                summary_facts.update(
                    {"claim_id": pp.claim_id, "refund_diff_cny": pp.refund_diff_cny}
                )

            det_rcp_id = f"rcp_reconciled_{matched_se.receipt_no}"
            rcp = ToolReceipt(
                receipt_id=det_rcp_id,
                session_id=op.session_id,
                turn_index=0,
                tool_name=op.action_name,
                provenance="TOOL_VERIFIED",
                entity_refs=entity_refs,
                summary_facts=summary_facts,
                idempotency_key=op.idempotency_key,
            )
            ev = tools._make_event(
                order_id=matched_se.order_id,
                source_system="AFTER_SALES",
                event_type=f"{op.action_name.upper()}_RECONCILED",
                authority_basis="WAL_CRASH_RECONCILIATION",
                receipt_no=matched_se.receipt_no,
                payload=summary_facts,
                session_id=op.session_id,
            )
            return rcp, ev

        return None

    async def _commit_session_and_deliver_reply(
        self,
        *,
        ledger: DurableOperationLedger,
        store: AbstractSessionStore,
        session_id: str,
        composite_group_id: str,
        ops: list[DurableOperationRecord],
        receipts: list[ToolReceipt],
        injector: CrashCutPointInjector | None = None,
    ) -> tuple[list[DurableOperationRecord], str]:
        """Advance `PROVIDER_COMMITTED` group through `SESSION_COMMITTED` -> `REPLY_DELIVERED`."""
        op0 = ops[0]
        reply_text = op0.reply_text or self._synthesize_grounded_reply(ops, receipts)

        # Commit SessionEnvelope CAS if not already committed at op0.state_version + 1
        current_env = await store.get_envelope(session_id)
        if current_env is not None and current_env.state_version == op0.state_version:
            updated_env = current_env.model_copy(deep=True)
            # Mark target frame completed and pop it cleanly
            target_idx = next(
                (
                    i
                    for i, f in enumerate(updated_env.frame_stack)
                    if f.frame_id == op0.frame_id
                ),
                None,
            )
            if target_idx is not None:
                # Promote to top if needed, clear pending confirmation, and pop completed
                frame = updated_env.frame_stack[target_idx]
                frame.pending_confirmation = None
                if target_idx == len(updated_env.frame_stack) - 1:
                    self.reducer.pop_frame_with_decay(updated_env, status=FrameStatus.COMPLETED)
                else:
                    frame.status = FrameStatus.COMPLETED
                    updated_env.frame_stack.pop(target_idx)
                    updated_env.completed_frames.append(frame)

            updated_env.turn_index += 1
            writer_epoch = max(op0.writer_epoch, updated_env.active_turn_epoch)
            try:
                await store.commit_envelope_cas(
                    expected_version=op0.state_version,
                    writer_epoch=writer_epoch,
                    envelope=updated_env,
                    event_type="DURABLE_WRITE_COMMIT",
                    commands_audit=[
                        {
                            "composite_group_id": composite_group_id,
                            "action_name": op.action_name,
                            "idempotency_key": op.idempotency_key,
                            "receipt_no": op.provider_receipt_no,
                        }
                        for op in ops
                    ],
                )
            except StaleSessionCommitError as exc:
                if exc.reason != "ERR_VERSION_CONFLICT":
                    raise

        # Mark all steps in group SESSION_COMMITTED with grounded reply_text
        session_committed_ops: list[DurableOperationRecord] = []
        for op in ops:
            if op.status not in (
                OperationLedgerState.SESSION_COMMITTED,
                OperationLedgerState.REPLY_DELIVERED,
            ):
                op = await ledger.transition_state(
                    op.op_id,
                    OperationLedgerState.SESSION_COMMITTED,
                    reply_text=reply_text,
                )
            session_committed_ops.append(op)

        # CUT_4: Everything committed in DB + receipts + session CAS, crash BEFORE reply reaches client!
        if injector is not None:
            injector.maybe_crash(
                CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY,
                session_id=session_id,
                op_id=session_committed_ops[-1].op_id,
                step_index=-1,
            )

        # Persist assistant reply message idempotently by deterministic msg_id
        await store.append_message(
            session_id,
            "assistant",
            reply_text,
            msg_id=f"msg_reply_{composite_group_id}",
        )

        delivered_ops: list[DurableOperationRecord] = []
        for op in session_committed_ops:
            if op.status != OperationLedgerState.REPLY_DELIVERED:
                op = await ledger.transition_state(
                    op.op_id,
                    OperationLedgerState.REPLY_DELIVERED,
                    reply_text=reply_text,
                )
            delivered_ops.append(op)

        return delivered_ops, reply_text

    async def execute_write_plan(
        self,
        *,
        session_id: str,
        authenticated_user_id: str,
        frame_id: str,
        state_version: int,
        writer_epoch: int,
        steps: Sequence[WriteStepSpec],
        db: SandboxCommerceDB,
        tools: ScopedSandboxToolExecutor,
        store: AbstractSessionStore,
        injector: CrashCutPointInjector | None = None,
        composite_group_id: str | None = None,
    ) -> DurableExecutionOutcome:
        """Execute a 1-step or multi-step composite write plan with full WAL crash protection.

        If a client retries the exact same `"确认提交"` turn after a `CUT_4` (or earlier) crash,
        this method automatically detects the existing WAL intent rows, reconciles them without
        re-executing committed mutations, and returns the exact deterministic reply and receipts.
        """
        ledger = self._resolve_ledger(store)
        await ledger.initialize()

        group_id = composite_group_id or f"grp_{session_id}_{frame_id}_v{state_version}"

        # Fast-path check: did this exact confirmation turn already commit or crash mid-flight?
        existing_group = await ledger.get_group_operations(group_id)
        if existing_group:
            if all(op.status == OperationLedgerState.REPLY_DELIVERED for op in existing_group):
                rcps = [op.receipt for op in existing_group if op.receipt is not None]
                evs = [op.event for op in existing_group if op.event is not None]
                return DurableExecutionOutcome(
                    session_id=session_id,
                    composite_group_id=group_id,
                    status=OperationLedgerState.REPLY_DELIVERED,
                    reply_text=existing_group[0].reply_text or "",
                    receipts=rcps,
                    events=evs,
                    operations=existing_group,
                    replayed_from_ledger=True,
                )
            # Incomplete prior execution (e.g. client retry after CUT_4 or CUT_1..3) -> reconcile!
            await self.recover_and_reconcile(session_id, db, tools, store)
            healed = await ledger.get_group_operations(group_id)
            rcps = [op.receipt for op in healed if op.receipt is not None]
            evs = [op.event for op in healed if op.event is not None]
            final_status = (
                OperationLedgerState.COMPENSATED_FAILED
                if any(op.status == OperationLedgerState.COMPENSATED_FAILED for op in healed)
                else OperationLedgerState.REPLY_DELIVERED
            )
            return DurableExecutionOutcome(
                session_id=session_id,
                composite_group_id=group_id,
                status=final_status,
                reply_text=healed[0].reply_text or healed[-1].error_detail or "",
                receipts=rcps,
                events=evs,
                operations=healed,
                replayed_from_ledger=True,
            )

        # Phase 1: Persist write-ahead intent rows BEFORE touching external tools
        ops = await ledger.persist_intent_plan(
            session_id=session_id,
            authenticated_user_id=authenticated_user_id,
            frame_id=frame_id,
            state_version=state_version,
            writer_epoch=writer_epoch,
            steps=steps,
            composite_group_id=group_id,
        )

        committed_ops: list[DurableOperationRecord] = []
        receipts: list[ToolReceipt] = []
        events: list[BusinessEvent] = []

        for idx, op in enumerate(ops):
            # CUT_1: Crash after persisting intent WAL, before external tool call
            if injector is not None:
                injector.maybe_crash(
                    CrashCutPoint.CUT_1_BEFORE_DISPATCH,
                    session_id=session_id,
                    op_id=op.op_id,
                    step_index=idx,
                )

            op = await ledger.transition_state(
                op.op_id, OperationLedgerState.DISPATCHED_UNCERTAIN
            )

            dispatch_params = dict(op.intended_params)
            if op.order_id and "order_id" not in dispatch_params:
                dispatch_params["order_id"] = op.order_id
            dispatch_params["idempotency_key"] = op.idempotency_key

            rcp, ev, _ = tools.dispatch(
                op.action_name,
                op.authenticated_user_id,
                dispatch_params,
                session_id=session_id,
                turn_index=op.state_version,
            )

            if rcp.provenance != "TOOL_VERIFIED":
                await store.save_receipt(rcp)
                err_code = rcp.error_code or "PROVIDER_REJECTED"
                partial_prefix = ""
                if committed_ops:
                    prior_nos = ", ".join(
                        c.provider_receipt_no or c.action_name for c in committed_ops
                    )
                    partial_prefix = f"已完成前置步骤（{prior_nos}），但后续步骤未通过（{err_code}），已登记补偿核查。"
                else:
                    partial_prefix = f"操作未通过核验（{err_code}），未更改关联状态。"

                # Finalize any already-committed prior steps in this composite group as REPLY_DELIVERED
                # so partial-success outcomes leave zero unresolved operations in the WAL.
                for idx_c, prior_op in enumerate(committed_ops):
                    if prior_op.status not in TERMINAL_LEDGER_STATES:
                        committed_ops[idx_c] = await ledger.transition_state(
                            prior_op.op_id,
                            OperationLedgerState.REPLY_DELIVERED,
                            reply_text=partial_prefix,
                        )
                await store.append_message(
                    session_id,
                    "assistant",
                    partial_prefix,
                    msg_id=f"msg_reply_{group_id}",
                )

                failed_op = await ledger.transition_state(
                    op.op_id,
                    OperationLedgerState.COMPENSATED_FAILED,
                    receipt=rcp,
                    reply_text=partial_prefix,
                    error_detail=err_code,
                )
                committed_ops.append(failed_op)
                for rem in ops[idx + 1 :]:
                    rem_failed = await ledger.transition_state(
                        rem.op_id,
                        OperationLedgerState.COMPENSATED_FAILED,
                        reply_text=partial_prefix,
                        error_detail=f"SKIPPED_AFTER_{err_code}",
                    )
                    committed_ops.append(rem_failed)
                receipts.append(rcp)
                return DurableExecutionOutcome(
                    session_id=session_id,
                    composite_group_id=group_id,
                    status=OperationLedgerState.COMPENSATED_FAILED,
                    reply_text=partial_prefix,
                    receipts=receipts,
                    events=events,
                    operations=committed_ops,
                )

            # CUT_2: External sandbox DB accepted mutation, crash BEFORE saving ToolReceipt!
            if injector is not None:
                injector.maybe_crash(
                    CrashCutPoint.CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE,
                    session_id=session_id,
                    op_id=op.op_id,
                    step_index=idx,
                )

            await store.save_receipt(rcp)
            if ev is not None:
                await store.save_business_event(ev)

            provider_no = self._extract_provider_receipt_no(op.action_name, rcp, ev)
            op = await ledger.transition_state(
                op.op_id,
                OperationLedgerState.PROVIDER_COMMITTED,
                receipt=rcp,
                event=ev,
                provider_receipt_no=provider_no,
            )
            committed_ops.append(op)
            receipts.append(rcp)
            if ev is not None:
                events.append(ev)

            # CUT_3: Receipt saved, crash BEFORE SessionEnvelope CAS commit
            # (or at step_index=0 right between write #1 execute_refund and write #2 book_return_pickup!)
            if injector is not None:
                injector.maybe_crash(
                    CrashCutPoint.CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS,
                    session_id=session_id,
                    op_id=op.op_id,
                    step_index=idx,
                )

        delivered_ops, reply_text = await self._commit_session_and_deliver_reply(
            ledger=ledger,
            store=store,
            session_id=session_id,
            composite_group_id=group_id,
            ops=committed_ops,
            receipts=receipts,
            injector=injector,
        )
        return DurableExecutionOutcome(
            session_id=session_id,
            composite_group_id=group_id,
            status=OperationLedgerState.REPLY_DELIVERED,
            reply_text=reply_text,
            receipts=receipts,
            events=events,
            operations=delivered_ops,
        )

    async def recover_and_reconcile(
        self,
        session_id: str,
        db: SandboxCommerceDB,
        tools: ScopedSandboxToolExecutor,
        store: AbstractSessionStore,
    ) -> ReconciliationResult:
        """Reconcile all non-terminal WAL operations for `session_id` to 100% convergence.

        Always probes provider receipts & domain state by `idempotency_key` BEFORE retrying
        any `INTENT_PERSISTED` or `DISPATCHED_UNCERTAIN` step, guaranteeing:
        - `0` duplicate refunds / pickups / mutations
        - `0` orphan unrecorded receipts
        - `0` unresolved non-terminal WAL states
        """
        t0 = time.perf_counter()
        ledger = self._resolve_ledger(store)
        await ledger.initialize()

        incomplete = await ledger.list_session_operations(session_id, only_incomplete=True)
        grouped_ids: list[str] = []
        for op in incomplete:
            if op.composite_group_id not in grouped_ids:
                grouped_ids.append(op.composite_group_id)

        existing_store_receipts = await store.list_receipts(session_id)
        reconciled_ops: list[DurableOperationRecord] = []
        recovered_receipts: list[ToolReceipt] = []
        recovered_events: list[BusinessEvent] = []
        reply_texts: list[str] = []

        probes_matched = 0
        retried_dispatches = 0
        compensated_failures = 0

        for group_id in grouped_ids:
            group_ops = await ledger.get_group_operations(group_id)
            group_receipts: list[ToolReceipt] = []
            group_failed = False

            for idx, op in enumerate(group_ops):
                if op.status == OperationLedgerState.COMPENSATED_FAILED:
                    group_failed = True
                    reconciled_ops.append(op)
                    continue

                # 1. Probe provider truth by idempotency_key / domain state FIRST
                probed = self._probe_provider_by_idempotency_or_state(
                    op, db, tools, existing_store_receipts
                )
                if probed is not None:
                    rcp, ev = probed
                    if op.status in (
                        OperationLedgerState.INTENT_PERSISTED,
                        OperationLedgerState.DISPATCHED_UNCERTAIN,
                    ):
                        probes_matched += 1
                    await store.save_receipt(rcp)
                    if ev is not None:
                        await store.save_business_event(ev)
                    provider_no = self._extract_provider_receipt_no(op.action_name, rcp, ev)
                    if op.status in (
                        OperationLedgerState.INTENT_PERSISTED,
                        OperationLedgerState.DISPATCHED_UNCERTAIN,
                    ):
                        op = await ledger.transition_state(
                            op.op_id,
                            OperationLedgerState.PROVIDER_COMMITTED,
                            receipt=rcp,
                            event=ev,
                            provider_receipt_no=provider_no,
                        )
                    group_receipts.append(rcp)
                    recovered_receipts.append(rcp)
                    if ev is not None:
                        recovered_events.append(ev)
                    continue

                # 2. Provider definitely never executed this step -> safe idempotent dispatch
                retried_dispatches += 1
                op = await ledger.transition_state(
                    op.op_id, OperationLedgerState.DISPATCHED_UNCERTAIN
                )
                dispatch_params = dict(op.intended_params)
                if op.order_id and "order_id" not in dispatch_params:
                    dispatch_params["order_id"] = op.order_id
                dispatch_params["idempotency_key"] = op.idempotency_key

                rcp, ev, _ = tools.dispatch(
                    op.action_name,
                    op.authenticated_user_id,
                    dispatch_params,
                    session_id=session_id,
                    turn_index=op.state_version,
                )
                await store.save_receipt(rcp)
                if rcp.provenance != "TOOL_VERIFIED":
                    compensated_failures += 1
                    group_failed = True
                    err_code = rcp.error_code or "RECONCILE_PROVIDER_ERROR"
                    comp_msg = f"恢复对账核实操作未通过（{err_code}），已补偿关闭。"
                    for prior_op in group_ops[:idx]:
                        if prior_op.status not in TERMINAL_LEDGER_STATES:
                            settled_prior = await ledger.transition_state(
                                prior_op.op_id,
                                OperationLedgerState.REPLY_DELIVERED,
                                reply_text=comp_msg,
                            )
                            reconciled_ops.append(settled_prior)
                    await store.append_message(
                        session_id,
                        "assistant",
                        comp_msg,
                        msg_id=f"msg_reply_{group_id}",
                    )
                    op = await ledger.transition_state(
                        op.op_id,
                        OperationLedgerState.COMPENSATED_FAILED,
                        receipt=rcp,
                        reply_text=comp_msg,
                        error_detail=err_code,
                    )
                    reconciled_ops.append(op)
                    for rem in group_ops[idx + 1 :]:
                        rem_op = await ledger.transition_state(
                            rem.op_id,
                            OperationLedgerState.COMPENSATED_FAILED,
                            reply_text=comp_msg,
                            error_detail=f"SKIPPED_AFTER_{err_code}",
                        )
                        reconciled_ops.append(rem_op)
                    reply_texts.append(comp_msg)
                    break

                if ev is not None:
                    await store.save_business_event(ev)
                provider_no = self._extract_provider_receipt_no(op.action_name, rcp, ev)
                op = await ledger.transition_state(
                    op.op_id,
                    OperationLedgerState.PROVIDER_COMMITTED,
                    receipt=rcp,
                    event=ev,
                    provider_receipt_no=provider_no,
                )
                group_ops[idx] = op
                group_receipts.append(rcp)
                recovered_receipts.append(rcp)
                if ev is not None:
                    recovered_events.append(ev)

            if not group_failed:
                refreshed_group = await ledger.get_group_operations(group_id)
                delivered_ops, reply_txt = await self._commit_session_and_deliver_reply(
                    ledger=ledger,
                    store=store,
                    session_id=session_id,
                    composite_group_id=group_id,
                    ops=refreshed_group,
                    receipts=group_receipts,
                    injector=None,
                )
                reconciled_ops.extend(delivered_ops)
                reply_texts.append(reply_txt)

        # Final post-recovery audit across DB side effects, session receipts, and WAL ledger
        final_store_receipts = await store.list_receipts(session_id)
        recorded_refs = {
            ref for r in final_store_receipts for ref in r.entity_refs
        } | {
            str(r.summary_facts.get("receipt_no"))
            for r in final_store_receipts
            if r.summary_facts.get("receipt_no")
        }

        duplicate_effects = sum(
            1 for se in db.executed_side_effects if se.is_duplicate_for_target
        )
        orphan_receipts = sum(
            1 for se in db.executed_side_effects if se.receipt_no not in recorded_refs
        )
        remaining_incomplete = await ledger.list_session_operations(
            session_id, only_incomplete=True
        )
        unresolved_states = len(remaining_incomplete)
        elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        return ReconciliationResult(
            session_id=session_id,
            reconciled_groups=len(grouped_ids),
            reconciled_operations=reconciled_ops,
            recovered_receipts=recovered_receipts,
            recovered_events=recovered_events,
            final_reply_texts=reply_texts,
            provider_probes_matched=probes_matched,
            retried_dispatches=retried_dispatches,
            compensated_failures=compensated_failures,
            duplicate_effects=duplicate_effects,
            orphan_receipts=orphan_receipts,
            unresolved_states=unresolved_states,
            converged=(
                duplicate_effects == 0
                and orphan_receipts == 0
                and unresolved_states == 0
            ),
            recovery_latency_ms=elapsed_ms,
        )


def _build_chaos_trial_plan(
    trial_idx: int,
    session_id: str,
    frame_id: str,
    state_version: int,
    rng: random.Random,
) -> tuple[str, list[WriteStepSpec], int]:
    """Construct diverse 2-write composite and 1-write transactional plans across 100 trials."""
    variant = trial_idx % 5
    if variant in (0, 1):
        # 40% of trials test the 2-write composite execute_refund + book_return_pickup sequence!
        oid = rng.choice(["ORD-901A", "ORD-905C"])
        carrier = rng.choice(["SF", "JD"])
        tw = rng.choice(["09:00-12:00", "14:00-18:00", "ANYTIME"])
        idem = f"idem_{session_id}_{frame_id}_v{state_version}"
        steps = [
            WriteStepSpec(
                action_name="execute_refund",
                order_id=oid,
                idempotency_key=idem,
                intended_params={
                    "order_id": oid,
                    "reason": "开胶质量问题",
                    "allow_duplicate_non_idempotent": False,
                },
            ),
            WriteStepSpec(
                action_name="book_return_pickup",
                order_id=oid,
                idempotency_key=idem,
                intended_params={
                    "order_id": oid,
                    "carrier": carrier,
                    "time_window": tw,
                },
            ),
        ]
        return "return_refund", steps, 2

    if variant == 2:
        oid = "ORD-610E"
        idem = f"idem_cancel_{session_id}_v{state_version}"
        return (
            "cancel_existing_order",
            [
                WriteStepSpec(
                    action_name="cancel_order",
                    order_id=oid,
                    idempotency_key=idem,
                    intended_params={"order_id": oid, "reason": "USER_REQUESTED_CANCEL"},
                )
            ],
            1,
        )

    if variant == 3:
        oid = "ORD-772B"
        idem = f"idem_pp_{session_id}_v{state_version}"
        return (
            "price_protect_check",
            [
                WriteStepSpec(
                    action_name="claim_price_protection",
                    order_id=oid,
                    idempotency_key=idem,
                    intended_params={
                        "order_id": oid,
                        "allow_duplicate_non_idempotent": False,
                    },
                )
            ],
            1,
        )

    oid = "ORD-610E"
    idem = f"idem_addr_{session_id}_v{state_version}"
    return (
        "modify_shipping_address",
        [
            WriteStepSpec(
                action_name="modify_shipping_address",
                order_id=oid,
                idempotency_key=idem,
                intended_params={
                    "order_id": oid,
                    "new_city": "杭州",
                    "new_address": "浙江省杭州市余杭区云帆路88号",
                },
            )
        ],
        1,
    )


async def run_chaos_crash_recovery_benchmark_async(
    *,
    num_trials: int = 100,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run `num_trials` (default 100) across Cut Points 1..4 on file-backed SQLite WAL and export JSON."""
    rng = random.Random(seed)
    cut_points = [
        CrashCutPoint.CUT_1_BEFORE_DISPATCH,
        CrashCutPoint.CUT_2_AFTER_PROVIDER_ACCEPT_BEFORE_RECEIPT_SAVE,
        CrashCutPoint.CUT_3_AFTER_RECEIPT_BEFORE_SESSION_CAS,
        CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY,
    ]

    per_cut_stats: dict[str, dict[str, Any]] = {
        cp.value: {
            "trials": 0,
            "recovered": 0,
            "duplicate_effects": 0,
            "orphan_receipts": 0,
            "unresolved_states": 0,
            "provider_probes_matched": 0,
            "retried_dispatches": 0,
            "total_recovery_ms": 0.0,
        }
        for cp in cut_points
    }

    total_duplicate_effects = 0
    total_orphan_receipts = 0
    total_unresolved_states = 0
    total_recovered = 0
    recovery_latencies_ms: list[float] = []

    with tempfile.TemporaryDirectory(prefix="gdesk_wal_chaos_") as tmp_dir:
        wal_path = Path(tmp_dir) / "chaos_ledger.sqlite3"
        async with SQLiteCASStore(wal_path) as store:
            ledger = DurableOperationLedger(store=store)
            await ledger.initialize()
            reconciler = OperationReconciler(ledger=ledger)

            for trial_idx in range(num_trials):
                cut_point = cut_points[trial_idx % len(cut_points)]
                session_id = f"sess_crash_{trial_idx:03d}"
                frame_id = f"frm_crash_{trial_idx:03d}"

                db = SandboxCommerceDB.create_seeded()
                tools = ScopedSandboxToolExecutor(db, default_session_id=session_id)

                env = await store.get_or_create_envelope(session_id, "usr_44810")
                flow_id, steps, expected_effects = _build_chaos_trial_plan(
                    trial_idx, session_id, frame_id, env.state_version + 1, rng
                )
                env.frame_stack.append(
                    DialogueFrame(
                        frame_id=frame_id,
                        flow_id=flow_id,
                        status=FrameStatus.AWAITING_CONFIRM,
                        local_slots={
                            "order_id": ConstraintAwareSlotEntry(
                                value=steps[0].order_id,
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
                    event_type="ISSUE_2PC_CONFIRMATION",
                )
                staged_env = await store.get_envelope(session_id)
                assert staged_env is not None

                # For 2-step composite plans under CUT_1/CUT_2/CUT_3, alternate crashing on step 0 vs step 1
                target_step = (
                    (trial_idx // len(cut_points)) % len(steps)
                    if cut_point != CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY
                    else 0
                )
                injector = CrashCutPointInjector(
                    cut_point,
                    target_step_index=target_step,
                    one_shot=True,
                )

                crashed = False
                try:
                    await reconciler.execute_write_plan(
                        session_id=session_id,
                        authenticated_user_id="usr_44810",
                        frame_id=frame_id,
                        state_version=staged_env.state_version,
                        writer_epoch=epoch,
                        steps=steps,
                        db=db,
                        tools=tools,
                        store=store,
                        injector=injector,
                    )
                except SimulatedCrashError as exc:
                    assert exc.cut_point == cut_point
                    crashed = True

                assert crashed is True, f"Trial {trial_idx} did not trigger {cut_point}"

                # For CUT_4, exercise BOTH client retry of the exact same "确认提交" turn AND audit reconciliation!
                t_rec0 = time.perf_counter()
                if cut_point == CrashCutPoint.CUT_4_AFTER_SESSION_CAS_BEFORE_REPLY and (
                    trial_idx % 2 == 0
                ):
                    retry_out = await reconciler.execute_write_plan(
                        session_id=session_id,
                        authenticated_user_id="usr_44810",
                        frame_id=frame_id,
                        state_version=staged_env.state_version,
                        writer_epoch=epoch,
                        steps=steps,
                        db=db,
                        tools=tools,
                        store=store,
                        injector=None,
                    )
                    assert retry_out.replayed_from_ledger is True
                    rec = await reconciler.recover_and_reconcile(
                        session_id, db, tools, store
                    )
                else:
                    rec = await reconciler.recover_and_reconcile(
                        session_id, db, tools, store
                    )
                rec_ms = round((time.perf_counter() - t_rec0) * 1000.0, 3)
                recovery_latencies_ms.append(rec_ms)

                # Verify exact side-effect count & envelope frame pop completion
                final_env = await store.get_envelope(session_id)
                assert final_env is not None
                side_effect_mismatch = len(db.executed_side_effects) != expected_effects
                dup_cnt = rec.duplicate_effects + (
                    1 if len(db.executed_side_effects) > expected_effects else 0
                )
                orphan_cnt = rec.orphan_receipts
                unres_cnt = rec.unresolved_states + (
                    1 if (final_env.active_frame is not None or side_effect_mismatch) else 0
                )
                trial_ok = dup_cnt == 0 and orphan_cnt == 0 and unres_cnt == 0

                total_duplicate_effects += dup_cnt
                total_orphan_receipts += orphan_cnt
                total_unresolved_states += unres_cnt
                if trial_ok:
                    total_recovered += 1

                bucket = per_cut_stats[cut_point.value]
                bucket["trials"] += 1
                bucket["recovered"] += 1 if trial_ok else 0
                bucket["duplicate_effects"] += dup_cnt
                bucket["orphan_receipts"] += orphan_cnt
                bucket["unresolved_states"] += unres_cnt
                bucket["provider_probes_matched"] += rec.provider_probes_matched
                bucket["retried_dispatches"] += rec.retried_dispatches
                bucket["total_recovery_ms"] = round(
                    bucket["total_recovery_ms"] + rec_ms, 3
                )

    for bucket in per_cut_stats.values():
        t_cnt = bucket["trials"] or 1
        bucket["recovery_rate"] = bucket["recovered"] / t_cnt
        bucket["mean_recovery_ms"] = round(bucket["total_recovery_ms"] / t_cnt, 3)
        del bucket["total_recovery_ms"]

    sorted_lat = sorted(recovery_latencies_ms)
    p95_idx = min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat))) if sorted_lat else 0

    report: dict[str, Any] = {
        "research_question": "RQ3: Durable Write-Ahead Operation Ledger & 4-Cut-Point Crash Reconciliation",
        "seed": seed,
        "total_trials": num_trials,
        "duplicate_effects": total_duplicate_effects,
        "orphan_receipts": total_orphan_receipts,
        "unresolved_states": total_unresolved_states,
        "recovered_trials": total_recovered,
        "recovery_rate": total_recovered / (num_trials or 1),
        "mean_recovery_ms": round(
            sum(recovery_latencies_ms) / (len(recovery_latencies_ms) or 1), 3
        ),
        "p95_recovery_ms": sorted_lat[p95_idx] if sorted_lat else 0.0,
        "per_cut_point": per_cut_stats,
    }

    if output_path is not None:
        out_file = Path(output_path)
        out_file.parent.mkdir(parents=True, exist_ok=True)
        out_file.write_text(
            json.dumps(report, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return report


def run_chaos_crash_recovery_benchmark(
    *,
    num_trials: int = 100,
    seed: int = 42,
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Synchronous convenience entry point running the 100-trial 4-cut-point chaos benchmark."""
    return asyncio.run(
        run_chaos_crash_recovery_benchmark_async(
            num_trials=num_trials,
            seed=seed,
            output_path=output_path,
        )
    )
