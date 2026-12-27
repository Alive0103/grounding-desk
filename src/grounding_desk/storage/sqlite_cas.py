"""Async SQLite Compare-And-Swap (CAS) session, ledger, and LSM preference store.

Combines an internal `asyncio.Lock` (serializing coroutine access over a shared
`aiosqlite` connection, including `:memory:` databases) with explicit SQLite
`BEGIN IMMEDIATE` write locks and `PRAGMA journal_mode = WAL` on file-backed DBs
so concurrent coroutines and multi-connection readers observe strict atomic CAS semantics.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
import time
import uuid
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager, suppress
from pathlib import Path
from typing import Any

import aiosqlite

from grounding_desk.contracts import (
    BusinessEvent,
    DPOFlywheelSample,
    PinnedCommitment,
    ServiceIssue,
    SessionEnvelope,
    SessionOwnership,
    SummaryOverlay,
    ToolReceipt,
    UserLongTermPreference,
    WhisperCard,
)
from grounding_desk.storage.base import (
    AbstractSessionStore,
    MessageRole,
    PreferenceCompactionState,
    PreferenceDeltaOp,
    PreferenceWalEntry,
    SessionEventRecord,
    StaleSessionCommitError,
    StoredMessage,
    TurnBatchPayload,
    build_turn_batch_payload,
    fold_preference_deltas,
)

SQLITE_SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS dialogue_sessions (
    session_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    authenticated_user_id TEXT NOT NULL,
    ownership TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    active_turn_epoch INTEGER NOT NULL,
    envelope_json TEXT NOT NULL,
    updated_at_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS dialogue_session_events (
    event_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    turn_epoch INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    commands_json TEXT NOT NULL,
    envelope_json TEXT NOT NULL,
    created_at_ts REAL NOT NULL,
    UNIQUE(session_id, state_version)
);

CREATE INDEX IF NOT EXISTS idx_session_events_lookup
    ON dialogue_session_events(session_id, state_version);

CREATE TABLE IF NOT EXISTS dialogue_messages (
    row_id INTEGER PRIMARY KEY AUTOINCREMENT,
    msg_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    attachments_json TEXT NOT NULL,
    tool_calls_json TEXT NOT NULL,
    tool_call_id TEXT,
    created_at_ts REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_messages_session_row
    ON dialogue_messages(session_id, row_id);

CREATE TABLE IF NOT EXISTS tool_receipts (
    row_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    receipt_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    provenance TEXT NOT NULL,
    idempotency_key TEXT,
    verified_at_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_receipts_session
    ON tool_receipts(session_id, row_seq);

CREATE TABLE IF NOT EXISTS pinned_commitments (
    row_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    commitment_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    issue_id TEXT,
    created_at_turn INTEGER NOT NULL,
    fulfilled INTEGER NOT NULL DEFAULT 0,
    fulfillment_ref TEXT,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_commitments_session
    ON pinned_commitments(session_id, row_seq);

CREATE TABLE IF NOT EXISTS service_issues (
    issue_id TEXT PRIMARY KEY,
    customer_uid TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_issues_customer_status
    ON service_issues(customer_uid, status, updated_at_ts DESC);

CREATE TABLE IF NOT EXISTS business_events (
    row_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    event_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    issue_id TEXT,
    occurred_at_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_business_events_session
    ON business_events(session_id, row_seq);

CREATE INDEX IF NOT EXISTS idx_business_events_issue
    ON business_events(issue_id, row_seq);

CREATE TABLE IF NOT EXISTS whisper_cards (
    row_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    card_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    created_at_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_whisper_cards_session
    ON whisper_cards(session_id, created_at_ts DESC, row_seq DESC);

CREATE TABLE IF NOT EXISTS dpo_samples (
    row_seq INTEGER PRIMARY KEY AUTOINCREMENT,
    sample_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    created_at_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_dpo_samples_session
    ON dpo_samples(session_id, row_seq);

CREATE TABLE IF NOT EXISTS artifacts (
    uri TEXT PRIMARY KEY,
    raw_json TEXT NOT NULL,
    created_at_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS summary_overlays (
    overlay_id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    covered_up_to_turn INTEGER NOT NULL,
    created_at_ts REAL NOT NULL,
    payload_json TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_summary_overlays_session
    ON summary_overlays(session_id, covered_up_to_turn DESC, overlay_id DESC);

CREATE TABLE IF NOT EXISTS user_preferences_compacted (
    user_id TEXT PRIMARY KEY,
    watermark_seq INTEGER NOT NULL DEFAULT 0,
    compaction_version INTEGER NOT NULL DEFAULT 0,
    preferences_json TEXT NOT NULL,
    updated_at_ts REAL NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_delta_wal (
    seq INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id TEXT NOT NULL,
    op TEXT NOT NULL,
    preference_json TEXT NOT NULL,
    created_at_ts REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_preference_wal_user_seq
    ON preference_delta_wal(user_id, seq);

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
    state_history_json TEXT NOT NULL DEFAULT '[]',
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


class SQLiteCASStore(AbstractSessionStore):
    """Production async `aiosqlite` implementation with `BEGIN IMMEDIATE` CAS transactions."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()
        self._initialized = False

    @property
    def db_path(self) -> str:
        return self._db_path

    def _is_memory_db(self) -> bool:
        return self._db_path == ":memory:" or "mode=memory" in self._db_path

    async def initialize(self) -> None:
        async with self._lock:
            if self._initialized and self._conn is not None:
                return
            conn = await aiosqlite.connect(self._db_path, isolation_level=None)
            conn.row_factory = aiosqlite.Row
            await conn.execute("PRAGMA foreign_keys = ON;")
            await conn.execute("PRAGMA busy_timeout = 5000;")
            if not self._is_memory_db():
                await conn.execute("PRAGMA journal_mode = WAL;")
                await conn.execute("PRAGMA synchronous = NORMAL;")
            await conn.executescript(SQLITE_SCHEMA_SQL)
            self._conn = conn
            self._initialized = True

    async def close(self) -> None:
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None
            self._initialized = False

    async def _ensure_conn(self) -> aiosqlite.Connection:
        if not self._initialized or self._conn is None:
            await self.initialize()
        assert self._conn is not None
        return self._conn

    @asynccontextmanager
    async def _immediate_tx(self) -> AsyncIterator[aiosqlite.Connection]:
        """Acquire coroutine mutex and enter a SQLite `BEGIN IMMEDIATE` write transaction."""
        conn = await self._ensure_conn()
        async with self._lock:
            await conn.execute("BEGIN IMMEDIATE;")
            try:
                yield conn
            except BaseException:
                with suppress(sqlite3.Error):
                    await conn.execute("ROLLBACK;")
                raise
            else:
                await conn.execute("COMMIT;")

    @asynccontextmanager
    async def _read_op(self) -> AsyncIterator[aiosqlite.Connection]:
        """Acquire coroutine mutex for consistent read queries over the shared connection."""
        conn = await self._ensure_conn()
        async with self._lock:
            yield conn

    async def expire_session(self, session_id: str) -> None:
        """Evict hot session row (simulating session TTL expiry while keeping cold event log)."""
        async with self._immediate_tx() as conn:
            await conn.execute(
                "DELETE FROM dialogue_sessions WHERE session_id = ?;",
                (session_id,),
            )

    # ------------------------------------------------------------------
    # L1 Session Envelope & 3-Fence Atomic CAS
    # ------------------------------------------------------------------

    async def get_envelope(self, session_id: str) -> SessionEnvelope | None:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT ownership, state_version, active_turn_epoch, envelope_json
                FROM dialogue_sessions
                WHERE session_id = ?;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                return None
            envelope = SessionEnvelope.model_validate_json(row["envelope_json"])
            envelope.ownership = SessionOwnership(row["ownership"])
            envelope.state_version = int(row["state_version"])
            envelope.active_turn_epoch = int(row["active_turn_epoch"])
            return envelope

    @staticmethod
    async def _reject_expired_id(conn: aiosqlite.Connection, session_id: str) -> None:
        # Called after a hot miss inside BEGIN IMMEDIATE. Forks may start above v1.
        async with conn.execute(
            "SELECT 1 FROM dialogue_session_events WHERE session_id = ? LIMIT 1;",
            (session_id,),
        ) as cursor:
            if await cursor.fetchone() is not None:
                raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)

    async def get_or_create_envelope(
        self,
        session_id: str,
        authenticated_user_id: str,
        tenant_id: str = "default",
        channel: str = "app_im",
    ) -> SessionEnvelope:
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                """
                SELECT ownership, state_version, active_turn_epoch, envelope_json
                FROM dialogue_sessions
                WHERE session_id = ?;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is not None:
                envelope = SessionEnvelope.model_validate_json(row["envelope_json"])
                envelope.ownership = SessionOwnership(row["ownership"])
                envelope.state_version = int(row["state_version"])
                envelope.active_turn_epoch = int(row["active_turn_epoch"])
                return envelope

            await self._reject_expired_id(conn, session_id)
            now_ts = time.time()
            envelope = SessionEnvelope(
                session_id=session_id,
                tenant_id=tenant_id,
                authenticated_user_id=authenticated_user_id,
                channel=channel,
                ownership=SessionOwnership.AI_ACTIVE,
                state_version=1,
                active_turn_epoch=0,
                turn_index=0,
                last_updated_ts=now_ts,
            )
            env_json = envelope.model_dump_json()
            await conn.execute(
                """
                INSERT INTO dialogue_sessions (
                    session_id, tenant_id, authenticated_user_id, ownership,
                    state_version, active_turn_epoch, envelope_json, updated_at_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    tenant_id,
                    authenticated_user_id,
                    envelope.ownership.value,
                    envelope.state_version,
                    envelope.active_turn_epoch,
                    env_json,
                    now_ts,
                ),
            )
            await conn.execute(
                """
                INSERT INTO dialogue_session_events (
                    session_id, state_version, turn_epoch, event_type,
                    commands_json, envelope_json, created_at_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    session_id,
                    1,
                    0,
                    "SESSION_CREATED",
                    "[]",
                    env_json,
                    now_ts,
                ),
            )
            return envelope.model_copy(deep=True)

    async def bump_turn_epoch(self, session_id: str) -> int:
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                """
                SELECT active_turn_epoch, envelope_json
                FROM dialogue_sessions
                WHERE session_id = ?;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)

            new_epoch = int(row["active_turn_epoch"]) + 1
            now_ts = time.time()
            envelope = SessionEnvelope.model_validate_json(row["envelope_json"])
            envelope.active_turn_epoch = new_epoch
            envelope.last_updated_ts = now_ts
            await conn.execute(
                """
                UPDATE dialogue_sessions
                SET active_turn_epoch = ?, envelope_json = ?, updated_at_ts = ?
                WHERE session_id = ?;
                """,
                (new_epoch, envelope.model_dump_json(), now_ts, session_id),
            )
            return new_epoch

    async def set_ownership_atomic(
        self,
        session_id: str,
        ownership: SessionOwnership,
    ) -> SessionEnvelope:
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                """
                SELECT state_version, active_turn_epoch, envelope_json
                FROM dialogue_sessions
                WHERE session_id = ?;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)

            now_ts = time.time()
            envelope = SessionEnvelope.model_validate_json(row["envelope_json"])
            envelope.ownership = ownership
            envelope.state_version = int(row["state_version"])
            envelope.active_turn_epoch = int(row["active_turn_epoch"])
            envelope.last_updated_ts = now_ts
            await conn.execute(
                """
                UPDATE dialogue_sessions
                SET ownership = ?, envelope_json = ?, updated_at_ts = ?
                WHERE session_id = ?;
                """,
                (ownership.value, envelope.model_dump_json(), now_ts, session_id),
            )
            return envelope.model_copy(deep=True)

    async def commit_envelope_cas(
        self,
        expected_version: int,
        writer_epoch: int,
        envelope: SessionEnvelope,
        event_type: str = "STATE_TRANSITION",
        commands_audit: list[dict[str, Any]] | None = None,
    ) -> None:
        session_id = envelope.session_id
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                """
                SELECT ownership, state_version, active_turn_epoch
                FROM dialogue_sessions
                WHERE session_id = ?;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            if row is None:
                raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)

            cur_ownership = SessionOwnership(row["ownership"])
            cur_version = int(row["state_version"])
            cur_epoch = int(row["active_turn_epoch"])

            # Fence 1: Human seat ownership fence
            if cur_ownership == SessionOwnership.HUMAN_ACTIVE and event_type != "HUMAN_WRAP_UP":
                raise StaleSessionCommitError(
                    "ERR_OWNED_BY_HUMAN",
                    session_id=session_id,
                    details={"ownership": cur_ownership.value, "event_type": event_type},
                )

            # Fence 2: Monotonic turn epoch fence
            if writer_epoch < cur_epoch:
                raise StaleSessionCommitError(
                    "ERR_SUPERSEDED_EPOCH",
                    session_id=session_id,
                    details={"writer_epoch": writer_epoch, "active_turn_epoch": cur_epoch},
                )

            # Fence 3: Optimistic state version CAS fence
            if cur_version != expected_version:
                raise StaleSessionCommitError(
                    "ERR_VERSION_CONFLICT",
                    session_id=session_id,
                    details={"expected_version": expected_version, "current_version": cur_version},
                )

            next_version = expected_version + 1
            next_epoch = max(cur_epoch, writer_epoch)
            now_ts = time.time()

            envelope.state_version = next_version
            envelope.active_turn_epoch = next_epoch
            envelope.last_updated_ts = now_ts
            env_json = envelope.model_dump_json()
            commands_json = json.dumps(commands_audit or [], ensure_ascii=False, default=str)

            await conn.execute(
                """
                UPDATE dialogue_sessions
                SET ownership = ?,
                    state_version = ?,
                    active_turn_epoch = ?,
                    envelope_json = ?,
                    updated_at_ts = ?
                WHERE session_id = ? AND state_version = ?;
                """,
                (
                    envelope.ownership.value,
                    next_version,
                    next_epoch,
                    env_json,
                    now_ts,
                    session_id,
                    expected_version,
                ),
            )

            try:
                await conn.execute(
                    """
                    INSERT INTO dialogue_session_events (
                        session_id, state_version, turn_epoch, event_type,
                        commands_json, envelope_json, created_at_ts
                    ) VALUES (?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        session_id,
                        next_version,
                        next_epoch,
                        event_type,
                        commands_json,
                        env_json,
                        now_ts,
                    ),
                )
            except sqlite3.IntegrityError as exc:
                raise StaleSessionCommitError(
                    "ERR_VERSION_CONFLICT",
                    session_id=session_id,
                    details={"duplicate_state_version": next_version},
                ) from exc

    async def list_session_events(self, session_id: str) -> list[SessionEventRecord]:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT event_id, session_id, state_version, turn_epoch,
                       event_type, commands_json, envelope_json, created_at_ts
                FROM dialogue_session_events
                WHERE session_id = ?
                ORDER BY state_version ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
            return [
                SessionEventRecord(
                    event_id=int(r["event_id"]),
                    session_id=r["session_id"],
                    state_version=int(r["state_version"]),
                    turn_epoch=int(r["turn_epoch"]),
                    event_type=r["event_type"],
                    commands_payload=json.loads(r["commands_json"]),
                    envelope_snapshot=SessionEnvelope.model_validate_json(r["envelope_json"]),
                    created_at_ts=float(r["created_at_ts"]),
                )
                for r in rows
            ]

    async def get_session_event(
        self,
        session_id: str,
        state_version: int,
    ) -> SessionEventRecord | None:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT event_id, session_id, state_version, turn_epoch,
                       event_type, commands_json, envelope_json, created_at_ts
                FROM dialogue_session_events
                WHERE session_id = ? AND state_version = ?;
                """,
                (session_id, state_version),
            )
            r = await cursor.fetchone()
            if r is None:
                return None
            return SessionEventRecord(
                event_id=int(r["event_id"]),
                session_id=r["session_id"],
                state_version=int(r["state_version"]),
                turn_epoch=int(r["turn_epoch"]),
                event_type=r["event_type"],
                commands_payload=json.loads(r["commands_json"]),
                envelope_snapshot=SessionEnvelope.model_validate_json(r["envelope_json"]),
                created_at_ts=float(r["created_at_ts"]),
            )

    async def create_forked_envelope(
        self,
        envelope: SessionEnvelope,
        source_session_id: str,
        source_version: int,
    ) -> SessionEnvelope:
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                "SELECT 1 FROM dialogue_sessions WHERE session_id = ?;",
                (envelope.session_id,),
            )
            if await cursor.fetchone() is not None:
                raise ValueError(f"Target fork session '{envelope.session_id}' already exists")

            await self._reject_expired_id(conn, envelope.session_id)
            now_ts = time.time()
            forked = envelope.model_copy(deep=True)
            forked.last_updated_ts = now_ts
            env_json = forked.model_dump_json()
            audit = json.dumps(
                [
                    {
                        "forked_from_session_id": source_session_id,
                        "forked_from_version": source_version,
                    }
                ],
                ensure_ascii=False,
            )

            await conn.execute(
                """
                INSERT INTO dialogue_sessions (
                    session_id, tenant_id, authenticated_user_id, ownership,
                    state_version, active_turn_epoch, envelope_json, updated_at_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    forked.session_id,
                    forked.tenant_id,
                    forked.authenticated_user_id,
                    forked.ownership.value,
                    forked.state_version,
                    forked.active_turn_epoch,
                    env_json,
                    now_ts,
                ),
            )
            await conn.execute(
                """
                INSERT INTO dialogue_session_events (
                    session_id, state_version, turn_epoch, event_type,
                    commands_json, envelope_json, created_at_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    forked.session_id,
                    forked.state_version,
                    forked.active_turn_epoch,
                    "FORKED_FROM_VERSION",
                    audit,
                    env_json,
                    now_ts,
                ),
            )
            return forked.model_copy(deep=True)

    # ------------------------------------------------------------------
    # Transcript & Burst-Safe Unanswered Turn Claiming
    # ------------------------------------------------------------------

    async def append_message(
        self,
        session_id: str,
        role: MessageRole,
        content: str,
        attachments: list[dict[str, Any]] | None = None,
        tool_calls: list[dict[str, Any]] | None = None,
        tool_call_id: str | None = None,
        msg_id: str | None = None,
        created_at_ts: float | None = None,
    ) -> StoredMessage:
        effective_msg_id = msg_id or f"msg_{uuid.uuid4().hex[:10]}"
        effective_ts = created_at_ts if created_at_ts is not None else time.time()
        att_list = attachments or []
        tc_list = tool_calls or []

        async with self._immediate_tx() as conn:
            existing_cur = await conn.execute(
                """
                SELECT row_id, msg_id, session_id, role, content,
                       attachments_json, tool_calls_json, tool_call_id, created_at_ts
                FROM dialogue_messages
                WHERE msg_id = ?;
                """,
                (effective_msg_id,),
            )
            existing = await existing_cur.fetchone()
            if existing is not None:
                return self._row_to_stored_message(existing)

            cursor = await conn.execute(
                """
                INSERT INTO dialogue_messages (
                    msg_id, session_id, role, content,
                    attachments_json, tool_calls_json, tool_call_id, created_at_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    effective_msg_id,
                    session_id,
                    role,
                    content,
                    json.dumps(att_list, ensure_ascii=False, default=str),
                    json.dumps(tc_list, ensure_ascii=False, default=str),
                    tool_call_id,
                    effective_ts,
                ),
            )
            row_id = int(cursor.lastrowid or 0)
            return StoredMessage(
                row_id=row_id,
                msg_id=effective_msg_id,
                session_id=session_id,
                role=role,
                content=content,
                attachments=list(att_list),
                tool_calls=list(tc_list),
                tool_call_id=tool_call_id,
                created_at_ts=effective_ts,
            )

    @staticmethod
    def _row_to_stored_message(row: aiosqlite.Row) -> StoredMessage:
        return StoredMessage(
            row_id=int(row["row_id"]),
            msg_id=row["msg_id"],
            session_id=row["session_id"],
            role=row["role"],
            content=row["content"],
            attachments=json.loads(row["attachments_json"]),
            tool_calls=json.loads(row["tool_calls_json"]),
            tool_call_id=row["tool_call_id"],
            created_at_ts=float(row["created_at_ts"]),
        )

    async def list_messages(self, session_id: str) -> list[StoredMessage]:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT row_id, msg_id, session_id, role, content,
                       attachments_json, tool_calls_json, tool_call_id, created_at_ts
                FROM dialogue_messages
                WHERE session_id = ?
                ORDER BY row_id ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
            return [self._row_to_stored_message(r) for r in rows]

    async def claim_unanswered_turn_batch(self, session_id: str) -> TurnBatchPayload:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT COALESCE(MAX(row_id), 0) AS last_reply_row_id
                FROM dialogue_messages
                WHERE session_id = ? AND role IN ('assistant', 'human_agent');
                """,
                (session_id,),
            )
            cursor_row = await cursor.fetchone()
            last_reply_row_id = int(cursor_row["last_reply_row_id"]) if cursor_row else 0

            msg_cur = await conn.execute(
                """
                SELECT row_id, msg_id, session_id, role, content,
                       attachments_json, tool_calls_json, tool_call_id, created_at_ts
                FROM dialogue_messages
                WHERE session_id = ? AND row_id > ? AND role = 'user'
                ORDER BY row_id ASC;
                """,
                (session_id, last_reply_row_id),
            )
            user_rows = await msg_cur.fetchall()
            user_messages = [self._row_to_stored_message(r) for r in user_rows]
            return build_turn_batch_payload(user_messages)

    # ------------------------------------------------------------------
    # Receipt Ledger, Authority Objects, Handoff & Artifacts
    # ------------------------------------------------------------------

    async def save_receipt(self, receipt: ToolReceipt) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO tool_receipts (
                    receipt_id, session_id, turn_index, tool_name,
                    provenance, idempotency_key, verified_at_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(receipt_id) DO UPDATE SET
                    turn_index = excluded.turn_index,
                    provenance = excluded.provenance,
                    idempotency_key = excluded.idempotency_key,
                    verified_at_ts = excluded.verified_at_ts,
                    payload_json = excluded.payload_json;
                """,
                (
                    receipt.receipt_id,
                    receipt.session_id,
                    receipt.turn_index,
                    receipt.tool_name,
                    receipt.provenance,
                    receipt.idempotency_key,
                    receipt.verified_at_ts,
                    receipt.model_dump_json(),
                ),
            )

    async def list_receipts(self, session_id: str) -> list[ToolReceipt]:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT payload_json
                FROM tool_receipts
                WHERE session_id = ?
                ORDER BY row_seq ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
            return [ToolReceipt.model_validate_json(r["payload_json"]) for r in rows]

    async def save_pinned_commitment(self, commitment: PinnedCommitment) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO pinned_commitments (
                    commitment_id, session_id, issue_id, created_at_turn,
                    fulfilled, fulfillment_ref, payload_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(commitment_id) DO UPDATE SET
                    issue_id = excluded.issue_id,
                    fulfilled = excluded.fulfilled,
                    fulfillment_ref = excluded.fulfillment_ref,
                    payload_json = excluded.payload_json;
                """,
                (
                    commitment.commitment_id,
                    commitment.session_id,
                    commitment.issue_id,
                    commitment.created_at_turn,
                    1 if commitment.fulfilled else 0,
                    commitment.fulfillment_ref,
                    commitment.model_dump_json(),
                ),
            )

    async def list_pinned_commitments(self, session_id: str) -> list[PinnedCommitment]:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT payload_json
                FROM pinned_commitments
                WHERE session_id = ?
                ORDER BY row_seq ASC;
                """,
                (session_id,),
            )
            rows = await cursor.fetchall()
            return [PinnedCommitment.model_validate_json(r["payload_json"]) for r in rows]

    async def update_commitment_fulfillment(
        self,
        session_id: str,
        commitment_id: str,
        fulfilled: bool,
        ref: str | None = None,
    ) -> PinnedCommitment | None:
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                """
                SELECT payload_json
                FROM pinned_commitments
                WHERE session_id = ? AND commitment_id = ?;
                """,
                (session_id, commitment_id),
            )
            row = await cursor.fetchone()
            if row is None:
                return None

            commitment = PinnedCommitment.model_validate_json(row["payload_json"])
            commitment.fulfilled = fulfilled
            commitment.fulfillment_ref = ref
            await conn.execute(
                """
                UPDATE pinned_commitments
                SET fulfilled = ?, fulfillment_ref = ?, payload_json = ?
                WHERE session_id = ? AND commitment_id = ?;
                """,
                (
                    1 if fulfilled else 0,
                    ref,
                    commitment.model_dump_json(),
                    session_id,
                    commitment_id,
                ),
            )
            return commitment

    async def save_service_issue(self, issue: ServiceIssue) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO service_issues (
                    issue_id, customer_uid, status, updated_at_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(issue_id) DO UPDATE SET
                    customer_uid = excluded.customer_uid,
                    status = excluded.status,
                    updated_at_ts = excluded.updated_at_ts,
                    payload_json = excluded.payload_json;
                """,
                (
                    issue.issue_id,
                    issue.customer_uid,
                    issue.status,
                    issue.updated_at_ts,
                    issue.model_dump_json(),
                ),
            )

    async def get_service_issue(self, issue_id: str) -> ServiceIssue | None:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                "SELECT payload_json FROM service_issues WHERE issue_id = ?;",
                (issue_id,),
            )
            row = await cursor.fetchone()
            return ServiceIssue.model_validate_json(row["payload_json"]) if row else None

    async def list_open_issues_for_user(self, customer_uid: str) -> list[ServiceIssue]:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT payload_json
                FROM service_issues
                WHERE customer_uid = ?
                  AND status NOT IN ('RESOLVED', 'CLOSED')
                ORDER BY updated_at_ts DESC;
                """,
                (customer_uid,),
            )
            rows = await cursor.fetchall()
            return [ServiceIssue.model_validate_json(r["payload_json"]) for r in rows]

    async def save_business_event(self, event: BusinessEvent) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO business_events (
                    event_id, session_id, issue_id, occurred_at_ts, payload_json
                ) VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(event_id) DO UPDATE SET
                    issue_id = excluded.issue_id,
                    occurred_at_ts = excluded.occurred_at_ts,
                    payload_json = excluded.payload_json;
                """,
                (
                    event.event_id,
                    event.session_id,
                    event.issue_id,
                    event.occurred_at_ts,
                    event.model_dump_json(),
                ),
            )

    async def list_business_events(
        self,
        session_id: str | None = None,
        issue_id: str | None = None,
    ) -> list[BusinessEvent]:
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if issue_id is not None:
            clauses.append("issue_id = ?")
            params.append(issue_id)

        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        async with self._read_op() as conn:
            cursor = await conn.execute(
                f"SELECT payload_json FROM business_events {where_sql} ORDER BY row_seq ASC;",
                tuple(params),
            )
            rows = await cursor.fetchall()
            return [BusinessEvent.model_validate_json(r["payload_json"]) for r in rows]

    async def save_whisper_card(self, card: WhisperCard) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO whisper_cards (
                    card_id, session_id, created_at_ts, payload_json
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(card_id) DO UPDATE SET
                    created_at_ts = excluded.created_at_ts,
                    payload_json = excluded.payload_json;
                """,
                (
                    card.card_id,
                    card.session_id,
                    card.created_at_ts,
                    card.model_dump_json(),
                ),
            )

    async def get_latest_whisper_card(self, session_id: str) -> WhisperCard | None:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT payload_json
                FROM whisper_cards
                WHERE session_id = ?
                ORDER BY created_at_ts DESC, row_seq DESC
                LIMIT 1;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            return WhisperCard.model_validate_json(row["payload_json"]) if row else None

    async def save_dpo_sample(self, sample: DPOFlywheelSample) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO dpo_samples (
                    sample_id, session_id, created_at_ts, payload_json
                ) VALUES (?, ?, ?, ?)
                ON CONFLICT(sample_id) DO UPDATE SET
                    created_at_ts = excluded.created_at_ts,
                    payload_json = excluded.payload_json;
                """,
                (
                    sample.sample_id,
                    sample.session_id,
                    sample.created_at_ts,
                    sample.model_dump_json(),
                ),
            )

    async def list_dpo_samples(
        self,
        session_id: str | None = None,
    ) -> list[DPOFlywheelSample]:
        async with self._read_op() as conn:
            if session_id is not None:
                cursor = await conn.execute(
                    "SELECT payload_json FROM dpo_samples WHERE session_id = ? ORDER BY row_seq ASC;",
                    (session_id,),
                )
            else:
                cursor = await conn.execute(
                    "SELECT payload_json FROM dpo_samples ORDER BY row_seq ASC;"
                )
            rows = await cursor.fetchall()
            return [DPOFlywheelSample.model_validate_json(r["payload_json"]) for r in rows]

    async def save_artifact(self, uri: str, raw_json: str) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO artifacts (uri, raw_json, created_at_ts)
                VALUES (?, ?, ?)
                ON CONFLICT(uri) DO UPDATE SET
                    raw_json = excluded.raw_json,
                    created_at_ts = excluded.created_at_ts;
                """,
                (uri, raw_json, time.time()),
            )

    async def get_artifact(self, uri: str) -> str | None:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                "SELECT raw_json FROM artifacts WHERE uri = ?;",
                (uri,),
            )
            row = await cursor.fetchone()
            return str(row["raw_json"]) if row else None

    async def save_summary_overlay(self, overlay: SummaryOverlay) -> None:
        async with self._immediate_tx() as conn:
            await conn.execute(
                """
                INSERT INTO summary_overlays (
                    session_id, covered_up_to_turn, created_at_ts, payload_json
                ) VALUES (?, ?, ?, ?);
                """,
                (
                    overlay.session_id,
                    overlay.covered_up_to_turn,
                    overlay.created_at_ts,
                    overlay.model_dump_json(),
                ),
            )

    async def get_latest_summary_overlay(self, session_id: str) -> SummaryOverlay | None:
        async with self._read_op() as conn:
            cursor = await conn.execute(
                """
                SELECT payload_json
                FROM summary_overlays
                WHERE session_id = ?
                ORDER BY covered_up_to_turn DESC, overlay_id DESC
                LIMIT 1;
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            return SummaryOverlay.model_validate_json(row["payload_json"]) if row else None

    # ------------------------------------------------------------------
    # LSM-Tree Read-Your-Writes User Preference Store
    # ------------------------------------------------------------------

    async def append_preference_wal_delta(
        self,
        preference: UserLongTermPreference,
        op: PreferenceDeltaOp = "UPSERT",
    ) -> int:
        now_ts = time.time()
        async with self._immediate_tx() as conn:
            cursor = await conn.execute(
                """
                INSERT INTO preference_delta_wal (user_id, op, preference_json, created_at_ts)
                VALUES (?, ?, ?, ?);
                """,
                (preference.user_id, op, preference.model_dump_json(), now_ts),
            )
            return int(cursor.lastrowid or 0)

    async def _load_compaction_state_unlocked(
        self,
        conn: aiosqlite.Connection,
        user_id: str,
    ) -> PreferenceCompactionState:
        mat_cur = await conn.execute(
            """
            SELECT watermark_seq, compaction_version, preferences_json
            FROM user_preferences_compacted
            WHERE user_id = ?;
            """,
            (user_id,),
        )
        mat_row = await mat_cur.fetchone()
        if mat_row is not None:
            watermark_seq = int(mat_row["watermark_seq"])
            compaction_version = int(mat_row["compaction_version"])
            raw_list = json.loads(mat_row["preferences_json"])
            compacted = [UserLongTermPreference.model_validate(item) for item in raw_list]
        else:
            watermark_seq = 0
            compaction_version = 0
            compacted = []

        wal_cur = await conn.execute(
            """
            SELECT seq, user_id, op, preference_json, created_at_ts
            FROM preference_delta_wal
            WHERE user_id = ? AND seq > ?
            ORDER BY seq ASC;
            """,
            (user_id, watermark_seq),
        )
        wal_rows = await wal_cur.fetchall()
        deltas = [
            PreferenceWalEntry(
                seq=int(r["seq"]),
                user_id=r["user_id"],
                op=r["op"],
                preference=UserLongTermPreference.model_validate_json(r["preference_json"]),
                created_at_ts=float(r["created_at_ts"]),
            )
            for r in wal_rows
        ]
        max_wal_seq = deltas[-1].seq if deltas else watermark_seq
        return PreferenceCompactionState(
            user_id=user_id,
            watermark_seq=watermark_seq,
            compaction_version=compaction_version,
            compacted_preferences=compacted,
            uncompacted_deltas=deltas,
            max_wal_seq=max_wal_seq,
        )

    async def get_preference_compaction_state(
        self,
        user_id: str,
    ) -> PreferenceCompactionState:
        async with self._read_op() as conn:
            return await self._load_compaction_state_unlocked(conn, user_id)

    async def compact_preference_deltas_cas(
        self,
        user_id: str,
        expected_version: int | None = None,
        new_watermark_seq: int | None = None,
        compacted_preferences: list[UserLongTermPreference] | None = None,
    ) -> bool:
        async with self._immediate_tx() as conn:
            state = await self._load_compaction_state_unlocked(conn, user_id)

            if expected_version is not None and expected_version != state.compaction_version:
                return False

            target_watermark = (
                new_watermark_seq if new_watermark_seq is not None else state.max_wal_seq
            )
            if target_watermark < state.watermark_seq:
                return False

            if compacted_preferences is not None:
                final_prefs = [p.model_copy(deep=True) for p in compacted_preferences]
            else:
                eligible_deltas = [
                    d for d in state.uncompacted_deltas if d.seq <= target_watermark
                ]
                final_prefs = fold_preference_deltas(
                    state.compacted_preferences,
                    eligible_deltas,
                )

            next_version = state.compaction_version + 1
            prefs_json = json.dumps(
                [p.model_dump(mode="json") for p in final_prefs],
                ensure_ascii=False,
            )
            now_ts = time.time()

            if state.compaction_version == 0:
                cursor = await conn.execute(
                    "SELECT 1 FROM user_preferences_compacted WHERE user_id = ?;",
                    (user_id,),
                )
                if await cursor.fetchone() is not None:
                    return False
                await conn.execute(
                    """
                    INSERT INTO user_preferences_compacted (
                        user_id, watermark_seq, compaction_version, preferences_json, updated_at_ts
                    ) VALUES (?, ?, ?, ?, ?);
                    """,
                    (user_id, target_watermark, next_version, prefs_json, now_ts),
                )
            else:
                upd = await conn.execute(
                    """
                    UPDATE user_preferences_compacted
                    SET watermark_seq = ?,
                        compaction_version = ?,
                        preferences_json = ?,
                        updated_at_ts = ?
                    WHERE user_id = ? AND compaction_version = ?;
                    """,
                    (
                        target_watermark,
                        next_version,
                        prefs_json,
                        now_ts,
                        user_id,
                        state.compaction_version,
                    ),
                )
                if upd.rowcount != 1:
                    return False

            # Garbage-collect ONLY deltas up to target_watermark; preserve all newer foreground deltas!
            await conn.execute(
                "DELETE FROM preference_delta_wal WHERE user_id = ? AND seq <= ?;",
                (user_id, target_watermark),
            )
            return True

    async def read_merged_user_preferences(
        self,
        user_id: str,
    ) -> list[UserLongTermPreference]:
        async with self._read_op() as conn:
            state = await self._load_compaction_state_unlocked(conn, user_id)
            return fold_preference_deltas(
                state.compacted_preferences,
                state.uncompacted_deltas,
            )
