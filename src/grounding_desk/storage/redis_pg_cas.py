"""Dual-tier Redis Lua CAS + PostgreSQL Transactional Ledger & Outbox Store.

Provides:
1. `CAS_COMMIT_LUA_SCRIPT`: Atomic server-side Redis Lua script enforcing all 3 fences
   (Human Ownership Fence, Turn Epoch Fence, State Version CAS Fence) + TTL renewal.
2. `POSTGRES_SCHEMA_SQL`: Production PostgreSQL 16+ DDL including `dialogue_session_events`
   (`UNIQUE(session_id, state_version)`), `memory_outbox` transactional outbox table,
   LSM preference compaction tables, and `FORCE ROW LEVEL SECURITY` tenant isolation policies.
3. `InMemoryLuaRedisEmulator` & `InMemoryPGPoolEmulator`: Deterministic local emulators
   enabling 100% daemon-free execution and adversarial concurrency verification.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import time
import uuid
from dataclasses import dataclass, field
from typing import Any
from weakref import WeakValueDictionary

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

CAS_COMMIT_LUA_SCRIPT = """
-- Atomic 3-Fence Session CAS Commit in Redis 7+
-- KEYS[1]: hot session hash key (e.g. gdesk:session:{session_id})
-- ARGV[1]: expected_version (integer)
-- ARGV[2]: writer_epoch (integer)
-- ARGV[3]: event_type (string: "STATE_TRANSITION" | "HUMAN_WRAP_UP" | ...)
-- ARGV[4]: new_ownership (string)
-- ARGV[5]: new_envelope_json (string)
-- ARGV[6]: ttl_seconds (integer)

if redis.call('EXISTS', KEYS[1]) == 0 then
    return {0, 'ERR_SESSION_EXPIRED'}
end

local cur_ownership = redis.call('HGET', KEYS[1], 'ownership')
local cur_epoch = tonumber(redis.call('HGET', KEYS[1], 'active_turn_epoch') or '0')
local cur_version = tonumber(redis.call('HGET', KEYS[1], 'state_version') or '0')

local expected_version = tonumber(ARGV[1])
local writer_epoch = tonumber(ARGV[2])
local event_type = ARGV[3]
local new_ownership = ARGV[4]
local new_envelope_json = ARGV[5]
local ttl_seconds = tonumber(ARGV[6])

-- Fence 1: Human Seat Ownership Fence
if cur_ownership == 'HUMAN_ACTIVE' and event_type ~= 'HUMAN_WRAP_UP' then
    return {0, 'ERR_OWNED_BY_HUMAN'}
end

-- Fence 2: Monotonic Turn Epoch Fence
if writer_epoch < cur_epoch then
    return {0, 'ERR_SUPERSEDED_EPOCH'}
end

-- Fence 3: Optimistic State Version CAS Fence
if cur_version ~= expected_version then
    return {0, 'ERR_VERSION_CONFLICT'}
end

local next_version = expected_version + 1
local next_epoch = cur_epoch
if writer_epoch > next_epoch then
    next_epoch = writer_epoch
end

redis.call('HSET', KEYS[1],
    'state_version', tostring(next_version),
    'active_turn_epoch', tostring(next_epoch),
    'ownership', new_ownership,
    'envelope_json', new_envelope_json
)
if ttl_seconds and ttl_seconds > 0 then
    redis.call('EXPIRE', KEYS[1], ttl_seconds)
end

return {1, 'OK', next_version, next_epoch}
""".strip()

BUMP_EPOCH_LUA_SCRIPT = """
-- Atomically increment active_turn_epoch on a live Redis session hash
if redis.call('EXISTS', KEYS[1]) == 0 then
    return {0, 'ERR_SESSION_EXPIRED'}
end
local next_epoch = redis.call('HINCRBY', KEYS[1], 'active_turn_epoch', 1)
local ttl_seconds = tonumber(ARGV[1])
if ttl_seconds and ttl_seconds > 0 then
    redis.call('EXPIRE', KEYS[1], ttl_seconds)
end
return {1, 'OK', next_epoch}
""".strip()

SET_OWNERSHIP_LUA_SCRIPT = """
-- Atomically update seat ownership on a live Redis session hash
if redis.call('EXISTS', KEYS[1]) == 0 then
    return {0, 'ERR_SESSION_EXPIRED'}
end
redis.call('HSET', KEYS[1], 'ownership', ARGV[1], 'envelope_json', ARGV[2])
local ttl_seconds = tonumber(ARGV[3])
if ttl_seconds and ttl_seconds > 0 then
    redis.call('EXPIRE', KEYS[1], ttl_seconds)
end
return {1, 'OK'}
""".strip()

POSTGRES_SCHEMA_SQL = """
-- Grounding-Desk Production PostgreSQL 16+ Schema with Row-Level Security (RLS)

CREATE TABLE IF NOT EXISTS dialogue_sessions (
    session_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    authenticated_user_id TEXT NOT NULL,
    ownership TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    active_turn_epoch INTEGER NOT NULL,
    envelope_snapshot JSONB NOT NULL,
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS dialogue_session_events (
    event_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    state_version INTEGER NOT NULL,
    turn_epoch INTEGER NOT NULL,
    event_type TEXT NOT NULL,
    commands_payload JSONB NOT NULL DEFAULT '[]'::jsonb,
    envelope_snapshot JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (session_id, state_version)
);

CREATE INDEX IF NOT EXISTS idx_pg_session_events_lookup
    ON dialogue_session_events (session_id, state_version);

CREATE TABLE IF NOT EXISTS memory_outbox (
    outbox_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    aggregate_type TEXT NOT NULL,
    event_type TEXT NOT NULL,
    payload JSONB NOT NULL,
    status TEXT NOT NULL DEFAULT 'PENDING',
    attempts INTEGER NOT NULL DEFAULT 0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    processed_at TIMESTAMPTZ
);

CREATE INDEX IF NOT EXISTS idx_pg_memory_outbox_pending
    ON memory_outbox (status, created_at)
    WHERE status = 'PENDING';

CREATE TABLE IF NOT EXISTS dialogue_messages (
    row_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    msg_id TEXT NOT NULL UNIQUE,
    session_id TEXT NOT NULL,
    role TEXT NOT NULL,
    content TEXT NOT NULL,
    attachments JSONB NOT NULL DEFAULT '[]'::jsonb,
    tool_calls JSONB NOT NULL DEFAULT '[]'::jsonb,
    tool_call_id TEXT,
    created_at_ts DOUBLE PRECISION NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_pg_messages_cursor
    ON dialogue_messages (session_id, row_id);

CREATE TABLE IF NOT EXISTS tool_receipts (
    receipt_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    turn_index INTEGER NOT NULL,
    tool_name TEXT NOT NULL,
    provenance TEXT NOT NULL,
    idempotency_key TEXT,
    verified_at_ts DOUBLE PRECISION NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS pinned_commitments (
    commitment_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    issue_id TEXT,
    created_at_turn INTEGER NOT NULL,
    fulfilled BOOLEAN NOT NULL DEFAULT FALSE,
    fulfillment_ref TEXT,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS service_issues (
    issue_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    customer_uid TEXT NOT NULL,
    status TEXT NOT NULL,
    updated_at_ts DOUBLE PRECISION NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS business_events (
    event_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    issue_id TEXT,
    occurred_at_ts DOUBLE PRECISION NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS whisper_cards (
    card_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    created_at_ts DOUBLE PRECISION NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS dpo_flywheel_samples (
    sample_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    created_at_ts DOUBLE PRECISION NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS artifacts (
    uri TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    raw_json TEXT NOT NULL,
    created_at_ts DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS summary_overlays (
    overlay_id BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    session_id TEXT NOT NULL,
    covered_up_to_turn INTEGER NOT NULL,
    created_at_ts DOUBLE PRECISION NOT NULL,
    payload JSONB NOT NULL
);

CREATE TABLE IF NOT EXISTS user_preferences_compacted (
    user_id TEXT PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    watermark_seq BIGINT NOT NULL DEFAULT 0,
    compaction_version BIGINT NOT NULL DEFAULT 0,
    preferences JSONB NOT NULL DEFAULT '[]'::jsonb,
    updated_at_ts DOUBLE PRECISION NOT NULL
);

CREATE TABLE IF NOT EXISTS preference_delta_wal (
    seq BIGSERIAL PRIMARY KEY,
    tenant_id TEXT NOT NULL DEFAULT 'default',
    user_id TEXT NOT NULL,
    op TEXT NOT NULL,
    preference JSONB NOT NULL,
    created_at_ts DOUBLE PRECISION NOT NULL
);

-- Multi-Tenant Strict Row-Level Security (RLS) Isolation
ALTER TABLE dialogue_sessions ENABLE ROW LEVEL SECURITY;
ALTER TABLE dialogue_sessions FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation_sessions ON dialogue_sessions
    USING (tenant_id = current_setting('app.current_tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true));

ALTER TABLE dialogue_session_events ENABLE ROW LEVEL SECURITY;
ALTER TABLE dialogue_session_events FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation_session_events ON dialogue_session_events
    USING (tenant_id = current_setting('app.current_tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true));

ALTER TABLE memory_outbox ENABLE ROW LEVEL SECURITY;
ALTER TABLE memory_outbox FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation_memory_outbox ON memory_outbox
    USING (tenant_id = current_setting('app.current_tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true));

ALTER TABLE dialogue_messages ENABLE ROW LEVEL SECURITY;
ALTER TABLE dialogue_messages FORCE ROW LEVEL SECURITY;
CREATE POLICY tenant_isolation_messages ON dialogue_messages
    USING (tenant_id = current_setting('app.current_tenant_id', true))
    WITH CHECK (tenant_id = current_setting('app.current_tenant_id', true));
""".strip()


class InMemoryLuaRedisEmulator:
    """Single-threaded atomic Redis hash & Lua script emulator for local verification."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._hashes: dict[str, dict[str, str]] = {}
        self._expires_at: dict[str, float] = {}
        self._scripts: dict[str, str] = {}
        self._cas_sha = hashlib.sha1(CAS_COMMIT_LUA_SCRIPT.encode("utf-8")).hexdigest()
        self._bump_sha = hashlib.sha1(BUMP_EPOCH_LUA_SCRIPT.encode("utf-8")).hexdigest()
        self._own_sha = hashlib.sha1(SET_OWNERSHIP_LUA_SCRIPT.encode("utf-8")).hexdigest()

    def _evict_if_expired_unlocked(self, key: str, now_ts: float | None = None) -> None:
        exp = self._expires_at.get(key)
        if exp is not None and (now_ts or time.time()) >= exp:
            self._hashes.pop(key, None)
            self._expires_at.pop(key, None)

    async def script_load(self, script: str) -> str:
        normalized = script.strip()
        sha = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        async with self._lock:
            self._scripts[sha] = normalized
        return sha

    async def exists(self, key: str) -> int:
        async with self._lock:
            self._evict_if_expired_unlocked(key)
            return 1 if key in self._hashes else 0

    async def delete(self, key: str) -> int:
        async with self._lock:
            existed = 1 if key in self._hashes else 0
            self._hashes.pop(key, None)
            self._expires_at.pop(key, None)
            return existed

    async def expire(self, key: str, ttl_seconds: int) -> int:
        async with self._lock:
            self._evict_if_expired_unlocked(key)
            if key not in self._hashes:
                return 0
            if ttl_seconds <= 0:
                self._hashes.pop(key, None)
                self._expires_at.pop(key, None)
            else:
                self._expires_at[key] = time.time() + float(ttl_seconds)
            return 1

    async def hget(self, key: str, field_name: str) -> str | None:
        async with self._lock:
            self._evict_if_expired_unlocked(key)
            bucket = self._hashes.get(key)
            return bucket.get(field_name) if bucket is not None else None

    async def hgetall(self, key: str) -> dict[str, str]:
        async with self._lock:
            self._evict_if_expired_unlocked(key)
            bucket = self._hashes.get(key)
            return dict(bucket) if bucket is not None else {}

    async def hset(
        self,
        key: str,
        mapping: dict[str, str] | None = None,
        **kwargs: str,
    ) -> int:
        async with self._lock:
            self._evict_if_expired_unlocked(key)
            bucket = self._hashes.setdefault(key, {})
            added = 0
            combined = dict(mapping or {})
            combined.update(kwargs)
            for k, v in combined.items():
                if k not in bucket:
                    added += 1
                bucket[k] = str(v)
            return added

    async def hsetnx_hash(
        self,
        key: str,
        mapping: dict[str, str],
        ttl_seconds: int = 86400,
    ) -> tuple[bool, dict[str, str]]:
        """Atomically initialize hash if key does not exist; return `(created, current_hash)`."""
        async with self._lock:
            self._evict_if_expired_unlocked(key)
            if key in self._hashes:
                return False, dict(self._hashes[key])
            self._hashes[key] = {k: str(v) for k, v in mapping.items()}
            if ttl_seconds > 0:
                self._expires_at[key] = time.time() + float(ttl_seconds)
            return True, dict(self._hashes[key])

    async def evalsha(
        self,
        sha: str,
        numkeys: int,
        *keys_and_args: Any,
    ) -> list[Any]:
        async with self._lock:
            if sha not in self._scripts:
                raise RuntimeError(f"NOSCRIPT No matching script for SHA {sha}")
            keys = [str(x) for x in keys_and_args[:numkeys]]
            argv = [str(x) for x in keys_and_args[numkeys:]]
            return self._execute_script_unlocked(sha, keys, argv)

    async def eval(
        self,
        script: str,
        numkeys: int,
        *keys_and_args: Any,
    ) -> list[Any]:
        normalized = script.strip()
        sha = hashlib.sha1(normalized.encode("utf-8")).hexdigest()
        async with self._lock:
            self._scripts[sha] = normalized
            keys = [str(x) for x in keys_and_args[:numkeys]]
            argv = [str(x) for x in keys_and_args[numkeys:]]
            return self._execute_script_unlocked(sha, keys, argv)

    def _execute_script_unlocked(
        self,
        sha: str,
        keys: list[str],
        argv: list[str],
    ) -> list[Any]:
        key = keys[0]
        self._evict_if_expired_unlocked(key)

        if sha == self._cas_sha:
            if key not in self._hashes:
                return [0, "ERR_SESSION_EXPIRED"]
            bucket = self._hashes[key]
            cur_ownership = bucket.get("ownership", "AI_ACTIVE")
            cur_epoch = int(bucket.get("active_turn_epoch", "0"))
            cur_version = int(bucket.get("state_version", "0"))

            expected_version = int(argv[0])
            writer_epoch = int(argv[1])
            event_type = argv[2]
            new_ownership = argv[3]
            new_envelope_json = argv[4]
            ttl_seconds = int(argv[5])

            if cur_ownership == "HUMAN_ACTIVE" and event_type != "HUMAN_WRAP_UP":
                return [0, "ERR_OWNED_BY_HUMAN"]
            if writer_epoch < cur_epoch:
                return [0, "ERR_SUPERSEDED_EPOCH"]
            if cur_version != expected_version:
                return [0, "ERR_VERSION_CONFLICT"]

            next_version = expected_version + 1
            next_epoch = max(cur_epoch, writer_epoch)
            bucket["state_version"] = str(next_version)
            bucket["active_turn_epoch"] = str(next_epoch)
            bucket["ownership"] = new_ownership
            bucket["envelope_json"] = new_envelope_json
            if ttl_seconds > 0:
                self._expires_at[key] = time.time() + float(ttl_seconds)
            return [1, "OK", next_version, next_epoch]

        if sha == self._bump_sha:
            if key not in self._hashes:
                return [0, "ERR_SESSION_EXPIRED"]
            bucket = self._hashes[key]
            next_epoch = int(bucket.get("active_turn_epoch", "0")) + 1
            bucket["active_turn_epoch"] = str(next_epoch)
            env_raw = bucket.get("envelope_json")
            if env_raw:
                env = SessionEnvelope.model_validate_json(env_raw)
                env.active_turn_epoch = next_epoch
                env.last_updated_ts = time.time()
                bucket["envelope_json"] = env.model_dump_json()
            ttl_seconds = int(argv[0]) if argv else 0
            if ttl_seconds > 0:
                self._expires_at[key] = time.time() + float(ttl_seconds)
            return [1, "OK", next_epoch]

        if sha == self._own_sha:
            if key not in self._hashes:
                return [0, "ERR_SESSION_EXPIRED"]
            bucket = self._hashes[key]
            bucket["ownership"] = argv[0]
            bucket["envelope_json"] = argv[1]
            ttl_seconds = int(argv[2]) if len(argv) > 2 else 0
            if ttl_seconds > 0:
                self._expires_at[key] = time.time() + float(ttl_seconds)
            return [1, "OK"]

        raise RuntimeError(f"Unsupported Lua script SHA in emulator: {sha}")

    async def close(self) -> None:
        return None


@dataclass
class OutboxRecord:
    """In-memory representation of a `memory_outbox` transactional event row."""

    outbox_id: int
    tenant_id: str
    session_id: str
    aggregate_type: str
    event_type: str
    payload: dict[str, Any]
    status: str = "PENDING"
    attempts: int = 0
    created_at_ts: float = field(default_factory=time.time)


class InMemoryPGPoolEmulator:
    """Transactional PostgreSQL cold-ledger, outbox, and RLS tenant isolation emulator."""

    def __init__(self) -> None:
        self._lock = asyncio.Lock()
        self._creation_locks: WeakValueDictionary[str, asyncio.Lock] = WeakValueDictionary()
        self.applied_schema_sql: str = ""
        self._active_tenant_rls: str | None = None

        self._event_seq: int = 0
        self._msg_seq: int = 0
        self._outbox_seq: int = 0
        self._wal_seq: int = 0

        # Cold session snapshots & `UNIQUE(session_id, state_version)` event log
        self._sessions: dict[str, tuple[str, str]] = {}  # session_id -> (tenant_id, envelope_json)
        self._session_events: dict[str, dict[int, tuple[str, str]]] = {}  # sid -> {ver: (tenant_id, record_json)}
        self._outbox: list[OutboxRecord] = []

        # Transcript
        self._messages: list[str] = []  # serialized StoredMessage JSON
        self._msg_by_id: dict[str, str] = {}

        # Authority & Memory Ledgers (all stored as immutable JSON strings for isolation)
        self._receipts: dict[str, str] = {}
        self._commitments: dict[str, str] = {}
        self._service_issues: dict[str, str] = {}
        self._business_events: dict[str, str] = {}
        self._whisper_cards: dict[str, str] = {}
        self._dpo_samples: dict[str, str] = {}
        self._artifacts: dict[str, str] = {}
        self._summary_overlays: list[str] = []

        # LSM Preference Compaction Tables
        self._prefs_compacted: dict[str, tuple[int, int, str, float]] = {}
        self._prefs_wal: list[tuple[int, str, str, str, float]] = []

    def set_rls_tenant(self, tenant_id: str | None) -> None:
        """Simulate `SET LOCAL app.current_tenant_id = ...` under `FORCE ROW LEVEL SECURITY`."""
        self._active_tenant_rls = tenant_id

    def _rls_allows(self, row_tenant_id: str) -> bool:
        if self._active_tenant_rls is None:
            return True
        return row_tenant_id == self._active_tenant_rls

    async def execute_schema(self, ddl_sql: str) -> None:
        async with self._lock:
            self.applied_schema_sql = ddl_sql

    def creation_lock(self, session_id: str) -> asyncio.Lock:
        """Serialize creation per ID across stores sharing this single-loop emulator."""
        return self._creation_locks.setdefault(session_id, asyncio.Lock())

    async def reject_expired_id(self, session_id: str) -> None:
        """Enforce globally unique IDs without loading another tenant's snapshot."""
        async with self._lock:
            if self._session_events.get(session_id):
                raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)

    async def append_session_event_and_outbox(
        self,
        *,
        tenant_id: str,
        session_id: str,
        state_version: int,
        turn_epoch: int,
        event_type: str,
        commands_payload: list[dict[str, Any]],
        envelope: SessionEnvelope,
    ) -> SessionEventRecord:
        async with self._lock:
            if not self._rls_allows(tenant_id):
                raise PermissionError(
                    f"RLS policy violation: current tenant '{self._active_tenant_rls}' "
                    f"cannot write tenant '{tenant_id}'"
                )
            by_ver = self._session_events.setdefault(session_id, {})
            if state_version in by_ver:
                raise StaleSessionCommitError(
                    "ERR_VERSION_CONFLICT",
                    session_id=session_id,
                    details={"pg_unique_violation_version": state_version},
                )

            self._event_seq += 1
            now_ts = time.time()
            record = SessionEventRecord(
                event_id=self._event_seq,
                session_id=session_id,
                state_version=state_version,
                turn_epoch=turn_epoch,
                event_type=event_type,
                commands_payload=list(commands_payload),
                envelope_snapshot=envelope.model_copy(deep=True),
                created_at_ts=now_ts,
            )
            by_ver[state_version] = (tenant_id, record.model_dump_json())
            self._sessions[session_id] = (tenant_id, envelope.model_dump_json())

            self._outbox_seq += 1
            self._outbox.append(
                OutboxRecord(
                    outbox_id=self._outbox_seq,
                    tenant_id=tenant_id,
                    session_id=session_id,
                    aggregate_type="DIALOGUE_SESSION",
                    event_type=event_type,
                    payload={
                        "state_version": state_version,
                        "turn_epoch": turn_epoch,
                        "commands_count": len(commands_payload),
                    },
                    created_at_ts=now_ts,
                )
            )
            return record

    async def update_cold_session_snapshot(
        self,
        tenant_id: str,
        envelope: SessionEnvelope,
    ) -> None:
        async with self._lock:
            if not self._rls_allows(tenant_id):
                raise PermissionError("RLS policy violation on dialogue_sessions update")
            self._sessions[envelope.session_id] = (tenant_id, envelope.model_dump_json())

    async def get_cold_session_snapshot(self, session_id: str) -> SessionEnvelope | None:
        async with self._lock:
            item = self._sessions.get(session_id)
            if item is None:
                return None
            tenant_id, env_json = item
            if not self._rls_allows(tenant_id):
                return None
            return SessionEnvelope.model_validate_json(env_json)

    async def list_session_events(self, session_id: str) -> list[SessionEventRecord]:
        async with self._lock:
            by_ver = self._session_events.get(session_id, {})
            results: list[SessionEventRecord] = []
            for ver in sorted(by_ver):
                tenant_id, raw_json = by_ver[ver]
                if self._rls_allows(tenant_id):
                    results.append(SessionEventRecord.model_validate_json(raw_json))
            return results

    async def get_session_event(
        self,
        session_id: str,
        state_version: int,
    ) -> SessionEventRecord | None:
        async with self._lock:
            by_ver = self._session_events.get(session_id, {})
            entry = by_ver.get(state_version)
            if entry is None:
                return None
            tenant_id, raw_json = entry
            if not self._rls_allows(tenant_id):
                return None
            return SessionEventRecord.model_validate_json(raw_json)

    async def list_outbox_events(self, session_id: str | None = None) -> list[OutboxRecord]:
        async with self._lock:
            return [
                OutboxRecord(
                    outbox_id=item.outbox_id,
                    tenant_id=item.tenant_id,
                    session_id=item.session_id,
                    aggregate_type=item.aggregate_type,
                    event_type=item.event_type,
                    payload=dict(item.payload),
                    status=item.status,
                    attempts=item.attempts,
                    created_at_ts=item.created_at_ts,
                )
                for item in self._outbox
                if self._rls_allows(item.tenant_id)
                and (session_id is None or item.session_id == session_id)
            ]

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
        async with self._lock:
            existing_json = self._msg_by_id.get(effective_msg_id)
            if existing_json is not None:
                return StoredMessage.model_validate_json(existing_json)

            self._msg_seq += 1
            stored = StoredMessage(
                row_id=self._msg_seq,
                msg_id=effective_msg_id,
                session_id=session_id,
                role=role,
                content=content,
                attachments=list(attachments or []),
                tool_calls=list(tool_calls or []),
                tool_call_id=tool_call_id,
                created_at_ts=effective_ts,
            )
            dumped = stored.model_dump_json()
            self._messages.append(dumped)
            self._msg_by_id[effective_msg_id] = dumped
            return stored.model_copy(deep=True)

    async def list_messages(self, session_id: str) -> list[StoredMessage]:
        async with self._lock:
            out: list[StoredMessage] = []
            for raw in self._messages:
                msg = StoredMessage.model_validate_json(raw)
                if msg.session_id == session_id:
                    out.append(msg)
            out.sort(key=lambda m: m.row_id)
            return out

    async def save_receipt(self, receipt: ToolReceipt) -> None:
        async with self._lock:
            self._receipts[receipt.receipt_id] = receipt.model_dump_json()

    async def list_receipts(self, session_id: str) -> list[ToolReceipt]:
        async with self._lock:
            return [
                r
                for raw in self._receipts.values()
                if (r := ToolReceipt.model_validate_json(raw)).session_id == session_id
            ]

    async def save_pinned_commitment(self, commitment: PinnedCommitment) -> None:
        async with self._lock:
            self._commitments[commitment.commitment_id] = commitment.model_dump_json()

    async def list_pinned_commitments(self, session_id: str) -> list[PinnedCommitment]:
        async with self._lock:
            return [
                c
                for raw in self._commitments.values()
                if (c := PinnedCommitment.model_validate_json(raw)).session_id == session_id
            ]

    async def update_commitment_fulfillment(
        self,
        session_id: str,
        commitment_id: str,
        fulfilled: bool,
        ref: str | None = None,
    ) -> PinnedCommitment | None:
        async with self._lock:
            raw = self._commitments.get(commitment_id)
            if raw is None:
                return None
            commitment = PinnedCommitment.model_validate_json(raw)
            if commitment.session_id != session_id:
                return None
            commitment.fulfilled = fulfilled
            commitment.fulfillment_ref = ref
            self._commitments[commitment_id] = commitment.model_dump_json()
            return commitment.model_copy(deep=True)

    async def save_service_issue(self, issue: ServiceIssue) -> None:
        async with self._lock:
            self._service_issues[issue.issue_id] = issue.model_dump_json()

    async def get_service_issue(self, issue_id: str) -> ServiceIssue | None:
        async with self._lock:
            raw = self._service_issues.get(issue_id)
            return ServiceIssue.model_validate_json(raw) if raw else None

    async def list_open_issues_for_user(self, customer_uid: str) -> list[ServiceIssue]:
        async with self._lock:
            issues = [
                iss
                for raw in self._service_issues.values()
                if (iss := ServiceIssue.model_validate_json(raw)).customer_uid == customer_uid
                and iss.status not in ("RESOLVED", "CLOSED")
            ]
            issues.sort(key=lambda item: item.updated_at_ts, reverse=True)
            return issues

    async def save_business_event(self, event: BusinessEvent) -> None:
        async with self._lock:
            self._business_events[event.event_id] = event.model_dump_json()

    async def list_business_events(
        self,
        session_id: str | None = None,
        issue_id: str | None = None,
    ) -> list[BusinessEvent]:
        async with self._lock:
            results: list[BusinessEvent] = []
            for raw in self._business_events.values():
                ev = BusinessEvent.model_validate_json(raw)
                if session_id is not None and ev.session_id != session_id:
                    continue
                if issue_id is not None and ev.issue_id != issue_id:
                    continue
                results.append(ev)
            return results

    async def save_whisper_card(self, card: WhisperCard) -> None:
        async with self._lock:
            self._whisper_cards[card.card_id] = card.model_dump_json()

    async def get_latest_whisper_card(self, session_id: str) -> WhisperCard | None:
        async with self._lock:
            matching = [
                c
                for raw in self._whisper_cards.values()
                if (c := WhisperCard.model_validate_json(raw)).session_id == session_id
            ]
            if not matching:
                return None
            matching.sort(key=lambda item: item.created_at_ts)
            return matching[-1]

    async def save_dpo_sample(self, sample: DPOFlywheelSample) -> None:
        async with self._lock:
            self._dpo_samples[sample.sample_id] = sample.model_dump_json()

    async def list_dpo_samples(
        self,
        session_id: str | None = None,
    ) -> list[DPOFlywheelSample]:
        async with self._lock:
            return [
                s
                for raw in self._dpo_samples.values()
                if (s := DPOFlywheelSample.model_validate_json(raw))
                and (session_id is None or s.session_id == session_id)
            ]

    async def save_artifact(self, uri: str, raw_json: str) -> None:
        async with self._lock:
            self._artifacts[uri] = raw_json

    async def get_artifact(self, uri: str) -> str | None:
        async with self._lock:
            return self._artifacts.get(uri)

    async def save_summary_overlay(self, overlay: SummaryOverlay) -> None:
        async with self._lock:
            self._summary_overlays.append(overlay.model_dump_json())

    async def get_latest_summary_overlay(self, session_id: str) -> SummaryOverlay | None:
        async with self._lock:
            candidates = [
                ov
                for raw in self._summary_overlays
                if (ov := SummaryOverlay.model_validate_json(raw)).session_id == session_id
            ]
            if not candidates:
                return None
            candidates.sort(key=lambda item: item.covered_up_to_turn)
            return candidates[-1]

    async def append_preference_wal_delta(
        self,
        preference: UserLongTermPreference,
        op: PreferenceDeltaOp = "UPSERT",
    ) -> int:
        async with self._lock:
            self._wal_seq += 1
            seq = self._wal_seq
            self._prefs_wal.append(
                (seq, preference.user_id, op, preference.model_dump_json(), time.time())
            )
            return seq

    def _load_compaction_state_unlocked(self, user_id: str) -> PreferenceCompactionState:
        mat = self._prefs_compacted.get(user_id)
        if mat is not None:
            watermark_seq, compaction_version, prefs_json, _ = mat
            compacted = [
                UserLongTermPreference.model_validate(item) for item in json.loads(prefs_json)
            ]
        else:
            watermark_seq = 0
            compaction_version = 0
            compacted = []

        deltas = [
            PreferenceWalEntry(
                seq=seq,
                user_id=uid,
                op=op,  # type: ignore[arg-type]
                preference=UserLongTermPreference.model_validate_json(pjson),
                created_at_ts=ts,
            )
            for (seq, uid, op, pjson, ts) in self._prefs_wal
            if uid == user_id and seq > watermark_seq
        ]
        deltas.sort(key=lambda d: d.seq)
        max_wal_seq = deltas[-1].seq if deltas else watermark_seq
        return PreferenceCompactionState(
            user_id=user_id,
            watermark_seq=watermark_seq,
            compaction_version=compaction_version,
            compacted_preferences=compacted,
            uncompacted_deltas=deltas,
            max_wal_seq=max_wal_seq,
        )

    async def get_preference_compaction_state(self, user_id: str) -> PreferenceCompactionState:
        async with self._lock:
            return self._load_compaction_state_unlocked(user_id)

    async def compact_preference_deltas_cas(
        self,
        user_id: str,
        expected_version: int | None = None,
        new_watermark_seq: int | None = None,
        compacted_preferences: list[UserLongTermPreference] | None = None,
    ) -> bool:
        async with self._lock:
            state = self._load_compaction_state_unlocked(user_id)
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
                eligible = [d for d in state.uncompacted_deltas if d.seq <= target_watermark]
                final_prefs = fold_preference_deltas(state.compacted_preferences, eligible)

            next_version = state.compaction_version + 1
            prefs_json = json.dumps(
                [p.model_dump(mode="json") for p in final_prefs],
                ensure_ascii=False,
            )
            self._prefs_compacted[user_id] = (
                target_watermark,
                next_version,
                prefs_json,
                time.time(),
            )
            self._prefs_wal = [
                row
                for row in self._prefs_wal
                if not (row[1] == user_id and row[0] <= target_watermark)
            ]
            return True

    async def close(self) -> None:
        return None


class RedisPostgresCASStore(AbstractSessionStore):
    """Production dual-tier hot-Redis Lua CAS + cold-PostgreSQL ledger & outbox store."""

    def __init__(
        self,
        redis_client: InMemoryLuaRedisEmulator | None = None,
        pg_pool: InMemoryPGPoolEmulator | None = None,
        *,
        key_prefix: str = "gdesk:session",
        session_ttl_seconds: int = 86400,
    ) -> None:
        self._redis = redis_client if redis_client is not None else InMemoryLuaRedisEmulator()
        self._pg = pg_pool if pg_pool is not None else InMemoryPGPoolEmulator()
        self._key_prefix = key_prefix
        self._session_ttl = session_ttl_seconds
        self._cas_sha: str | None = None
        self._bump_sha: str | None = None
        self._own_sha: str | None = None
        self._coord_lock = asyncio.Lock()
        self._initialized = False

    @property
    def redis_client(self) -> InMemoryLuaRedisEmulator:
        return self._redis

    @property
    def pg_pool(self) -> InMemoryPGPoolEmulator:
        return self._pg

    def _session_key(self, session_id: str) -> str:
        return f"{self._key_prefix}:{session_id}"

    async def initialize(self) -> None:
        async with self._coord_lock:
            if self._initialized:
                return
            self._cas_sha = await self._redis.script_load(CAS_COMMIT_LUA_SCRIPT)
            self._bump_sha = await self._redis.script_load(BUMP_EPOCH_LUA_SCRIPT)
            self._own_sha = await self._redis.script_load(SET_OWNERSHIP_LUA_SCRIPT)
            await self._pg.execute_schema(POSTGRES_SCHEMA_SQL)
            self._initialized = True

    async def close(self) -> None:
        async with self._coord_lock:
            await self._redis.close()
            await self._pg.close()
            self._initialized = False

    async def _ensure_initialized(self) -> None:
        if not self._initialized:
            await self.initialize()

    async def expire_session(self, session_id: str) -> None:
        """Evict hot Redis session hash (simulating Redis TTL expiration)."""
        await self._ensure_initialized()
        await self._redis.delete(self._session_key(session_id))

    # ------------------------------------------------------------------
    # L1 Session Envelope & 3-Fence Atomic CAS via Redis Lua + PG Outbox
    # ------------------------------------------------------------------

    async def get_envelope(self, session_id: str) -> SessionEnvelope | None:
        await self._ensure_initialized()
        raw_hash = await self._redis.hgetall(self._session_key(session_id))
        if not raw_hash or "envelope_json" not in raw_hash:
            return None
        envelope = SessionEnvelope.model_validate_json(raw_hash["envelope_json"])
        envelope.ownership = SessionOwnership(raw_hash["ownership"])
        envelope.state_version = int(raw_hash["state_version"])
        envelope.active_turn_epoch = int(raw_hash["active_turn_epoch"])
        return envelope

    async def get_or_create_envelope(
        self,
        session_id: str,
        authenticated_user_id: str,
        tenant_id: str = "default",
        channel: str = "app_im",
    ) -> SessionEnvelope:
        await self._ensure_initialized()
        key = self._session_key(session_id)
        async with self._coord_lock, self._pg.creation_lock(session_id):
            existing_hash = await self._redis.hgetall(key)
            if existing_hash and "envelope_json" in existing_hash:
                envelope = SessionEnvelope.model_validate_json(existing_hash["envelope_json"])
                envelope.ownership = SessionOwnership(existing_hash["ownership"])
                envelope.state_version = int(existing_hash["state_version"])
                envelope.active_turn_epoch = int(existing_hash["active_turn_epoch"])
                return envelope

            # Check before publishing a new hot hash so retries cannot see a false v1.
            await self._pg.reject_expired_id(session_id)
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
            created, _ = await self._redis.hsetnx_hash(
                key,
                {
                    "state_version": "1",
                    "active_turn_epoch": "0",
                    "ownership": envelope.ownership.value,
                    "envelope_json": env_json,
                },
                ttl_seconds=self._session_ttl,
            )
            if not created:
                current = await self.get_envelope(session_id)
                if current is None:
                    raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)
                return current
            await self._pg.append_session_event_and_outbox(
                tenant_id=tenant_id,
                session_id=session_id,
                state_version=1,
                turn_epoch=0,
                event_type="SESSION_CREATED",
                commands_payload=[],
                envelope=envelope,
            )
            return envelope.model_copy(deep=True)

    async def bump_turn_epoch(self, session_id: str) -> int:
        await self._ensure_initialized()
        assert self._bump_sha is not None
        res = await self._redis.evalsha(
            self._bump_sha,
            1,
            self._session_key(session_id),
            self._session_ttl,
        )
        if int(res[0]) == 0:
            raise StaleSessionCommitError(str(res[1]), session_id=session_id)
        return int(res[2])

    async def set_ownership_atomic(
        self,
        session_id: str,
        ownership: SessionOwnership,
    ) -> SessionEnvelope:
        await self._ensure_initialized()
        assert self._own_sha is not None
        key = self._session_key(session_id)
        async with self._coord_lock:
            raw_hash = await self._redis.hgetall(key)
            if not raw_hash or "envelope_json" not in raw_hash:
                raise StaleSessionCommitError("ERR_SESSION_EXPIRED", session_id=session_id)

            envelope = SessionEnvelope.model_validate_json(raw_hash["envelope_json"])
            envelope.ownership = ownership
            envelope.state_version = int(raw_hash["state_version"])
            envelope.active_turn_epoch = int(raw_hash["active_turn_epoch"])
            envelope.last_updated_ts = time.time()
            env_json = envelope.model_dump_json()

            res = await self._redis.evalsha(
                self._own_sha,
                1,
                key,
                ownership.value,
                env_json,
                self._session_ttl,
            )
            if int(res[0]) == 0:
                raise StaleSessionCommitError(str(res[1]), session_id=session_id)
            await self._pg.update_cold_session_snapshot(envelope.tenant_id, envelope)
            return envelope.model_copy(deep=True)

    async def commit_envelope_cas(
        self,
        expected_version: int,
        writer_epoch: int,
        envelope: SessionEnvelope,
        event_type: str = "STATE_TRANSITION",
        commands_audit: list[dict[str, Any]] | None = None,
    ) -> None:
        await self._ensure_initialized()
        assert self._cas_sha is not None
        session_id = envelope.session_id
        key = self._session_key(session_id)

        async with self._coord_lock:
            candidate = envelope.model_copy(deep=True)
            candidate.state_version = expected_version + 1
            candidate.last_updated_ts = time.time()

            res = await self._redis.evalsha(
                self._cas_sha,
                1,
                key,
                expected_version,
                writer_epoch,
                event_type,
                candidate.ownership.value,
                candidate.model_dump_json(),
                self._session_ttl,
            )
            if int(res[0]) == 0:
                raise StaleSessionCommitError(str(res[1]), session_id=session_id)

            next_version = int(res[2])
            next_epoch = int(res[3])
            envelope.state_version = next_version
            envelope.active_turn_epoch = next_epoch
            envelope.last_updated_ts = candidate.last_updated_ts

            # Ensure stored Redis envelope_json reflects exact effective next_epoch
            await self._redis.hset(key, envelope_json=envelope.model_dump_json())

            await self._pg.append_session_event_and_outbox(
                tenant_id=envelope.tenant_id,
                session_id=session_id,
                state_version=next_version,
                turn_epoch=next_epoch,
                event_type=event_type,
                commands_payload=commands_audit or [],
                envelope=envelope,
            )

    async def list_session_events(self, session_id: str) -> list[SessionEventRecord]:
        await self._ensure_initialized()
        return await self._pg.list_session_events(session_id)

    async def get_session_event(
        self,
        session_id: str,
        state_version: int,
    ) -> SessionEventRecord | None:
        await self._ensure_initialized()
        return await self._pg.get_session_event(session_id, state_version)

    async def create_forked_envelope(
        self,
        envelope: SessionEnvelope,
        source_session_id: str,
        source_version: int,
    ) -> SessionEnvelope:
        await self._ensure_initialized()
        key = self._session_key(envelope.session_id)
        async with self._coord_lock, self._pg.creation_lock(envelope.session_id):
            if await self._redis.exists(key) == 1:
                raise ValueError(f"Target fork session '{envelope.session_id}' already exists")

            await self._pg.reject_expired_id(envelope.session_id)
            forked = envelope.model_copy(deep=True)
            forked.last_updated_ts = time.time()
            env_json = forked.model_dump_json()

            created, _ = await self._redis.hsetnx_hash(
                key,
                {
                    "state_version": str(forked.state_version),
                    "active_turn_epoch": str(forked.active_turn_epoch),
                    "ownership": forked.ownership.value,
                    "envelope_json": env_json,
                },
                ttl_seconds=self._session_ttl,
            )
            if not created:
                raise ValueError(f"Target fork session '{envelope.session_id}' already exists")

            await self._pg.append_session_event_and_outbox(
                tenant_id=forked.tenant_id,
                session_id=forked.session_id,
                state_version=forked.state_version,
                turn_epoch=forked.active_turn_epoch,
                event_type="FORKED_FROM_VERSION",
                commands_payload=[
                    {
                        "forked_from_session_id": source_session_id,
                        "forked_from_version": source_version,
                    }
                ],
                envelope=forked,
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
        await self._ensure_initialized()
        return await self._pg.append_message(
            session_id=session_id,
            role=role,
            content=content,
            attachments=attachments,
            tool_calls=tool_calls,
            tool_call_id=tool_call_id,
            msg_id=msg_id,
            created_at_ts=created_at_ts,
        )

    async def list_messages(self, session_id: str) -> list[StoredMessage]:
        await self._ensure_initialized()
        return await self._pg.list_messages(session_id)

    async def claim_unanswered_turn_batch(self, session_id: str) -> TurnBatchPayload:
        await self._ensure_initialized()
        messages = await self._pg.list_messages(session_id)
        last_reply_row_id = 0
        for msg in messages:
            if msg.role in ("assistant", "human_agent") and msg.row_id > last_reply_row_id:
                last_reply_row_id = msg.row_id

        unanswered_user_msgs = [
            msg for msg in messages if msg.row_id > last_reply_row_id and msg.role == "user"
        ]
        return build_turn_batch_payload(unanswered_user_msgs)

    # ------------------------------------------------------------------
    # Receipt Ledger, Authority Objects, Handoff & Artifacts
    # ------------------------------------------------------------------

    async def save_receipt(self, receipt: ToolReceipt) -> None:
        await self._ensure_initialized()
        await self._pg.save_receipt(receipt)

    async def list_receipts(self, session_id: str) -> list[ToolReceipt]:
        await self._ensure_initialized()
        return await self._pg.list_receipts(session_id)

    async def save_pinned_commitment(self, commitment: PinnedCommitment) -> None:
        await self._ensure_initialized()
        await self._pg.save_pinned_commitment(commitment)

    async def list_pinned_commitments(self, session_id: str) -> list[PinnedCommitment]:
        await self._ensure_initialized()
        return await self._pg.list_pinned_commitments(session_id)

    async def update_commitment_fulfillment(
        self,
        session_id: str,
        commitment_id: str,
        fulfilled: bool,
        ref: str | None = None,
    ) -> PinnedCommitment | None:
        await self._ensure_initialized()
        return await self._pg.update_commitment_fulfillment(
            session_id=session_id,
            commitment_id=commitment_id,
            fulfilled=fulfilled,
            ref=ref,
        )

    async def save_service_issue(self, issue: ServiceIssue) -> None:
        await self._ensure_initialized()
        await self._pg.save_service_issue(issue)

    async def get_service_issue(self, issue_id: str) -> ServiceIssue | None:
        await self._ensure_initialized()
        return await self._pg.get_service_issue(issue_id)

    async def list_open_issues_for_user(self, customer_uid: str) -> list[ServiceIssue]:
        await self._ensure_initialized()
        return await self._pg.list_open_issues_for_user(customer_uid)

    async def save_business_event(self, event: BusinessEvent) -> None:
        await self._ensure_initialized()
        await self._pg.save_business_event(event)

    async def list_business_events(
        self,
        session_id: str | None = None,
        issue_id: str | None = None,
    ) -> list[BusinessEvent]:
        await self._ensure_initialized()
        return await self._pg.list_business_events(session_id=session_id, issue_id=issue_id)

    async def save_whisper_card(self, card: WhisperCard) -> None:
        await self._ensure_initialized()
        await self._pg.save_whisper_card(card)

    async def get_latest_whisper_card(self, session_id: str) -> WhisperCard | None:
        await self._ensure_initialized()
        return await self._pg.get_latest_whisper_card(session_id)

    async def save_dpo_sample(self, sample: DPOFlywheelSample) -> None:
        await self._ensure_initialized()
        await self._pg.save_dpo_sample(sample)

    async def list_dpo_samples(
        self,
        session_id: str | None = None,
    ) -> list[DPOFlywheelSample]:
        await self._ensure_initialized()
        return await self._pg.list_dpo_samples(session_id=session_id)

    async def save_artifact(self, uri: str, raw_json: str) -> None:
        await self._ensure_initialized()
        await self._pg.save_artifact(uri, raw_json)

    async def get_artifact(self, uri: str) -> str | None:
        await self._ensure_initialized()
        return await self._pg.get_artifact(uri)

    async def save_summary_overlay(self, overlay: SummaryOverlay) -> None:
        await self._ensure_initialized()
        await self._pg.save_summary_overlay(overlay)

    async def get_latest_summary_overlay(self, session_id: str) -> SummaryOverlay | None:
        await self._ensure_initialized()
        return await self._pg.get_latest_summary_overlay(session_id)

    # ------------------------------------------------------------------
    # LSM-Tree Read-Your-Writes User Preference Store
    # ------------------------------------------------------------------

    async def append_preference_wal_delta(
        self,
        preference: UserLongTermPreference,
        op: PreferenceDeltaOp = "UPSERT",
    ) -> int:
        await self._ensure_initialized()
        return await self._pg.append_preference_wal_delta(preference, op=op)

    async def get_preference_compaction_state(
        self,
        user_id: str,
    ) -> PreferenceCompactionState:
        await self._ensure_initialized()
        return await self._pg.get_preference_compaction_state(user_id)

    async def compact_preference_deltas_cas(
        self,
        user_id: str,
        expected_version: int | None = None,
        new_watermark_seq: int | None = None,
        compacted_preferences: list[UserLongTermPreference] | None = None,
    ) -> bool:
        await self._ensure_initialized()
        return await self._pg.compact_preference_deltas_cas(
            user_id=user_id,
            expected_version=expected_version,
            new_watermark_seq=new_watermark_seq,
            compacted_preferences=compacted_preferences,
        )

    async def read_merged_user_preferences(
        self,
        user_id: str,
    ) -> list[UserLongTermPreference]:
        await self._ensure_initialized()
        state = await self._pg.get_preference_compaction_state(user_id)
        return fold_preference_deltas(state.compacted_preferences, state.uncompacted_deltas)
