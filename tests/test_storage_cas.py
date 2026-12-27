"""Comprehensive async CAS concurrency, ledger, LSM preference & time-travel tests."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from pathlib import Path

import aiosqlite
import pytest

from grounding_desk.contracts import (
    BusinessEvent,
    CandidateOption,
    ConstraintAwareSlotEntry,
    DPOFlywheelSample,
    DialogueFrame,
    FrameStatus,
    GroundingStage,
    PendingConfirmation,
    PendingQuestion,
    PinnedCommitment,
    ServiceIssue,
    SessionOwnership,
    SlotSource,
    SummaryOverlay,
    ToolReceipt,
    UserLongTermPreference,
    WhisperCard,
)
from grounding_desk.storage import (
    CAS_COMMIT_LUA_SCRIPT,
    POSTGRES_SCHEMA_SQL,
    AbstractSessionStore,
    RedisPostgresCASStore,
    SQLiteCASStore,
    StaleSessionCommitError,
    TimeTravelDebugger,
)


@pytest.fixture(params=["sqlite", "redis_pg"])
async def store(request: pytest.FixtureRequest) -> AsyncIterator[AbstractSessionStore]:
    """Parameterized fixture running tests identically against SQLite and Redis+PG stores."""
    if request.param == "sqlite":
        backend: AbstractSessionStore = SQLiteCASStore(":memory:")
    else:
        backend = RedisPostgresCASStore()
    await backend.initialize()
    try:
        yield backend
    finally:
        await backend.close()


async def test_get_or_create_envelope_and_initial_event(store: AbstractSessionStore) -> None:
    assert await store.get_envelope("sess_init") is None

    created = await store.get_or_create_envelope(
        "sess_init",
        authenticated_user_id="usr_1001",
        tenant_id="tenant_alpha",
        channel="miniapp",
    )
    assert created.session_id == "sess_init"
    assert created.authenticated_user_id == "usr_1001"
    assert created.tenant_id == "tenant_alpha"
    assert created.channel == "miniapp"
    assert created.state_version == 1
    assert created.active_turn_epoch == 0
    assert created.ownership == SessionOwnership.AI_ACTIVE

    # Second call is idempotent and returns isolated copy
    fetched = await store.get_or_create_envelope("sess_init", authenticated_user_id="usr_other")
    assert fetched.authenticated_user_id == "usr_1001"
    assert fetched.state_version == 1

    events = await store.list_session_events("sess_init")
    assert len(events) == 1
    assert events[0].state_version == 1
    assert events[0].event_type == "SESSION_CREATED"


async def test_concurrent_worker_epoch_fencing_pod_a_rejected_after_pod_b(
    store: AbstractSessionStore,
) -> None:
    """Pod-A (epoch 7) must be rejected with ERR_SUPERSEDED_EPOCH after Pod-B (epoch 8) commits."""
    env = await store.get_or_create_envelope("sess_epoch_race", "usr_race")

    # Advance session through epochs up to 7 (Pod-A claims turn epoch 7)
    epoch_a = 0
    for _ in range(7):
        epoch_a = await store.bump_turn_epoch("sess_epoch_race")
    assert epoch_a == 7

    pod_a_env = await store.get_envelope("sess_epoch_race")
    assert pod_a_env is not None
    pod_a_expected_ver = pod_a_env.state_version

    # User sends follow-up burst; Pod-B claims turn epoch 8 and commits first
    epoch_b = await store.bump_turn_epoch("sess_epoch_race")
    assert epoch_b == 8

    pod_b_env = await store.get_envelope("sess_epoch_race")
    assert pod_b_env is not None
    pod_b_env.turn_index = 1
    pod_b_env.frame_stack.append(
        DialogueFrame(
            frame_id="frm_exchange",
            flow_id="exchange_size",
            local_slots={
                "target_size": ConstraintAwareSlotEntry(
                    value="43",
                    source=SlotSource.USER_EXPLICIT,
                    confirmed=True,
                )
            },
        )
    )
    await store.commit_envelope_cas(
        expected_version=pod_b_env.state_version,
        writer_epoch=epoch_b,
        envelope=pod_b_env,
        commands_audit=[{"action": "START_FLOW", "flow_id": "exchange_size"}],
    )

    # Late Pod-A (epoch 7) finishes slow LLM call and attempts to commit stale refund frame
    pod_a_env.frame_stack.append(DialogueFrame(frame_id="frm_stale_refund", flow_id="refund_order"))
    with pytest.raises(StaleSessionCommitError) as exc_info:
        await store.commit_envelope_cas(
            expected_version=pod_a_expected_ver,
            writer_epoch=epoch_a,
            envelope=pod_a_env,
        )
    assert exc_info.value.reason == "ERR_SUPERSEDED_EPOCH"

    # Verify Pod-B's state remained intact
    final_env = await store.get_envelope("sess_epoch_race")
    assert final_env is not None
    assert final_env.state_version == 2
    assert final_env.active_turn_epoch == 8
    assert final_env.active_flow_id == "exchange_size"


async def test_optimistic_version_conflict_detection(store: AbstractSessionStore) -> None:
    """Two writers at the same epoch reading v=1: second writer fails Fence 3 (ERR_VERSION_CONFLICT)."""
    await store.get_or_create_envelope("sess_ver_race", "usr_v")
    epoch = await store.bump_turn_epoch("sess_ver_race")

    worker_1_env = await store.get_envelope("sess_ver_race")
    worker_2_env = await store.get_envelope("sess_ver_race")
    assert worker_1_env is not None and worker_2_env is not None

    worker_1_env.turn_index = 1
    await store.commit_envelope_cas(
        expected_version=1,
        writer_epoch=epoch,
        envelope=worker_1_env,
    )

    worker_2_env.turn_index = 99
    with pytest.raises(StaleSessionCommitError) as exc_info:
        await store.commit_envelope_cas(
            expected_version=1,
            writer_epoch=epoch,
            envelope=worker_2_env,
        )
    assert exc_info.value.reason == "ERR_VERSION_CONFLICT"

    persisted = await store.get_envelope("sess_ver_race")
    assert persisted is not None
    assert persisted.state_version == 2
    assert persisted.turn_index == 1


async def test_human_active_fence_blocks_late_ai_and_allows_human_wrap_up(
    store: AbstractSessionStore,
) -> None:
    """Fence 1 blocks AI writes during HUMAN_ACTIVE while permitting HUMAN_WRAP_UP transition."""
    await store.get_or_create_envelope("sess_handoff", "usr_vip")
    epoch = await store.bump_turn_epoch("sess_handoff")

    in_flight_ai_env = await store.get_envelope("sess_handoff")
    assert in_flight_ai_env is not None

    # Human agent claims seat atomically while AI worker is still in flight
    human_owned = await store.set_ownership_atomic("sess_handoff", SessionOwnership.HUMAN_ACTIVE)
    assert human_owned.ownership == SessionOwnership.HUMAN_ACTIVE

    # Late AI worker has valid epoch and valid expected_version, yet MUST fail Fence 1!
    in_flight_ai_env.turn_index = 2
    with pytest.raises(StaleSessionCommitError) as exc_info:
        await store.commit_envelope_cas(
            expected_version=in_flight_ai_env.state_version,
            writer_epoch=epoch,
            envelope=in_flight_ai_env,
            event_type="STATE_TRANSITION",
        )
    assert exc_info.value.reason == "ERR_OWNED_BY_HUMAN"

    # Human agent completes wrap-up and hands session back to AI_ACTIVE
    wrap_env = await store.get_envelope("sess_handoff")
    assert wrap_env is not None
    wrap_env.ownership = SessionOwnership.AI_ACTIVE
    wrap_env.historical_completed_orders.append("ORD-HUMAN-9001")
    await store.commit_envelope_cas(
        expected_version=wrap_env.state_version,
        writer_epoch=wrap_env.active_turn_epoch,
        envelope=wrap_env,
        event_type="HUMAN_WRAP_UP",
        commands_audit=[{"staff_id": "agt_42", "resolution": "RESOLVED"}],
    )

    restored = await store.get_envelope("sess_handoff")
    assert restored is not None
    assert restored.ownership == SessionOwnership.AI_ACTIVE
    assert restored.state_version == 2
    assert "ORD-HUMAN-9001" in restored.historical_completed_orders


async def test_expired_session_fencing(store: AbstractSessionStore) -> None:
    """Expired or missing hot sessions raise StaleSessionCommitError(ERR_SESSION_EXPIRED)."""
    env = await store.get_or_create_envelope("sess_ttl", "usr_ttl")
    if isinstance(store, SQLiteCASStore):
        await store.expire_session("sess_ttl")
    elif isinstance(store, RedisPostgresCASStore):
        await store.expire_session("sess_ttl")

    assert await store.get_envelope("sess_ttl") is None

    with pytest.raises(StaleSessionCommitError) as exc_commit:
        await store.commit_envelope_cas(expected_version=1, writer_epoch=1, envelope=env)
    assert exc_commit.value.reason == "ERR_SESSION_EXPIRED"

    with pytest.raises(StaleSessionCommitError) as exc_bump:
        await store.bump_turn_epoch("sess_ttl")
    assert exc_bump.value.reason == "ERR_SESSION_EXPIRED"

    with pytest.raises(StaleSessionCommitError) as exc_own:
        await store.set_ownership_atomic("sess_ttl", SessionOwnership.HUMAN_ACTIVE)
    assert exc_own.value.reason == "ERR_SESSION_EXPIRED"


async def test_expired_ids_cannot_restart_or_be_fork_targets(store: AbstractSessionStore) -> None:
    """A fork starting at v2 also owns its session ID, even without a v1 event."""
    assert isinstance(store, (SQLiteCASStore, RedisPostgresCASStore))
    source = await store.get_or_create_envelope("source", "customer")
    epoch = await store.bump_turn_epoch("source")
    source.turn_index = 1
    await store.commit_envelope_cas(1, epoch, source)
    debugger = TimeTravelDebugger(store)
    await debugger.fork_at_version("source", 2, "branch")

    for sid in ("source", "branch"):
        events = await store.list_session_events(sid)
        await store.expire_session(sid)
        for _ in range(2):
            with pytest.raises(StaleSessionCommitError) as exc:
                await store.get_or_create_envelope(sid, "customer")
            assert exc.value.reason == "ERR_SESSION_EXPIRED"
            assert await store.get_envelope(sid) is None

        other = "source" if sid == "branch" else "branch"
        with pytest.raises(StaleSessionCommitError) as exc:
            await debugger.fork_at_version(other, 2, sid)
        assert exc.value.reason == "ERR_SESSION_EXPIRED"
        assert await store.get_envelope(sid) is None
        assert await store.list_session_events(sid) == events
        if isinstance(store, RedisPostgresCASStore):
            assert len(await store.pg_pool.list_outbox_events(sid)) == len(events)

    assert (await store.get_or_create_envelope("fresh", "customer")).state_version == 1


async def test_shared_redis_pg_concurrent_first_open(monkeypatch: pytest.MonkeyPatch) -> None:
    """Different store instances can miss the same hot key before either creates it."""
    async with RedisPostgresCASStore() as a, RedisPostgresCASStore(a.redis_client, a.pg_pool) as b:
        read = a.redis_client.hgetall

        async def delayed_read(key: str) -> dict[str, str]:
            result = await read(key)
            await asyncio.sleep(0)
            return result

        monkeypatch.setattr(a.redis_client, "hgetall", delayed_read)
        first, second = await asyncio.gather(
            a.get_or_create_envelope("new", "customer"),
            b.get_or_create_envelope("new", "customer"),
        )
        assert first == second
        assert len(await a.list_session_events("new")) == 1
        assert len(await a.pg_pool.list_outbox_events("new")) == 1


async def test_disk_sqlite_wal_mode_and_parallel_coroutine_cas_race(tmp_path: Path) -> None:
    """Verify file-backed SQLite enables WAL mode and guarantees single winner under 12-way race."""
    db_file = tmp_path / "grounding_desk_cas.sqlite3"
    async with SQLiteCASStore(db_file) as disk_store:
        async with aiosqlite.connect(str(db_file)) as probe_conn:
            cur = await probe_conn.execute("PRAGMA journal_mode;")
            mode_row = await cur.fetchone()
            assert mode_row is not None
            assert str(mode_row[0]).lower() == "wal"

        await disk_store.get_or_create_envelope("sess_12way", "usr_stress")
        epoch = await disk_store.bump_turn_epoch("sess_12way")

        async def contender(worker_idx: int) -> str:
            snap = await disk_store.get_envelope("sess_12way")
            assert snap is not None
            snap.turn_index = worker_idx
            await asyncio.sleep(0.001)
            try:
                await disk_store.commit_envelope_cas(
                    expected_version=1,
                    writer_epoch=epoch,
                    envelope=snap,
                )
                return f"WIN:{worker_idx}"
            except StaleSessionCommitError as err:
                return f"REJECT:{err.reason}"

        outcomes = await asyncio.gather(*(contender(i) for i in range(1, 13)))
        winners = [o for o in outcomes if o.startswith("WIN:")]
        rejects = [o for o in outcomes if o == "REJECT:ERR_VERSION_CONFLICT"]
        assert len(winners) == 1
        assert len(rejects) == 11

        events = await disk_store.list_session_events("sess_12way")
        assert [e.state_version for e in events] == [1, 2]


async def test_claim_unanswered_turn_batch_preserves_all_burst_fragments(
    store: AbstractSessionStore,
) -> None:
    """Prevents latest-message-only loss by extracting all user fragments after last reply cursor."""
    sid = "sess_burst"
    t0 = 1_700_000_000.0

    # Empty session returns empty batch
    empty_batch = await store.claim_unanswered_turn_batch(sid)
    assert empty_batch.formatted_text == ""
    assert empty_batch.raw_texts == []

    # User sends 3 rapid fragments with multimodal attachments + duplicate webhook retry
    m1 = await store.append_message(
        sid,
        "user",
        "帮我退掉刚才那双跑鞋",
        msg_id="msg_u1",
        created_at_ts=t0,
    )
    # Duplicate delivery of msg_u1 must be idempotent
    m1_dup = await store.append_message(
        sid,
        "user",
        "帮我退掉刚才那双跑鞋",
        msg_id="msg_u1",
        created_at_ts=t0,
    )
    assert m1_dup.row_id == m1.row_id

    m2 = await store.append_message(
        sid,
        "user",
        "不对，别退了，换成43码黑色",
        attachments=[{"type": "image", "uri": "oss://shoe_tag.jpg"}],
        msg_id="msg_u2",
        created_at_ts=t0 + 0.6,
    )
    m3 = await store.append_message(
        sid,
        "user",
        "顺便别发极兔快递",
        attachments=[{"type": "order_card", "order_id": "ORD-7788"}],
        msg_id="msg_u3",
        created_at_ts=t0 + 1.8,
    )

    batch_1 = await store.claim_unanswered_turn_batch(sid)
    assert batch_1.raw_texts == [
        "帮我退掉刚才那双跑鞋",
        "不对，别退了，换成43码黑色",
        "顺便别发极兔快递",
    ]
    assert batch_1.source_message_ids == [m1.msg_id, m2.msg_id, m3.msg_id]
    assert batch_1.attachments == [
        {"type": "image", "uri": "oss://shoe_tag.jpg"},
        {"type": "order_card", "order_id": "ORD-7788"},
    ]
    assert batch_1.formatted_text == (
        "[分句#1 +0.0s] 帮我退掉刚才那双跑鞋\n"
        "[分句#2 +0.6s] 不对，别退了，换成43码黑色\n"
        "[分句#3 +1.8s] 顺便别发极兔快递"
    )

    # Assistant responds -> advances cursor
    await store.append_message(sid, "assistant", "好的，已为您发起43码黑色换货确认", created_at_ts=t0 + 2.5)
    assert (await store.claim_unanswered_turn_batch(sid)).raw_texts == []

    # Second burst with interleaved tool record, then human agent reply
    await store.append_message(sid, "user", "地址改到公司", msg_id="msg_u4", created_at_ts=t0 + 10.0)
    await store.append_message(
        sid,
        "tool",
        '{"address_valid": true}',
        tool_call_id="tc_addr",
        created_at_ts=t0 + 10.2,
    )
    await store.append_message(sid, "user", "朝阳区望京SOHO", msg_id="msg_u5", created_at_ts=t0 + 11.5)

    batch_2 = await store.claim_unanswered_turn_batch(sid)
    assert batch_2.raw_texts == ["地址改到公司", "朝阳区望京SOHO"]
    assert batch_2.formatted_text == (
        "[分句#1 +0.0s] 地址改到公司\n"
        "[分句#2 +1.5s] 朝阳区望京SOHO"
    )

    # Human agent replies -> cursor advances past msg_u4 & msg_u5
    await store.append_message(sid, "human_agent", "人工专员已为您修改收货地址", created_at_ts=t0 + 12.0)
    assert (await store.claim_unanswered_turn_batch(sid)).raw_texts == []
    assert len(await store.list_messages(sid)) == 8


async def test_lsm_preference_zero_ms_read_your_writes_cross_session(
    store: AbstractSessionStore,
) -> None:
    """Uncompacted WAL deltas are immediately visible across sessions in 0ms."""
    uid = "customer_lsm_01"

    p_delivery = UserLongTermPreference(
        user_id=uid,
        category="DELIVERY_WINDOW",
        fact="工作日白天请放丰巢柜，勿电话打扰",
        source_session_id="sess_morning",
    )
    p_size_v1 = UserLongTermPreference(
        user_id=uid,
        category="SIZE_PREFERENCE",
        fact="运动鞋穿42码",
        source_session_id="sess_morning",
    )
    seq1 = await store.append_preference_wal_delta(p_delivery)
    seq2 = await store.append_preference_wal_delta(p_size_v1)
    assert seq2 > seq1

    # Immediate cross-session read before any background compaction runs
    merged = await store.read_merged_user_preferences(uid)
    by_cat = {p.category: p for p in merged}
    assert set(by_cat) == {"DELIVERY_WINDOW", "SIZE_PREFERENCE"}
    assert by_cat["SIZE_PREFERENCE"].fact == "运动鞋穿42码"
    assert by_cat["SIZE_PREFERENCE"].version == 1

    # User updates SIZE_PREFERENCE in a second session -> overrides & bumps version
    p_size_v2 = UserLongTermPreference(
        user_id=uid,
        category="SIZE_PREFERENCE",
        fact="足弓偏高，运动鞋改穿42.5码宽楦",
        source_session_id="sess_afternoon",
    )
    await store.append_preference_wal_delta(p_size_v2)

    merged_updated = {p.category: p for p in await store.read_merged_user_preferences(uid)}
    assert merged_updated["SIZE_PREFERENCE"].fact == "足弓偏高，运动鞋改穿42.5码宽楦"
    assert merged_updated["SIZE_PREFERENCE"].version == 2

    # Tombstone delete via WAL
    await store.append_preference_wal_delta(p_delivery, op="DELETE")
    merged_after_del = {p.category: p for p in await store.read_merged_user_preferences(uid)}
    assert "DELIVERY_WINDOW" not in merged_after_del
    assert "SIZE_PREFERENCE" in merged_after_del


async def test_lsm_preference_slow_worker_cas_protection_concurrent_workers(
    store: AbstractSessionStore,
) -> None:
    """Version CAS prevents a slow background compaction worker from overwriting a newer compaction."""
    uid = "customer_race_workers"

    pref_old = UserLongTermPreference(
        user_id=uid,
        category="COMMUNICATION_STYLE",
        fact="喜欢详细解释条款",
        source_session_id="sess_1",
    )
    seq_old = await store.append_preference_wal_delta(pref_old)

    # Slow Worker A snapshots compaction state at t=1 (compaction_version=0, watermark=0, max_seq=1)
    worker_a_view = await store.get_preference_compaction_state(uid)
    assert worker_a_view.compaction_version == 0
    assert worker_a_view.max_wal_seq == seq_old

    # Meanwhile, foreground appends newer user edit and Fast Worker B compacts up to seq_new
    pref_new = UserLongTermPreference(
        user_id=uid,
        category="COMMUNICATION_STYLE",
        fact="极简沟通，直接给结论和单号",
        source_session_id="sess_2",
        version=2,
    )
    seq_new = await store.append_preference_wal_delta(pref_new)

    fast_committed = await store.compact_preference_deltas_cas(
        user_id=uid,
        expected_version=0,
        new_watermark_seq=seq_new,
        compacted_preferences=[pref_new],
    )
    assert fast_committed is True

    # Slow Worker A wakes up and attempts to CAS-commit its stale snapshot (expected_version=0)
    slow_committed = await store.compact_preference_deltas_cas(
        user_id=uid,
        expected_version=worker_a_view.compaction_version,
        new_watermark_seq=seq_old,
        compacted_preferences=[pref_old],
    )
    assert slow_committed is False

    # Newer preference remains intact
    merged = await store.read_merged_user_preferences(uid)
    assert len(merged) == 1
    assert merged[0].fact == "极简沟通，直接给结论和单号"


async def test_lsm_preference_slow_worker_preserves_newer_foreground_wal_edits(
    store: AbstractSessionStore,
) -> None:
    """When a single slow worker compacts up to seq_1 while foreground writes seq_2, seq_2 survives."""
    uid = "customer_race_fg"

    p1 = UserLongTermPreference(
        user_id=uid,
        category="DELIVERY_WINDOW",
        fact="周末派送",
        source_session_id="sess_1",
    )
    seq1 = await store.append_preference_wal_delta(p1)
    snap = await store.get_preference_compaction_state(uid)

    # Foreground writes seq2 while worker is slowly compacting seq1
    p2 = UserLongTermPreference(
        user_id=uid,
        category="DELIVERY_WINDOW",
        fact="仅限工作日晚19点后上门派送",
        source_session_id="sess_2",
    )
    seq2 = await store.append_preference_wal_delta(p2)
    assert seq2 > seq1

    # Worker commits compaction ONLY up to snap.max_wal_seq (seq1)
    committed = await store.compact_preference_deltas_cas(
        user_id=uid,
        expected_version=snap.compaction_version,
        new_watermark_seq=snap.max_wal_seq,
        compacted_preferences=[p1],
    )
    assert committed is True

    post_state = await store.get_preference_compaction_state(uid)
    assert post_state.watermark_seq == seq1
    assert post_state.compaction_version == 1
    assert [d.seq for d in post_state.uncompacted_deltas] == [seq2]

    # Foreground read overlays seq2 > watermark_seq (seq1) -> zero regression!
    merged = await store.read_merged_user_preferences(uid)
    assert len(merged) == 1
    assert merged[0].fact == "仅限工作日晚19点后上门派送"


async def test_receipt_ledger_and_lazy_artifacts(store: AbstractSessionStore) -> None:
    sid = "sess_receipts"
    uri = "artifact://sess_receipts/logistics_trace_991.json"
    raw_blob = '{"carrier": "SF", "checkpoints": [{"city": "Shanghai"}, {"city": "Beijing"}]}'

    await store.save_artifact(uri, raw_blob)
    assert await store.get_artifact(uri) == raw_blob
    assert await store.get_artifact("artifact://missing") is None

    rcp = ToolReceipt(
        receipt_id="rcp_ord_991",
        session_id=sid,
        turn_index=1,
        tool_name="query_logistics_trace",
        provenance="TOOL_VERIFIED",
        entity_refs=["ORD-991"],
        summary_facts={"latest_city": "Beijing", "status": "IN_TRANSIT"},
        artifact_uri=uri,
        raw_byte_size=len(raw_blob),
        idempotency_key="idem_991",
    )
    await store.save_receipt(rcp)

    receipts = await store.list_receipts(sid)
    assert len(receipts) == 1
    assert receipts[0].receipt_id == "rcp_ord_991"
    assert receipts[0].summary_facts["latest_city"] == "Beijing"
    assert receipts[0].is_fresh() is True


async def test_pinned_commitments_and_fulfillment_lifecycle(store: AbstractSessionStore) -> None:
    sid = "sess_promises"
    pin = PinnedCommitment(
        commitment_id="pin_coupon_20",
        session_id=sid,
        issue_id="ISS-2026A",
        created_at_turn=2,
        promise_type="COMPENSATION_COUPON",
        exact_terms="承诺补偿20元无门槛运费券",
        bound_order_id="ORD-5001",
        amount_cny=20.0,
    )
    await store.save_pinned_commitment(pin)

    listed = await store.list_pinned_commitments(sid)
    assert len(listed) == 1
    assert listed[0].fulfilled is False

    updated = await store.update_commitment_fulfillment(
        sid,
        "pin_coupon_20",
        fulfilled=True,
        ref="rcp_cpn_888",
    )
    assert updated is not None
    assert updated.fulfilled is True
    assert updated.fulfillment_ref == "rcp_cpn_888"

    reloaded = await store.list_pinned_commitments(sid)
    assert reloaded[0].fulfilled is True
    assert reloaded[0].fulfillment_ref == "rcp_cpn_888"


async def test_authority_service_issues_and_business_events(store: AbstractSessionStore) -> None:
    uid = "cust_multi_party"
    open_issue = ServiceIssue(
        issue_id="ISS-OPEN-01",
        customer_uid=uid,
        title="冷链包裹破损理赔",
        primary_order_id="ORD-COLD-1",
        grounding_stage=GroundingStage.ACCEPTED,
        status="AWAITING_HUMAN_SPECIALIST",
        updated_at_ts=200.0,
    )
    resolved_issue = ServiceIssue(
        issue_id="ISS-DONE-02",
        customer_uid=uid,
        title="历史运费退差",
        primary_order_id="ORD-OLD-2",
        grounding_stage=GroundingStage.RESOLVED,
        status="RESOLVED",
        updated_at_ts=300.0,
    )
    await store.save_service_issue(open_issue)
    await store.save_service_issue(resolved_issue)

    fetched = await store.get_service_issue("ISS-OPEN-01")
    assert fetched is not None
    assert fetched.title == "冷链包裹破损理赔"

    active_for_user = await store.list_open_issues_for_user(uid)
    assert [i.issue_id for i in active_for_user] == ["ISS-OPEN-01"]

    bev_1 = BusinessEvent(
        event_id="BEV-101",
        issue_id="ISS-OPEN-01",
        session_id="sess_a",
        order_id="ORD-COLD-1",
        source_system="AFTER_SALES",
        event_type="CLAIM_TICKET_CREATED",
        actor="PLATFORM_AI",
        authority_basis="POLICY_FRESH_DAMAGE_V3",
        receipt_no="AS-90011",
    )
    bev_2 = BusinessEvent(
        event_id="BEV-102",
        issue_id="ISS-OPEN-01",
        session_id="sess_b",
        order_id="ORD-COLD-1",
        source_system="COUPON_CENTER",
        event_type="APOLOGY_COUPON_ISSUED",
        actor="HUMAN_AGENT",
        authority_basis="STAFF_APPROVAL_77",
        receipt_no="CPN-33022",
    )
    await store.save_business_event(bev_1)
    await store.save_business_event(bev_2)

    by_issue = await store.list_business_events(issue_id="ISS-OPEN-01")
    assert [e.event_id for e in by_issue] == ["BEV-101", "BEV-102"]

    by_session = await store.list_business_events(session_id="sess_b")
    assert [e.event_id for e in by_session] == ["BEV-102"]


async def test_handoff_whisper_cards_dpo_samples_and_summary_overlays(
    store: AbstractSessionStore,
) -> None:
    sid = "sess_collab"
    card_1 = WhisperCard(
        card_id="wsp_01",
        session_id=sid,
        escalation_code="U02_CLARIFY_EXCEEDED",
        three_line_summary=["客户诉求换货43码", "库存锁定超时"],
        verified_slots={"order_id": "ORD-123"},
        do_not_reask_fields=["order_id"],
        created_at_ts=100.0,
    )
    card_2 = WhisperCard(
        card_id="wsp_02",
        session_id=sid,
        escalation_code="R01_HIGH_VALUE_APPROVAL",
        three_line_summary=["高价值订单¥2999申请特殊退货", "需主管审批权限"],
        verified_slots={"order_id": "ORD-123", "amount_cny": 2999},
        do_not_reask_fields=["order_id"],
        created_at_ts=200.0,
    )
    await store.save_whisper_card(card_1)
    await store.save_whisper_card(card_2)

    latest_card = await store.get_latest_whisper_card(sid)
    assert latest_card is not None
    assert latest_card.card_id == "wsp_02"

    dpo = DPOFlywheelSample(
        sample_id="dpo_01",
        session_id=sid,
        escalation_code="R01_HIGH_VALUE_APPROVAL",
        dialogue_context="User requested waiver on VIP damaged box",
        rejected_ai_output="对不起系统不支持退货",
        chosen_human_resolution="已为您提交主管特批免举证退货单，顺丰明早取件",
    )
    await store.save_dpo_sample(dpo)
    samples = await store.list_dpo_samples()
    assert len(samples) == 1
    assert samples[0].sample_id == "dpo_01"

    await store.save_summary_overlay(
        SummaryOverlay(
            session_id=sid,
            covered_up_to_turn=4,
            overlay_summary="Turns 1-4: verified ORD-123",
            original_token_estimate=1200,
            compressed_token_estimate=180,
        )
    )
    await store.save_summary_overlay(
        SummaryOverlay(
            session_id=sid,
            covered_up_to_turn=9,
            overlay_summary="Turns 1-9: verified ORD-123 and escalated high-value approval",
            original_token_estimate=2800,
            compressed_token_estimate=290,
        )
    )
    overlay = await store.get_latest_summary_overlay(sid)
    assert overlay is not None
    assert overlay.covered_up_to_turn == 9


async def test_redis_postgres_lua_ddl_outbox_and_rls_isolation() -> None:
    """Verify CAS_COMMIT_LUA_SCRIPT, POSTGRES_SCHEMA_SQL, memory_outbox, and RLS tenant policy."""
    assert "ERR_OWNED_BY_HUMAN" in CAS_COMMIT_LUA_SCRIPT
    assert "ERR_SUPERSEDED_EPOCH" in CAS_COMMIT_LUA_SCRIPT
    assert "ERR_VERSION_CONFLICT" in CAS_COMMIT_LUA_SCRIPT
    assert "ERR_SESSION_EXPIRED" in CAS_COMMIT_LUA_SCRIPT

    assert "dialogue_session_events" in POSTGRES_SCHEMA_SQL
    assert "UNIQUE (session_id, state_version)" in POSTGRES_SCHEMA_SQL
    assert "memory_outbox" in POSTGRES_SCHEMA_SQL
    assert "FORCE ROW LEVEL SECURITY" in POSTGRES_SCHEMA_SQL
    assert "app.current_tenant_id" in POSTGRES_SCHEMA_SQL

    async with RedisPostgresCASStore() as rpg:
        assert rpg.pg_pool.applied_schema_sql == POSTGRES_SCHEMA_SQL

        env_a = await rpg.get_or_create_envelope(
            "sess_tenant_a",
            authenticated_user_id="u_a",
            tenant_id="tenant_A",
        )
        ep = await rpg.bump_turn_epoch("sess_tenant_a")
        env_a.turn_index = 1
        await rpg.commit_envelope_cas(1, ep, env_a)

        await rpg.get_or_create_envelope(
            "sess_tenant_b",
            authenticated_user_id="u_b",
            tenant_id="tenant_B",
        )

        # Verify transactional memory_outbox emitted both SESSION_CREATED and STATE_TRANSITION
        outbox_a = await rpg.pg_pool.list_outbox_events("sess_tenant_a")
        assert [o.event_type for o in outbox_a] == ["SESSION_CREATED", "STATE_TRANSITION"]

        # Enforce RLS tenant context = tenant_A: tenant_B events & outbox are completely invisible!
        rpg.pg_pool.set_rls_tenant("tenant_A")
        assert len(await rpg.list_session_events("sess_tenant_a")) == 2
        assert await rpg.list_session_events("sess_tenant_b") == []
        with pytest.raises(PermissionError):
            await rpg.pg_pool.update_cold_session_snapshot(
                "tenant_B",
                await rpg.get_or_create_envelope("sess_tenant_a", "u_a", tenant_id="tenant_A"),
            )
        rpg.pg_pool.set_rls_tenant(None)


async def test_time_travel_debugger_timeline_fork_and_structural_diffs(
    store: AbstractSessionStore,
) -> None:
    """Verify TimeTravelDebugger list_events, get_snapshot_at_version, fork_at_version & diff_snapshots."""
    debugger = TimeTravelDebugger(store)
    sid = "sess_timetravel"

    # Version 1: SESSION_CREATED
    env = await store.get_or_create_envelope(sid, "usr_tt")
    ep1 = await store.bump_turn_epoch(sid)

    # Version 2: Start refund_order frame with slot + exclusion + PendingQuestion bound to v=2
    frame_refund = DialogueFrame(
        frame_id="frm_ref_1",
        flow_id="refund_order",
        step_id="AWAITING_REASON",
        status=FrameStatus.ACTIVE,
        local_slots={
            "order_id": ConstraintAwareSlotEntry(
                value="ORD-301",
                source=SlotSource.TOOL_VERIFIED,
                confirmed=True,
                updated_at_version=2,
            ),
            "carrier": ConstraintAwareSlotEntry(
                value="SF",
                excluded_values=["J&T"],
                source=SlotSource.USER_EXPLICIT,
                confirmed=True,
                updated_at_version=2,
            ),
        },
        pending_question=PendingQuestion(
            question_id="q_reason",
            target_slot="refund_reason",
            prompt_type="DISAMBIGUATION",
            prompt_text="请选择退货原因",
            options=[
                CandidateOption(option_key="1", entity_id="SIZE", display_label="尺码不合适"),
                CandidateOption(option_key="NONE", entity_id="__REJECT_ALL__", display_label="以上都不是"),
            ],
            bound_state_version=2,
        ),
    )
    env.frame_stack.append(frame_refund)
    env.turn_index = 1
    await store.commit_envelope_cas(1, ep1, env)

    # Version 3: Acquire 2PC PendingConfirmation lock + push nested logistics digression frame
    ep2 = await store.bump_turn_epoch(sid)
    v2_live = await store.get_envelope(sid)
    assert v2_live is not None
    rf = v2_live.frame_stack[0]
    rf.status = FrameStatus.AWAITING_CONFIRM
    rf.step_id = "CONFIRM_REFUND"
    rf.pending_question = None
    rf.local_slots["refund_reason"] = ConstraintAwareSlotEntry(
        value="SIZE",
        failed_remedies=["INSOLE_PAD"],
        source=SlotSource.BUTTON_PAYLOAD,
        confirmed=True,
        updated_at_version=3,
    )
    rf.local_slots["carrier"].add_exclusion("EMS")
    hash_v3 = PendingConfirmation.compute_hash("submit_refund", rf.positive_slot_values())
    rf.pending_confirmation = PendingConfirmation(
        confirm_id="cfm_ref_v3",
        action_name="submit_refund",
        payload_preview={"order_id": "ORD-301", "reason": "SIZE"},
        snapshot_hash=hash_v3,
        idempotency_key="idem_ref_301",
        bound_state_version=3,
    )
    v2_live.frame_stack.append(
        DialogueFrame(
            frame_id="frm_faq_2",
            flow_id="shipping_fee_faq",
            status=FrameStatus.ACTIVE,
        )
    )
    v2_live.turn_index = 2
    await store.commit_envelope_cas(2, ep2, v2_live)

    # Version 4: Escalate ownership to QUEUING_HUMAN and release confirmation lock
    ep3 = await store.bump_turn_epoch(sid)
    v3_live = await store.get_envelope(sid)
    assert v3_live is not None
    v3_live.ownership = SessionOwnership.QUEUING_HUMAN
    v3_live.frame_stack[0].pending_confirmation = None
    v3_live.frame_stack.pop()  # remove frm_faq_2
    await store.commit_envelope_cas(3, ep3, v3_live)

    # 1. Inspect full timeline
    events = await debugger.list_events(sid)
    assert [e.state_version for e in events] == [1, 2, 3, 4]

    snap_v2 = await debugger.get_snapshot_at_version(sid, 2)
    snap_v3 = await debugger.get_snapshot_at_version(sid, 3)
    snap_v4 = await debugger.get_snapshot_at_version(sid, 4)
    assert snap_v2 is not None and snap_v3 is not None and snap_v4 is not None

    # 2. Structural diff v2 -> v3: frame added, slot added & exclusion modified, 2PC lock acquired
    diff_2_3 = debugger.diff_snapshots(snap_v2, snap_v3)
    assert diff_2_3.has_changes is True
    assert diff_2_3.ownership_changed is False
    assert diff_2_3.frames_added == ["frm_faq_2"]
    assert diff_2_3.active_frame_before == "frm_ref_1"
    assert diff_2_3.active_frame_after == "frm_faq_2"

    slot_by_key = {s.slot_key: s for s in diff_2_3.slot_diffs}
    assert slot_by_key["refund_reason"].change_type == "ADDED"
    assert slot_by_key["refund_reason"].failed_remedies_after == ["INSOLE_PAD"]
    assert slot_by_key["carrier"].change_type == "MODIFIED"
    assert slot_by_key["carrier"].excluded_before == ["J&T"]
    assert slot_by_key["carrier"].excluded_after == ["J&T", "EMS"]

    assert len(diff_2_3.confirmation_lock_changes) == 1
    assert diff_2_3.confirmation_lock_changes[0].change_type == "LOCK_ACQUIRED"
    assert diff_2_3.confirmation_lock_changes[0].snapshot_hash_after == hash_v3

    # 3. Structural diff v3 -> v4: ownership change, frame removed, 2PC lock released
    diff_3_4 = await debugger.diff_versions(sid, 3, 4)
    assert diff_3_4.ownership_changed is True
    assert diff_3_4.ownership_before == SessionOwnership.AI_ACTIVE
    assert diff_3_4.ownership_after == SessionOwnership.QUEUING_HUMAN
    assert diff_3_4.frames_removed == ["frm_faq_2"]
    assert len(diff_3_4.confirmation_lock_changes) == 1
    assert diff_3_4.confirmation_lock_changes[0].change_type == "LOCK_RELEASED"

    # 4. Counterfactual fork at version 2 into independent session
    forked = await debugger.fork_at_version(sid, 2, "sess_fork_v2")
    assert forked.session_id == "sess_fork_v2"
    assert forked.state_version == 2
    assert forked.active_turn_epoch == 0
    assert forked.frame_stack[0].pending_question is not None
    # Version-bound PendingQuestion remains valid on the forked snapshot!
    assert forked.frame_stack[0].pending_question.is_valid_for(forked.state_version) is True

    # Commit counterfactual turn on forked session without mutating original session
    fork_ep = await store.bump_turn_epoch("sess_fork_v2")
    forked.frame_stack[0].local_slots["order_id"].value = "ORD-COUNTERFACTUAL-999"
    await store.commit_envelope_cas(2, fork_ep, forked)

    fork_after = await store.get_envelope("sess_fork_v2")
    orig_v3_check = await debugger.get_snapshot_at_version(sid, 3)
    assert fork_after is not None and orig_v3_check is not None
    assert fork_after.state_version == 3
    assert fork_after.frame_stack[0].local_slots["order_id"].value == "ORD-COUNTERFACTUAL-999"
    assert orig_v3_check.frame_stack[0].local_slots["order_id"].value == "ORD-301"

    # Fork validation guards
    with pytest.raises(ValueError, match="already exists"):
        await debugger.fork_at_version(sid, 2, "sess_fork_v2")
    with pytest.raises(ValueError, match="does not exist"):
        await debugger.fork_at_version(sid, 999, "sess_fork_invalid")
    with pytest.raises(ValueError, match="must differ"):
        await debugger.fork_at_version(sid, 2, sid)


async def test_lsm_multi_generation_auto_compaction_and_watermark_monotonicity(
    store: AbstractSessionStore,
) -> None:
    """Verify multi-generation compaction (v0 -> v1 -> v2) and monotonic watermark regression fence."""
    uid = "customer_multigen"

    s1 = await store.append_preference_wal_delta(
        UserLongTermPreference(
            user_id=uid,
            category="SIZE_PREFERENCE",
            fact="外套穿L码",
            source_session_id="s1",
        )
    )
    # Generation 1 auto-fold compaction (v0 -> v1)
    assert await store.compact_preference_deltas_cas(uid) is True
    st1 = await store.get_preference_compaction_state(uid)
    assert st1.compaction_version == 1
    assert st1.watermark_seq == s1
    assert st1.uncompacted_deltas == []

    # Regression below current watermark must be rejected
    assert (
        await store.compact_preference_deltas_cas(
            uid,
            expected_version=1,
            new_watermark_seq=s1 - 1,
        )
        is False
    )

    # Append second delta and run Generation 2 compaction (v1 -> v2)
    s2 = await store.append_preference_wal_delta(
        UserLongTermPreference(
            user_id=uid,
            category="COMMUNICATION_STYLE",
            fact="优先发图文教程",
            source_session_id="s2",
        )
    )
    assert await store.compact_preference_deltas_cas(uid, expected_version=1) is True
    st2 = await store.get_preference_compaction_state(uid)
    assert st2.compaction_version == 2
    assert st2.watermark_seq == s2
    merged = {p.category: p.fact for p in await store.read_merged_user_preferences(uid)}
    assert merged == {
        "SIZE_PREFERENCE": "外套穿L码",
        "COMMUNICATION_STYLE": "优先发图文教程",
    }


async def test_time_travel_confirmation_lock_rotation_and_dormant_demotion_diff(
    store: AbstractSessionStore,
) -> None:
    """Verify LOCK_ROTATED and ACTIVE_STACK -> DORMANT tier transitions in diff_snapshots."""
    debugger = TimeTravelDebugger(store)
    sid = "sess_lock_rotate"
    env = await store.get_or_create_envelope(sid, "usr_rot")
    ep1 = await store.bump_turn_epoch(sid)

    slots_a = {"order_id": "ORD-1", "amount": 100}
    env.frame_stack.append(
        DialogueFrame(
            frame_id="frm_pay",
            flow_id="compensate_diff",
            status=FrameStatus.AWAITING_CONFIRM,
            local_slots={
                "amount": ConstraintAwareSlotEntry(value=100, confirmed=True),
            },
            pending_confirmation=PendingConfirmation(
                confirm_id="cfm_1",
                action_name="issue_refund_diff",
                payload_preview=slots_a,
                snapshot_hash=PendingConfirmation.compute_hash("issue_refund_diff", slots_a),
                idempotency_key="idem_1",
                bound_state_version=2,
            ),
        )
    )
    env.frame_stack.append(
        DialogueFrame(
            frame_id="frm_old_digression",
            flow_id="invoice_apply",
            status=FrameStatus.SUSPENDED,
        )
    )
    await store.commit_envelope_cas(1, ep1, env)

    # Rotate confirmation hash after amount adjustment & demote suspended frame to dormant_frames
    ep2 = await store.bump_turn_epoch(sid)
    v2 = await store.get_envelope(sid)
    assert v2 is not None
    demoted = v2.frame_stack.pop()
    demoted.status = FrameStatus.DORMANT
    v2.dormant_frames.append(demoted)

    slots_b = {"order_id": "ORD-1", "amount": 150}
    v2.frame_stack[0].local_slots["amount"].value = 150
    v2.frame_stack[0].pending_confirmation = PendingConfirmation(
        confirm_id="cfm_2",
        action_name="issue_refund_diff",
        payload_preview=slots_b,
        snapshot_hash=PendingConfirmation.compute_hash("issue_refund_diff", slots_b),
        idempotency_key="idem_2",
        bound_state_version=3,
    )
    await store.commit_envelope_cas(2, ep2, v2)

    events = await debugger.list_events(sid)
    diff = debugger.diff_snapshots(events[1], events[2])
    assert len(diff.confirmation_lock_changes) == 1
    assert diff.confirmation_lock_changes[0].change_type == "LOCK_ROTATED"
    assert diff.confirmation_lock_changes[0].confirm_id_before == "cfm_1"
    assert diff.confirmation_lock_changes[0].confirm_id_after == "cfm_2"

    tier_diffs = [f for f in diff.frame_diffs if f.frame_id == "frm_old_digression"]
    assert len(tier_diffs) == 1
    assert tier_diffs[0].tier_before == "ACTIVE_STACK"
    assert tier_diffs[0].tier_after == "DORMANT"


async def test_redis_emulator_ttl_expiry_and_direct_lua_eval() -> None:
    """Verify Redis TTL expiration and direct Lua script eval execution."""
    rpg = RedisPostgresCASStore(session_ttl_seconds=60)
    await rpg.initialize()
    try:
        env = await rpg.get_or_create_envelope("sess_lua_direct", "usr_lua")
        key = f"gdesk:session:{env.session_id}"
        assert await rpg.redis_client.exists(key) == 1
        assert await rpg.redis_client.hget(key, "state_version") == "1"

        # Direct EVAL of CAS_COMMIT_LUA_SCRIPT succeeds for (expected=1, epoch=1)
        env.turn_index = 1
        res_ok = await rpg.redis_client.eval(
            CAS_COMMIT_LUA_SCRIPT,
            1,
            key,
            1,
            1,
            "STATE_TRANSITION",
            "AI_ACTIVE",
            env.model_dump_json(),
            60,
        )
        assert res_ok[0] == 1 and res_ok[2] == 2

        # Expire key via 0s TTL and verify Lua returns ERR_SESSION_EXPIRED
        await rpg.redis_client.expire(key, 0)
        assert await rpg.redis_client.exists(key) == 0
        res_exp = await rpg.redis_client.eval(
            CAS_COMMIT_LUA_SCRIPT,
            1,
            key,
            2,
            1,
            "STATE_TRANSITION",
            "AI_ACTIVE",
            env.model_dump_json(),
            60,
        )
        assert res_exp == [0, "ERR_SESSION_EXPIRED"]
    finally:
        await rpg.close()
