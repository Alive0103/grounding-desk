"""Local, single-process sandbox. Publish only snapshots accepted by SQLite CAS."""

import asyncio
from copy import deepcopy
from functools import lru_cache
import json
from pathlib import Path
import time
from contextlib import asynccontextmanager
from typing import Annotated, Any, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from .cli import REPORTS
from .compiler import BUTTON_PREFIX
from .compiler.compact_dsl import (
    benchmark_compact_dsl_corpus,
    encode_compact_dsl,
    estimate_qwen_bpe_tokens,
)
from .concurrency.ingress_aggregator import AdaptiveIngressAggregator, RawInboundEvent
from .concurrency.turn_coordinator import (
    CollisionDecision,
    DuplicateInFlightWriteError,
    SessionTurnCoordinator,
    StaleEpochError,
)
from .contracts import ARQCheckpoint, DUCompilationResult, HumanWrapUpWriteback
from .runtime import HUMAN, GroundingDesk
from .sandbox.domain_db import FaultMode, SandboxCommerceDB
from .sandbox.naive_react_agent import NaiveReActBaselineAgent
from .storage.base import StaleSessionCommitError
from .storage.sqlite_cas import SQLiteCASStore

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]

WEB_DIST = Path(__file__).resolve().parents[2] / "web" / "dist"

FAULT_MODES: tuple[FaultMode, ...] = ("NONE", "EMPTY_RESULT", "HTTP_504", "HTTP_200_BIZ_ERR")

SUPPORTED_FAULT_TOOLS: tuple[str, ...] = (
    "query_refund_progress",
    "list_user_orders",
    "get_order_scoped",
    "diagnose_logistics",
    "calc_refundable_amount",
    "execute_refund",
    "book_return_pickup",
    "modify_shipping_address",
    "create_exchange_order",
    "claim_price_protection",
    "cancel_order",
)


def _user_orders(desk: GroundingDesk) -> list[dict[str, str]]:
    """Read authenticated user's orders directly from sandbox DB without triggering tool faults."""
    uid = desk.env.authenticated_user_id
    return [
        {"order_id": o.order_id, "label": o.product_name}
        for o in desk.tools.db.orders.values()
        if o.owner_user_id == uid
    ]


def _rebind_button_token(raw_token: str, new_sid: str) -> str:
    """Re-bind the session scope (`sid`) inside a serialized `BUTTON_PREFIX` token."""
    if not raw_token.startswith(BUTTON_PREFIX):
        return raw_token
    try:
        payload = json.loads(raw_token[len(BUTTON_PREFIX) :])
    except json.JSONDecodeError:
        return raw_token
    if not isinstance(payload, dict):
        return raw_token
    updated = {"sid": new_sid, **{k: v for k, v in payload.items() if k != "sid"}}
    return BUTTON_PREFIX + json.dumps(updated)


def _rebind_pair_session_id(
    desk: GroundingDesk,
    baseline: NaiveReActBaselineAgent,
    new_sid: str,
) -> None:
    """Re-bind all internal session identifiers on a cloned `(desk, baseline)` pair."""
    old_sid = desk.env.session_id
    desk.env.session_id = new_sid
    desk.tools.default_session_id = new_sid
    desk.ledger.default_session_id = new_sid
    desk.ledger._receipts = [
        r.model_copy(update={"session_id": new_sid}) if r.session_id == old_sid else r
        for r in desk.ledger._receipts
    ]
    for cmt in desk.commitments:
        if cmt.session_id == old_sid:
            cmt.session_id = new_sid
    for frame in (*desk.env.frame_stack, *desk.env.dormant_frames):
        pc = frame.pending_confirmation
        if pc is not None and f":{old_sid}:" in pc.idempotency_key:
            pc.idempotency_key = pc.idempotency_key.replace(f":{old_sid}:", f":{new_sid}:", 1)
    desk.issued = {_rebind_button_token(tok, new_sid) for tok in desk.issued}

    for ticket_map in (desk.handoff._active_tickets, desk.handoff._last_handoff_context):
        if old_sid in ticket_map:
            tkt = ticket_map.pop(old_sid)
            tkt.session_id = new_sid
            tkt.whisper_card.session_id = new_sid
            ticket_map[new_sid] = tkt
    if desk.handoff._cooldown_until:
        desk.handoff._cooldown_until = {
            (new_sid if s == old_sid else s, code): deadline
            for (s, code), deadline in desk.handoff._cooldown_until.items()
        }

    baseline.session_id = new_sid
    baseline.executor.default_session_id = new_sid


def _encode_turn_wire_metrics(
    desk: GroundingDesk,
    grounded: Any,
    captured_du: DUCompilationResult | None,
) -> dict[str, Any]:
    """Compute lossless Compact Command DSL wire representation and token estimates."""
    du_res = captured_du or DUCompilationResult(
        arq=ARQCheckpoint(
            repair_type=grounded.detected_repair_type,
            user_sentiment=desk.env.last_sentiment,
        ),
        commands=list(grounded.commands),
        patches=list(grounded.patches),
        compiler_backend=grounded.compiler_backend or "deterministic_hybrid",
    )
    registry = getattr(desk.compiler, "registry", None)
    compact_wire = encode_compact_dsl(du_res, include_guidelines=True, registry=registry)
    slim_wire = encode_compact_dsl(du_res, include_guidelines=False, registry=registry)
    canonical_json = json.dumps(
        {
            "arq": du_res.arq.model_dump(mode="json"),
            "commands": [
                c.model_dump(mode="json", exclude_none=True) for c in du_res.commands
            ],
            "patches": [
                p.model_dump(mode="json", exclude_none=True, exclude={"source", "confidence"})
                for p in du_res.patches
            ],
        },
        ensure_ascii=False,
        separators=(",", ":"),
    )
    return {
        "compact_dsl": compact_wire,
        "slim_compact_dsl": slim_wire,
        "json_tokens_est": estimate_qwen_bpe_tokens(canonical_json),
        "compact_tokens_est": estimate_qwen_bpe_tokens(compact_wire),
        "slim_tokens_est": estimate_qwen_bpe_tokens(slim_wire),
    }


def _read_report_json(filename: str) -> dict[str, Any]:
    """Read a JSON report from `REPORTS`, gracefully returning `{}` if missing or regenerating."""
    path = REPORTS / filename
    if not path.is_file():
        return {}
    try:
        raw = path.read_text(encoding="utf-8")
        if not raw.strip():
            return {}
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"data": parsed}
    except (OSError, json.JSONDecodeError):
        return {}


@lru_cache(maxsize=1)
def _cached_compact_dsl_report() -> dict[str, Any]:
    try:
        return benchmark_compact_dsl_corpus().model_dump(mode="json")
    except Exception:
        return {}


class Incoming(BaseModel):
    text: Text
    modality: Literal["TEXT", "BUTTON"] = "TEXT"
    packets: list[Text] = Field(default_factory=list, max_length=16)
    barge_in: bool = False

    async def aggregate(self, sid: str):
        batches = []
        ingress = AdaptiveIngressAggregator(batches.append)
        for packet in self.packets:
            await ingress.submit(RawInboundEvent(bucket_key=sid, content=packet))
        await ingress.submit(RawInboundEvent(bucket_key=sid, content=self.text, modality=self.modality))
        await ingress.flush_bucket(sid)
        await ingress.close()
        # A deliberate submit in the simulator ends the whole group, even after EoU.
        return "；".join(b.combined_text.replace("\n", "；") for b in batches), batches


class WrapUp(BaseModel):
    summary: Text
    resolution: Literal["RESOLVED", "FOLLOW_UP_PENDING", "POLICY_DECLINED"] = "RESOLVED"
    verified_entities: list[Text] = Field(default_factory=list, max_length=12)


class ForkRequest(BaseModel):
    turn_index: int


class FaultInjectionRequest(BaseModel):
    tool_name: Text
    mode: FaultMode


class Session:
    def __init__(
        self,
        sid: str,
        store: SQLiteCASStore,
        *,
        desk: GroundingDesk | None = None,
        baseline: NaiveReActBaselineAgent | None = None,
        history: list[dict[str, Any]] | None = None,
        checkpoints: list[tuple[GroundingDesk, NaiveReActBaselineAgent]] | None = None,
    ):
        self.sid = sid
        self.store = store
        if desk is None or baseline is None:
            db = SandboxCommerceDB.create_seeded()
            self.desk = GroundingDesk(db, session_id=sid)
            self.baseline = NaiveReActBaselineAgent(db.clone(), session_id=sid)
        else:
            self.desk = desk
            self.baseline = baseline
        self.control = SessionTurnCoordinator(sid, envelope=self.desk.env)
        self.history: list[dict[str, Any]] = history if history is not None else []
        self.checkpoints: list[tuple[GroundingDesk, NaiveReActBaselineAgent]] = (
            checkpoints if checkpoints is not None else [deepcopy((self.desk, self.baseline))]
        )

    def set_fault(self, tool_name: str, mode: FaultMode) -> dict[str, FaultMode]:
        self.desk.tools.db.set_fault(tool_name, mode)
        self.baseline.db.set_fault(tool_name, mode)
        if self.checkpoints:
            tip_desk, tip_baseline = self.checkpoints[-1]
            tip_desk.tools.db.set_fault(tool_name, mode)
            tip_baseline.db.set_fault(tool_name, mode)
        return dict(self.desk.tools.db.fault_rules)

    async def submit(self, body: Incoming | WrapUp, notify):
        started = time.perf_counter()
        timeline = []

        def mark(label):
            stage = {"label": label, "ms": round((time.perf_counter() - started) * 1000, 2)}
            timeline.append(stage)
            notify(stage)

        wrapping = isinstance(body, WrapUp)
        if wrapping:
            text = body.summary.replace("\x00", "")
        else:
            text, batches = await body.aggregate(self.desk.env.session_id)
            text = text.replace("\x00", "")
            for batch in batches:
                mark(f"{batch.flush_reason} · {len(batch.events)}")
            if body.barge_in:
                mark("BARGE_IN")

        def stage_turn(snapshot: tuple[GroundingDesk, NaiveReActBaselineAgent]):
            # Simulated tools mutate a thread-private copy. Superseded turns leave no effects.
            desk, baseline = snapshot
            if wrapping:
                if desk.ownership not in HUMAN:
                    raise HTTPException(409, "当前会话不在人工处理阶段。")
                note = HumanWrapUpWriteback(
                    session_id=desk.env.session_id, agent_staff_id="sandbox_agent",
                    resolution_status=body.resolution, new_verified_entities=body.verified_entities,
                    summary_for_future_ai_turns=text,
                )
                desk.apply_human_wrap_up(note)
                baseline.apply_human_wrap_up(note)
                return desk, baseline, {"summary": text}
            if BUTTON_PREFIX in text:
                if text not in desk.issued or not text.startswith(BUTTON_PREFIX):
                    raise HTTPException(409, "该按钮已过期，请使用最新选项。")
                try:
                    parsed_btn = json.loads(text[len(BUTTON_PREFIX) :])
                except json.JSONDecodeError as exc:
                    raise HTTPException(400, "无效的按钮载荷。") from exc
                if not isinstance(parsed_btn, dict) or parsed_btn.get("sid") not in (
                    None,
                    desk.env.session_id,
                ):
                    raise HTTPException(409, "该按钮不属于当前会话，请使用最新选项。")
            opts = dict(barge_in=body.barge_in, modality=body.modality, is_burst_packet=bool(body.packets))

            captured_du: list[DUCompilationResult] = []
            had_instance_compile = "compile" in desk.compiler.__dict__
            orig_compile = desk.compiler.compile

            def _capture_compile(utterance: str, env: Any) -> DUCompilationResult:
                res = orig_compile(utterance, env)
                captured_du.append(res)
                return res

            desk.compiler.compile = _capture_compile
            try:
                grounded = desk.step(text, **opts)
            finally:
                if had_instance_compile:
                    desk.compiler.compile = orig_compile
                else:
                    desk.compiler.__dict__.pop("compile", None)

            naive = baseline.step(text, **opts)
            grounded_payload = grounded.model_dump(mode="json")
            if not grounded.suppressed_reply:
                grounded_payload.update(
                    _encode_turn_wire_metrics(
                        desk,
                        grounded,
                        captured_du[-1] if captured_du else None,
                    )
                )
            return desk, baseline, {
                "text": text,
                "grounded": grounded_payload,
                "baseline": naive.model_dump(mode="json"),
            }

        async def prepare():
            if wrapping:
                # WrapUp is an authoritative human-seat critical write; enter shielded commit immediately
                # so concurrent customer messages enqueue behind wrap-up rather than cancelling it.
                if self.desk.ownership not in HUMAN:
                    raise HTTPException(409, "当前会话不在人工处理阶段。")
                return None
            mark("DU_COMPILE")
            snapshot = deepcopy((self.desk, self.baseline))
            result = await asyncio.to_thread(stage_turn, snapshot)
            mark("GROUNDING_AUDIT")
            return result

        async def runner(ctx):
            async def commit(staged):
                if wrapping:
                    mark("HUMAN_WRAP_UP")
                    snapshot = deepcopy((self.desk, self.baseline))
                    desk, baseline, data = await asyncio.to_thread(stage_turn, snapshot)
                else:
                    desk, baseline, data = staged
                env = desk.env
                suppressed_human_turn = (
                    not wrapping
                    and self.desk.ownership in HUMAN
                    and bool(data.get("grounded", {}).get("suppressed_reply"))
                )
                if suppressed_human_turn:
                    # Respect Storage Fence 1 (HUMAN_ACTIVE / QUEUING_HUMAN): suppressed AI turn
                    # must never mutate SessionEnvelope or advance state_version in SQLite CAS.
                    data.update(state=self.desk.env.model_dump(mode="json"), timeline=timeline)
                    return data

                commands = data.get("grounded", {}).get("commands", [])
                await self.store.commit_envelope_cas(
                    self.desk.env.state_version, ctx.epoch, env,
                    "HUMAN_WRAP_UP" if wrapping else "TURN", commands,
                )
                self.desk, self.baseline = desk, baseline
                self.control.envelope = self.desk.env
                mark("CAS_COMMIT")
                data.update(state=env.model_dump(mode="json"), timeline=timeline)
                self.history.append(data)
                self.checkpoints.append(deepcopy((self.desk, self.baseline)))
                return data

            return await ctx.execute_guarded_write(f"turn:{ctx.epoch}", prepare, commit)

        # Two consecutive confirmations can refer to distinct prompts (order, then write).
        active = self.desk.env.active_frame
        key = f"wrap_up:{text}" if wrapping else text
        if not wrapping and active and active.pending_confirmation and text in {"确认", "确定", "同意"}:
            key = f"{active.pending_confirmation.confirm_id} {text}"
        submission = await self.control.submit_turn(
            key, runner, critical_immediate=wrapping
        )
        if submission.decision == CollisionDecision.REJECT:
            raise HTTPException(409, submission.reason)
        try:
            return await submission.wait()
        except (StaleSessionCommitError, StaleEpochError, DuplicateInFlightWriteError) as exc:
            raise HTTPException(409, str(exc)) from None
        except asyncio.CancelledError:
            if submission.epoch < self.control.active_epoch:
                raise HTTPException(409, "该轮已被后续消息打断。") from None
            raise


@asynccontextmanager
async def lifespan(app):
    store = SQLiteCASStore()
    await store.initialize()
    app.state.sessions = {}
    app.state.store = store
    yield
    await store.close()


app = FastAPI(title="Grounding Desk · Sandbox", lifespan=lifespan)


def current(sid: str, request: Request):
    if sid not in request.app.state.sessions:
        raise HTTPException(404, "会话不存在。")
    return request.app.state.sessions[sid]


LiveSession = Annotated[Session, Depends(current)]


@app.post("/api/sessions")
async def create(request: Request):
    sid = uuid4().hex
    store = request.app.state.store
    session = Session(sid, store)
    desk = session.desk
    uid = desk.env.authenticated_user_id
    desk.env = await store.get_or_create_envelope(sid, uid)
    session.control.envelope = desk.env
    session.control.active_epoch = desk.env.active_turn_epoch
    session.checkpoints[0] = deepcopy((session.desk, session.baseline))
    request.app.state.sessions[sid] = session
    return {
        "session_id": sid,
        "state": desk.env,
        "orders": _user_orders(desk),
        "faults": dict(desk.tools.db.fault_rules),
    }


@app.get("/api/sessions/{sid}/history")
async def history(session: LiveSession):
    return session.history


@app.post("/api/sessions/{sid}/fork")
async def fork_session(sid: str, session: LiveSession, body: ForkRequest, request: Request):
    if body.turn_index < 0 or body.turn_index >= len(session.checkpoints):
        raise HTTPException(
            400,
            f"无效的快照轮次索引 {body.turn_index}（有效范围 0..{len(session.checkpoints) - 1}）。",
        )
    forked_sid = uuid4().hex
    store: SQLiteCASStore = request.app.state.store

    source_version = session.checkpoints[body.turn_index][0].env.state_version
    cloned_checkpoints = deepcopy(session.checkpoints[: body.turn_index + 1])
    for cp_desk, cp_baseline in cloned_checkpoints:
        _rebind_pair_session_id(cp_desk, cp_baseline, forked_sid)

    forked_desk, forked_baseline = deepcopy(cloned_checkpoints[-1])
    forked_desk.env = await store.create_forked_envelope(
        forked_desk.env,
        source_session_id=sid,
        source_version=source_version,
    )
    cloned_checkpoints[-1] = deepcopy((forked_desk, forked_baseline))

    forked_history = deepcopy(session.history[: body.turn_index])
    for entry in forked_history:
        if isinstance(entry.get("state"), dict):
            entry["state"]["session_id"] = forked_sid
        grounded_entry = entry.get("grounded")
        if isinstance(grounded_entry, dict) and isinstance(grounded_entry.get("buttons"), list):
            for btn in grounded_entry["buttons"]:
                if isinstance(btn, dict) and isinstance(btn.get("payload"), str):
                    btn["payload"] = _rebind_button_token(btn["payload"], forked_sid)

    forked = Session(
        forked_sid,
        store,
        desk=forked_desk,
        baseline=forked_baseline,
        history=forked_history,
        checkpoints=cloned_checkpoints,
    )
    request.app.state.sessions[forked_sid] = forked
    return {
        "session_id": forked_sid,
        "forked_from": sid,
        "forked_at_turn": body.turn_index,
        "state": forked_desk.env,
        "history": forked_history,
        "orders": _user_orders(forked_desk),
        "faults": dict(forked_desk.tools.db.fault_rules),
    }


@app.get("/api/sessions/{sid}/faults")
async def get_faults(sid: str, session: LiveSession):
    return {
        "session_id": sid,
        "faults": dict(session.desk.tools.db.fault_rules),
        "supported_tools": list(SUPPORTED_FAULT_TOOLS),
        "modes": list(FAULT_MODES),
    }


@app.post("/api/sessions/{sid}/faults")
async def set_fault(sid: str, session: LiveSession, body: FaultInjectionRequest):
    if body.tool_name not in SUPPORTED_FAULT_TOOLS:
        raise HTTPException(400, f"不支持故障注入的沙盒工具: {body.tool_name}")
    active_faults = session.set_fault(body.tool_name, body.mode)
    return {
        "session_id": sid,
        "tool_name": body.tool_name,
        "mode": body.mode,
        "faults": active_faults,
        "supported_tools": list(SUPPORTED_FAULT_TOOLS),
        "modes": list(FAULT_MODES),
    }


@app.post("/api/sessions/{sid}/wrap-up")
async def wrap_up(session: LiveSession, body: WrapUp):
    return await session.submit(body, lambda _: None)


@app.post("/api/sessions/{sid}/turn")
async def turn(session: LiveSession, body: Incoming, stream: bool = False):
    if not stream:
        return await session.submit(body, lambda _: None)

    async def events():
        queue = asyncio.Queue()

        async def run():
            try:
                result = await session.submit(body, lambda stage: queue.put_nowait(("stage", stage)))
                queue.put_nowait(("result", result))
            except HTTPException as error:
                queue.put_nowait(("error", {"detail": error.detail}))

        async with asyncio.TaskGroup() as tasks:
            tasks.create_task(run())
            while True:
                kind, value = await queue.get()
                yield f"event: {kind}\ndata: {json.dumps(value, ensure_ascii=False)}\n\n"
                if kind != "stage":
                    break

    return StreamingResponse(events(), media_type="text/event-stream", headers={"Cache-Control": "no-store"})


@app.get("/api/benchmark")
def benchmark():
    return _read_report_json("benchmark.json")


@app.get("/api/training")
def training():
    return _read_report_json("training.json")


@app.get("/api/chain-attribution")
def chain_attribution():
    return _read_report_json("chain_attribution.json")


@app.get("/api/protocol-comparison")
def protocol_comparison():
    return _read_report_json("protocol_comparison.json")


@app.get("/api/crash-recovery")
def crash_recovery():
    return _read_report_json("crash_recovery.json")


@app.get("/api/compact-dsl")
def compact_dsl_report():
    return _cached_compact_dsl_report()


@app.get("/{full_path:path}", include_in_schema=False)
async def serve_spa(full_path: str):
    if full_path == "api" or full_path.startswith("api/"):
        raise HTTPException(404, "API route not found.")
    index_file = WEB_DIST / "index.html"
    if not index_file.is_file():
        raise HTTPException(404, "Frontend dist not built.")
    if full_path:
        dist_root = WEB_DIST.resolve()
        candidate = (dist_root / full_path).resolve()
        if candidate.is_relative_to(dist_root) and candidate.is_file():
            return FileResponse(candidate)
    return FileResponse(index_file)
