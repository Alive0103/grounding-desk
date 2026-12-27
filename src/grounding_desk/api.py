"""Local, single-process sandbox. Publish only snapshots accepted by SQLite CAS."""

import asyncio
import json
import time
from contextlib import asynccontextmanager
from copy import deepcopy
from typing import Annotated, Literal
from uuid import uuid4

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field, StringConstraints

from .cli import REPORTS
from .compiler import BUTTON_PREFIX
from .concurrency.ingress_aggregator import AdaptiveIngressAggregator, RawInboundEvent
from .concurrency.turn_coordinator import CollisionDecision, SessionTurnCoordinator
from .contracts import HumanWrapUpWriteback
from .runtime import HUMAN, GroundingDesk
from .sandbox.domain_db import SandboxCommerceDB
from .sandbox.naive_react_agent import NaiveReActBaselineAgent
from .storage.sqlite_cas import SQLiteCASStore

Text = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)]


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


class Session:
    def __init__(self, sid: str, store: SQLiteCASStore):
        self.store = store
        db = SandboxCommerceDB.create_seeded()
        self.desk = GroundingDesk(db, session_id=sid)
        self.baseline = NaiveReActBaselineAgent(db.clone(), session_id=sid)
        self.control = SessionTurnCoordinator(sid)
        self.history = []

    async def submit(self, body: Incoming | WrapUp, notify):
        started = time.perf_counter()
        timeline = []

        def mark(label):
            stage = {"label": label, "ms": round((time.perf_counter() - started) * 1000, 2)}
            timeline.append(stage)
            notify(stage)

        wrapping = isinstance(body, WrapUp)
        if wrapping:
            text = body.summary
        else:
            text, batches = await body.aggregate(self.desk.env.session_id)
            for batch in batches:
                mark(f"{batch.flush_reason} · {len(batch.events)}")
            if body.barge_in:
                mark("BARGE_IN")

        def stage_turn():
            # Simulated tools mutate a private copy. Superseded turns leave no effects.
            desk, baseline = deepcopy((self.desk, self.baseline))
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
            if BUTTON_PREFIX in text and text not in desk.issued:
                raise HTTPException(409, "该按钮已过期，请使用最新选项。")
            opts = dict(barge_in=body.barge_in, modality=body.modality, is_burst_packet=bool(body.packets))
            grounded = desk.step(text, **opts)
            naive = baseline.step(text, **opts)
            return desk, baseline, {"text": text, "grounded": grounded.model_dump(mode="json"),
                                    "baseline": naive.model_dump(mode="json")}

        async def prepare():
            mark("HUMAN_WRAP_UP" if wrapping else "DU_COMPILE")
            result = await asyncio.to_thread(stage_turn)
            if not wrapping:
                mark("GROUNDING_AUDIT")
            return result

        async def runner(ctx):
            async def commit(staged):
                desk, baseline, data = staged
                env = desk.env
                commands = data.get("grounded", {}).get("commands", [])
                await self.store.commit_envelope_cas(
                    self.desk.env.state_version, ctx.epoch, env,
                    "HUMAN_WRAP_UP" if wrapping else "TURN", commands,
                )
                self.desk, self.baseline = desk, baseline
                mark("CAS_COMMIT")
                data.update(state=env.model_dump(mode="json"), timeline=timeline)
                self.history.append(data)
                return data

            return await ctx.execute_guarded_write(f"turn:{ctx.epoch}", prepare, commit)

        # Two consecutive confirmations can refer to distinct prompts (order, then write).
        active = self.desk.env.active_frame
        key = text
        if active and active.pending_confirmation and text in {"确认", "确定", "同意"}:
            key = f"{active.pending_confirmation.confirm_id} {text}"
        submission = await self.control.submit_turn(key, runner)
        if submission.decision == CollisionDecision.REJECT:
            raise HTTPException(409, submission.reason)
        try:
            return await submission.wait()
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
    request.app.state.sessions[sid] = session
    _, _, data = desk.tools.list_user_orders(uid)
    return {"session_id": sid, "state": desk.env, "orders": [
        {"order_id": o["order_id"], "label": o["product_name"]} for o in data["orders"]
    ]}


@app.get("/api/sessions/{sid}/history")
async def history(session: LiveSession):
    return session.history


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
    return json.loads((REPORTS / "benchmark.json").read_text())


@app.get("/api/training")
def training():
    return json.loads((REPORTS / "training.json").read_text())
