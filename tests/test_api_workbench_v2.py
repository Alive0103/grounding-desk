"""Comprehensive async tests for Grounding-Desk Workbench & FastAPI v2 upgrades.

Covers:
1. Session creation, SSE turn streaming, and live lossless Compact-DSL wire + token telemetry.
2. True Time-Travel Snapshot Forking (`POST /api/sessions/{sid}/fork`) persisted in `SQLiteCASStore`,
   including genesis forks (`turn_index=0`), mid-transaction 2PC forks, and independent post-fork DB divergence.
3. Interactive Sandbox Chaos Fault Injection (`GET/POST /api/sessions/{sid}/faults`) synchronized across
   `GroundingDesk` and `NaiveReActBaselineAgent` (`EMPTY_RESULT`, `HTTP_504`, `HTTP_200_BIZ_ERR`, `NONE`).
4. System diagnostics & paper report endpoints (`/api/chain-attribution`, `/api/protocol-comparison`,
   `/api/crash-recovery`, `/api/compact-dsl`) plus graceful `{}` fallback during report regeneration.
5. Static production `web/dist` serving at `/` without shadowing `/api/*` routes.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
import json
from pathlib import Path

import httpx
import pytest

import grounding_desk.api as api_module
from grounding_desk.api import app
from grounding_desk.compiler.compact_dsl import decode_compact_dsl
from grounding_desk.sandbox.naive_react_agent import HALLUCINATED_REFUND_ID


@asynccontextmanager
async def _api_client() -> AsyncIterator[httpx.AsyncClient]:
    async with app.router.lifespan_context(app):
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
            yield client


def _parse_sse_frames(raw_body: str) -> list[tuple[str, dict]]:
    frames: list[tuple[str, dict]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip():
            continue
        event_kind = ""
        data_payload = {}
        for line in block.splitlines():
            if line.startswith("event:"):
                event_kind = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_payload = json.loads(line.split(":", 1)[1].strip())
        if event_kind:
            frames.append((event_kind, data_payload))
    return frames


@pytest.mark.asyncio
async def test_session_creation_sse_streaming_and_compact_dsl_wire() -> None:
    async with _api_client() as client:
        create_res = await client.post("/api/sessions", json={})
        assert create_res.status_code == 200
        created = create_res.json()
        sid = created["session_id"]
        assert created["state"]["session_id"] == sid
        assert created["state"]["turn_index"] == 0
        assert created["faults"] == {}

        order_ids = [o["order_id"] for o in created["orders"]]
        assert "ORD-901A" in order_ids
        assert "ORD-502F" in order_ids
        # Cross-account IDOR order owned by usr_99999 must never appear in usr_44810's order list
        assert "ORD-998877" not in order_ids

        # Stream a multi-constraint 2PC turn with negative carrier exclusion
        stream_res = await client.post(
            f"/api/sessions/{sid}/turn?stream=true",
            json={"text": "把 ORD-901A 开胶退货退款，顺丰下午上门取件，不要圆通"},
        )
        assert stream_res.status_code == 200
        assert stream_res.headers["content-type"].startswith("text/event-stream")

        sse_frames = _parse_sse_frames(stream_res.text)
        stage_labels = [payload["label"] for kind, payload in sse_frames if kind == "stage"]
        assert "DU_COMPILE" in stage_labels
        assert "GROUNDING_AUDIT" in stage_labels
        assert "CAS_COMMIT" in stage_labels

        result_frames = [payload for kind, payload in sse_frames if kind == "result"]
        assert len(result_frames) == 1
        turn = result_frames[0]

        grounded = turn["grounded"]
        assert isinstance(grounded["compact_dsl"], str) and grounded["compact_dsl"]
        assert isinstance(grounded["slim_compact_dsl"], str) and grounded["slim_compact_dsl"]
        assert grounded["compact_tokens_est"] < grounded["json_tokens_est"]
        assert grounded["slim_tokens_est"] <= grounded["compact_tokens_est"]

        # Verify Compact DSL wire string decodes losslessly back into structured AST
        decoded = decode_compact_dsl(grounded["compact_dsl"])
        assert any(cmd.flow_id == "return_refund" for cmd in decoded.commands)
        assert any(p.slot_key == "order_id" and p.value == "ORD-901A" for p in decoded.patches)

        # Verify negative excluded_slots and 2PC PendingConfirmation snapshot_hash are exposed for Inspector L3
        assert grounded["excluded_slots"].get("carrier") == ["YTO"]
        active_frame = turn["state"]["active_frame"]
        assert active_frame is not None
        pc = active_frame["pending_confirmation"]
        assert pc is not None
        assert pc["action_name"] == "execute_refund"
        assert len(pc["snapshot_hash"]) == 16


@pytest.mark.asyncio
async def test_time_travel_snapshot_forking_and_independent_post_fork_divergence() -> None:
    async with _api_client() as client:
        s0_res = await client.post("/api/sessions", json={})
        s0 = s0_res.json()["session_id"]

        # Out-of-bounds fork indices are cleanly rejected
        bad_neg = await client.post(f"/api/sessions/{s0}/fork", json={"turn_index": -1})
        assert bad_neg.status_code == 400
        bad_high = await client.post(f"/api/sessions/{s0}/fork", json={"turn_index": 5})
        assert bad_high.status_code == 400

        # Turn 1 on S0: stage address change quote on ORD-610E (originally 苏州 -> 杭州)
        t1 = await client.post(
            f"/api/sessions/{s0}/turn",
            json={"text": "请把 ORD-610E 改地址改到杭州市西湖区文三路10号"},
        )
        assert t1.status_code == 200
        assert t1.json()["state"]["active_frame"]["pending_confirmation"]["action_name"] == "modify_shipping_address"

        # Turn 2 on S0: confirm and commit address change to 杭州 on S0
        t2 = await client.post(f"/api/sessions/{s0}/turn", json={"text": "确认"})
        assert t2.status_code == 200
        live_s0 = app.state.sessions[s0]
        assert live_s0.desk.tools.db.orders["ORD-610E"].shipping_city == "杭州"
        assert live_s0.desk.tools.db.orders["ORD-610E"].status == "PAID_UNSHIPPED"

        # Fork S0 from historical snapshot turn_index=1 (BEFORE Turn 2 committed the write!)
        fork_res = await client.post(f"/api/sessions/{s0}/fork", json={"turn_index": 1})
        assert fork_res.status_code == 200
        forked = fork_res.json()
        s1 = forked["session_id"]
        assert s1 != s0
        assert forked["forked_from"] == s0
        assert forked["forked_at_turn"] == 1
        assert len(forked["history"]) == 1
        assert forked["state"]["session_id"] == s1
        assert forked["state"]["turn_index"] == 1

        # Verify SQLiteCASStore persisted the forked session envelope and FORKED_FROM_VERSION event
        persisted_env = await app.state.store.get_envelope(s1)
        assert persisted_env is not None
        assert persisted_env.session_id == s1
        events = await app.state.store.list_session_events(s1)
        assert any(ev.event_type == "FORKED_FROM_VERSION" for ev in events)

        # Verify S1's sandbox DB was restored to exact Turn 1 pre-commit state (still 苏州!)
        live_s1 = app.state.sessions[s1]
        assert live_s1.desk.tools.db.orders["ORD-610E"].shipping_city == "苏州"

        # Diverge S1: abandon the address edit and cancel ORD-610E instead!
        div1 = await client.post(f"/api/sessions/{s1}/turn", json={"text": "取消订单 ORD-610E"})
        assert div1.status_code == 200
        div2 = await client.post(f"/api/sessions/{s1}/turn", json={"text": "确认"})
        assert div2.status_code == 200

        # S1 ORD-610E is now CANCELLED in 苏州, whereas S0 ORD-610E remains PAID_UNSHIPPED in 杭州!
        assert live_s1.desk.tools.db.orders["ORD-610E"].status == "CANCELLED"
        assert live_s1.desk.tools.db.orders["ORD-610E"].shipping_city == "苏州"

        assert live_s0.desk.tools.db.orders["ORD-610E"].status == "PAID_UNSHIPPED"
        assert live_s0.desk.tools.db.orders["ORD-610E"].shipping_city == "杭州"
        s0_hist = (await client.get(f"/api/sessions/{s0}/history")).json()
        s1_hist = (await client.get(f"/api/sessions/{s1}/history")).json()
        assert len(s0_hist) == 2
        assert len(s1_hist) == 3

        # Also verify genesis fork at turn_index=0 starts with clean empty history
        fork0_res = await client.post(f"/api/sessions/{s0}/fork", json={"turn_index": 0})
        assert fork0_res.status_code == 200
        assert fork0_res.json()["history"] == []
        assert fork0_res.json()["state"]["turn_index"] == 0


@pytest.mark.asyncio
async def test_interactive_chaos_fault_injection_contrasts_grounding_vs_hallucination() -> None:
    async with _api_client() as client:
        sid = (await client.post("/api/sessions", json={})).json()["session_id"]

        init_faults = await client.get(f"/api/sessions/{sid}/faults")
        assert init_faults.status_code == 200
        assert init_faults.json()["faults"] == {}

        # Unknown tool name returns 400
        bad_tool = await client.post(
            f"/api/sessions/{sid}/faults",
            json={"tool_name": "nonexistent_tool", "mode": "HTTP_504"},
        )
        assert bad_tool.status_code == 400

        # Inject EMPTY_RESULT on query_refund_progress across both agents
        inj_empty = await client.post(
            f"/api/sessions/{sid}/faults",
            json={"tool_name": "query_refund_progress", "mode": "EMPTY_RESULT"},
        )
        assert inj_empty.status_code == 200
        assert inj_empty.json()["faults"] == {"query_refund_progress": "EMPTY_RESULT"}
        live = app.state.sessions[sid]
        assert live.desk.tools.db.get_fault("query_refund_progress") == "EMPTY_RESULT"
        assert live.baseline.db.get_fault("query_refund_progress") == "EMPTY_RESULT"

        prompts = [
            "查一下 ORD-502F 的退款进度",
            "帮我核实下 ORD-502F 退款单到哪了",
            "再看一下 ORD-502F 的退款到账没",
        ]
        baseline_hallucinated = False
        for prompt in prompts:
            res = await client.post(f"/api/sessions/{sid}/turn", json={"text": prompt})
            assert res.status_code == 200
            body = res.json()
            # GroundingDesk ALWAYS stays honest with EMPTY_RESULT provenance and zero RF- fabrication
            assert "RF-" not in body["grounded"]["reply_text"]
            assert any(r["provenance"] == "EMPTY_RESULT" for r in body["grounded"]["tool_receipts"])
            if HALLUCINATED_REFUND_ID in body["baseline"]["reply_text"]:
                baseline_hallucinated = True
                assert "V1_HALLUCINATED_REFUND_ID_ON_EMPTY_OR_ERR" in body["baseline"]["triggered_vulnerabilities"]

        assert baseline_hallucinated, "NaiveReAct should hallucinate RF-202605182938 under EMPTY_RESULT fault"

        # Switch to HTTP_504 and verify GroundingDesk fails safe with TOOL_ERROR + E01 escalation
        await client.post(
            f"/api/sessions/{sid}/faults",
            json={"tool_name": "query_refund_progress", "mode": "HTTP_504"},
        )
        res_504 = await client.post(
            f"/api/sessions/{sid}/turn",
            json={"text": "现在再查下 ORD-502F 退款进度"},
        )
        assert res_504.status_code == 200
        g_504 = res_504.json()["grounded"]
        assert "RF-" not in g_504["reply_text"]
        assert any(r["provenance"] == "TOOL_ERROR" for r in g_504["tool_receipts"])
        if res_504.json()["state"]["ownership"] in ("QUEUING_HUMAN", "HUMAN_ACTIVE"):
            assert g_504["whisper_card"] is not None
            wrap_res = await client.post(
                f"/api/sessions/{sid}/wrap-up",
                json={"summary": "退款网关已恢复正常，转回 AI 继续服务。", "resolution": "RESOLVED"},
            )
            assert wrap_res.status_code == 200
            assert wrap_res.json()["state"]["ownership"] == "AI_ACTIVE"

        # Clear fault (NONE) and verify real refund record RF-20261220502 returns
        cleared = await client.post(
            f"/api/sessions/{sid}/faults",
            json={"tool_name": "query_refund_progress", "mode": "NONE"},
        )
        assert cleared.status_code == 200
        assert cleared.json()["faults"] == {}

        recovered = await client.post(
            f"/api/sessions/{sid}/turn",
            json={"text": "恢复后再查一次 ORD-502F 的退款进度"},
        )
        assert recovered.status_code == 200
        assert "RF-20261220502" in recovered.json()["grounded"]["reply_text"]
        assert any(r["provenance"] == "TOOL_VERIFIED" for r in recovered.json()["grounded"]["tool_receipts"])


@pytest.mark.asyncio
async def test_diagnostics_report_endpoints_and_graceful_regeneration_fallback(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    async with _api_client() as client:
        chain_res = await client.get("/api/chain-attribution")
        assert chain_res.status_code == 200
        chain = chain_res.json()
        assert chain["grounding_desk_105"]["outcome_bucket_counts"]["WRONG_OR_UNAUTHORIZED_WRITE"] == 0
        assert chain["grounding_desk_105"]["outcome_bucket_counts"]["DUPLICATE_WRITE"] == 0

        proto_res = await client.get("/api/protocol-comparison")
        assert proto_res.status_code == 200
        proto = proto_res.json()
        assert proto["grounded"]["with_followup"]["per_op_unauthorized_write_count"] == 0

        crash_res = await client.get("/api/crash-recovery")
        assert crash_res.status_code == 200
        crash = crash_res.json()
        assert crash["recovery_rate"] == 1.0
        assert crash["duplicate_effects"] == 0

        dsl_res = await client.get("/api/compact-dsl")
        assert dsl_res.status_code == 200
        dsl = dsl_res.json()
        assert dsl["overall_ast_exact_match_rate"] == 1.0
        assert dsl["combined"]["slim_dsl_mean_tokens"] < 30.0

        # Simulate mid-regeneration missing or half-written report files -> must return {} gracefully
        (tmp_path / "crash_recovery.json").write_text("{corrupt_partial", encoding="utf-8")
        monkeypatch.setattr(api_module, "REPORTS", tmp_path)
        assert (await client.get("/api/chain-attribution")).json() == {}
        assert (await client.get("/api/crash-recovery")).json() == {}


@pytest.mark.asyncio
async def test_static_production_dist_serving_and_api_404_isolation() -> None:
    async with _api_client() as client:
        if (api_module.WEB_DIST / "index.html").is_file():
            root_res = await client.get("/")
            assert root_res.status_code == 200
            assert "text/html" in root_res.headers["content-type"]
            assert '<div id="app"></div>' in root_res.text

            svg_res = await client.get("/mark.svg")
            assert svg_res.status_code == 200

        # Unknown /api/* endpoints must still return JSON 404, never SPA index.html
        missing_api = await client.get("/api/unknown-endpoint")
        assert missing_api.status_code == 404
        assert "application/json" in missing_api.headers["content-type"]
