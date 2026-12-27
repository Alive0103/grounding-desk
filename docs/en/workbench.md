# Workbench guide

[中文](../zh/workbench.md) · [Transaction transcripts](../reports/transactions.md)

Grounding Desk and Naive ReAct each receive a separate copy of the same simulated orders. All changes stay in the local sandbox. The default compiler uses Chinese language rules and needs no model key.

## Start the workbench

Use uv, Python 3.12 or later, Node.js 22.12 or later and npm. On macOS or Linux, run `./dev.sh` at the project root to launch both services together. For separate logs, use two terminals as shown below.

**Terminal 1** starts the API.

```sh
uv run --frozen gdesk serve
```

**Terminal 2** installs the frontend dependencies and starts the UI.

```sh
cd web
npm ci
npm run dev -- --host 127.0.0.1
```

Open the [workbench](http://127.0.0.1:5173) and click **EN** at the top right. Customer messages, replies and action buttons remain in Chinese. The UI proxies `/api` to `127.0.0.1:8765`. The initial shipment query runs in a separate demo session. Your first message starts a fresh session. Use **New session** to reset the orders.

## Try a price adjustment

1. Open **Playground → Scenarios → Price protection**. Review the draft `申请 ORD-772B 价保` and click **Send**. In normal mode, Enter sends and Shift + Enter adds a line. Scenario tiles fill the draft. The adjacent shortcuts send immediately.
2. Check the Grounding Desk quote. The customer paid ¥299, the current price is ¥264 and the difference is ¥35. Click **确认提交** to submit and look for a claim ID beginning with `PP-`. To discard the draft instead, click **暂不提交** and send `算了不改了`.
3. Expand a tool name beneath a reply to inspect its receipt and facts. **Inspector** shows ownership, the frame stack, commands and slots, and turn receipts. Open **JSON** for the full snapshot. Move the **Time travel** slider to compare states before and after confirmation. **Go live** resumes interaction. Replay is read-only and cannot undo a transaction.

To repeat the same flow in an independent CLI session, run this from the repository root.

```sh
uv run --frozen gdesk chat '请查订单 ORD-772B 的价保' '确认提交'
```

## Other views and controls

| Goal | Steps and expected behavior |
| --- | --- |
| Interrupt an address change | Start a new session and select **Scenarios → Barge in**. Send the address request. Before confirming, choose **Interrupt & track → Send**. Look for `BARGE_IN` in the trace and a shipment update for ORD-883D. |
| Send fragments | Enable **Burst**. Enter `帮我查物流` and `ORD-883D` on separate lines. Click **Send**. The UI submits one turn and shows the flush reasons and cumulative times. |
| Return a case to AI | Start a new session. Choose **Scenarios → Locked stock → Send**, then **Open handoff**. In **Handoff**, enter `专员核实换货单` in Case notes and `EXC-2026122791` separately in Verified IDs. Click **Save & resume AI → Ask AI for the verified ID**. Check that the reply cites the ID. This simulates a staff verification without creating an exchange order. |
| Read benchmarks | Switch between pass¹, pass⁴ and pass⁸ to compare the probability of passing all k trials across five groups. The deterministic compiler repeats the same result for identical input. |
| Check training | Inspect the recorded GPU, steps, loss and available held-out scores. **Refresh** reloads a local report. This screen cannot start training or change the active chat model. |

## HTTP and server-sent events

Use the [API explorer](http://127.0.0.1:8765/docs) or run the following with curl and Python 3 to create a session, stream a turn and inspect its history.

```sh
api=http://127.0.0.1:8765/api
sid=$(curl -fsS -X POST "$api/sessions" | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')
curl -NsS "$api/sessions/$sid/turn?stream=true" -H 'Content-Type: application/json' \
  -d '{"text":"查询 ORD-502F 的退款进度"}'
curl -fsS "$api/sessions/$sid/history"
```

- `POST /api/sessions` returns `session_id`, `state` and `orders`. Use the full session ID. Each `text` must have 1–2,000 characters after trimming. Provide up to 16 earlier messages in `packets` and set `barge_in: true` to simulate an interruption.
- Omit `?stream=true` for a single JSON response. The stream sends stages followed by a result. An illustrative stage has `event: stage` followed on the next line by `data: {"label":"DU_COMPILE","ms":0.42}`. Times are cumulative milliseconds from the start of processing.
- The `event: result` payload includes `text`, `grounded`, `baseline`, `state` and `timeline`. Inspect `grounded.reply_text` and `grounded.tool_receipts`. To click an action programmatically, send its exact `payload` from the latest `grounded.buttons` as the next `text` with `"modality":"BUTTON"`.
- `POST /api/sessions/{sid}/wrap-up` requires a session under human handling. A sample body is `{"summary":"专员核实换货单","verified_entities":["EXC-2026122791"]}`. It accepts up to 12 IDs and returns `summary`, `state` and `timeline`.
- Unknown sessions return HTTP 404. Stale actions or conflicting requests can return HTTP 409. For an open stream, inspect `detail` on `event: error`. Check history before proceeding.
- `GET /api/benchmark` and `GET /api/training` read packaged reports. Running `uv run --frozen gdesk benchmark --output ./run` saves a separate set of results. The workbench keeps reading its packaged files.

The server keeps sessions in memory in a single process. Reloading the page opens a new demo. Restarting the API clears sessions. Burst and interruption controls simulate message delivery. The stream reports stages and complete results, so its timing cannot measure live network interruption latency.
