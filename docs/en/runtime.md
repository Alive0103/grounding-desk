# From request to receipt

[中文](../zh/runtime.md) · [Run the workbench](workbench.md) · [Scoring](evaluation.md)

Consider a price claim on `ORD-772B`. The first turn reads the order and quotes ¥299 − ¥264 = ¥35. The customer can decline or ask about a different order. A separate approval authorizes the write. If the shop changes its price to ¥279, the next turn displays ¥20 and asks again. See TX13 in the [transaction transcripts](../reports/transactions.md).

![System architecture](../diagrams/architecture.svg)

## Boundaries within one turn

1. The [API](../../src/grounding_desk/api.py) groups inbound packets. A deliberate submit flushes the batch. Stage timings are cumulative within a turn. The CLI and scenario simulator can call [GroundingDesk.step](../../src/grounding_desk/runtime.py) directly.
2. The [compiler](../../src/grounding_desk/compiler/du_compiler.py) proposes commands and slot patches. Customers can supply an order, a reason or a target size. The business layer supplies authoritative fees, stock and amounts. Only button payloads issued for the live turn are accepted.
3. The [frame stack](../../src/grounding_desk/engine/stack_reducer.py) suspends drafts, restores a task, applies exclusions and invalidates derived values. Inferred historical orders require confirmation. A change of order does not carry a return reason across orders.
4. [Actions](../../src/grounding_desk/actions.py) check ownership and prepare a quote. The [confirmation gate](../../src/grounding_desk/engine/confirmation_gate.py) binds the action and slot fingerprint to a version, an idempotency key and a 180-second lifetime. The runtime rechecks terms, fees and order state before submission. Editing and accepting in one message requires another review.
5. The [auditor](../../src/grounding_desk/memory/output_auditor.py) checks supported identifier patterns and completion claims against current receipts and recorded commitments. Its checks cover specific formats. It runs after tools return and cannot reverse a completed write.

## Concurrent turns and human ownership

Each API session holds two independent sandboxes. A turn stages agent and commerce changes on private copies. A new turn may supersede preparation. The [turn coordinator](../../src/grounding_desk/concurrency/turn_coordinator.py) protects the commit phase. [SQLite](../../src/grounding_desk/storage/sqlite_cas.py) checks the previous version, epoch and ownership before the API publishes the copies and appends history. The direct CLI and benchmark paths bypass this HTTP commit sequence.

During a transfer the AI falls silent. A [whisper card](../../src/grounding_desk/handoff/escalation_engine.py) carries the focused order, known details, tool attempts and unresolved issues. Its `verified_slots` may contain customer-supplied values as well as tool facts. Inspect provenance on the slots and receipts. Wrap-up stores free text separately from the staff-supplied `verified_entities` that can be cited on a later turn.

## Operating limits

- One local process, synthetic identities and in-memory sessions. There is no staff authentication, session eviction, load characterization or restart recovery.
- Discarding a private sandbox copy is cheap. An external write needs reconciliation. If a refund succeeds and a pickup fails, record the partial success before retrying the pickup.
- Storage adapters, long-term memory and voice ingress are independent components. The default service has no live Redis, Postgres, CRM, voice or payment integration.
- `gdesk chat --compiler vllm` reads `GDESK_MODEL` and optionally `GDESK_VLLM_URL`. The Gemini path also needs `GEMINI_API_KEY` and can fall back to rules. Inspect `compiler_backend` in `--json` output. External compilers receive utterances and context. Use synthetic data.
