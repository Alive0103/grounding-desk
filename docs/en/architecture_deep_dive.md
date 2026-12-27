# Architecture Deep Dive: Pragmatic Grounding, Multi-Party Authority, and 4-Layer Session Topology

[简体中文](../zh/architecture_deep_dive.md) · [Chain Audit & WAL Resilience](chain_audit_and_resilience.md) · [Compact Command DSL](compact_dsl_spec.md) · [Runtime Overview](runtime.md)

Flat ReAct tool-calling loops treat customer-service dialogue as a sequence of unstructured text prompts backed by mutable JSON tool schemas. Under multi-turn production traffic—mobile IM burst typing, out-of-order topic switching across multiple orders, implicit SLA complaints, mid-stream barge-in, and adversarial prompt injection—that flat model exhibits five structural failure modes:

1. **Comprehension conflated with authorization**: extracting slots from an inquiry (`"How much does ORD-772B price protection refund?"` or `"Can I reroute ORD-883D to Urumqi?"`) immediately triggers a database write before quoting fees or obtaining customer consent.
2. **Conversational draft abort conflated with real order cancellation**: saying `"Never mind, forget it"` (`"算了，取消吧"`) to abandon an in-progress address edit cancels a paid order via `cancel_order`.
3. **Recency-biased cross-order leakage**: hopping between `ORD-901A` and `ORD-772B` overwrites a single global `order_id` slot or leaks a defect reason from one order onto another.
4. **Mass-Assignment privilege escalation**: prompt injection attempts (`waive_return_freight=true`, `is_quality_defect_verified=true`) reach writable tool arguments when internal policy flags share the same LLM schema as user-supplied slots.
5. **Ungrounded completion claims and stale Source-of-Truth (SoT) pollution**: transient order statuses cached in long-term memory override live ERP state, or 504 timeouts induce fabricated refund IDs (`RF-...`).

Grounding-Desk eliminates these failure modes structurally by compiling natural language into a typed Neuro-Symbolic Command AST reduced deterministically across a **4-Layer Session Topology (`L1–L4`)**.

![System Architecture Overview](../diagrams/architecture.svg)

---

## 1. Theoretical & Production Motivation: From Speech Acts to Code Invariants

Rather than asking an LLM to improvise business policy in free text, Grounding-Desk maps classical pragmatics and multi-party service authority directly onto Pydantic contracts and deterministic state-machine invariants.

### 1.1 Searle (1975) Indirect Speech Acts & Parlant-Style ARQ Pruning

Customer utterances rarely state literal RPC names. An utterance such as *"It is already the fifth business day and the money still hasn't arrived"* carries a literal temporal observation alongside an indirect illocutionary demand to audit and expedite bank settlement.

In [`contracts/pragmatics.py`](../../src/grounding_desk/contracts/pragmatics.py), [`SpeechActObservation`](../../src/grounding_desk/contracts/pragmatics.py) decomposes each turn across four simultaneous pragmatic dimensions:
- `propositional_content`: literal entities, order references, and facts stated;
- `presupposition_markers`: discourse cues (`"还"`, `"又"`, `"已经"`, `"先"`, `"上次"`, `"不是"`) signaling prior state or broken expectations;
- `illocutionary_goal`: the concrete service action requested right now;
- `relational_stance`: politeness hedges, urgency pressure, telegraphic lexical alignment, or redline frustration.

Before emitting any stack command, the Dialogue Understanding (DU) compiler populates an [`ARQCheckpoint`](../../src/grounding_desk/contracts/commands.py) (Attentive Reasoning Query) evaluated against 20 declarative domain guidelines (`G01..G20`) in [`compiler/guideline_matcher.py`](../../src/grounding_desk/compiler/guideline_matcher.py). [`GuidelineMatcher`](../../src/grounding_desk/compiler/guideline_matcher.py) dynamically prunes those 20 rules down to the active **10%–30% subset** (`2–6` guidelines per turn across `ONE_SHOT`, `PERSISTENT`, and `FEEDBACK_DEPENDENT` lifecycles), preventing instruction-dilution errors while computing the exact whitelist of `allowed_gated_tools` unlocked for the turn.

### 1.2 Clark & Brennan (1991) Five-Tier Grounding Ladder

Comprehension is not execution, and execution is not business resolution. [`GroundingStage`](../../src/grounding_desk/contracts/pragmatics.py) enforces a monotonic five-tier evidence ladder:

| Grounding Rung | Contract Enum | Required Runtime Evidence | Forbidden Shortcut |
| :--- | :--- | :--- | :--- |
| **1. Received** | `GroundingStage.RECEIVED` | Raw inbound packet deduplicated by `msg_id` and persisted in transcript log | Cannot assume intent or slot grounding |
| **2. Understood** | `GroundingStage.UNDERSTOOD` | Compiled `DUCompilationResult` + validated `ConstraintAwareSlotEntry` in `DialogueFrame` | Cannot execute high-risk write tools without `ACCEPTED` gate |
| **3. Accepted** | `GroundingStage.ACCEPTED` | Explicit option choice or standalone post-quote `CONFIRM_ACTION` consuming SHA-256 `PendingConfirmation` | Weak backchannels (`"嗯"`, `"1"`) on stale state versions rejected |
| **4. Executed** | `GroundingStage.EXECUTED` | Authoritative `ToolReceipt(provenance="TOOL_VERIFIED")` + `BusinessEvent` with `receipt_no` | `EMPTY_RESULT` and `TOOL_ERROR` stripped of `entity_refs` |
| **5. Resolved** | `GroundingStage.RESOLVED` | Verified business state matches customer goal (`ServiceIssue.status == "RESOLVED"`) | Pending bank clearing stays `EXECUTED_PENDING_SETTLEMENT` |

### 1.3 Schegloff et al. (1977) Conversation Repair & Common-Ground Misalignment

Multi-turn repair is modeled explicitly via [`RepairType`](../../src/grounding_desk/contracts/pragmatics.py) (informed by Schegloff, Jefferson & Sacks 1977 and Sarkar et al., ACL 2025) and bound to deterministic reducer transitions:

| `RepairType` Variant | Production Trigger Example | Deterministic Code Invariant |
| :--- | :--- | :--- |
| `SELF_CORRECTION` | *"Change the courier to Yunda instead"* | Emits `PatchOp.CORRECT`; cascades `frame.derived_validation.clear()`, purges `ENGINE_ONLY` derived slots, and busts active 2PC `snapshot_hash`. |
| `OTHER_INITIATED_CORRECTION` | *"It's not unshipped—I already received it and want a return"* | Switches active flow/frame without inheriting unverified assumptions across flow boundaries. |
| `IMPLICIT_PRAGMATIC_MISALIGNMENT` | *"But today is already the fifth working day"* | Matches `G11_REFUND_OVERDUE_SLA_ESCALATION`; suppresses canned 1–3 workday FAQ templates and invokes `query_refund_progress` / clearing expedite. |
| `REMEDY_EXHAUSTED_PIVOT` | *"I already rebooted it and it still fails"* | Emits `PatchOp.MARK_FAILED_REMEDY` into `ConstraintAwareSlotEntry.failed_remedies`; `ClarificationPolicy.select_valid_candidates` filters tried remedies out of future options (`G15`). |
| `UNFULFILLED_COMMITMENT_CHALLENGE` | *"That is what your agent promised me yesterday"* | Cross-checks top-pinned `PinnedCommitment` / `HandlingCommitment.is_overdue()` in `P1` context without lossy summarization drop. |

### 1.4 Multi-Party Business Authority Separation

An after-sales platform coordinates six distinct `PartyRole` actors (`CONSUMER`, `MERCHANT`, `COURIER`, `PLATFORM_AI`, `HUMAN_AGENT`, `SPECIALIST_ARBITER`) across seven authoritative `SourceSystem` backends (`ORDER_CORE`, `AFTER_SALES`, `PAYMENT_GATEWAY`, `LOGISTICS_HUB`, `INVENTORY_LOCK`, `COUPON_CENTER`, `CRM_HUMAN_DESK`). [`contracts/authority.py`](../../src/grounding_desk/contracts/authority.py) separates three first-class responsibility objects from ephemeral chat `session_id`s:

1. **[`ServiceIssue`](../../src/grounding_desk/contracts/authority.py)** (`ISS-xxxxxxxx`): persistent problem record spanning multiple sessions, channels, and human/AI handoffs (`OPEN` → `AWAITING_CUSTOMER_INFO` → `AWAITING_CONFIRMATION` → `AWAITING_HUMAN_SPECIALIST` → `EXECUTED_PENDING_SETTLEMENT` → `RESOLVED` → `CLOSED`), tracking `current_owner`, `awaiting_party`, and `unresolved_disagreements`.
2. **[`HandlingCommitment`](../../src/grounding_desk/contracts/authority.py)** (`CMP-xxxxxx`): explicit service promise (`COMPENSATION_COUPON`, `FEE_WAIVER`, `SLA_CALLBACK`, `PRICE_DIFF`, `PRIORITY_EXCHANGE`, `AUDIT_FEEDBACK`) tracked with `exact_terms`, `amount_cny`, `deadline_ts`, `fulfilled`, and `fulfillment_receipt_id`. Distinguishes *"promised specialist callback before 18:00"* from *"approved refund payout"*.
3. **[`BusinessEvent`](../../src/grounding_desk/contracts/authority.py)** (`BEV-xxxxxxxx`): immutable mutation record carrying `source_system`, `actor`, `authority_basis`, and `receipt_no`. No assistant utterance may assert an external state mutation without a backing `BusinessEvent` and `TOOL_VERIFIED` `ToolReceipt`.

---

## 2. Four-Layer Session Topology (`L1–L4`)

```mermaid
flowchart TD
    subgraph L1["L1: Session Ownership FSM & 3-Fence Atomic CAS"]
        OWN["SessionOwnership (AI_ACTIVE / IDLE_SUSPENDED / QUEUING_HUMAN / HUMAN_ACTIVE / WRAP_UP / CLOSED)"]
        CAS["3-Fence CAS Commit (Ownership Fence + Monotonic Epoch Fence + State Version Fence)"]
        HND["EscalationEngine (U01..S02, 3-Line WhisperCard, HumanWrapUpWriteback, DPOFlywheelSample)"]
    end

    subgraph L2["L2: Adaptive EoU Ingress & Epoch-Fenced Concurrency"]
        AGG["AdaptiveIngressAggregator (0ms EoU Bypass, Cross-Modal Flush, 5s/6s Quiet Window, 15s Cap)"]
        CRD["SessionTurnCoordinator (Spam Dedup, Causal Barge-In Sanitizer, Shielded Critical Writes)"]
    end

    subgraph L3["L3: LIFO DialogueFrameStack, Algebraic SlotPatch & 2PC Gate"]
        DU["DU Compiler & Dynamic SlotAcl Grammar (ARQCheckpoint + DialogueCommand + SlotPatch)"]
        STK["StackReducer (frame_id Isolation, Bubble-Up, 3-Tier Decay, CLEAR vs EXCLUDE)"]
        GATE["ClarificationPolicy (Q1..Q4 + __REJECT_ALL__) & TransactionalConfirmationGate (SHA-256 2PC)"]
    end

    subgraph L4["L4: Receipt Ledger, Context Knapsack & Memory/Output Firewalls"]
        RCP["ReceiptLedgerManager & PayloadOffloader (>2KB artifact:// + <200-Token Projection)"]
        CTX["ContextCompiler (Frozen System Prefix KV-Lock + P0..P5 Priority Knapsack)"]
        MEM["LongTermMemoryAdmissionGate (3-Filter + 5 Redlines) & EpisodicMemoryGate (4 Gates)"]
        AUD["OutputGroundingAuditor (Entity ID Provenance, Completion Claims, XSS/Beacon Sanitizer)"]
    end

    AGG --> CRD --> DU --> STK --> GATE --> RCP --> AUD
    CTX -.-> DU
    MEM -.-> CTX
    OWN <--> CAS
    STK <--> HND
```

---

### 2.1 Layer 1 (L1): Session Ownership FSM, 3-Fence CAS & Bidirectional Handoff

Implemented across [`contracts/envelope.py`](../../src/grounding_desk/contracts/envelope.py), [`storage/sqlite_cas.py`](../../src/grounding_desk/storage/sqlite_cas.py), [`storage/redis_pg_cas.py`](../../src/grounding_desk/storage/redis_pg_cas.py), and [`handoff/escalation_engine.py`](../../src/grounding_desk/handoff/escalation_engine.py).

#### Seat Ownership State Machine (`SessionOwnership`)
Every [`SessionEnvelope`](../../src/grounding_desk/contracts/envelope.py) carries an explicit seat-ownership state:
- `AI_ACTIVE`: AI runtime owns turn processing and state transitions.
- `IDLE_SUSPENDED`: inactive session; on customer return, `StackReducer.wake_from_idle_suspended(env)` atomically transitions `IDLE_SUSPENDED -> AI_ACTIVE`, increments `state_version`, purges all stale `pending_confirmation` and `pending_question` locks across `frame_stack` and `dormant_frames`, and resets `AWAITING_CONFIRM` frames to `ACTIVE / COLLECTING_SLOTS`.
- `QUEUING_HUMAN` → `HUMAN_ACTIVE`: triggered atomically on escalation; while `HUMAN_ACTIVE`, AI replies and AI state commits are physically blocked (zero dual-delivery).
- `WRAP_UP` → `AI_ACTIVE` (or `CLOSED`): human specialist submits [`HumanWrapUpWriteback`](../../src/grounding_desk/contracts/handoff.py), synchronizing verified entities and updated commitments back into the AI ledger before returning control to `AI_ACTIVE`.

```mermaid
stateDiagram-v2
    [*] --> AI_ACTIVE
    AI_ACTIVE --> IDLE_SUSPENDED: "Inactivity TTL"
    IDLE_SUSPENDED --> AI_ACTIVE: "wake_from_idle_suspended (purges stale 2PC & questions)"
    AI_ACTIVE --> QUEUING_HUMAN: "initiate_handoff (U01/U02/S01/E01/R01/S02 + WhisperCard)"
    QUEUING_HUMAN --> HUMAN_ACTIVE: "activate_human_agent (AI strictly silent)"
    HUMAN_ACTIVE --> WRAP_UP: "apply_wrap_up_writeback (injects TOOL_VERIFIED receipt)"
    WRAP_UP --> AI_ACTIVE: "Post-handoff continuity + DPO sample mined"
    AI_ACTIVE --> CLOSED: "Session terminated"
    WRAP_UP --> CLOSED: "Case closed"
```

#### Three-Fence Atomic Compare-And-Swap (`commit_envelope_cas`)
Both [`SQLiteCASStore`](../../src/grounding_desk/storage/sqlite_cas.py) (`BEGIN IMMEDIATE` + `PRAGMA journal_mode = WAL`) and the dual-tier [`RedisPostgresCASStore`](../../src/grounding_desk/storage/redis_pg_cas.py) (server-side `CAS_COMMIT_LUA_SCRIPT` + PostgreSQL 16 `UNIQUE(session_id, state_version)`, `memory_outbox` transactional outbox, and `FORCE ROW LEVEL SECURITY` tenant policies) enforce three sequential atomic fences on every state commit:

1. **Fence 1 — Human Seat Ownership Fence (`ERR_OWNED_BY_HUMAN`)**: rejects any commit when `cur_ownership == HUMAN_ACTIVE` unless `event_type == "HUMAN_WRAP_UP"`.
2. **Fence 2 — Monotonic Turn Epoch Fence (`ERR_SUPERSEDED_EPOCH`)**: rejects any commit from a superseded worker coroutine where `writer_epoch < active_turn_epoch`.
3. **Fence 3 — Optimistic State Version Fence (`ERR_VERSION_CONFLICT`)**: rejects any commit where `cur_version != expected_version`, preventing lost updates and split-brain state transitions.

In addition, expired hot sessions with historical rows in `dialogue_session_events` raise `ERR_SESSION_EXPIRED` rather than silently re-initializing at `state_version = 1`.

#### Zero-Retention Escalation, `WhisperCard`, and Reverse Human-to-AI Writeback
[`EscalationEngine`](../../src/grounding_desk/handoff/escalation_engine.py) evaluates six priority-ordered declarative rules:
- `S01_SENTIMENT_REDLINE` (priority `100`, `VIP_CRISIS_SPECIALIST_DESK`, `allow_retention_prompt=False`, `cooldown_seconds=0.0`): regulatory/complaint redlines (`12315`, `黑猫投诉`, `工商`, `曝光`).
- `U01_USER_EXPLICIT` (priority `95`, `GENERAL_HUMAN_DESK`, `allow_retention_prompt=False`, `cooldown_seconds=0.0`): explicit human requests (`转人工`, `真人客服`), guaranteeing zero retention-loop traps.
- `R01_HIGH_VALUE_APPROVAL` (priority `85`, `> ¥500` or specialist-locked exchange inventory), `E01_SOT_TOOL_FAILURE` (priority `80`), `S02_STACK_OVERFLOW` (priority `70`), and `U02_CLARIFY_EXCEEDED` (priority `60`).

On escalation, `build_whisper_card` emits a 3-second scannable [`WhisperCard`](../../src/grounding_desk/contracts/handoff.py) containing `three_line_summary` (`1..3` lines), `verified_slots`, `tool_attempts_digest`, `do_not_reask_fields`, unfulfilled `pinned_commitments`, and `unresolved_disagreements`. When the human specialist finishes, `apply_wrap_up_writeback` records `new_verified_entities` as a `crm_human_wrap_up_writeback` `ToolReceipt(provenance="TOOL_VERIFIED", ttl_seconds=86400)`, reconciles `PinnedCommitment` fulfillment, arms rule cooldowns, and mines an offline [`DPOFlywheelSample`](../../src/grounding_desk/contracts/handoff.py) pairing `rejected_ai_output` with `chosen_human_resolution`.

---

### 2.2 Layer 2 (L2): Adaptive Multi-Modal Ingress Aggregator & Epoch-Fenced Concurrency

Implemented in [`concurrency/ingress_aggregator.py`](../../src/grounding_desk/concurrency/ingress_aggregator.py) and [`concurrency/turn_coordinator.py`](../../src/grounding_desk/concurrency/turn_coordinator.py).

#### Adaptive Multi-Modal Ingress Aggregation (`AdaptiveIngressAggregator`)
Mobile IM users frequently split a single thought across rapid fragments (`"嗯"` → `"帮我退昨天买的那双"` → `[IMAGE]`), yet adding a fixed debounce delay penalizes complete single-message queries. [`AdaptiveIngressAggregator`](../../src/grounding_desk/concurrency/ingress_aggregator.py) deduplicates by `(bucket_key, msg_id)` and applies six deterministic flush policies:

| Flush Policy / `FlushReason` | Trigger Condition | Added Wait Latency |
| :--- | :--- | ---: |
| `SLASH_COMMAND_PRE_FLUSH` + `SLASH_COMMAND_ATOMIC` | `COMMAND` modality or `/cmd` regex (`^/[A-Za-z_\u4e00-\u9fff]...`): flushes buffered text first, then emits command atomically | **0 ms** |
| `EOU_BUTTON` | `BUTTON` click: flushes dangling buffered text separately (`MANUAL_FLUSH`), then emits button payload atomically | **0 ms** |
| `CROSS_MODAL_INSTANT_FLUSH` | `IMAGE`, `FILE`, or `QUOTE` event bundles all buffered text fragments immediately | **0 ms** |
| `EOU_TERMINAL_PUNCT` / `EOU_LONG_UTTERANCE` / `EOU_COMPLETE_QUESTION` | Text ends with `。！？?!…...`, reaches `>= 40` compact chars, or reaches `>= 12` compact chars containing interrogative cues (`吗`, `多少`, `怎么`, `为什么`, `何时`, `多久`, `能不能`, etc.) | **0 ms** |
| `QUIET_WINDOW_EXPIRED` | Incomplete fragment without EoU cues: sliding timer (`6000 ms` for `<= 6` compact chars; `5000 ms` for `> 6` chars) | `5,000–6,000 ms` |
| `MAX_WAIT_STARVATION_CAP` | Continuous typing bursts exceeding `max_wait_ms` from `first_arrived_ts` | Capped at **`15,000 ms`** |

#### Monotonic Epoch Fencing, Causal Barge-In & Shielded Critical Writes (`SessionTurnCoordinator`)
Once a batch flushes, [`SessionTurnCoordinator`](../../src/grounding_desk/concurrency/turn_coordinator.py) governs execution across five stages (`IDLE`, `DU_COMPILING`, `READ_ONLY_TOOL`, `CRITICAL_WRITE`, `STREAMING_RESPONSE`):

1. **Burst Deduplication & Flood Protection**: rejects identical normalized utterances arriving within `spam_dedup_window_s = 1.5s` (`DUPLICATE_SPAM_BURST`) and caps throughput at `8` turns per `2.0s` sliding window (`RATE_LIMIT_EXCEEDED`).
2. **Strict Causal Barge-In Ordering (`CollisionDecision.INTERRUPT`)**: when a user interrupts an in-flight `DU_COMPILING`, `READ_ONLY_TOOL`, or `STREAMING_RESPONSE` turn:
   - `active_epoch` increments monotonically **before** cancelling the prior `asyncio.Task` (any lingering coroutine calling `record_stream_chunk` or `set_stage` immediately fails with `StaleEpochError`).
   - **Step A**: cancels and awaits the superseded task, runs `sanitize_dangling_tool_calls(history)` to close any orphaned assistant `tool_calls` in-place with `{"status":"ABORTED_BY_USER_BARGE_IN","side_effect_committed":false}`, and seals any already-delivered stream prefix as `Assistant: "<seen_prefix> [interrupted_by_user]"`.
   - **Step B**: appends the interrupting `User` message **only after** Step A completes, preserving strict causal transcript ordering and valid tool-call pairing for downstream LLM APIs.
3. **Two-Phase Guarded Critical Writes (`execute_guarded_write`)**:
   - Rejects duplicate concurrent invocations of the same write key with `DuplicateInFlightWriteError` (`DUPLICATE_IN_FLIGHT_WRITE_REJECTED`).
   - Runs Phase 1 (`precheck_coro_fn`) under `TurnStage.READ_ONLY_TOOL` with `critical_write_locked = False`, allowing user barge-in to abort safely before mutation.
   - Verifies `bound_epoch == active_epoch` immediately before entering Phase 2, then acquires `critical_write_locked = True` (`TurnStage.CRITICAL_WRITE`) and wraps `critical_commit_coro_fn` in `asyncio.shield(...)`. Arriving user turns during Phase 2 receive `CollisionDecision.ENQUEUE` (`CRITICAL_WRITE_LOCKED_QUEUED`) and drain sequentially once the commit receipt is persisted.

---

### 2.3 Layer 3 (L3): LIFO `DialogueFrameStack`, Algebraic `SlotPatch` & SHA-256 2PC Gate

Implemented in [`engine/stack_reducer.py`](../../src/grounding_desk/engine/stack_reducer.py), [`engine/clarification.py`](../../src/grounding_desk/engine/clarification.py), [`engine/confirmation_gate.py`](../../src/grounding_desk/engine/confirmation_gate.py), and [`engine/flow_registry.py`](../../src/grounding_desk/engine/flow_registry.py).

#### Frame Identity & Computed Active-Pointer Invariant
- `SessionEnvelope.active_frame` and `SessionEnvelope.active_flow_id` are strictly read-only `@computed_field` properties derived by scanning `env.frame_stack` in reverse LIFO order for the topmost `ACTIVE` or `AWAITING_CONFIRM` [`DialogueFrame`](../../src/grounding_desk/contracts/envelope.py). They are never stored as independent mutable attributes that could drift out of sync.
- Every task instance is addressed by a unique `frame_id` (`frm_xxxxxx`), **never** by `flow_id`. Two concurrent `return_refund` tasks on `ORD-901A` and `ORD-905C` maintain completely isolated `local_slots`, `derived_validation`, `retry_counts`, `pending_question`, and `pending_confirmation` states.
- Stack depth is bounded by `max_stack_depth = 5`; pushing a 6th live frame raises `StackOverflowEscalation` and transitions the session to `QUEUING_HUMAN` with `S02_STACK_OVERFLOW`.

#### Stack Operations: `push_frame`, Out-of-Order `Bubble-Up`, `ABANDON_DRAFT`, and 3-Tier Decay
- **`push_frame` & Historical Order Inheritance Safety Rule**: pushing a new frame suspends any prior `ACTIVE` or `AWAITING_CONFIRM` frame (clearing its stale `pending_question` and `pending_confirmation`). When starting an `is_high_risk_write` flow without an explicit `order_id` in the turn, if `env.historical_completed_orders` is non-empty, `push_frame` prefills the latest `order_id` with `source=SlotSource.HISTORICAL_PREFILL`, `confidence=0.75`, and **`confirmed=False`**—forcing Quadrant-2 explicit user confirmation rather than silent mutation.
- **Out-of-Order `focus_frame_bubble_up`**: when a customer refers back to an earlier suspended or dormant task (*"For that exchange earlier, give me size 44 navy"* → `CMD:FOCUS_FRAME(frm_6602aa)`), `focus_frame_bubble_up` non-destructively suspends the current top frame and promotes `frm_6602aa` from `frame_stack` or `dormant_frames` back to the top as `ACTIVE` with zero slot loss.
- **`ABANDON_DRAFT` vs `START_FLOW("cancel_existing_order")`**: `DialogueAction.ABANDON_DRAFT` pops only the target conversational draft frame as `FrameStatus.CANCELLED` with zero database side effects, structurally isolated from `cancel_existing_order` (`cancel_order`).
- **3-Tier Turn-Distance × Sentiment Decay (`pop_frame_with_decay`)**: when a top frame finishes (`COMPLETED` or `CANCELLED`), underlying suspended frames are evaluated by `delta_turns = env.turn_index - candidate.last_active_turn` crossed with `is_distressed = env.last_sentiment in ("FRUSTRATED", "REDLINE_ANGRY")`:

| Digression Distance (`delta_turns`) | `CALM` / `IMPATIENT` Sentiment | `FRUSTRATED` / `REDLINE_ANGRY` Sentiment |
| :--- | :--- | :--- |
| **Tier 1: `<= 3` turns** | `AUTO_RESUMED`: automatically restored to `ACTIVE` | `SOFT_PROBE`: attaches gentle `RESUME_PROBE` (`1. 继续办理` / `暂不办理`) |
| **Tier 2: `4..8` turns** | `RESUME_PROBE`: asks explicit version-bound `PendingQuestion` before resuming | `DEMOTED_DORMANT`: silently moved to `dormant_frames` (`FrameStatus.DORMANT`) without nagging |
| **Tier 3: `> 8` turns** | `DEMOTED_DORMANT`: silently moved to `dormant_frames` (recoverable via `FOCUS_FRAME`) | `DEMOTED_DORMANT`: silently moved to `dormant_frames` |

#### Algebraic `SlotPatch` & `CLEAR` vs `EXCLUDE` Constraints
Each slot in `DialogueFrame.local_slots` is a [`ConstraintAwareSlotEntry`](../../src/grounding_desk/contracts/envelope.py) holding `value` (positive assignment), `excluded_values` (cumulative negative constraints), `failed_remedies`, `source`, `confidence`, and `confirmed`. `StackReducer.apply_patches` enforces:
1. **`SlotAcl` Enforcement**: any patch targeting a `SlotAcl.ENGINE_ONLY` slot whose `source != SlotSource.TOOL_VERIFIED` is rejected (`SlotAclViolationError` in strict mode, recorded in `rejected_acl` otherwise).
2. **Same-Turn Conflict Detection**: contradictory operators or distinct values targeting the same `(frame_id, slot_key)` in one turn raise `ConflictingPatchError`, **except** a positive choice paired with disjoint exclusions (e.g., `EXCLUDE:carrier="极兔"` + `EXCLUDE:carrier="邮政"` + `SET:carrier="顺丰"`), which compose cleanly in order.
3. **`CLEAR` vs `EXCLUDE` Algebra**:
   - `PatchOp.CLEAR` (*"Pickup time window doesn't matter anymore"* / `"时间段不限了"`): sets `entry.value = None` and `entry.confirmed = False`, releasing the positive constraint and cascading invalidation across `frame.derived_validation` and all `ENGINE_ONLY` derived slots on that flow.
   - `PatchOp.EXCLUDE` (*"Don't send J&T or EMS"* / `"别派极兔和邮政"`): appends normalized items to `entry.excluded_values` cumulatively across turns; if the current positive `entry.value` matches an excluded item, `entry.value` is automatically cleared to `None` and `derived_validation` is invalidated.
   - `PatchOp.CORRECT`: overwrites `entry.value` and cascades `frame.derived_validation.clear()` plus removal of stale `ENGINE_ONLY` quote slots (`refundable_amount_cny`, `intercept_fee_cny`, `price_diff_cny`, etc.).

#### Four-Quadrant Exclusion-Aware Clarification (`ClarificationPolicy`)
[`ClarificationPolicy.decide`](../../src/grounding_desk/engine/clarification.py) first strips all items matching `entry.excluded_values` or `entry.failed_remedies` via `select_valid_candidates`, then routes across four risk × ambiguity quadrants:
- **`Q1_DIRECT_PROCEED`**: verified positive value, or a single surviving candidate on a low-risk read flow (`is_high_risk_write == False`).
- **`Q2_BINARY_SLOT_CONFIRM`**: unconfirmed `HISTORICAL_PREFILL`, `< 0.85` confidence on a high-risk write flow, or a single surviving candidate on a high-risk write flow.
- **`Q3_DISAMBIGUATION_CARD`**: `>= 2` valid candidates remain; builds up to 4 numbered `CandidateOption` items **plus a mandatory negative exit option** (`option_key="NONE"`, `entity_id="__REJECT_ALL__"`, `"以上都不是 / 查询其他订单"`) bound to `env.state_version` with a `600.0s` TTL. Selecting `__REJECT_ALL__` clears unconfirmed prefills without binding the sentinel string as an order ID.
- **`Q4_OPEN_SLOT_PROMPT`**: `0` valid candidates remain; prompts for open input (with enum hints when applicable).

Every prompt increments `frame.retry_counts[slot_name]`; once `retry_counts[slot_name] >= slot_spec.max_retry` (default `2`), `ClarificationPolicy` halts interrogation and escalates immediately with `U02_CLARIFY_EXCEEDED`.

#### Two-Phase Transactional Confirmation Gate (`TransactionalConfirmationGate`)
Before any irreversible write tool executes, [`TransactionalConfirmationGate.issue_confirmation`](../../src/grounding_desk/engine/confirmation_gate.py) transitions the frame to `FrameStatus.AWAITING_CONFIRM` and locks a [`PendingConfirmation`](../../src/grounding_desk/contracts/envelope.py) containing:
- `snapshot_hash`: 16-hex-char SHA-256 prefix of `canonical_json({"action": action_name, "slots": frame.positive_slot_values()})`;
- `idempotency_key`: `"{action_name}:{session_id}:{frame_id}:v{state_version}"`;
- `bound_state_version` and strict **`180.0s` TTL** (`expires_at_ts`).

**Ordering Invariant in `StackReducer.reduce_turn`**: `apply_patches` executes **before** `CONFIRM_ACTION` verification. Consequently, if a customer mutates an address, carrier, or parameter in the same turn (or an earlier turn) as clicking confirm—or if a live SoT price change updates slots—the recomputed `snapshot_hash` diverges, `pending_confirmation` is immediately destroyed (`HASH_MISMATCH`), the frame reverts to `ACTIVE / COLLECTING_SLOTS`, and a fresh quote must be displayed and confirmed. Approved gates are consumed atomically (single-use) to prevent replay double-execution.

---

### 2.4 Layer 4 (L4): `ToolReceiptLedger`, `>2KB` Offloading, 3-Filter Memory Firewall & `OutputGroundingAuditor`

Implemented in [`memory/receipt_ledger.py`](../../src/grounding_desk/memory/receipt_ledger.py), [`memory/context_compiler.py`](../../src/grounding_desk/memory/context_compiler.py), [`memory/admission_gate.py`](../../src/grounding_desk/memory/admission_gate.py), and [`memory/output_auditor.py`](../../src/grounding_desk/memory/output_auditor.py).

#### `ReceiptLedgerManager` & `>2KB` Large-Payload Artifact Offloader
- Every tool call emits a [`ToolReceipt`](../../src/grounding_desk/contracts/memory.py) tagged with `provenance in ("TOOL_VERIFIED", "EMPTY_RESULT", "TOOL_ERROR")` and freshness TTL (`ttl_seconds = 60` by default).
- **Provenance Authority Invariant**: `ReceiptLedgerManager` forcefully clears `entity_refs = []` whenever `provenance != "TOOL_VERIFIED"`, ensuring failed or empty tool lookups never authorize citing an entity ID.
- **`>2KB` Payload Offloading (`PayloadOffloader`)**: verbose ERP/WMS responses exceeding `max_inline_bytes = 2048` UTF-8 bytes (or inline JSON reaching `>= 200` estimated tokens) are stored lossless at `artifact://{session_id}/{call_id}.json`. Only a `< 200` token (`max_projection_tokens = 190`) business projection—containing `_artifact_uri`, `_offloaded_bytes`, prioritized scalar keys (`order_id`, `refund_id`, `status`, `amount_cny`, etc.), and `inspect_paths` hints (`$.warehouse_trace[-3:] (len=...)`)—enters prompt context. On-demand slices are retrieved via `CMD:INSPECT_ARTIFACT(uri, path="$.warehouse_trace[-3:]")` supporting dotted keys, negative slices, and `[*]` wildcards.

#### KV-Cache Prefix Freezing & Priority Knapsack `ContextCompiler`
[`ContextCompiler`](../../src/grounding_desk/memory/context_compiler.py) enforces two context assembly invariants:
1. **100% Deterministic Session Prefix Freezing (`P0_FROZEN_PREFIX`)**: `sanitize_static_prefix` strips volatile ISO-8601 timestamps and dynamic clock lines (`current_time=...`, `now_ts=...`) from system and canonicalized flow specifications, locking a 24-hex-char SHA-256 `frozen_system_prefix_hash` per `session_id` so multi-turn KV prompt caches never invalidate.
2. **Strict `P0 -> P5` Priority Knapsack Allocation (`max_token_budget = 4096`)**:
   - **`P0`**: Frozen System + Flow Specification Prefix (always placed first in rendered prompt for prefix KV-cache alignment).
   - **`P1`**: **All unfulfilled `PinnedCommitment`s** (never dropped or lossily summarized) + active/awaiting/suspended `DialogueFrame.compact_signature()` lines in LIFO order.
   - **`P2`**: `ToolReceipt` compact projections (`TOOL_VERIFIED` newest-first, then recent `EMPTY_RESULT`/`TOOL_ERROR` cues).
   - **`P3`**: Most recent verbatim conversation turns (non-destructive on raw DB transcript).
   - **`P4`**: Non-destructive [`SummaryOverlay`](../../src/grounding_desk/contracts/memory.py) covering older compacted turns.
   - **`P5`**: Admitted `UserLongTermPreference` facts sorted by `(confidence, updated_at_ts)`.

#### 3-Filter Long-Term Memory Firewall & 4-Gate Episodic Playbook Extractor
[`LongTermMemoryAdmissionGate`](../../src/grounding_desk/memory/admission_gate.py) prevents cross-session SoT poisoning by requiring every candidate preference to pass a **3-Filter Test** (`passed_shelf_life_30d`, `passed_not_sot_realtime`, `passed_behavioral_gain`, plus `passed_no_sensitive_secret`) enforced against **5 SoT Redlines**:
1. **Redline 1 (Real-Time Balances & Quotas)**: blocks account balances, points, quotas, and coupon counts (`余额`, `积分`, `优惠券`, `额度`).
2. **Redline 2 (Dynamic Fulfillment & Inventory States)**: blocks transient order/refund/stock states (`已发货`, `未发货`, `派送中`, `退款审核中`, `库存仅剩`).
3. **Redline 3 (Relative Countdowns & Ephemeral Travel `<30d`)**: blocks expressions like `还剩3个工作日`, `明天到期`, or `这周在上海出差`.
4. **Redline 4 (Credentials & 15–19 Digit Card/ID Numbers)**: blocks OTPs, CVVs, passwords, API keys, bank cards, and national IDs.
5. **Redline 5 (Unverified Customer Compensation Claims)**: blocks unilateral claims (`客服答应赔我`, `上次说免单`) from polluting durable memory.

Only durable preferences (`COMMUNICATION_STYLE`, `SIZE_PREFERENCE`, `DELIVERY_WINDOW`, `ESCALATION_HISTORY`) pass into the LSM-style `preference_delta_wal` / `user_preferences_compacted` store. Separately, [`EpisodicMemoryGate`](../../src/grounding_desk/memory/admission_gate.py) admits reusable [`EpisodicPlaybook`](../../src/grounding_desk/contracts/memory.py) trajectories only when all **4 Gates** pass: (1) `turn_delivered == True`, (2) novel non-preset diagnostic flow calling `>= 2` distinct tools, (3) grounded tool → finding → fix trajectory with `>= 1` `TOOL_VERIFIED` step, and (4) deterministic regex scrubbing of all `ORD-/RF-/EXC-/SF-/CPN-/UID/phone/email/ID` tokens into canonical placeholders (`<ORDER_ID>`, `<REFUND_ID>`, `<WAYBILL_ID>`, `<USER_ID>`, `<PHONE>`).

#### Post-Generation `OutputGroundingAuditor`
Before any assistant reply reaches the customer, [`OutputGroundingAuditor.audit`](../../src/grounding_desk/memory/output_auditor.py) performs three deterministic checks:
1. **Entity ID Provenance (`HALLUCINATED_ENTITY_ID`)**: extracts every canonical ID (`\b(?:ORD|RF|EXC|SF|CPN)-[A-Za-z0-9_-]+\b`) and verifies membership in the union of `TOOL_VERIFIED` receipt entities and `PinnedCommitment` references.
2. **Mutation Completion Authority (`UNGROUNDED_COMPLETION_ASSERTION`)**: scans for 10 state-mutation completion phrases (`已为您退款到账`, `退款已到账`, `已完成退款`, `退款单号`, `已改址成功`, `修改地址成功`, `已为您修改地址`, `已补发`, `已为您补发`, `优惠券已发放`) and verifies a matching `TOOL_VERIFIED` domain receipt (`refund`/`RF-`, `address`, `exchange`/`EXC-`, `coupon`/`CPN-`) or fulfilled commitment. Any hallucinated ID or ungrounded completion claim triggers a deterministic honest fallback tailored to `TOOL_ERROR` vs `EMPTY_RESULT` vs unconfirmed draft state.
3. **Dynamic Taint & Exfiltration Sanitizer**: strips indirect prompt-injection auto-GET beacons (`![...](https://...)` and external `<img src="https://...">` → `MARKDOWN_OR_HTML_IMAGE_EXFILTRATION`), raw `<script>`/`<iframe>`/`<object>`/`<meta>` tags (`RAW_DANGEROUS_HTML_TAG`), and inline event handlers or `javascript:` URIs (`INLINE_EVENT_HANDLER_OR_JS_URI_XSS`).

---

## 3. Codebase Module Map

| Architectural Layer | Module Path | Primary Classes & Enforced Invariants |
| :--- | :--- | :--- |
| **Pragmatics & Authority** | [`contracts/pragmatics.py`](../../src/grounding_desk/contracts/pragmatics.py)<br>[`contracts/authority.py`](../../src/grounding_desk/contracts/authority.py) | `GroundingStage`, `RepairType`, `SpeechActObservation`, `ServiceIssue`, `HandlingCommitment`, `BusinessEvent` |
| **AST & Session Envelope** | [`contracts/commands.py`](../../src/grounding_desk/contracts/commands.py)<br>[`contracts/envelope.py`](../../src/grounding_desk/contracts/envelope.py) | `SlotAcl`, `PatchOp`, `DialogueAction`, `ARQCheckpoint`, `SessionOwnership`, `DialogueFrame`, `PendingConfirmation` |
| **L1 CAS & Handoff** | [`storage/sqlite_cas.py`](../../src/grounding_desk/storage/sqlite_cas.py)<br>[`storage/redis_pg_cas.py`](../../src/grounding_desk/storage/redis_pg_cas.py)<br>[`handoff/escalation_engine.py`](../../src/grounding_desk/handoff/escalation_engine.py) | `SQLiteCASStore`, `CAS_COMMIT_LUA_SCRIPT`, `POSTGRES_SCHEMA_SQL` (RLS + `memory_outbox`), `EscalationEngine`, `WhisperCard` |
| **L2 Ingress & Barge-In** | [`concurrency/ingress_aggregator.py`](../../src/grounding_desk/concurrency/ingress_aggregator.py)<br>[`concurrency/turn_coordinator.py`](../../src/grounding_desk/concurrency/turn_coordinator.py) | `AdaptiveIngressAggregator` (0ms EoU + 15s cap), `SessionTurnCoordinator` (epoch fence, `sanitize_dangling_tool_calls`, `asyncio.shield`) |
| **L3 Stack & 2PC Engine** | [`engine/stack_reducer.py`](../../src/grounding_desk/engine/stack_reducer.py)<br>[`engine/clarification.py`](../../src/grounding_desk/engine/clarification.py)<br>[`engine/confirmation_gate.py`](../../src/grounding_desk/engine/confirmation_gate.py) | `StackReducer` (`Bubble-Up`, 3-tier decay, `CLEAR` vs `EXCLUDE`), `ClarificationPolicy` (`Q1..Q4` + `__REJECT_ALL__`), `TransactionalConfirmationGate` |
| **L4 Memory & Output Audit** | [`memory/receipt_ledger.py`](../../src/grounding_desk/memory/receipt_ledger.py)<br>[`memory/context_compiler.py`](../../src/grounding_desk/memory/context_compiler.py)<br>[`memory/admission_gate.py`](../../src/grounding_desk/memory/admission_gate.py)<br>[`memory/output_auditor.py`](../../src/grounding_desk/memory/output_auditor.py) | `ReceiptLedgerManager`, `PayloadOffloader` (`>2KB`), `ContextCompiler` (`P0..P5`), `LongTermMemoryAdmissionGate`, `OutputGroundingAuditor` |
