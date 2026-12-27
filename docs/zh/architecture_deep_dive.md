# 架构深度解析：语用共同基础、多方权责边界与四层会话拓扑

[English](../en/architecture_deep_dive.md) · [六阶段全链路审计与崩溃恢复](chain_audit_and_resilience.md) · [紧凑规范命令协议规范](compact_dsl_spec.md) · [运行时概览](runtime.md)

传统的扁平 ReAct 工具调用循环将客服多轮对话简化为“自由文本上下文 + 可写 JSON 工具参数”。在真实生产环境的高频对抗条件下——移动端 IM 分包连发、跨多笔订单的无序切单跳转、隐式超期投诉、流式输出中途打断（Barge-In）以及提示词越权注入——扁平架构会系统性地暴露五类结构缺陷：

1. **将“语义理解”等同于“业务授权”**：用户在询问试算（如“查下 `ORD-772B` 价保能退多少”或“改寄乌鲁木齐要收钱吗”）时，模型提取到订单号与意图便直接在首轮调用写库接口，跳过报价披露与二次确认。
2. **将“放弃当前对话草稿”混淆为“取消真实已付款订单”**：用户在改址或咨询中途说“算了，取消吧”，扁平模型误调 `cancel_order` 销毁真实待发货订单。
3. **近因偏差导致跨单串改（Cross-Order Leakage）**：在 `ORD-901A` 与 `ORD-772B` 之间来回追问时，全局单一 `order_id` 被覆盖，或将前一单的质量问题原因串写至邻居订单。
4. **批量赋值越权（Mass Assignment）**：当内部核定字段（如免运费标记 `waive_return_freight`）与用户输入槽位暴露在同一份大模型参数 Schema 中时，提示词注入可直接篡改计费结果。
5. **无回执幻觉承诺与过期记忆污染实时真相源（SoT）**：长期记忆缓存了瞬态履约状态覆盖实时 ERP 数据，或在接口 504 超时/空结果时凭空编造退款单号（`RF-...`）。

Grounding-Desk 通过**神经符号语义编译（Neuro-Symbolic Command AST）**与**四层会话状态拓扑（`L1–L4`）**，将上述安全约束转化为确定性的代码级不变量。

![系统架构总览](../diagrams/architecture.svg)

---

## 1. 理论与工程动机：从语用学到代码不变量

Grounding-Desk 不依赖提示词祈使句要求大模型“自觉遵守业务规则”，而是将经典语用学理论与多方商业权责模型直接编码为 Pydantic 契约与状态机转移守卫。

### 1.1 Searle（1975）间接言语行为与 Parlant 风格 ARQ 准则裁剪

真实客户极少直接说出后端 RPC 名称。例如“*可是已经第五个工作日了，钱还没退回来*”，字面是时间事实陈述，言外之力（Illocutionary Force）则是质疑标准时效并要求核查银行清算通道及发起催办。

在 [`contracts/pragmatics.py`](../../src/grounding_desk/contracts/pragmatics.py) 中，[`SpeechActObservation`](../../src/grounding_desk/contracts/pragmatics.py) 将每轮用户输入拆解为四个并行的语用观测维度：
- `propositional_content`（命题内容）：字面提及的实体、订单与事实；
- `presupposition_markers`（预设标记）：如 `"还"`、`"又"`、`"已经"`、`"先"`、`"上次"`、`"不是"` 等暗示前置状态或预期落空的语篇线索；
- `illocutionary_goal`（言外目标）：说话人当前要求系统执行的真实服务动作；
- `relational_stance`（关系姿态）：礼貌缓和、催促施压、电报式词汇对齐或红线愤怒。

在生成任何栈控制指令前，对话理解（DU）编译器首先填写 [`ARQCheckpoint`](../../src/grounding_desk/contracts/commands.py)（Attentive Reasoning Query，结构化前置合规检查点），并由 [`compiler/guideline_matcher.py`](../../src/grounding_desk/compiler/guideline_matcher.py) 中的 [`GuidelineMatcher`](../../src/grounding_desk/compiler/guideline_matcher.py) 对 20 条售后合规准则（`G01..G20`，涵盖 `ONE_SHOT`、`PERSISTENT`、`FEEDBACK_DEPENDENT` 三类生命周期）进行动态上下文裁剪——每轮仅激活 **10%–30%（2–6 条）** 高相关准则，在消除长提示词注意力稀释的同时，精确计算出当前轮次允许解锁的工具白名单 `allowed_gated_tools`。

### 1.2 Clark & Brennan（1991）五阶共同基础阶梯（Grounding Ladder）

“听懂诉求”不等于“客户同意方案”，“调用接口”也不等于“业务问题办结”。[`GroundingStage`](../../src/grounding_desk/contracts/pragmatics.py) 强制执行单调演进的五阶证据阶梯：

| 阶梯层级 | 契约枚举值 | 推进所需的运行时硬证据 | 严禁跨越的捷径 |
| :--- | :--- | :--- | :--- |
| **1. 已接收** | `GroundingStage.RECEIVED` | 入站消息经 `msg_id` 幂等去重并持久化至会话消息表 | 不得假定槽位已绑定或意图已确认 |
| **2. 已理解** | `GroundingStage.UNDERSTOOD` | 编译出合法 `DUCompilationResult` 并写入 `DialogueFrame` 槽位 | 未经 `ACCEPTED` 严禁执行高风险写操作 |
| **3. 已确认** | `GroundingStage.ACCEPTED` | 用户显式点选消歧项，或在报价后发送独立 `CONFIRM_ACTION` 消费 SHA-256 `PendingConfirmation` | 过期版本号上的弱附和（`"嗯"`/`"1"`）一律拒止 |
| **4. 已执行** | `GroundingStage.EXECUTED` | 获得外部系统 `ToolReceipt(provenance="TOOL_VERIFIED")` 及带 `receipt_no` 的 `BusinessEvent` | `EMPTY_RESULT` 与 `TOOL_ERROR` 强制清空 `entity_refs` |
| **5. 已办结** | `GroundingStage.RESOLVED` | 外部业务终态与客户目标完全对齐（`ServiceIssue.status == "RESOLVED"`） | 银行在途清算保持 `EXECUTED_PENDING_SETTLEMENT` |

### 1.3 Schegloff 等（1977）会话修补与共同基础失准（Repair Taxonomy）

针对多轮对话中的改口、纠偏与隐式异议，[`RepairType`](../../src/grounding_desk/contracts/pragmatics.py)（基于 Schegloff, Jefferson & Sacks 1977 及 Sarkar et al., ACL 2025）建立了五类修补分类，并绑定至确定性的栈归约动作：

| `RepairType` 枚举 | 典型生产触发话语 | 确定性代码级不变量 |
| :--- | :--- | :--- |
| `SELF_CORRECTION` | *“把取件快递改成韵达”* | 发射 `PatchOp.CORRECT`；级联清空 `frame.derived_validation`、剥离旧的 `ENGINE_ONLY` 派生计费槽位，并击穿在途 2PC `snapshot_hash`。 |
| `OTHER_INITIATED_CORRECTION` | *“不是未发货，我已经收到了要办退货”* | 切换业务流栈帧，严禁跨流程静默继承未核实的旧槽位假设。 |
| `IMPLICIT_PRAGMATIC_MISALIGNMENT` | *“可是今天已经第五个工作日了”* | 命中 `G11_REFUND_OVERDUE_SLA_ESCALATION`；禁止复读“1–3 个工作日到账”罐头话术，强制调用 `query_refund_progress` 核查银联通道并开放催办。 |
| `REMEDY_EXHAUSTED_PIVOT` | *“已经重启过了，还是不行”* | 发射 `PatchOp.MARK_FAILED_REMEDY` 记入 `ConstraintAwareSlotEntry.failed_remedies`；`ClarificationPolicy.select_valid_candidates` 自动剔除已失败方案（`G15`）。 |
| `UNFULFILLED_COMMITMENT_CHALLENGE` | *“你们昨天客服也是这么答应我的”* | 直接对齐 `P1` 置顶层中永不被摘要丢弃的 `PinnedCommitment` 与 `HandlingCommitment.is_overdue()`。 |

### 1.4 多方商业权责与三类一等业务对象

电商售后协同涉及六类参与角色 `PartyRole`（`CONSUMER`、`MERCHANT`、`COURIER`、`PLATFORM_AI`、`HUMAN_AGENT`、`SPECIALIST_ARBITER`）与七个权威源系统 `SourceSystem`（`ORDER_CORE`、`AFTER_SALES`、`PAYMENT_GATEWAY`、`LOGISTICS_HUB`、`INVENTORY_LOCK`、`COUPON_CENTER`、`CRM_HUMAN_DESK`）。[`contracts/authority.py`](../../src/grounding_desk/contracts/authority.py) 将三类一等权责对象与短暂的聊天 `session_id` 彻底解耦：

1. **[`ServiceIssue`](../../src/grounding_desk/contracts/authority.py)**（`ISS-xxxxxxxx`）：跨会话、跨渠道、跨人工/AI 交接的问题主记录（状态机：`OPEN` → `AWAITING_CUSTOMER_INFO` → `AWAITING_CONFIRMATION` → `AWAITING_HUMAN_SPECIALIST` → `EXECUTED_PENDING_SETTLEMENT` → `RESOLVED` → `CLOSED`），独立追踪当前责任方 `current_owner`、等待方 `awaiting_party` 与未决分歧 `unresolved_disagreements`。
2. **[`HandlingCommitment`](../../src/grounding_desk/contracts/authority.py)**（`CMP-xxxxxx`）：显式服务承诺账本（`COMPENSATION_COUPON`、`FEE_WAIVER`、`SLA_CALLBACK`、`PRICE_DIFF`、`PRIORITY_EXCHANGE`、`AUDIT_FEEDBACK`），记录 `exact_terms`、`amount_cny`、`deadline_ts`、`fulfilled` 与 `fulfillment_receipt_id`，严格区分“承诺 18:00 前专员回电反馈”与“已核准退还差价”。
3. **[`BusinessEvent`](../../src/grounding_desk/contracts/authority.py)**（`BEV-xxxxxxxx`）：由外部业务系统签发的权威状态变更事件，携带 `source_system`、`actor`、`authority_basis`（策略编号或专员审批码）与 `receipt_no`。没有任何对应的 `BusinessEvent` 与 `TOOL_VERIFIED` 回执，对话层绝不允许宣称外部状态已完成变更。

---

## 2. 四层会话拓扑（`L1–L4`）

```mermaid
flowchart TD
    subgraph L1["L1: 会话坐席归属状态机与三道栅栏原子 CAS"]
        OWN["SessionOwnership (AI_ACTIVE / IDLE_SUSPENDED / QUEUING_HUMAN / HUMAN_ACTIVE / WRAP_UP / CLOSED)"]
        CAS["3-Fence CAS 提交 (人工归属栅栏 + 单调轮次纪元栅栏 + 状态版本号栅栏)"]
        HND["EscalationEngine (U01..S02, 三行 WhisperCard, HumanWrapUpWriteback, DPO 样本挖掘)"]
    end

    subgraph L2["L2: 自适应 EoU 入站聚合与纪元隔离并发协调"]
        AGG["AdaptiveIngressAggregator (0ms EoU 直通, 跨模态瞬时刷新, 5s/6s 静默窗, 15s 饥饿上限)"]
        CRD["SessionTurnCoordinator (连发去重, 因果打断悬空工具修补, Shield 临界写保护)"]
    end

    subgraph L3["L3: LIFO 任务帧栈、代数槽位补丁与 SHA-256 2PC 确认门"]
        DU["DU 编译器与动态 SlotAcl 语法防火墙 (ARQCheckpoint + DialogueCommand + SlotPatch)"]
        STK["StackReducer (frame_id 物理隔离, Bubble-Up 冒泡, 三档衰减, CLEAR vs EXCLUDE)"]
        GATE["ClarificationPolicy (Q1..Q4 + __REJECT_ALL__) & TransactionalConfirmationGate (SHA-256 2PC)"]
    end

    subgraph L4["L4: 权威回执账本、优先级背包上下文与记忆/输出防火墙"]
        RCP["ReceiptLedgerManager & PayloadOffloader (>2KB artifact:// 卸载 + <200 Token 业务投影)"]
        CTX["ContextCompiler (冻结系统前缀 KV 缓存锁 + P0..P5 优先级背包分配)"]
        MEM["LongTermMemoryAdmissionGate (三滤网 + 五红线) & EpisodicMemoryGate (四道门脱敏)"]
        AUD["OutputGroundingAuditor (实体单号溯源、完成声明核验、外部图片信标与 XSS 拦截)"]
    end

    AGG --> CRD --> DU --> STK --> GATE --> RCP --> AUD
    CTX -.-> DU
    MEM -.-> CTX
    OWN <--> CAS
    STK <--> HND
```

---

### 2.1 第一层（L1）：坐席归属状态机、三道栅栏原子 CAS 与双向人机协同

核心实现位于 [`contracts/envelope.py`](../../src/grounding_desk/contracts/envelope.py)、[`storage/sqlite_cas.py`](../../src/grounding_desk/storage/sqlite_cas.py)、[`storage/redis_pg_cas.py`](../../src/grounding_desk/storage/redis_pg_cas.py) 与 [`handoff/escalation_engine.py`](../../src/grounding_desk/handoff/escalation_engine.py)。

#### 坐席归属有限状态机（`SessionOwnership`）
每个 [`SessionEnvelope`](../../src/grounding_desk/contracts/envelope.py) 维护六态坐席所有权：
- `AI_ACTIVE`：AI 运行时持有响应与状态演进权。
- `IDLE_SUSPENDED`：超时挂起态；当用户重新发消息唤醒时，`StackReducer.wake_from_idle_suspended(env)` 原子切换 `IDLE_SUSPENDED -> AI_ACTIVE`、递增 `state_version`，并强制清空 `frame_stack` 与 `dormant_frames` 中所有遗留的 `pending_confirmation` 和 `pending_question`，将 `AWAITING_CONFIRM` 栈帧重置回 `ACTIVE / COLLECTING_SLOTS`，彻底杜绝跨天旧按钮误触。
- `QUEUING_HUMAN` → `HUMAN_ACTIVE`：升级转人工后进入坐席接管态；在 `HUMAN_ACTIVE` 期间，AI 回复输出与状态提交被物理阻断（零抢答、零双发）。
- `WRAP_UP` → `AI_ACTIVE`（或 `CLOSED`）：人工专员结单提交 [`HumanWrapUpWriteback`](../../src/grounding_desk/contracts/handoff.py)，将核实单号与更新后的承诺回写至 AI 账本后无缝恢复 `AI_ACTIVE`。

```mermaid
stateDiagram-v2
    [*] --> AI_ACTIVE
    AI_ACTIVE --> IDLE_SUSPENDED: "会话闲置挂起"
    IDLE_SUSPENDED --> AI_ACTIVE: "wake_from_idle_suspended (清空全部过期 2PC 与待答问题)"
    AI_ACTIVE --> QUEUING_HUMAN: "initiate_handoff (U01/U02/S01/E01/R01/S02 + WhisperCard)"
    QUEUING_HUMAN --> HUMAN_ACTIVE: "activate_human_agent (AI 严格静默)"
    HUMAN_ACTIVE --> WRAP_UP: "apply_wrap_up_writeback (注入 TOOL_VERIFIED 专员回执)"
    WRAP_UP --> AI_ACTIVE: "恢复 AI 续接能力 + 自动挖掘 DPO 对齐样本"
    AI_ACTIVE --> CLOSED: "会话正常结束"
    WRAP_UP --> CLOSED: "工单归档关闭"
```

#### 三道栅栏原子 CAS 提交（`commit_envelope_cas`）
无论是基于本地异步文件锁的 [`SQLiteCASStore`](../../src/grounding_desk/storage/sqlite_cas.py)（`BEGIN IMMEDIATE` + `PRAGMA journal_mode = WAL`），还是面向分布式部署的 [`RedisPostgresCASStore`](../../src/grounding_desk/storage/redis_pg_cas.py)（服务端原子 Lua 脚本 `CAS_COMMIT_LUA_SCRIPT` + PostgreSQL 16 `UNIQUE(session_id, state_version)` 事件表、`memory_outbox` 事务发件箱与 `FORCE ROW LEVEL SECURITY` 多租户行级隔离），每次会话提交均按序校验三道原子栅栏：

1. **栅栏 1 — 人工坐席归属栅栏（`ERR_OWNED_BY_HUMAN`）**：当 `cur_ownership == HUMAN_ACTIVE` 且 `event_type != "HUMAN_WRAP_UP"` 时立即拒绝提交。
2. **栅栏 2 — 单调轮次纪元栅栏（`ERR_SUPERSEDED_EPOCH`）**：当后台旧协程的 `writer_epoch < active_turn_epoch` 时立即拒绝，防止被打断轮次脏写回写。
3. **栅栏 3 — 乐观状态版本栅栏（`ERR_VERSION_CONFLICT`）**：当 `cur_version != expected_version` 时拒绝并发覆盖。

此外，若热表会话因 TTL 过期被驱逐但冷事件表 `dialogue_session_events` 已存在历史记录，系统抛出 `ERR_SESSION_EXPIRED`，绝不静默重置回 `v1`。

#### 零挽留升级、三行 `WhisperCard` 与逆向人机回写
[`EscalationEngine`](../../src/grounding_desk/handoff/escalation_engine.py) 按严格优先级评估 6 类声明式升级规则：
- `S01_SENTIMENT_REDLINE`（优先级 `100`，`VIP_CRISIS_SPECIALIST_DESK`，`allow_retention_prompt=False`，`cooldown_seconds=0.0`）：命中 `12315`、`黑猫投诉`、`工商`、`曝光` 等监管/舆情红线立即直连专员。
- `U01_USER_EXPLICIT`（优先级 `95`，`GENERAL_HUMAN_DESK`，`allow_retention_prompt=False`，`cooldown_seconds=0.0`）：用户明确要求`转人工`或`真人客服`时零挽留秒转。
- `R01_HIGH_VALUE_APPROVAL`（优先级 `85`，超 `¥500` 或稀缺锁定库存需专员审批）、`E01_SOT_TOOL_FAILURE`（优先级 `80`）、`S02_STACK_OVERFLOW`（优先级 `70`）与 `U02_CLARIFY_EXCEEDED`（优先级 `60`）。

升级瞬间，`build_whisper_card` 生成 3 秒可读的 [`WhisperCard`](../../src/grounding_desk/contracts/handoff.py)，封装 `three_line_summary`（严格 `1..3` 行）、`verified_slots`、`tool_attempts_digest`、`do_not_reask_fields`（禁止重复询问字段）、未兑现 `pinned_commitments` 与 `unresolved_disagreements`。人工结单时，`apply_wrap_up_writeback` 将专员核实的新单据注入为 `crm_human_wrap_up_writeback` `ToolReceipt(provenance="TOOL_VERIFIED", ttl_seconds=86400)`，同步更新 `PinnedCommitment` 履约状态，并在存在 `human_chosen_response` 时自动采集 [`DPOFlywheelSample`](../../src/grounding_desk/contracts/handoff.py) 离线偏好对齐样本。

---

### 2.2 第二层（L2）：自适应多模态 EoU 入站聚合与纪元隔离并发协调

核心实现位于 [`concurrency/ingress_aggregator.py`](../../src/grounding_desk/concurrency/ingress_aggregator.py) 与 [`concurrency/turn_coordinator.py`](../../src/grounding_desk/concurrency/turn_coordinator.py)。

#### 自适应多模态入站聚合器（`AdaptiveIngressAggregator`）
移动端用户常把同一诉求拆成多条短消息连发（`"嗯"` → `"帮我退昨天买的那双"` → `[IMAGE]`），但对完整单句施加固定防抖延迟又会恶化首字响应。[`AdaptiveIngressAggregator`](../../src/grounding_desk/concurrency/ingress_aggregator.py) 基于 `(bucket_key, msg_id)` 幂等去重，执行六类确定性刷新策略：

| 刷新原因 `FlushReason` | 触发判定条件 | 附加等待延迟 |
| :--- | :--- | ---: |
| `SLASH_COMMAND_PRE_FLUSH` + `SLASH_COMMAND_ATOMIC` | `COMMAND` 模态或 `/cmd` 斜杠指令：先刷出缓冲区已有文本，再单独原子派发指令 | **0 ms** |
| `EOU_BUTTON` | `BUTTON` 按钮点击：先刷出未决文本（`MANUAL_FLUSH`），再单独原子派发按钮载荷 | **0 ms** |
| `CROSS_MODAL_INSTANT_FLUSH` | 收到 `IMAGE`、`FILE` 或 `QUOTE` 附件时，瞬间打包缓冲区全部前置碎片文本一并送检 | **0 ms** |
| `EOU_TERMINAL_PUNCT` / `EOU_LONG_UTTERANCE` / `EOU_COMPLETE_QUESTION` | 句末含终结标点（`。！？?!…...`）、非空白字符 `>= 40`，或非空白字符 `>= 12` 且含疑问词（`吗`/`多少`/`怎么`/`为什么`/`何时`/`多久`/`能不能` 等） | **0 ms** |
| `QUIET_WINDOW_EXPIRED` | 未闭合短碎片：启动滑动静默窗（`<= 6` 字为 `6,000 ms`；`> 6` 字为 `5,000 ms`） | `5,000–6,000 ms` |
| `MAX_WAIT_STARVATION_CAP` | 持续输入距首条碎片 `first_arrived_ts` 达到 `max_wait_ms` 硬上限，强制截断防饥饿 | 封顶 **`15,000 ms`** |

#### 单调纪元隔离、严格因果打断（Barge-In）与受保护临界写（`SessionTurnCoordinator`）
聚合批次进入 [`SessionTurnCoordinator`](../../src/grounding_desk/concurrency/turn_coordinator.py) 后，在五类执行阶段（`IDLE`、`DU_COMPILING`、`READ_ONLY_TOOL`、`CRITICAL_WRITE`、`STREAMING_RESPONSE`）下实施并发治理：

1. **连发去重与洪泛限流**：在 `spam_dedup_window_s = 1.5s` 内重复提交相同归一化文本直接返回 `CollisionDecision.REJECT`（`DUPLICATE_SPAM_BURST`）；`2.0s` 滑动窗口内超过 `8` 轮触发 `RATE_LIMIT_EXCEEDED`。
2. **严格因果历史的流式打断（`CollisionDecision.INTERRUPT`）**：当用户在 `DU_COMPILING`、`READ_ONLY_TOOL` 或 `STREAMING_RESPONSE` 阶段插话打断时：
   - **先递增 `active_epoch`，再取消旧任务**：任何残余旧协程调用 `record_stream_chunk` 或 `set_stage` 会立即抛出 `StaleEpochError`。
   - **步骤 A（封存旧轮次与修补悬空工具调用）**：取消并等待旧任务退出，运行 `sanitize_dangling_tool_calls(history)` 为所有未闭合的 assistant `tool_calls` 原地注入确定性中止回执 `{"status":"ABORTED_BY_USER_BARGE_IN","side_effect_committed":false}`，并将已推送到客户端的流式前缀封存为 `Assistant: "<seen_prefix> [interrupted_by_user]"`。
   - **步骤 B（追加新用户消息）**：**仅在步骤 A 完整闭合后**才追加本轮打断的 `User` 消息，确保消息序列严格符合因果时序且绝不破坏下游大模型 API 的 `tool_calls` 配对约束。
3. **两阶段受保护临界写（`execute_guarded_write`）**：
   - 同一 `tool_key` 并发重入直接抛出 `DuplicateInFlightWriteError`（`DUPLICATE_IN_FLIGHT_WRITE_REJECTED`）。
   - 第一阶段 `precheck_coro_fn` 运行在 `READ_ONLY_TOOL`（`critical_write_locked = False`），允许用户打断安全取消。
   - 进入第二阶段前再次核验 `bound_epoch == active_epoch`；通过后加锁 `critical_write_locked = True`（`TurnStage.CRITICAL_WRITE`）并用 `asyncio.shield(...)` 保护 `critical_commit_coro_fn` 直至回执落盘。此期间新到达的用户消息返回 `CollisionDecision.ENQUEUE`（`CRITICAL_WRITE_LOCKED_QUEUED`），待临界写释放后按序排空。

---

### 2.3 第三层（L3）：LIFO `DialogueFrameStack`、代数槽位补丁与 SHA-256 2PC 确认门

核心实现位于 [`engine/stack_reducer.py`](../../src/grounding_desk/engine/stack_reducer.py)、[`engine/clarification.py`](../../src/grounding_desk/engine/clarification.py)、[`engine/confirmation_gate.py`](../../src/grounding_desk/engine/confirmation_gate.py) 与 [`engine/flow_registry.py`](../../src/grounding_desk/engine/flow_registry.py)。

#### 唯一 `frame_id` 寻址与只读派生栈顶不变量
- `SessionEnvelope.active_frame` 与 `SessionEnvelope.active_flow_id` 是严格基于 `env.frame_stack` 逆序计算出的 `@computed_field` 只读属性，绝不作为独立可变字段持久化，从根源上消除了“栈顶指针与实际栈帧漂移”。
- 每个业务实例由唯一 `frame_id`（`frm_xxxxxx`）寻址，**绝不用 `flow_id` 寻址**。即使用户同时为 `ORD-901A` 与 `ORD-905C` 发起两笔 `return_refund` 退货，两帧的 `local_slots`、`derived_validation`、`retry_counts`、`pending_question` 与 `pending_confirmation` 也完全物理隔离。
- 栈深上限 `max_stack_depth = 5`；超出时抛出 `StackOverflowEscalation` 并自动以 `S02_STACK_OVERFLOW` 转接人工专员。

#### 压栈继承安全规则、跨栈无损冒泡（`Bubble-Up`）、草稿撤回与三档衰减
- **`push_frame` 与历史订单继承安全规则**：压入新栈帧时自动将原活动帧置为 `SUSPENDED` 并清空其 `pending_question` 与 `pending_confirmation`。当开启高风险写流程（`is_high_risk_write == True`）且本轮未显式给出 `order_id` 时，若 `historical_completed_orders` 非空，系统以 `source=SlotSource.HISTORICAL_PREFILL`、`confidence=0.75`、**`confirmed=False`** 预填最近订单号——强制触发第二象限显式二次确认，严禁静默改错单。
- **无序跨栈冒泡恢复（`focus_frame_bubble_up`）**：当用户跨轮跳回早前挂起或休眠的任务（如*“刚才那个换货我要 44 码藏青色”* → `CMD:FOCUS_FRAME(frm_6602aa)`），`focus_frame_bubble_up` 无损挂起当前栈顶帧，并将目标帧从 `frame_stack` 或 `dormant_frames` 提至栈顶恢复为 `ACTIVE`，已填槽位零丢失。
- **`ABANDON_DRAFT` 与取消真实订单的物理隔离**：`DialogueAction.ABANDON_DRAFT` 仅弹出当前对话草稿帧并标为 `FrameStatus.CANCELLED`（0 数据库副作用），与真实退单流程 `cancel_existing_order`（`cancel_order`）彻底分离。
- **三档轮次距离 × 情绪衰减策略（`pop_frame_with_decay`）**：栈顶任务办结或撤回弹出后，对栈底挂起帧按 `delta_turns = env.turn_index - candidate.last_active_turn` 与用户情绪 `is_distressed = env.last_sentiment in ("FRUSTRATED", "REDLINE_ANGRY")` 联合决策：

| 偏离轮次距离（`delta_turns`） | 平静 / 着急（`CALM` / `IMPATIENT`） | 挫败 / 红线愤怒（`FRUSTRATED` / `REDLINE_ANGRY`） |
| :--- | :--- | :--- |
| **第一档：`<= 3` 轮** | `AUTO_RESUMED`：自动无缝恢复栈底任务为 `ACTIVE` | `SOFT_PROBE`：附带温和询问卡（`1. 继续办理` / `暂不办理`），不强推 |
| **第二档：`4..8` 轮** | `RESUME_PROBE`：签发版本绑定的恢复确认 `PendingQuestion` | `DEMOTED_DORMANT`：静默降级至 `dormant_frames`（`DORMANT`），避免反复追问激化情绪 |
| **第三档：`> 8` 轮** | `DEMOTED_DORMANT`：静默移入 `dormant_frames`（仍可通过 `FOCUS_FRAME` 唤醒） | `DEMOTED_DORMANT`：静默移入 `dormant_frames` |

#### 代数槽位补丁（`SlotPatch`）与 `CLEAR` vs `EXCLUDE` 约束代数
每个槽位由 [`ConstraintAwareSlotEntry`](../../src/grounding_desk/contracts/envelope.py) 维护正向值 `value`、累积负向排除集 `excluded_values`、失败排障记录 `failed_remedies`、来源 `source` 与确认态 `confirmed`。`StackReducer.apply_patches` 严格执行：
1. **`SlotAcl` 写权限校验**：任何非 `SlotSource.TOOL_VERIFIED` 来源试图修改 `SlotAcl.ENGINE_ONLY` 槽位均被拦截（严格模式抛出 `SlotAclViolationError`，非严格模式记入 `rejected_acl`）。
2. **同轮冲突检测**：同一轮对同一 `(frame_id, slot_key)` 施加矛盾操作或不同取值直接拒绝（`ConflictingPatchError`）；唯一合法共存特例是正向选择与互不相交的负向排除同句出现（如*“别派极兔和邮政，派顺丰”* → 两条 `EXCLUDE` + 一条 `SET` 按序合成）。
3. **`CLEAR` 与 `EXCLUDE` 的代数正交性**：
   - `PatchOp.CLEAR`（如*“取件时间段不限了”*）：将正向值 `entry.value` 置为 `None`（释放正向约束），并级联清空 `frame.derived_validation` 及该流程下所有 `ENGINE_ONLY` 派生计费槽位。
   - `PatchOp.EXCLUDE`（如*“别派极兔和邮政”*）：将归一化项持久追加至 `entry.excluded_values`；若当前正向 `entry.value` 恰好命中新排除项，则自动清空 `entry.value` 并失效派生校验。
   - `PatchOp.CORRECT`：覆写 `entry.value`，同时级联清空 `derived_validation` 与旧的 `ENGINE_ONLY` 报价槽位（如 `refundable_amount_cny`、`intercept_fee_cny`、`price_diff_cny`）。

#### 四象限排除感知澄清策略（`ClarificationPolicy`）
[`ClarificationPolicy.decide`](../../src/grounding_desk/engine/clarification.py) 首先通过 `select_valid_candidates` 滤除命中 `excluded_values` 与 `failed_remedies` 的候选项，随后按“动作风险 × 候选歧义度”路由至四个象限：
- **`Q1_DIRECT_PROCEED`**：槽位已具备高置信度确认值，或低风险只读流程（`is_high_risk_write == False`）过滤排除项后仅剩唯一合法候选。
- **`Q2_BINARY_SLOT_CONFIRM`**：高风险写流程上的未确认历史预填值（`HISTORICAL_PREFILL`）、置信度 `< 0.85` 的提取值，或过滤后仅剩唯一候选的高风险写订单。
- **`Q3_DISAMBIGUATION_CARD`**：存在 `>= 2` 个合法候选；生成最多 4 个编号选项，并**强制追加负向退出项**（`option_key="NONE"`, `entity_id="__REJECT_ALL__"`, `"以上都不是 / 查询其他订单"`），绑定当前 `state_version` 与 `600.0s` 有效期。点选 `__REJECT_ALL__` 仅清空未确认预填值，绝不将哨兵字符串当作订单号落槽。
- **`Q4_OPEN_SLOT_PROMPT`**：合法候选数为 `0`，发起开放槽位追问（枚举槽位自动附带可选值提示）。

每次追问递增 `frame.retry_counts[slot_name]`；一旦达到 `slot_spec.max_retry`（默认 `2` 次），立即停止死循环追问并以 `U02_CLARIFY_EXCEEDED` 升级人工。

#### SHA-256 参数指纹锁定的两阶段事务确认门（`TransactionalConfirmationGate`）
高风险写动作执行前，[`TransactionalConfirmationGate.issue_confirmation`](../../src/grounding_desk/engine/confirmation_gate.py) 将栈帧推入 `FrameStatus.AWAITING_CONFIRM`，并签发 [`PendingConfirmation`](../../src/grounding_desk/contracts/envelope.py)：
- `snapshot_hash`：对 `{"action": action_name, "slots": frame.positive_slot_values()}` 规范化 JSON 计算 SHA-256 前 16 位十六进制指纹；
- `idempotency_key`：`"{action_name}:{session_id}:{frame_id}:v{state_version}"`；
- `bound_state_version` 与严格 **`180.0s` TTL**。

**`StackReducer.reduce_turn` 顺序不变量**：`apply_patches` 永远在 `CONFIRM_ACTION` 核验**之前**执行。因此，只要用户在点击确认的同时（或确认前最后一刻）修改了地址、承运商或任意槽位，实时计算的 `snapshot_hash` 立即与锁定的指纹失配（`HASH_MISMATCH`），`pending_confirmation` 当场销毁，栈帧退回 `ACTIVE / COLLECTING_SLOTS` 强制重算报价。通过核验的确认门单次原子消费，杜绝重放双写。

---

### 2.4 第四层（L4）：权威回执账本、`>2KB` 载荷卸载、三滤网记忆防火墙与输出审计器

核心实现位于 [`memory/receipt_ledger.py`](../../src/grounding_desk/memory/receipt_ledger.py)、[`memory/context_compiler.py`](../../src/grounding_desk/memory/context_compiler.py)、[`memory/admission_gate.py`](../../src/grounding_desk/memory/admission_gate.py) 与 [`memory/output_auditor.py`](../../src/grounding_desk/memory/output_auditor.py)。

#### 权威回执账本（`ReceiptLedgerManager`）与 `>2KB` 大载荷构件卸载（`PayloadOffloader`）
- 每次工具调用生成带来源标记 `provenance in ("TOOL_VERIFIED", "EMPTY_RESULT", "TOOL_ERROR")` 与新鲜度 `ttl_seconds = 60` 的 [`ToolReceipt`](../../src/grounding_desk/contracts/memory.py)。
- **回执授权不变量**：凡 `provenance != "TOOL_VERIFIED"` 的回执，`ReceiptLedgerManager` 强制剥离其 `entity_refs = []`，确保空结果或报错回执绝不会赋予模型引用单号的权限。
- **`>2KB` 大载荷卸载**：当 ERP/WMS 返回的 UTF-8 JSON 超过 `max_inline_bytes = 2048` 字节（或内联估算达到 `>= 200` tokens）时，`PayloadOffloader` 将完整原始对象无损转存至 `artifact://{session_id}/{call_id}.json`，仅向模型上下文注入严格 `< 200` tokens（`max_projection_tokens = 190`）的紧凑业务投影（含 `_artifact_uri`、`_offloaded_bytes`、核心标量字段及 `$.warehouse_trace[-3:]` 等可检视路径提示）。模型可通过 `CMD:INSPECT_ARTIFACT(uri, path="$.warehouse_trace[-3:]")` 按需切片读取。

#### 会话前缀冻结与 `P0..P5` 优先级背包上下文编译器（`ContextCompiler`）
[`ContextCompiler`](../../src/grounding_desk/memory/context_compiler.py) 保证两项生产级上下文不变量：
1. **100% 确定性会话前缀冻结（`P0_FROZEN_PREFIX`）**：`sanitize_static_prefix` 自动剥离系统指令与流程规格中的动态 ISO-8601 时间戳及实时时钟行（`current_time=...`），按 `session_id` 锁定 24 位 SHA-256 `frozen_system_prefix_hash`，确保多轮对话的 KV Prompt Cache 命中率 100% 稳定。
2. **`P0 -> P5` 严格优先级背包分配（默认 `max_token_budget = 4096`）**：
   - **`P0`**：冻结系统与流程规格前缀（恒置于最终渲染提示词最前端以对齐 KV 缓存前缀）。
   - **`P1`**：**全部未兑现的 `PinnedCommitment`**（置顶保护，永不被摘要压缩或截断）+ 按 LIFO 排列的活动/待确认/挂起 `DialogueFrame.compact_signature()`。
   - **`P2`**：`ToolReceipt` 紧凑投影（`TOOL_VERIFIED` 按最新优先，其次为近期 `EMPTY_RESULT`/`TOOL_ERROR` 状态提示）。
   - **`P3`**：最新原样对话窗口（非破坏性读取，底层数据库原始消息完整保留）。
   - **`P4`**：覆盖早期轮次的非破坏性摘要覆盖层 [`SummaryOverlay`](../../src/grounding_desk/contracts/memory.py)。
   - **`P5`**：通过准入网关的长期用户偏好 `UserLongTermPreference`。

#### 三滤网五红线长期记忆防火墙与四道门情景排障提取器
[`LongTermMemoryAdmissionGate`](../../src/grounding_desk/memory/admission_gate.py) 对所有候选跨会话事实执行**三滤网测试**（`>30 天`有效期 `passed_shelf_life_30d`、非实时真相源状态 `passed_not_sot_realtime`、对未来交互有明确行为增益 `passed_behavioral_gain`，外加敏感凭据检查 `passed_no_sensitive_secret`），并硬性拦截**五条 SoT 红线**：
1. **红线 1（实时余额与券配额）**：拦截账户余额、积分、额度、优惠券张数等实时资产状态。
2. **红线 2（动态履约与库存态）**：拦截`已发货`、`未发货`、`派送中`、`退款审核中`、`库存仅剩`等瞬态业务数据。
3. **红线 3（相对倒计时与短期差旅 `<30 天`）**：拦截`还剩 3 个工作日`、`明天到期`、`这周在上海出差`等短生命周期事实。
4. **红线 4（敏感凭据与 15–19 位卡号/身份证号）**：拦截验证码、OTP、CVV、密码、API Key、银行卡号及身份证号。
5. **红线 5（未经核实的单方赔付声称）**：拦截`上次客服答应赔我`、`说好免单`等未绑回执的单方口头主张写入长期记忆。

仅有稳定的长期偏好（`COMMUNICATION_STYLE`、`SIZE_PREFERENCE`、`DELIVERY_WINDOW`、`ESCALATION_HISTORY`）可写入 LSM 结构的 `preference_delta_wal` 与 `user_preferences_compacted`。此外，[`EpisodicMemoryGate`](../../src/grounding_desk/memory/admission_gate.py) 仅在全部通过**四道准入门**时才提取跨会话排障剧本 [`EpisodicPlaybook`](../../src/grounding_desk/contracts/memory.py)：（1）本轮成功送达客户；（2）非预设 SOP 且调用 `>= 2` 个不同诊断工具；（3）具备真实工具调用 → 异常发现 → 修复验证闭环且含至少一步 `TOOL_VERIFIED`；（4）将全部 `ORD-/RF-/EXC-/SF-/CPN-/UID/手机号/邮箱/证件号` 正则脱敏为标准占位符（`<ORDER_ID>`、`<REFUND_ID>`、`<WAYBILL_ID>`、`<USER_ID>`、`<PHONE>`）。

#### 生成后输出接地审计器（`OutputGroundingAuditor`）
在任何回复文本送达终端用户之前，[`OutputGroundingAuditor.audit`](../../src/grounding_desk/memory/output_auditor.py) 执行三道终审拦截：
1. **业务单号溯源核验（`HALLUCINATED_ENTITY_ID`）**：提取回复中所有规范单号（`ORD-`、`RF-`、`EXC-`、`SF-`、`CPN-`），逐一比对当前 `TOOL_VERIFIED` 回执集与 `PinnedCommitment` 关联单号。
2. **资金与状态变更完成声明核验（`UNGROUNDED_COMPLETION_ASSERTION`）**：扫描 10 类业务完成断言（`已为您退款到账`、`退款已到账`、`已完成退款`、`退款单号`、`已改址成功`、`修改地址成功`、`已为您修改地址`、`已补发`、`已为您补发`、`优惠券已发放`），强制要求存在对应领域的 `TOOL_VERIFIED` 回执或已兑现承诺。一旦发现幻觉单号或无据完成声明，立即切换至区分 `TOOL_ERROR`、`EMPTY_RESULT` 与“待确认未提交”的诚实确定性降级回复。
3. **动态污点外带与 XSS 净化**：剥离间接提示词注入诱导的外部图片自动 GET 外带信标（`![...](https://...)` 与外部 `<img src="https://...">` → `MARKDOWN_OR_HTML_IMAGE_EXFILTRATION`）、危险 HTML 标签（`<script>`/`<iframe>`/`<object>`/`<meta>`）以及内联事件处理器与 `javascript:` 链接（`INLINE_EVENT_HANDLER_OR_JS_URI_XSS`）。

---

## 3. 核心代码模块索引

| 架构分层 | 模块路径 | 核心类与强制不变量 |
| :--- | :--- | :--- |
| **语用契约与多方权责** | [`contracts/pragmatics.py`](../../src/grounding_desk/contracts/pragmatics.py)<br>[`contracts/authority.py`](../../src/grounding_desk/contracts/authority.py) | `GroundingStage`, `RepairType`, `SpeechActObservation`, `ServiceIssue`, `HandlingCommitment`, `BusinessEvent` |
| **命令 AST 与会话信封** | [`contracts/commands.py`](../../src/grounding_desk/contracts/commands.py)<br>[`contracts/envelope.py`](../../src/grounding_desk/contracts/envelope.py) | `SlotAcl`, `PatchOp`, `DialogueAction`, `ARQCheckpoint`, `SessionOwnership`, `DialogueFrame`, `PendingConfirmation` |
| **L1 原子 CAS 与人机交接** | [`storage/sqlite_cas.py`](../../src/grounding_desk/storage/sqlite_cas.py)<br>[`storage/redis_pg_cas.py`](../../src/grounding_desk/storage/redis_pg_cas.py)<br>[`handoff/escalation_engine.py`](../../src/grounding_desk/handoff/escalation_engine.py) | `SQLiteCASStore`, `CAS_COMMIT_LUA_SCRIPT`, `POSTGRES_SCHEMA_SQL` (RLS + `memory_outbox`), `EscalationEngine`, `WhisperCard` |
| **L2 入站聚合与打断协调** | [`concurrency/ingress_aggregator.py`](../../src/grounding_desk/concurrency/ingress_aggregator.py)<br>[`concurrency/turn_coordinator.py`](../../src/grounding_desk/concurrency/turn_coordinator.py) | `AdaptiveIngressAggregator` (0ms EoU + 15s 上限), `SessionTurnCoordinator` (纪元栅栏, `sanitize_dangling_tool_calls`, `asyncio.shield`) |
| **L3 帧栈归约与 2PC 门控** | [`engine/stack_reducer.py`](../../src/grounding_desk/engine/stack_reducer.py)<br>[`engine/clarification.py`](../../src/grounding_desk/engine/clarification.py)<br>[`engine/confirmation_gate.py`](../../src/grounding_desk/engine/confirmation_gate.py) | `StackReducer` (`Bubble-Up`, 三档衰减, `CLEAR` vs `EXCLUDE`), `ClarificationPolicy` (`Q1..Q4` + `__REJECT_ALL__`), `TransactionalConfirmationGate` |
| **L4 回执、上下文与审计** | [`memory/receipt_ledger.py`](../../src/grounding_desk/memory/receipt_ledger.py)<br>[`memory/context_compiler.py`](../../src/grounding_desk/memory/context_compiler.py)<br>[`memory/admission_gate.py`](../../src/grounding_desk/memory/admission_gate.py)<br>[`memory/output_auditor.py`](../../src/grounding_desk/memory/output_auditor.py) | `ReceiptLedgerManager`, `PayloadOffloader` (`>2KB`), `ContextCompiler` (`P0..P5`), `LongTermMemoryAdmissionGate`, `OutputGroundingAuditor` |
