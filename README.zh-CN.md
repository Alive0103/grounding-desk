# Grounding Desk

[![CI](https://github.com/Alive0103/grounding-desk/actions/workflows/ci.yml/badge.svg)](https://github.com/Alive0103/grounding-desk/actions/workflows/ci.yml)

[English](README.md) · [工作台与 API](docs/zh/workbench.md) · [运行机制](docs/zh/runtime.md) · [四层架构深潜](docs/zh/architecture_deep_dive.md) · [评测方法](docs/zh/evaluation.md) · [六阶段链路与容灾](docs/zh/chain_audit_and_resilience.md) · [紧凑指令协议](docs/zh/compact_dsl_spec.md) · [研究结论与路线图](RESEARCH_AND_FUTURE_DIRECTIONS.md)

**一个可以逐轮核对的电商客服沙盒。** 办退款时插一句“先帮我查另一单物流”，再回到退款。你能看到客服识别了什么、选中了哪笔订单、什么时候真正写入，以及回复中的单号来自哪张回执。

界面支持中英文，示例对话和内置规则使用中文。默认数据全是模拟订单，无需模型密钥或 GPU。

## 第一次运行

macOS 或 Linux 需要 Python 3.12 以上、uv、Node.js 22.12 以上、npm 和 curl。在项目根目录执行一条命令。

```sh
./dev.sh
```

打开[本地工作台](http://127.0.0.1:5173)。首页的物流查询是独立示例。点 **申请价保**，核对 `ORD-772B` 实付 ¥299、现价 ¥264、可退 ¥35。再点 **确认提交**，检查申请单号和工具回执。把快照滑块往回拖一格，就能对照提交前的报价。回放不会撤销写入。

如果只想用命令行，可在项目根目录直接运行以下示例。

```sh
uv run --frozen gdesk chat --dsl '申请 ORD-772B 价保' '确认提交'
uv run --frozen gdesk chat --json '把 ORD-901A 换货成 RUN_BLK_43'
uv run --frozen gdesk journeys
uv run --frozen gdesk benchmark --output colab/outputs/replay
uv run --frozen gdesk protocol-b
uv run --frozen gdesk chain-audit
uv run --frozen gdesk crash-test --trials 100
uv run --frozen gdesk compact-dsl
```

第二条会遇到库存锁定，可以从 `whisper_card` 查看专员接手时能获取哪些信息。[工作台手册](docs/zh/workbench.md)还介绍了连发、打断、人工回写和流式 API。

## 一轮对话怎么走

![编译器解析用户消息，任务栈和确认机制约束操作，工具按账号访问订单，回复核对回执后再展示](docs/diagrams/architecture.svg)

| 可以试的业务 | 关键观察点 |
| --- | --- |
| 退货退款、上门取件、换货 | 原因、快递与时段、运费扣减、库存、写入回执 |
| 修改地址、取消订单、价保退差 | 报价变化后重新核对，用户确认后才执行 |
| 物流诊断、退款进度 | 中转节点、清算状态，超期催办另行确认 |
| 打断、跨订单切换、转人工 | 活动与挂起的任务、过期按钮、人工接管时 AI 静默、核实信息回写 |

工作台默认用规则解析，两个客服各自操作独立的模拟订单。API 在副本内准备结果，核对会话版本和当前轮次后再提交。本地服务采用单进程内存存储，人工身份为模拟值。只在本机运行，请用虚构数据。

## 实测结果

![确定性规则和模拟基线在不同重复次数和五轮场景下的通过率](docs/reports/benchmark.svg)

原始 105 个场景各重复八次（[Protocol A 严格固定脚本](docs/zh/evaluation.md)），规则版每次通过 **67/105**（`pass¹ = pass⁴ = pass⁸ = 63.8%`）。模拟基线的 `pass¹` 为 **51.8%**，`pass⁸` 为 **7.6%**；虽然基线表面数据库终态一致率更高（`79.6%` vs `63.8%`），但穿透「澄清 → 选单 → 授权 → 重算 → 回执 → 转人工」的[全链路六阶段审计](docs/reports/chain_attribution.md)揭示：基线在 840 次运行中产生了 **237 次越权/串单/旧价误写（`28.2%`）** 与 **50 次非幂等重复写入（`6.0%`）**，而 `GroundingDesk` 保持 **0 误写、0 重复写入**（未通过的 38 例包含 `32` 例保护性拒绝/待确认停顿与 `6` 例漏办，详见[逐例复盘索引](docs/reports/failures.md)）。

| 评测套件与工程韧性维度 | `GroundingDesk` | `NaiveReAct` 模拟基线 | 报告与制品索引 |
| --- | ---: | ---: | --- |
| **105 对抗评测 · Protocol A**（固定轮次回放，`pass⁸`） | **67/105 (`63.8%`)** · `0` 误写 | `pass⁸ = 7.6%` · `237/840` 误写 | [`benchmark.json`](src/grounding_desk/reports/benchmark.json) · [`chain_attribution.md`](docs/reports/chain_attribution.md) |
| **105 对抗评测 · Protocol B**（仅观察公开输出的对等授权交互） | **102/105 (`97.1%`)** 全通过 · **103/105 (`98.1%`)** 终态 · `0` 越权写入 | `54/105` 全通过 · `51` 越权写入 | [`crash_and_protocol_b.md`](docs/reports/crash_and_protocol_b.md) · [`protocol_comparison.json`](src/grounding_desk/reports/protocol_comparison.json) |
| **16 段多轮完整交易旅程**（全六阶段闭环校验） | **16/16 (`100.0%`)** | **0/16 (`0.0%`)**（表面终态 `6/16`） | [`transactions.md`](docs/reports/transactions.md) · [`examples/transactions.py`](examples/transactions.py) |
| **四切点持久化 WAL 崩溃恢复**（`CUT_1..CUT_4` + `os._exit(9)` 强杀） | **100/100 (`100.0%`)** · `0` 双写 · `0` 孤立回执（均值 `2.07 ms`） | — | [`crash_reconciler.py`](src/grounding_desk/storage/crash_reconciler.py) · [`crash_recovery.json`](src/grounding_desk/reports/crash_recovery.json) |
| **紧凑指令协议 Compact-DSL**（`1,320` 条训练+留出无损双射） | **1,320/1,320 (`100.0%`)** AST 无损 · **`170.9 → 24.4` tok（精简 `7.00×` / 完整 `34.8`）** | — | [`compact_dsl_spec.md`](docs/zh/compact_dsl_spec.md) · [`compact_dsl.md`](docs/reports/compact_dsl.md) |

另有 [16 段完整交易对话](docs/reports/transactions.md)覆盖二次确认提交、报价变化重算、弱应答与显式授权分离、撤回和人工交接，结果单列。Colab T4 Qwen 微调与对比实验请看[训练与模型业务评测](docs/reports/qwen.md)和[复现说明](colab/README.md)。工作台不会自动切换到微调模型。

### 第二轮模型结果

[在同一张 T4 上对比三个模型](docs/reports/round2.md)，v2 在 105 个原始场景中从 **23 例提升到 45 例**，16 段独立交易从 **7 段提升到 15 段**。原始场景中三方均无写入，v2 仍有 6 例订单选择错误，原始留出集的完整指令匹配也从 105/120 回落到 102/120。默认保留规则编译器。可在 **模型训练 → 原始场景 → 退步** 查看两例退步的逐轮记录。

![三个模型的指令匹配与业务结果](docs/reports/paired.svg)

## 从源码继续

- [会话主流程](src/grounding_desk/runtime.py)、[业务动作](src/grounding_desk/actions.py)、[紧凑指令编解码器](src/grounding_desk/compiler/compact_dsl.py)与[四切点 WAL 崩溃对账器](src/grounding_desk/storage/crash_reconciler.py)
- [FastAPI 服务](src/grounding_desk/api.py)（支持历史快照分叉与实时故障注入）与 [Vue 3 双语工作台](web/src/App.vue)（含[链路与容灾视图](web/src/ResiliencePanel.vue)）
- [原始场景](src/grounding_desk/edd/scenarios.py)、[判分器](src/grounding_desk/edd/evaluator.py)、[Protocol B 对等授权评测器](src/grounding_desk/edd/consent_protocol.py)、[六阶段链路审计器](src/grounding_desk/edd/chain_audit.py)和[实测报告](docs/reports)
- 专题深潜文档：[四层神经符号架构](docs/zh/architecture_deep_dive.md) · [六阶段全链路审计与崩溃恢复](docs/zh/chain_audit_and_resilience.md) · [Compact-DSL 语法规范](docs/zh/compact_dsl_spec.md) · [实证发现与下一阶段研究路线图](RESEARCH_AND_FUTURE_DIRECTIONS.md)
- 可编辑架构图：[系统主架构图](docs/diagrams/architecture.svg)（[draw.io](docs/diagrams/architecture.drawio) · [Excalidraw](docs/diagrams/architecture.excalidraw)）与[六阶段链路及 WAL 状态机图](docs/diagrams/six_stage_chain_and_wal.svg)（[draw.io](docs/diagrams/six_stage_chain_and_wal.drawio) · [Excalidraw](docs/diagrams/six_stage_chain_and_wal.excalidraw)）
- 项目采用 [Apache 2.0](LICENSE) 许可，基础模型权重单独获取。
