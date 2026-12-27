# Grounding Desk

[English](README.md) · [工作台与 API](docs/zh/workbench.md) · [运行机制](docs/zh/runtime.md) · [评测方法](docs/zh/evaluation.md) · [研究计划](RESEARCH_AND_FUTURE_DIRECTIONS.md)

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
uv run --frozen gdesk chat '申请 ORD-772B 价保' '确认提交'
uv run --frozen gdesk chat --json '把 ORD-901A 换货成 RUN_BLK_43'
uv run --frozen gdesk benchmark --output colab/outputs/replay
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

原始 105 个场景各重复八次，规则版每次通过 **67/105**。模拟基线的 pass¹ 为 **51.8%**，pass⁸ 为 **7.6%**，但数据库终态一致率更高，达到 79.6%，规则版为 63.8%。规则版未通过的 38 个场景均在预期写入前结束。[复盘索引](docs/reports/failures.md)逐项列出需要确认、补充信息或恢复办理的情况。

另有 [16 段完整对话](docs/reports/transactions.md)覆盖实际提交、报价变化、撤回和交接，结果单列。Qwen 实验请看[训练与模型业务评测](docs/reports/qwen.md)和[复现说明](colab/README.md)。工作台不会自动切换到微调模型。

## 从源码继续

- [会话主流程](src/grounding_desk/runtime.py)与[业务动作](src/grounding_desk/actions.py)
- [FastAPI 服务](src/grounding_desk/api.py)与 [Vue 3 工作台](web/src/App.vue)
- [原始场景](src/grounding_desk/edd/scenarios.py)、[判分器](src/grounding_desk/edd/evaluator.py)和[实测报告](docs/reports)
- 可编辑架构图提供 [draw.io](docs/diagrams/architecture.drawio) 和 [Excalidraw](docs/diagrams/architecture.excalidraw) 两种格式
- 项目采用 [Apache 2.0](LICENSE) 许可，基础模型权重单独获取。
