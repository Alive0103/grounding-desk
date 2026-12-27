# 从请求到回执

[English](../en/runtime.md) · [运行工作台](workbench.md) · [评测口径](evaluation.md)

以“申请 ORD-772B 价保”为例。第一轮读取订单，计算 ¥299 − ¥264 = ¥35，返回报价和两个按钮。此时用户可以反悔，也可以先查别的订单。第二轮接受有效确认后才会产生价保事件。如果店铺把现价改成 ¥279，系统会改报 ¥20，等待下一次确认。可在[交易记录 TX13](../reports/transactions.md)查看完整过程。

![从用户输入到回执核对的执行路径](../diagrams/architecture.svg)

## 一轮处理的边界

1. [入口](../../src/grounding_desk/api.py)把一批消息分组。手动发送会结束整组，交互时间轴显示各阶段在本轮内的累计时间。CLI 和评测也可以直接调用 [GroundingDesk.step](../../src/grounding_desk/runtime.py)。
2. [编译器](../../src/grounding_desk/compiler/du_compiler.py)提取命令与槽位补丁。用户可以提供订单、原因和期望规格，平台核准的金额、库存或费用字段由业务逻辑填写。按钮只接受本轮发给当前会话的载荷。
3. [任务栈](../../src/grounding_desk/engine/stack_reducer.py)负责切换业务、挂起草稿、恢复历史上下文、处理排除项及失效的派生值。仅凭历史推断的订单需要再核对。切换订单时不自动沿用原订单的退货原因。
4. [业务动作](../../src/grounding_desk/actions.py)在当前用户范围内查订单、核库存、核费用和生成报价。需要写入时，[确认机制](../../src/grounding_desk/engine/confirmation_gate.py)记录操作、槽位指纹、版本、幂等键和 180 秒有效期。运行时还会核对最新报价参数、费用和订单状态。确认消息同时带有修改时，必须重新核对。
5. [输出核对](../../src/grounding_desk/memory/output_auditor.py)检查受支持的单号模式和办理完成表述，依据本轮回执及已记录承诺给出结果。规则只能检查已覆盖的格式。检查发生在业务调用后，不能撤销已经成功的工具操作。

## 并发与人工接手

API 对每个会话分别保存两套沙盒。处理一轮时先复制客服状态及业务库，再交给[轮次协调器](../../src/grounding_desk/concurrency/turn_coordinator.py)管理准备与提交。新消息可以取代尚未提交的工作，进入写入阶段后由协调器保护。提交时 [SQLite](../../src/grounding_desk/storage/sqlite_cas.py)检查旧版本、轮次和归属，成功后发布新副本与历史快照。直接调用 CLI 或模拟器不会经过这条 HTTP 提交路径。

转人工后，系统把当前订单、已知事实、工具尝试和待解决问题写入[交接卡](../../src/grounding_desk/handoff/escalation_engine.py)，AI 暂停回复。卡片中的 `verified_slots` 可能同时包含用户提供的值和已核实的工具字段，判断来源需要查看槽位和回执。人工回写时，备注和核实单号分开保存。后续引用专员单号使用 `verified_entities` 形成的回执。

## 适用范围

- 工作台为本机单进程示例，没有真实账号认证、员工权限、会话过期清理和跨重启恢复。副本随历史增长，未做吞吐压测。
- 本地沙盒可以丢弃未提交的副本。外部系统的成功写入仍须单独对账。例如退款成功而预约取件失败时，应记录部分成功，避免重复退款。
- 存储适配器、长记忆、语音入口等模块可独立使用。默认服务没有接入线上 Redis、Postgres、CRM、实时语音或真实支付。
- 如用 `gdesk chat --compiler vllm`，需提供 `GDESK_MODEL`，可设置 `GDESK_VLLM_URL`。Gemini 路径还需 `GEMINI_API_KEY`，失败时可能切回规则。检查 `--json` 输出的 `compiler_backend`。调用外部编译器会发送用户话语和当前上下文，只输入合成数据。
