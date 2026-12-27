# 工作台使用手册

[English](../en/workbench.md) · [多轮交易记录](../reports/transactions.md)

工作台用两份独立的模拟订单对比 Grounding Desk 与 Naive ReAct。所有操作都在本地沙盒内完成。默认用中文规则解析消息，无需模型密钥。

## 启动

准备 uv、Python 3.12 或更高版本、Node.js 22.12 或更高版本及 npm。在 macOS 或 Linux 上，可在仓库根目录用 `./dev.sh` 一起启动两个服务。若要分别观察日志，按下面步骤打开两个终端。

**终端一** 启动 API。

```sh
uv run --frozen gdesk serve
```

**终端二** 安装前端依赖并启动工作台。

```sh
cd web
npm ci
npm run dev -- --host 127.0.0.1
```

打开 [工作台](http://127.0.0.1:5173)。前端将 `/api` 转发至 `127.0.0.1:8765`。启动示例是独立的物流查询，第一条用户消息自动进入空白会话。点 **新会话** 可重置模拟订单。右上角 **EN** 切换界面语言，示例输入和回复保留中文。

## 试一次价保

1. 在 **对话实验室 → 场景库 → 价保退差** 载入草稿 `申请 ORD-772B 价保`，点 **发送**。普通模式下 Enter 发送，Shift + Enter 换行。场景库只填入草稿，旁边的快捷短语会直接发送。
2. 查看 Grounding Desk 给出的实付 ¥299、现价 ¥264 和差价 ¥35。点 **确认提交** 后再查看 `PP-` 开头的申请单号。若想放弃，点 **暂不提交**，再发送 `算了不改了`。
3. 展开回复下方的工具名，核对回执和业务事实。**状态检查器** 依次展示会话归属、任务栈、指令与槽位、本轮回执。点 **JSON** 查看原始快照。拖动 **快照回放** 对比确认前后，点 **回到最新** 继续。回放只读，不能撤销写入。

也可在仓库根目录用命令行复现价保。每次调用会创建独立沙盒。

```sh
uv run --frozen gdesk chat '请查订单 ORD-772B 的价保' '确认提交'
```

## 其他操作

| 目标 | 操作与观察点 |
| --- | --- |
| 打断改址 | 新建会话，选 **场景库 → 中途打断**，发送改址请求。在确认前点 **打断查物流 → 发送**。核对 `BARGE_IN` 标记和 ORD-883D 的物流信息。 |
| 模拟连发 | 点 **连发模拟**，分两行输入 `帮我查物流` 和 `ORD-883D`，点 **发送**。多条消息合成一轮，执行轨迹记录分批原因和累计耗时。 |
| 人工回写 | 新建会话，选 **场景库 → 锁定库存 → 发送**，点 **查看交接卡**。在 **人工接管** 填入备注 `专员核实换货单`，在单号栏单独填入模拟值 `EXC-2026122791`。点 **回写并恢复 AI → 向 AI 核对专员单号**，检查回复是否引用该值。输入单号是模拟人工核实，不会创建换货订单。 |
| 历史快照分叉 | 拖动 **快照回放** 滑块回到任意历史轮次 $k$（例如刚给出报价尚未提交前），点击 **从该快照分叉试探**。服务端会深度克隆第 $k$ 轮的会话栈、独立模拟订单库与回执作用域，生成新会话供反事实分支探索，原会话时间线保持零污染。 |
| 实时故障注入 | 在对话工具栏点击 **故障注入**，为指定工具配置 `EMPTY_RESULT`（空返回）、`HTTP_504`（网关超时）或 `HTTP_200_BIZ_ERR`（HTTP 200 假成功业务报错）。观察 `GroundingDesk` 诚实降级或连续故障升级 `E01_SOT_TOOL_FAILURE`，而模拟基线易凭空编造退款单号。 |
| 评测、链路容灾与训练 | 在顶部导航切换 **基准评测**（`pass¹/pass⁴/pass⁸`）、**链路与容灾**（六阶段全链路归因、Protocol A/B 对照、四切点 WAL 崩溃对账与 `7.00×` Compact-DSL 压缩）以及 **模型训练**（设备、损失曲线与 16 段逐轮追踪）。 |

**模型训练**默认打开 v2。选择“原始场景”查看 105 例，按改对、退步或跨单风险筛选。在“交易回放”中选 TX01，展开未通过原因，再对照末轮两张回执。另有整组留出集、短句和失效旧例对照。[查看第二轮报告](../reports/round2.md)。

## HTTP 和事件流

运行 [API 文档](http://127.0.0.1:8765/docs) 中的请求，或在终端用 curl 和 Python 3 创建会话、流式查询并查看历史。

```sh
api=http://127.0.0.1:8765/api
sid=$(curl -fsS -X POST "$api/sessions" | python3 -c 'import json,sys; print(json.load(sys.stdin)["session_id"])')
curl -NsS "$api/sessions/$sid/turn?stream=true" -H 'Content-Type: application/json' \
  -d '{"text":"查询 ORD-502F 的退款进度"}'
curl -fsS "$api/sessions/$sid/history"
```

- `POST /api/sessions` 返回 `session_id`、`state`、`orders`。使用完整 ID。每条 `text` 去除首尾空白后为 1–2000 个字符，`packets` 最多放 16 条先到的消息。设置 `barge_in: true` 模拟打断。
- 省略 `?stream=true` 可得到整轮 JSON。流式模式推送阶段和最终结果。示例阶段为 `event: stage`，下一行为 `data: {"label":"DU_COMPILE","ms":0.42}`。毫秒数从服务端处理本轮消息时开始累计，实际值随运行变化。
- `event: result` 的数据含 `text`、`grounded`、`baseline`、`state`、`timeline`。回复见 `grounded.reply_text`，回执见 `grounded.tool_receipts`。点击按钮时，把最新 `grounded.buttons` 中所选按钮的 `payload` 原样作为下一轮 `text`，并传 `"modality":"BUTTON"`。
- `POST /api/sessions/{sid}/wrap-up` 仅用于人工处理中的会话。示例请求体为 `{"summary":"专员核实换货单","verified_entities":["EXC-2026122791"]}`。该操作立即获取不可打断临界锁（`critical_immediate=True`），最多接受 12 个单号，返回 `summary`、`state` 和 `timeline`。
- `POST /api/sessions/{sid}/fork` 接受 `{"turn_index": k}`（从 `0` 开始的快照序号），返回从第 $k$ 轮快照深度克隆的新 `session_id`（含独立订单副本、重绑定回执与绑定新 `sid` 的按钮令牌；跨分叉混用旧按钮令牌将触发 HTTP 409 拒止）。
- `POST /api/sessions/{sid}/faults` 接受 `{"rules": {"query_refund_clearing_progress": "EMPTY_RESULT"}}`（可选 `NONE`、`EMPTY_RESULT`、`HTTP_504`、`HTTP_200_BIZ_ERR`），用于动态注入工具故障。
- 未知会话返回 HTTP 404。过期按钮、跨会话按钮重放或版本/轮次冲突返回 HTTP 409，流已建立时检查 `event: error` 的 `detail`。先查询历史再决定下一步。
- `GET /api/benchmark`、`GET /api/training`、`GET /api/chain-attribution`、`GET /api/crash-recovery`、`GET /api/protocol-comparison` 与 `GET /api/compact-dsl` 读取包内报告。若已执行 `cd web && npm run build`，`gdesk serve` 会直接在 `http://127.0.0.1:8765` 托管前端静态工作台。

服务使用单进程内存会话。刷新页面会打开新示例，重启 API 会清空会话。工作台模拟分包和打断，事件流只传阶段与结果，无法据此测量真实网络打断延迟。
