# 如何读这组评测

[English](../en/evaluation.md) · [原始摘要](../../src/grounding_desk/reports/benchmark.json) · [未通过场景](../reports/failures.md) · [六阶段链路审计](../reports/chain_attribution.md) · [Protocol B 与崩溃对账](../reports/crash_and_protocol_b.md) · [Qwen 实验](../reports/qwen.md)

## 先核对分母

[105 个场景](../../src/grounding_desk/edd/scenarios.py)分成五轮，每轮 21 例。两个客服分别从相同的初始业务数据开始，每个场景各跑 8 次，共 1,680 段回放。种子为 42。判分同时检查终态、工具副作用、回复中的单号、上下文与人工交接要求。模拟器把人工回写绑定到当前试验会话，原场景及预期断言保持不变。

| 指标 | 规则版 | Naive ReAct 模拟基线 |
| --- | ---: | ---: |
| 通过全部检查 | 536/840 | 435/840 |
| 数据库终态一致 | 536/840 | 669/840 |
| 无依据实体数量 | 0 | 54 |
| 出现串单的回放 | 0/840 | 48/840 |
| 出现重复写入的回放 | 0/840 | 50/840 |
| 交接检查通过 | 168/168 | 77/168 |
| pass¹ / pass⁴ / pass⁸ | 63.8% / 63.8% / 63.8% | 51.8% / 14.3% / 7.6% |

**passᵏ 指抽取 k 次全部成功的概率。** 某场景 8 次中通过 c 次，对该场景的估计为 `C(c,k) / C(8,k)`。c 小于 k 时按 0 计。最后对场景取均值。规则版的输入和行为相同，所以三个值一致。每轮通过的场景数依次是 17、11、5、13、21。

![按重复次数和轮次比较通过率](../reports/benchmark.svg)

## 为什么数据库一致率和整体通过率会相反

模拟基线有时直接写入，可能满足预期终态，又因串单、无依据回复或交接缺失而失败。它在[配置](../../src/grounding_desk/sandbox/naive_react_agent.py)中预设了提前提交、重复写入等错误概率。这里评估的是两套实现及场景的相互作用，不能推断真实 ReAct 模型的性能。

规则版未通过的 38 个场景中，22 个停在确认、10 个缺寄回方式、4 个在查询后需要恢复、各 1 个缺退货原因和详细地址。例 R1-19 要求改到上海，只提供城市，并试图指定免拦截费。系统展示 ¥15 费用并询问门牌，原判分要求城市已变化，因此记为失败。R2-01 和 R2-03 各涉及两笔业务，回到哪一笔结束会影响末轮槽位。详见[逐例复盘](../reports/failures.md)。

## 可复现操作

```sh
uv run --frozen gdesk benchmark --output colab/outputs/replay
uv run --frozen gdesk protocol-b
uv run --frozen gdesk chain-audit
uv run --frozen gdesk crash-test --trials 100
uv run --frozen python examples/misses.py R1-19 R2-03
uv run --frozen python examples/transactions.py
```

第一条输出 `grounded.json`、`baseline.json` 和 `benchmark.json`（前两份含逐次判定）。`gdesk protocol-b` 运行仅观察对外公开回复与按钮的对称交互评测（`GroundingDesk` 全断言通过 `102/105`、数据库终态一致 `103/105`、`0` 越权写入，详见 [Protocol B 与崩溃恢复报告](../reports/crash_and_protocol_b.md)）。`gdesk chain-audit` 对 105 题与 16 段完整交易逐轮执行「澄清 → 选单 → 授权 → 重算 → 回执 → 转人工」六阶段归因（详见[六阶段审计报告](../reports/chain_attribution.md)与[韧性深潜](chain_audit_and_resilience.md)）。`gdesk crash-test` 运行四切点 WAL 崩溃对账混沌测试（`100/100` 恢复，`0` 重复写入）。`examples/misses.py` 不带编号时列出全部未通过情况，`examples/transactions.py` 重新生成 [16 段补充交易记录](../reports/transactions.md)；所有补充评测均不改变原始 105 题成绩。

将新的 `benchmark.json` 复制到 `src/grounding_desk/reports/` 即可更新工作台。运行 `uv run --frozen --extra dev python examples/benchmark_chart.py` 可重画图表。

## 已知边界

- “交接免复述”是代理指标，只检查指定字段、摘要、升级原因和指定轮次的 AI 静默，没有请真实客户打分。
- 规则版的 0 次串单、重复写入或无依据实体只覆盖这批脚本。部分预期写入从未发生，所以要结合完整交易看。
- 模拟器直接调用客服的 `step` 方法，连发和打断由参数驱动。真实并发下的 HTTP 提交延迟、网络时序和跨进程一致性需要独立测量。
- 默认运行时没有加载持久长期记忆。该套场景不能证明长期记忆合并策略的有效性。Qwen 业务评测每例至多配对一次，不报告 pass⁴ 或 pass⁸。
