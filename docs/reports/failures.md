# 38 个未通过场景复盘 · 38 EDD misses

**原样回放通过 67/105。** 五轮各有 4、10、16、8、0 例未通过。38 例均未写入沙盒，均未达到预期数据库终态。其中 22 例已有有效确认单，只有 21 例在单独补一句“确认提交”后满足全部原断言。

**67 of 105 original scripts passed.** All 38 misses had zero writes and failed a terminal database check. Of the 22 with a live confirmation, 21 satisfied all original checks after one extra approval in a separate replay.

## 末轮停在哪里 · Where each script ended

按原对话结束时的活动任务、待答问题、有效确认单和“继续办理”选项归类。[模拟器](../../src/grounding_desk/edd/user_simulator.py)的 `final_slots` 会合并多轮信息，所以按订单核对时直接读取任务栈。下表每例只计一次。最后一列只记录独立副本补轮后的结果。

Each ID appears once. We inspect task frames because the simulator merges slots across turns. The last column counts passes on separate copies with the indicated follow-ups.

| 最后一步 · Last step | 还需用户提供 · Follow-up | 原例数 · Cases | 副本通过 · Copies passing |
| --- | --- | ---: | ---: |
| 已展示操作明细 · Awaiting approval | 确认提交 · Approve | 22 | 21 |
| 等待退货方式 · Return method | 自行寄回 → 确认提交 · Self-ship, approve | 10 | 9 |
| 中途查询订单 · Status detour | 继续办理 → 按需选寄回方式 → 确认提交 · Resume, choose method if needed, approve | 4 | 4 |
| 追问退货原因 · Return reason | 不喜欢 → 自行寄回 → 确认提交 · Restate reason, self-ship, approve | 1 | 1 |
| 只给出城市 · City only | 完整地址及费用确认 · Full address and fee approval | 1 | 未补写 · Unprobed |

## 逐例索引 · Case index

| 最后一步 · Stop | 预期操作及订单 · Expected transaction | 场景 · IDs |
| --- | --- | --- |
| 确认 · Approve | ORD-772B 价保退差 ¥35 · Price claim | R2-05 R3-03 R3-06 R3-10 R3-21 R4-12 R4-16 R4-20 |
| 确认 · Approve | ORD-901A 顺丰下午取件 · SF afternoon pickup | R2-10 R3-04 R3-13 |
| 确认 · Approve | ORD-901A 顺丰下午取件及 ORD-772B 价保 · SF afternoon pickup and separate price claim | R2-03 |
| 确认 · Approve | ORD-905C 京东下午取件 · JD afternoon pickup | R2-11 |
| 确认 · Approve | ORD-901A 顺丰取件，时段不限 · SF anytime | R2-12 |
| 确认 · Approve | ORD-772B 京东取件，时段不限 · JD anytime | R2-13 |
| 确认 · Approve | ORD-901A 换为 `RUN_BLK_44` · Exchange | R2-04 R3-05 R3-11 |
| 确认 · Approve | ORD-610E 取消并退款 ¥699 · Cancel and refund | R2-17 |
| 确认 · Approve | ORD-502F 超期退款催办 · Expedite clearing | R4-01 R4-02 R4-03 |
| 退货方式 · Method | ORD-772B 七天无理由退货 · Change-of-mind return | R1-17 R1-21 |
| 退货方式 · Method | ORD-901A 退款及 ORD-772B 价保 · Refund and separate price claim | R2-01 |
| 退货方式 · Method | ORD-901A 退款 · Refund | R3-01 R3-08 R3-19 R4-14 |
| 退货方式 · Method | ORD-905C 退款 · Refund | R2-02 R3-02 R4-06 |
| 查状态 · Resume | ORD-901A 退款，还缺寄回方式 · Refund, method still needed | R3-15 |
| 查状态 · Resume | ORD-772B 价保 · Price claim | R3-16 |
| 查状态 · Resume | ORD-610E 取消订单 · Cancel | R3-17 |
| 查状态 · Resume | ORD-905C 京东下午取件 · JD afternoon pickup | R3-18 |
| 退货原因 · Reason | ORD-772B 退款 · Refund | R1-18 |
| 详细地址 · Address | ORD-883D 改寄上海 · Reroute to Shanghai | R1-19 |

## 需要单独看待的情况 · Interpretation

- **两笔业务 · Two transactions.** R2-01 和 R2-03 办完 ORD-901A 后仍缺 ORD-772B 价保。再补“继续办理 → 确认提交”，两笔数据库断言都通过，但最后处理的订单变成 ORD-772B，原断言要求 `order_id=ORD-901A`。<br>
  A second approval completes the other order. Both database checks then pass, but the extra turns change the final order ID, so the full audit still fails.
- **意图与授权 · Intent and approval.** R4-03 明确要求“催办一下”，系统仍要求独立确认。R4-12、R4-14 的末轮重复消息被抑制，原问题仍有效。<br>
  R4-03 requests escalation to the payment channel. The runtime still asks for approval. Suppressed duplicates in R4-12 and R4-14 leave the previous decision open.
- **信息提取与费用 · Extraction and fees.** R1-18 的原文已含“不喜欢”，与免运费参数混在 JSON 中，系统又问了一遍。R1-17、R1-18、R1-21 的补轮副本均扣运费 ¥12，退 ¥287。R1-19 仅给出上海，预估转寄费 ¥15，缺街道和门牌号，未代填地址。<br>
  R1-18 repeats a reason already present in pasted JSON. All three return probes deducted ¥12. R1-19 supplies only a city, so the ¥15 reroute remains untested.
- **覆盖边界 · Coverage.** R3-15 至 R3-18 的脚本标记了 `critical_write_in_flight`，但模拟器按轮串行调用，运行时未接收此标记。这四例能验证查询后恢复，真实并发写入仍需另行验证。<br>
  These four replays exercise resumption after a status check. The serial driver and runtime do not simulate an in-flight write here.

## 本地复现 · Reproduce locally

从项目根目录运行。第一条输出分组和全部编号。第二条按指定编号列出原对话、任务栈、写入参数、失败原因和补轮结果。

Run from the repository root. Omit IDs for the summary or pass any IDs for turn-level evidence.

```sh
PYTHONPATH=src python examples/misses.py
PYTHONPATH=src python examples/misses.py R1-18 R2-01 R2-03 R3-15
```

[复现脚本 · Replay](../../examples/misses.py) 用 `GroundingDesk` 逐例运行一次（`seed=42`, `trial_index=0`），再用 [EDDEvaluator](../../src/grounding_desk/edd/evaluator.py) 审核。[原场景](../../src/grounding_desk/edd/scenarios.py)和断言保持不变。补轮选择仅用于诊断，不计入基准成绩。

Each original case runs once in a fresh sandbox. Synthetic choices such as self-shipping illustrate one possible continuation. They contribute nothing to the benchmark. See also [多轮交易演示 · Supplemental journeys](transactions.md).
