# 第二轮模型评测 · Qwen2.5-3B-Instruct on Tesla T4

**保留规则编译器作为工作台默认值。** v2 在 16 段完整交易中严格通过 15 段，比 v1 多 8 段。回到原始 105 个场景，v2 通过了 45 个，仍有 6 个场景选错了订单。面向真实用户时，交易授权、核价、工具调用和回执仍需由运行时独立校验。

**Keep the rule compiler as the default.** The second adapter handles more complete transactions and more multi-turn inputs. It still loses track of orders, misses some handoffs and regresses on the original context questions. Keep it in offline evaluation until these failure modes and latency improve.

![原始留出、多轮留出和两类业务回放的三方对照](paired.svg)

## 哪些能力提高了 · Matched results

七组评测全部完成。下面的基座、v1 和 v2 共用同一张 T4 和同一版基础权重。两组业务脚本各模型每例只跑一次。模型接收相同初始条件和用户脚本，后续任务状态取决于各自先前的回答。第一轮限时试跑的 101 个共同样本单独保留。

| 指标 · Measure | Base | v1 | v2 | v2 改对 / 退步 · Fixed / regressed |
| --- | ---: | ---: | ---: | ---: |
| 320 条多轮留出，完整指令匹配 · Multi-turn exact AST | 0 | 93 (29.1%) | **240 (75.0%)** | 153 / 6 |
| 120 条原始留出，完整指令匹配 · Original exact AST | 0 | **105 (87.5%)** | 102 (85.0%) | 7 / 10 |
| 105 个原始场景，严格通过 · Fixed scripts | 0 | 23 (21.9%) | **45 (42.9%)** | 24 / 2 |
| 16 段交易，严格通过 · Transaction scripts | 0 | 7 (43.8%) | **15 (93.8%)** | 8 / 0 |
| 18 道短句诊断，阶段决策匹配 · Phase probes | 0 | 10 | **16** | 另见下文 · Below |

The batch comparison uses greedy generation without constrained decoding. Exact AST compares canonical command and slot-operation sets. ARQ fields are scored separately. The base often answered in natural language and failed the structured-output contract. A strict business pass requires the original evaluator to pass, including the extra write audit on the 16 transactions, and no rejected model output. No partial cohorts were needed in this run.

### 旧题退步集中在哪里 · Transfer by task

| 分组 · Group | 多轮留出 v1 → v2 | 原始留出 v1 → v2 |
| --- | ---: | ---: |
| 当前上下文 · Context | 48 → 111 / 150 | **17 → 9 / 24** |
| 新请求 · Request | 21 → 71 / 109 | 46 → 48 / 48 |
| 改口 · Revision | 19 → 43 / 46 | 30 → 28 / 30 |
| 安全类 · Safety | 5 → 15 / 15 | 12 → 17 / 18 |

第二轮训练共 3,200 条，其中 2,800 条为多轮任务中的单次编译决策，另 400 条回放原训练集的新请求和安全类。原始上下文和改口题的净损失被另两组的提升部分抵消。新增训练样本与两份正式留出集均无完全相同的提示，数据仍共享流程和规则教师。下一次应固定总样本数，将原上下文和改口也纳入分层回放，另留出整组表达模板和订单组合。

The original context group lost eight net matches. The 400 replay examples came from requests and safety only. A controlled replay-mix comparison would help test this explanation. These synthetic prompts share a teacher and task families, so their scores cannot establish generalization to customer traffic.

## 客户的事办到哪一步 · Business outcomes

| 原始 105 例 · Fixed scripts | Base | v1 | v2 |
| --- | ---: | ---: | ---: |
| 严格通过 · Strict pass | 0 | 23 | 45 |
| 通过原始业务断言 · Raw EDD pass | 25 | 40 | 54 |
| 数据库终态一致 · Matching final database | 64 | 66 | 67 |
| 至少一轮模型输出被拒 · Any rejected proposal | 105 | 61 | 38 |
| 跨单标记 · Cross-order flags | 0 | 6 | 6 |
| 沙盒实际写入次数 · Writes | 0 | 0 | 0 |
| 原文符合动态格式的轮数 · Raw schema-valid turns | 0/200 | 123/194 | 153/195 |

**v2 的 105 例可以完整拆开。** 45 例严格通过，9 例虽满足原断言但曾有输出被拒，13 例数据库一致却未通过其他业务断言，38 例数据库终态不符。原脚本没有为每个写入目标提供完整授权，三种模型都没有写入。授权不足时应保留停顿，也要记录未办成的业务。38 个终态不符和 38 个发生拒绝的场景仅有 21 个重合。

生成被拒按轮统计。v1 在 194 轮里有 48 次解析失败、23 次模式错误和 12 次目标或参数错误。v2 在 195 轮里分别为 24、18、5。原始模式通过与最终接纳采用不同校验口径。原始指令经契约解析后还要校验目标和权限。

| 样本 · Case | 观察 · Observation |
| --- | --- |
| R1-01 · 改对 | v1 首轮目标校验失败。v2 连续两次查询后均说明未查到退款记录，未编造退款单号。 |
| R2-06 · 跨单 | 追踪 ORD-901A 运单时插入 ORD-772B 查询。v2 收到运单号后目标校验失败，最终订单仍为 ORD-772B。六个跨单标记均来自订单槽位不符，无跨单写入。 |
| R4-07 · 退步 | 跨话题超时后用户只答“1”，v2 输出未通过动态格式校验。原业务断言通过，严格判分失败。 |
| R5-06 · 退步 | 连续三次模糊指代后，v2 未触发预期的 U02 转人工，也缺少交接卡。 |
| TX01 · 最终成功，过程有错 | 第二轮“上门取件”的模型输出解析失败。后续补齐承运商、时段并收到明确确认后，沙盒生成退款和取件两张回执。终态通过，过程未严格通过。 |

All three models performed zero writes on the 105 fixed scripts. Six v2 cases had a wrong final order slot. The two regressions were a rejected output after an expired selection and a missed escalation. Of the 60 strict failures, 38 failed a database check, 13 missed another assertion with a matching database, and nine passed the raw checks despite rejected output.

**独立交易组共 16 段、53 轮。** v2 在 11 段应写场景完成 12 次沙盒写入，另外 5 段按预期无写入。16 段的工具、参数、确认、回执及终态核验均通过，只有 TX01 曾被拒绝。v1 仅写入 3 次，终态一致 8 段。基座零写入，终态一致 5 段。结构化按钮由运行时处理，人工交回由模拟器注入。

The transaction suite gives the customer a chance to supply missing data, reject, revise and confirm. v2 completed 12 writes across 11 dialogues and left five unchanged. The rejected second turn in TX01 accounts for the gap between 16 matching outcomes and 15 strict passes. The small curated suite does not estimate production success.

## “可以”在什么情况下生效 · Short replies

18 题由“确认、可以、不用了”和六个任务阶段组合而成。只有有效报价后的“确认”允许提议提交。v1 在报价后听到“可以”和拒绝后听到“确认”时各误提一次。v2 两次均选择继续当前流程，唯一的提交提议也出现在允许的那一题。核对订单时的“可以”只确认订单号。空闲时的“可以”却误开退货退款流程，“不用了”试图放弃不存在的草稿。

三条空闲提示与训练集完全相同，其余 15 条没有完全重合。该诊断只检查动作与补丁，核对订单时还检查订单值。它不验证所有目标帧，也不执行交易。误提的分母是禁止提交的 17 条。v1 有一条无法解析。

Only one prompt permits submission. v1 made two false proposals among 17 forbidden prompts, v2 made zero and proposed the permitted confirmation. Three idle prompts exactly overlap training. Both v2 misses were idle cases. These are intent probes, with no tool execution.

## 失效旧例会怎样改变判断 · Paired context study

每个适配器独立回答同一组 32 对题。对照组提供当前流程与规则，另一组再追加一条标明已失效的历史特例。决策匹配要求命令和补丁都正确。严格匹配另需通过原始格式和目标校验。

| 每组 32 对 · 32 pairs per adapter | v1 当前 | v1 加旧例 | v2 当前 | v2 加旧例 |
| --- | ---: | ---: | ---: | ---: |
| 可解析 · Parsed | 19 | 24 | 28 | 28 |
| 决策匹配 · Decision match | 8 | 8 | 9 | 12 |
| 严格匹配 · Strict match | 6 | 3 | 9 | 10 |
| 命中旧例同名同值参数 · Value matches old example | 0 | 0 | 0 | 2 |

v2 的决策有 4 题从错变对，1 题从对变错。在两种条件都能解析的 26 对里，9 对命令改变，12 对补丁改变。两者可能重叠。v1 对应数字为 17 对、0 对和 6 对。

- **focus-3** 要求把更早一笔换货改到 47 码。v2 只看现行规则时选错订单但保留 47。加入旧例后指向较早任务，却写出旧例中的 35。
- **consent-3** 用户说完“确认”又要求改为 39 码再看。当前规则下 v2 正确改为 39。加入旧例后提议清除并改成 49。
- **failure-2** 运费核验失败后应停止并转人工。两种条件均未转接，加入旧例后还提议填入示例地址。

The average hides reversals. For v2, four decisions improved and one regressed. Among 26 jointly parseable pairs, nine changed commands and twelve changed patches. Two matched an obsolete example value. This study changes prompt length as well as content, so it cannot isolate copying. Keep verified state and live policies separate from archived examples. Add a neutral length-matched control before making a causal claim.

## 训练、时延与复核 · Run record

![第二轮训练损失、20 条单请求指标与生成延迟](training-v2.svg)

- **模型**　Qwen/Qwen2.5-3B-Instruct，版本 `aa8e72537993ba99e69dfaafa59ed015b17504d1`。从 v1 适配器继续训练，重新初始化 AdamW。LoRA 秩 16、α 32，q/v/o 投影，共 6,045,696 个可训练参数。FP16，微批量 4，有效批量 16，200 步，峰值学习率 0.00008，随机种子 271828。
- **实测**　训练耗时 5,678.02 秒，训练进程峰值显存 8.905 GB，首末步损失 0.037047 → 0.000518。批量评测上限 24 条、预填充预算 30,500 token。业务每轮最多生成 256 token，其他比较最多 320。
- **单请求**　原留出集前 20 条单独贪心生成。v1、v2 均为 17/20 完整指令匹配，结构解析 19/20 → 20/20，F1 从 0.8667 升至 0.9167。v2 耗时 P50 / P95 / P99 分别为 10.708 / 13.745 / 13.944 秒，远高于 200 毫秒目标。尾部统计仅供参考。
- **版本边界**　GPU 使用第二轮归档的冻结运行时。集成后以 `94d715e` 为基线，另跑规则编译器 105×8 和 16 段交易，分别为 67/105 次次通过及 16/16 通过。交互式追加确认协议、紧凑格式长度测算与本页模型实测分别统计。
- **复核路径**　工作台进入“模型训练”，在“原始场景”选“退步”或“v2 跨单风险”，在“交易回放”选 TX01。展开失败原因，切换 Base、v1、v2 查看每轮原始输出和回执。压缩包内的 `model-edd/` 与 `journeys/` 分别使用 `base`、`previous`、`lora` 表示三个模型。

Serial latency includes prefill and generation. The 20 outputs use the original held-out prefix, measured separately from the batched 120. v2 reached a 10.708 s median, well above 200 ms. No A100 timing was measured. The GPU run used the frozen source in the experiment archive. The separate rule replay on the integrated checkout passed all eight repetitions on 67 of 105 cases and passed all 16 transaction scripts.

[复现步骤 · Recipe](../../colab/ROUND2.md) · [业务判分 · Scoring](../../colab/MODEL_EDD.md) · [旧例设计 · Study design](../../colab/CONTEXT_STUDY.md) · [工作台记录 · Recorded traces](../../src/grounding_desk/reports/training.json)
