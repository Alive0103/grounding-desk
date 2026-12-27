# Qwen 命令编译实验 · Qwen command compilation

[第二轮同卡三方对比 · Matched three-model evaluation](round2.md)

[训练配置](../../colab/README.md) · [English reproduction guide](../en/training.md) · [工作台数据](../../src/grounding_desk/reports/training.json) · [业务评测口径](../../colab/MODEL_EDD.md)

## 第一次训练 · Initial run

在一张 Tesla T4 上用 FP16 微调 `Qwen/Qwen2.5-3B-Instruct`。基座版本为 `aa8e72537993ba99e69dfaafa59ed015b17504d1`。使用 PyTorch 2.14.1+cu130、Transformers 4.57.6、PEFT 0.18.1、Accelerate 1.12.0。LoRA 训练 6,045,696 个参数，秩为 16，目标投影为 q、v、o。微批量 2，累积至 16，75 次优化共 1,200 条，耗时 1,889.48 秒，PyTorch 记录的峰值显存 7.538 GB。首末步损失分别为 1.6058 和 0.0029。训练损失只反映对合成正例的拟合。

![第一轮损失、结构化输出与延迟](training.svg)

Each side generated a response to the same first 20 of 120 held-out prompts. The run used greedy decoding, no schema enforcement at generation time, no fallback and a limit of 320 new tokens. The held-out examples use fresh utterances and order identifiers but share task templates with training.

| 指标 · Metric | Base | LoRA v1 |
| --- | ---: | ---: |
| 解析成功 · Parsed | 0/20 | 19/20 |
| 指令及槽位完全一致 · Exact AST | 0/20 | 17/20 |
| 指令与槽位 F1 · AST F1 | 0.0000 | 0.8667 |
| 合规字段一致 · Exact ARQ | 0/20 | 19/20 |
| 平均新 token 数 · Mean output length | 98.05 | 164.95 |
| P50 / P95 / P99 · seconds | 3.885 / 10.849 / 11.576 | 11.890 / 13.909 / 15.274 |

**基座的零分需要结合输出格式理解。** 基座在这组提示词下常直接回复客户，20 条均未通过项目的结构化解析。这项比较测量自由生成对指定指令协议的遵循程度。未给基座补充示例，也没有用约束解码。单条延迟计入预填充与生成，未计入网络、加载、分词。两边输出长度不同，20 条数据不足以稳定估计尾部延迟。当前实现未达到 200 毫秒的整条指令生成目标。

The zero base score reflects failure to emit the expected machine-readable contract under this prompt. The base model often replied in natural language. Output lengths differ. Latency includes prefill and generation and excludes loading, tokenization and networking. Twenty samples give a weak tail estimate. Neither run met a 200 ms end-to-end generation target.

### 微调后仍错在哪里 · Error analysis

| 留出序号 | 观察结果 · Observation |
| ---: | --- |
| 1 | 用户要回到前面的退货，模型选择继续当前任务。It continued the active flow instead of focusing the suspended return. |
| 4 | 换货的颜色和尺码值正确，但模型给出 `CORRECT`，参考为首次设置 `SET`。The values matched but the operation differed. |
| 17 | 用户没有指定寄回方式，模型补入 `self_ship`，并输出了不能解析的结构。It inferred an unstated shipping method and emitted malformed JSON. |

这三条原始输出可在工作台“模型训练”页按序号查看。业务回放严格拒绝非法输出。没有写入的场景也可能通过部分终态检查，所以必须同时看模型输出有效性和业务断言。

The workbench exposes each raw response by row number. Rejected generations can leave the database unchanged and still satisfy some assertions. Read the strict business score alongside raw terminal-state consistency.

### 限时业务回放 · Time-limited pilot

在同一张 T4 上关闭或启用适配器。总时限 960 秒，v1 完成 105 个场景，基座完成 101 个，基座缺 R4-19、R4-21、R5-10 和 R5-12。下面仅报告双方均完成的 101 个场景。每个场景只有一次回放，不能据此估计多次全部成功的概率。

| 共同完成的场景 · Paired cases | Base | LoRA v1 |
| --- | ---: | ---: |
| 严格通过 · No invalid generations and EDD passed | 0/101 | 23/101 |
| 原始业务断言通过 · Raw EDD | 23/101 | 39/101 |
| 数据库终态一致 · Matching DB | 60/101 | 62/101 |
| 至少一次拒绝 · Any rejection | 101/101 | 59/101 |
| 原文满足动态模式 · Raw schema compliance | 0/196 轮 | 120/190 轮 |

v1 共有 45 轮无法解析、25 轮未通过动态结构校验、12 轮的操作目标或参数无效。合成指令测试只检查协议和参考答案，业务回放还需要跨轮追踪订单与办理条件。尤其在不要求写入的场景，数据库未变不代表问题已经解决。这里保存的是第一轮当时的运行时和提示策略。后续同卡比较使用更新后的统一运行时重新回放三种模型。

This pilot stopped at the specified time limit. The four missing base cases are omitted for both models. The base failed to produce a usable command on every paired turn, yet leaving the database untouched met some terminal assertions. Full traces and rejection reasons are included in the experiment archive. Use the matched three-model rerun for version comparisons.
