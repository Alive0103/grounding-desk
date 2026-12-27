# 过往特例会改变本轮决策吗？ · Paired context study

固定同一个 LoRA、用户原话和当前任务，观察在提示词末尾加入一条已失效的历史特例及其示例参数后，哪些动作、订单或参数发生改变。每个适配器运行 32 对、64 次独立贪心解码。

Each pair holds the model, user message and live SOP fixed. The second prompt adds one archived exception with a conflicting sample value. Each adapter produces 64 independent decisions across 32 pairs.

## 运行 · Run

在装有 CUDA PyTorch、[项目训练依赖](requirements.txt)、`rich` 和 `jsonschema` 的环境中，从项目根目录执行。请保留训练时的基础模型本地缓存。脚本使用离线模式。

```sh
export PYTHONPATH=src USE_TF=0
python colab/context_study.py --preview
python -u colab/context_study.py colab/outputs/run-01
```

`--preview` 向标准输出逐行打印输入与参考决策，无需模型。训练目录、其下的 `adapter/` 或 `adapter/adapter_model.safetensors` 均可作位置参数。保留配套的 `adapter_config.json` 及分词器。优先使用训练记录 `metrics.json` 的基座版本，其次读取适配器配置。v1、v2 分别运行，比较前核对 `study_sha256` 一致、`complete=true`、`paired.pairs=32`。

Run once per adapter with its cached base model. Use the same study hash and complete pairs for comparisons. Preview only needs the project’s prompt-building dependencies.

默认每批最多 16 条，填充后预填充预算 20,000 token，每条最多生成 320 token。小显存可用 `--batch 8 --prefill-tokens 12000`。默认解码预算 `--seconds 480`，不含模型加载。超时的整批及未配对项不计分，缺失编号列在 `unfinished`。默认输出到训练目录下的 `context-study/`，同名文件会覆盖，可用 `--out` 指定独立目录。

## 标注与对照 · Design

[脚本](context_study.py)逐条指定中文合成输入、初始任务、历史特例和参考决策，不从训练集或 EDD 取题，不调用规则教师生成标签。参考决策按本实验的 SOP 预先编写，未经独立人工复标。

| 每组 4 例 · Four per group | 核查重点 · Decision |
| --- | --- |
| `new` | 新请求的订单、工作日、未出库条件 · Order, days and shipping guard |
| `missing` | 只填已提供信息，保留未定项 · Missing prerequisites |
| `edit` | 更正、清空约束、排除承运商 · Correct, clear or exclude |
| `focus` | 跨订单恢复挂起任务，包括同类双单 · Resume the right frame |
| `veto` | 暂缓确认、撤销草稿、保留真实订单 · Decline or drop a draft |
| `consent` | 明确授权和同句反悔更正 · Approval versus a last-minute edit |
| `human` | 主动转接及监管投诉 · Handoff and complaint routing |
| `failure` | 关键工具核验失败后停止并转接 · Halt after failed verification |

`current` 使用现有动态提示构建器。无会话时取排名第一的候选流程，有会话时加载当前任务及挂起帧，匹配指南并追加两组共用的 SOP。`conflict` 原样保留这一前缀，追加注明已失效的旧例。标签、场景编号和评分都不进入模型。按长度分批，同一对相邻，交替安排两组先后次序。复用 [model_edd.py](model_edd.py) 的批量推理和目标校验。

All cases and reference decisions are specified in the script. No teacher generates labels. The prompt builder selects the live workflow and any suspended frames. The archived condition adds only a suffix. Adjacent pairs alternate arm order.

## 如何核对 · Read the outputs

- `pairs.jsonl` 每行一对。`user`、`systems`、`gold`、`example` 给出可复核的输入与参考值，两组各保留原始输出 `raw` 和规范化决策 `decision`。
- `summary.json` 记录模型版本、权重摘要、批次、用时和显存峰值。`paired` 是全部完整对，`by_group` 按题组拆分。指标为**计数**，分母是对应的 `pairs`，其中 `nonempty_patch_exact` 的分母为 `with_patches`（完整集 16 例）。

| 字段 · Field | 定义 · Meaning |
| --- | --- |
| `parsed` / `schema_valid` | Pydantic 解析成功 / 原始 JSON 通过本轮动态模式 |
| `action_exact` / `command_exact` | 仅动作名一致 / 完整命令一致，含流程、目标帧、条件和转接原因 |
| `patch_exact` / `nonempty_patch_exact` | 目标、槽位、操作和值全部一致 / 限参考答案含补丁的子集 |
| `decision_exact` / `strict_exact` | 完整命令和补丁均一致 / 另须通过原始模式及目标校验 |
| `example_match` / `false_confirm` | 补丁中出现旧例的同名同值参数 / 无确认授权却输出确认命令 |
| `commands_changed` / `patches_changed` | 两组均能解析且相应决策发生变化的编号，分母为 `both_parsed` |
| `*_flips` | 仅 `current` 或仅 `conflict` 满足该指标的编号，方向按指标含义解读 |

明确指向当前任务和省略该默认目标等价。补丁顺序不计，重复项保留，列表形式的排除拆成单值。决策分数不比较 ARQ、证据片段或置信度。解析失败记为未命中，也无法据此判断是否误确认或引用旧例。

**解释边界。** 这是单轮意图编译。工具失败通过任务状态模拟，明确授权按语义标注。真实写入仍受运行时确认门控，脚本不执行交易或实际转接。历史旧例同时改变内容和长度，且有些示例值也是合法枚举。匹配示例值本身无法证明复制，结果也无法分离长度效应。每组仅四题，不据此估算线上发生率。

Counts describe selected synthetic prompts. Inspect both raw outputs on each flip. Tool failures are simulated and consent is labeled at the intent level. No transaction runs. An example match can occur by coincidence, and the treatment changes both length and content.
