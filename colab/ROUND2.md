# 继续训练与同卡比较 · Continued training and matched evaluation

这轮实验把三项问题分开。第一项对比同一条短句在六种状态下的含义。第二项观察失效旧例是否改变当前任务决策。第三项对比命令质量和真实沙盒终态。研究资料只用于提出问题，训练内容为人工设计模板生成的合成对话。训练时未使用评测场景脚本和终态答案。

Use the same base revision as the first run. The second adapter starts from the first adapter's weights with a fresh optimizer. Train on new multi-turn snapshots and a replay subset of the original data. Keep the original held-out split fixed for serial latency measurements. Run the full split comparisons in batches on a single GPU.

## 从项目根目录运行 · Run from the project root

准备一个包含第一轮 `adapter/`、`metrics.json`、`loss.jsonl`、`model-edd/summary.json`、`base.jsonl`、`lora.jsonl` 的目录，并把变量 `first` 指向该目录。每一步在前一进程退出后再运行。下面是小显存设备的示例。本次 T4 的评测批量上限为 24，预填充预算为 30,500 token。复核原始数字时使用归档中的冻结代码和数据。使用其他运行时重新生成时请单独记录版本。

```sh
python -m pip install -r colab/requirements.txt rich jsonschema aiosqlite matplotlib
export PYTHONPATH=src:examples USE_TF=0
first=colab/outputs/run-01
second=colab/outputs/run-02
data=v2-data  # supplied in the experiment archive
revision=aa8e72537993ba99e69dfaafa59ed015b17504d1
# Only in a fresh project checkout without the archived data, run both lines below.
# data=colab/outputs/v2-data
# python colab/v2_data.py --out "$data" --count 3200
python -u colab/train.py --train-data "$data" --init-adapter "$first/adapter" \
  --revision "$revision" --out "$second" --batch 4 --steps 200 --lr 0.00008 \
  --seed 271828 --checkpointing --save-every 50 --eval-count 20
python -u colab/model_edd.py "$second" --previous "$first" --seconds 5400 --batch 24 --prefill-tokens 30500
python -u colab/model_edd.py "$second" --previous "$first" --journeys --seconds 1500 --batch 24 --prefill-tokens 30500
python -u colab/context_study.py "$first" --seconds 900 --out "$second/context-v1" --batch 24 --prefill-tokens 30500
python -u colab/context_study.py "$second" --seconds 900 --out "$second/context-v2" --batch 24 --prefill-tokens 30500
python -u colab/compare.py "$first" "$second" "$data" --batch 24 --prefill-tokens 30500
mkdir -p docs/reports src/grounding_desk/reports
python colab/report.py "$second"
python colab/paired_chart.py "$second"
python colab/snapshot.py "$first" "$second"
```

参数 `--seed 271828` 控制继续训练，第二轮训练与多轮留出数据的种子同样为 271828，见 `v2-data/manifest.json`。归档 `metrics.json` 的 `data.seed` 沿用原始留出文件的种子 314159。回放和批量比较使用 42。执行 `snapshot.py` 会替换本地工作台报告，请在复现实验副本中运行。

The archived training data and continuation use seed 271828. The original held-out manifest supplies `data.seed` (314159) in the combined metrics file. The batched comparison uses seed 42. Use a separate checkout when regenerating the workbench snapshot.

## 结果对照 · Interpretation

| 目录 | 评测内容 · Measurement |
| --- | --- |
| `comparison/short-answers` | 18 条阶段对照。按动作类别和是否带多余补丁评分，核对订单时检查确认的订单值。记录错误提议提交的次数。These are command proposals. The runtime checks consent independently. |
| `comparison/original` | 第一轮 120 条完整留出集。Generations are batched and may differ from the first 20 serial decodes. |
| `comparison/multi-turn` | 第二轮独立的 320 条留出题。按组统计解析、AST、ARQ，以及改对与退步的配对条数。These are synthetic compiler decisions, not multi-turn business success rates. |
| `context-v1` 和 `context-v2` | 两个适配器分别对 32 组任务进行当前 SOP 与加入旧例的配对比较。Read the [study design](CONTEXT_STUDY.md) before interpreting differences. |
| `journeys` | 独立的 16 段交易回放，含确认轮次、写入参数与回执一致性，分开报告。Independent end-to-end transaction cases. |
| `model-edd` | 基座和两代适配器分别回放 105 个场景，按共同完成的场景比较。See [business scoring](MODEL_EDD.md). |

短句对照含部分训练中出现过的高频表达，只测状态敏感性。历史材料对照也改变了提示长度，不能据此归因于单一变量。各次生成均不启用约束解码。先查看逐项原文、未完成数和拒绝原因，再决定是否启用新模型。

For the short responses, familiar words are intentional. The study varies context, not vocabulary. Historical examples also increase prompt length. These probes use free generation. Check raw predictions, unfinished cases and rejection reasons before considering deployment.
