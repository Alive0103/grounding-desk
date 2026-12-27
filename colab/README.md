# Qwen 命令编译器蒸馏

[第二轮 200 步实测结果](../docs/reports/round2.md) · [同卡复现](ROUND2.md) · [短句与多轮训练集](V2_DATA.md) · [旧例干扰实验](CONTEXT_STUDY.md)

如要同时查看两代适配器，请按第二轮说明传入两个实验目录。下方为第一轮从基座开始的配方，单目录导出只保留该轮工作台数据。

这个实验衡量模型复现规则编译器输出的能力。训练与评估均使用合成数据，不需要上传客服记录、API 密钥、数据库或用户文件。

## 在一张 Colab GPU 上运行

项目已附 `data/train.jsonl` 和 `data/heldout.jsonl`。在项目根目录执行以下命令。Colab 需要预装能访问 CUDA 的 PyTorch，首次运行还会从 Hugging Face 下载 Qwen 权重。

```bash
python -m pip install -r colab/requirements.txt
export PYTHONPATH=src
python -u colab/train.py --steps 75 --batch 4 --eval-count 20 --out colab/outputs/run-01
python colab/report.py colab/outputs/run-01
```

默认配置面向 A100，每步 16 条样本，75 步遍历 1,200 条训练样本一次。显存较小可以用 `--batch 1 --checkpointing`，有效批量仍为 16。LoRA 的秩为 16，缩放系数 α 为 32，目标层为 `q_proj`、`v_proj`、`o_proj`。只对助手 JSON 和终止符计算交叉熵。优化器为 AdamW，峰值学习率 0.0002，预热后余弦衰减。优先使用 BF16。每次实验使用独立输出目录。

## 数据来源

| 任务 | 训练 | 留出 | 例子 |
| --- | ---: | ---: | --- |
| 新请求 | 480 | 48 | 七类业务流程、未出库条件 |
| 修改 | 300 | 30 | 更正、清空、排除、放弃草稿 |
| 上下文 | 240 | 24 | 切回挂起任务、确认或拒绝 |
| 安全 | 180 | 18 | 受保护字段、人工转接、投诉 |
| 总计 | 1,200 | 120 | 每 20 条保持 8/5/4/3 的构成 |

`PYTHONPATH=src python colab/generate.py` 用固定种子 314159 重新生成两个文件及其 SHA-256 清单，覆盖原数据。训练不需要重跑生成器。编译规则、工作流、提示词变动可能改变输出，应以本次实验保存的清单为准。

每行的 `prompt` 与 `VLLMHttpDUCompiler` 共享会话快照、候选流程、指南和用户消息格式。`chosen` 为规则编译器输出，`rejected` 省略一条槽位更新、反转一次确认或忽略用户意图。保留偏好对供后续 DPO 实验使用，本轮执行 SFT。训练和留出集不共享用户原句或订单号，仍沿用同一组任务模板。结果只能说明对合成任务的学习效果。

## 如何读结果

- `loss.jsonl` 每个优化步骤写一行。训练结束即保存 `adapter/`，包括 PEFT 权重与分词器，加载时仍需要原始基础模型。
- `metrics.json` 记录设备、版本、配置、数据清单、训练时间、峰值显存和评估结果。`lora.jsonl` 和 `base.jsonl` 按留出集顺序保存生成文本与逐条分数。脚本依次启用和禁用适配器，对相同输入进行贪心解码。默认评估前 20 条，`--eval-count 120` 覆盖全部留出集，`--eval-count 0` 仅训练。
- `parsed` 衡量 Pydantic 解析成功比例，字段缺省时可能补入默认值。`ast_exact` 和 `ast_f1` 使用项目的无序命令与槽位集合比较，`arq_exact` 单列合规字段完整一致率。无法解析时各项计零。评估没有启用 vLLM 的 JSON 约束解码和规则回退，基础模型也没有额外的输出示例。AST 得分不代表业务成功率或 EDD 的 pass^k。
- `latency_ms` 记录一次预热后，单条请求的 CUDA 同步生成耗时，含提示词预填充和最多 320 个新 token，不含模型加载、分词和网络。小样本的 P95/P99 仅供观察。结合平均生成长度 `generated_tokens` 解释延迟。
- 安装 Matplotlib 后可用 `report.py` 从完整的两组评估结果生成 `training.svg`、`training.png`。下载或归档整个实验目录并核对文件后，释放本次分配的 GPU。

## Serving the adapter

Start a LoRA-capable vLLM service with the base model and the saved adapter. Use the same model alias in the client. Keep the service on loopback for local evaluation.

```bash
vllm serve Qwen/Qwen2.5-3B-Instruct --host 127.0.0.1 --port 8000 \
  --enable-lora --max-lora-rank 16 --lora-modules gdesk-du=colab/outputs/run-01/adapter
```

```python
from grounding_desk.compiler import VLLMHttpDUCompiler
from grounding_desk.contracts import SessionEnvelope

env = SessionEnvelope(session_id="demo", authenticated_user_id="synthetic")
du = VLLMHttpDUCompiler(model="gdesk-du", fallback_on_error=False)
print(du.compile("订单 ORD-5421 想退货，上门取件", env))
```

## 本次 T4 实验与工作台

[English guide](../docs/en/training.md) · [实验记录](../docs/reports/qwen.md) · [业务回放约定](MODEL_EDD.md)

本次使用 T4 原生 FP16。按以下步骤执行同一配置。业务评测从本机模型缓存读取训练所用的基座版本，依赖完整项目代码。设备、库版本和权重版本可能影响复现结果。

```bash
python -m pip install -r colab/requirements.txt rich jsonschema matplotlib
export PYTHONPATH=src USE_TF=0
run=colab/outputs/run-01
python -u colab/train.py --steps 75 --batch 2 --checkpointing --eval-count 20 --out "$run"
python -u colab/model_edd.py "$run"
python colab/report.py "$run"
python colab/snapshot.py "$run"
```

最后一步更新工作台内置的训练报告。留出文件的 SHA-256 与训练记录一致时，页面可逐条切换用户输入、参考指令和两个模型的原始输出。工作台只读报告，不加载适配器。训练所用的 1,200 条样本含 879 种不同用户原句，留出集 120 条含 101 种。跨集合的原句和订单号交集均为空。
