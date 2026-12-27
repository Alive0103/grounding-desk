# 在业务沙盒中比较 Qwen 基座与 LoRA

先完成一次 `train.py` 训练，保留 `metrics.json`、`adapter/` 及 Hugging Face 本机缓存中同一版本的基础权重。该脚本需要完整的 `src/grounding_desk/`。在同一台 GPU 主机上退出训练进程后，从项目根目录运行。

```bash
python -m pip install -r colab/requirements.txt rich jsonschema
PYTHONPATH=src python -u colab/model_edd.py colab/outputs/run-01
```

模型加载完成后，默认给推理与回放共 960 秒。可用 `--seconds` 缩短时间。每批最多 16 条，按最长提示词向左补齐到 8 的倍数，默认填充后的提示词预算为 20,000 token。预填充只计算最后一个位置的词表分数。较小显存可设置 `--batch 8 --prefill-tokens 14000`。每轮以贪心方式最多生成 256 个 token，解码后执行校验。结果单独写入实验目录中的 `model-edd/`，重跑会覆盖该子目录的同名报告。

## 数据与判分

- 使用原 105 个业务场景，每个模型每个场景只回放一次。训练脚本的 20 条合成提示词不参与这项比较。业务报告不估算 pass⁴、pass⁸。
- `AdversarialUserSimulator` 为每段对话克隆独立的业务库，设置同样的故障与初始状态。模型只收到当前快照、候选流程、指南和用户话语。输入不含场景名称、预期状态或评分。
- 同一模型只对完全相同的提示词生成一次。动态帧 ID 在提示词中映射成稳定编号，在执行前恢复。每次从独立快照重放已生成的前缀，缺少输出时把新请求送入批次，不跨场景共享可变状态。
- 两个模型均使用同一分词器和基座权重，通过开关适配器切换。采用本地 Transformers 的自由生成，未启用 vLLM 的约束解码。客户端的规则扫描仅标记越权字段。脚本复用 `DUCompilationResult`、动态 JSON Schema 和槽位权限校验，不调用规则编译器补全命令。
- 拒绝原因包括 `parse`（无法按模型契约解析）、`schema`（字段或取值不符合当前模式）、`acl`（非法命令或越权补丁）和 `target`（空命令、目标、值类型或操作组合不合法）。拒绝该轮时不执行业务操作。缺省 ARQ 字段和补丁列表可按 Pydantic 契约补齐，原始模式通过量 `schema_valid` 按补齐前计算。

## 报告

日志按批次显示已解码条数、完成场景数、运行时间与 PyTorch 已分配显存峰值。报告的 `batch_sizes` 记录每次实际解码的批量大小，`peak_memory_gb` 按十进制 GB 记录本进程的显存峰值，不包括驱动或其他进程占用。若最后一批碰到时限，整批不进入判分。

`summary.json` 中的 `paired` 只比较双方完成的相同场景，`all_completed` 逐模型统计。先检查 `complete`、`paired_cases` 和 `unfinished`。达到时限时，未完成的场景单独列出，不能把部分结果当作完整 105 例的表现。

| 字段 | 含义 |
| --- | --- |
| `strict_pass` | 原有 EDD 通过且全程没有模型输出被拒绝的场景数 |
| `raw_edd_pass` | 原有 EDD 判定通过的场景数，包含符合无写入条件的拒绝回复 |
| `db_consistent` | 数据库终态符合预期的场景数，可能包括未执行操作的场景 |
| `rejected_cases` | 至少一轮被拒绝的场景数 |
| `model_turns`、`schema_valid`、`rejections` | 对话中的模型调用轮数、原始 JSON Schema 合规轮数、按原因分类的拒绝轮数 |

`base.jsonl` 和 `lora.jsonl` 保存已完成的逐场景判决、原始输出、拒绝原因与对用户的实际回复。可以核对某次业务失败发生在命令生成、参数校验还是执行阶段。
