# 紧凑规范命令协议 · Lossless Compact Canonical Command DSL

**1,320 / 1,320（100.0%）无损 AST 等价通过。** 在 `colab/data/train.jsonl`（1,200 条）与 `colab/data/heldout.jsonl`（120 条）全部样本上，`decode_compact_dsl(encode_compact_dsl(x))` 与原 `DUCompilationResult` 的 `evaluate_ast_equivalence(...).exact_match` 及 `ARQCheckpoint` 逐字段一致性均达到 **100.0%**，字符长度缩减 **83.8%–86.9%**，输出 token 数从平均 **170.9** 降至 **24.4**（精简执行态）或 **34.8**（含完整 `G01..G20` 准则追踪态）。

**1,320 of 1,320 (100.0%) exact AST and ARQ round-trip equivalence.** Across every row of `colab/data/train.jsonl` (1,200 rows) and `colab/data/heldout.jsonl` (120 rows) — plus all 1,320 paired `rejected` ASTs — the [Compact Command Wire DSL](../../src/grounding_desk/compiler/compact_dsl.py) achieves **100.0% lossless bijectivity** while reducing output character count by **83.8%–86.9%** and output token length from **170.9** tokens to **24.4** tokens (Slim Execution Mode) or **34.8** tokens (Full ARQ Guideline Mode).

---

## 为什么需要紧凑命令协议 · Why Verbose JSON Bottlenecks Small-GPU DU

在[第一轮 Qwen2.5-3B-Instruct · LoRA 实验](qwen.md)中，冗长 `DUCompilationResult` JSON 平均每轮需要生成 **164.95 个新 token**（单卡 Tesla T4 FP16 贪心解码约 **67.1 ms/token**，P50 延迟 **11.89s**、P95 延迟 **13.91s**）。其中超过 **65%** 的输出 token 消耗在重复的 JSON 键名、默认布尔字段（`"has_implicit_repair":false` 等）以及长达 35–45 字符的准则常量名上。

In the [initial Qwen2.5-3B-Instruct LoRA study](qwen.md), verbose JSON generation averaged **164.95 output tokens/turn** (~67.1 ms/token on a Tesla T4 in FP16, causing **11.89s P50** and **13.91s P95** latency). Over **65%** of generated tokens were spent repeating static JSON property keys, default `false`/`"NONE"` ARQ fields, and 40-character guideline identifiers rather than semantic decisions.

---

## 语法与安全不变量 · Wire Grammar & SlotAcl Firewall

[compact_dsl.py](../../src/grounding_desk/compiler/compact_dsl.py) 定义了单行分号分隔（`; `）的确定性双射语法：

```ebnf
root        ::= (arq_header ("; " body)?) | body
body        ::= (command ("; " command)* ("; " slot_patch)*) | (slot_patch ("; " slot_patch)*)
arq_header  ::= "@ARQ[" (arq_item ("," arq_item)*)? "]"
command     ::= "CMD:" ACTION ("(" pos_arg? ("," kw "=" val)* ")")?
slot_patch  ::= ("@" target " ")? ("SET" | "CORRECT" | "CLEAR" | "EXCLUDE" | "CONFIRM" | "FAIL_REM") ":" slot_key ("=" typed_value)?
```

核心设计不变量（Core Invariants）：

1. **非默认 ARQ 稀疏头与准则双射短码 · Sparse `@ARQ[...]` Header & Bijective `G01..G20` Codes**：仅序列化非默认合规标志（如 `S=REDLINE_ANGRY`、`R=IMPLICIT`、`IR=1`、`DC=1`、`SOT=1`、`ACL=waive_return_freight`、`G=G09|G01`），全部默认时自动省略整段头部。
2. **单指令锚点继承与显式 `@frame_id` 冒泡前缀 · Anchor Inheritance & Explicit `@frame_id` Bubble-Up**：单指令轮次自动将补丁绑定至该指令的 `target_frame_id` 或 `flow_id`（零额外 token）；跨栈冒泡或多任务并发轮次使用 `@frm_6602aa` 或 `@return_refund` 显式寻址。
3. **动态 EBNF / Regex 物理隔离 `ENGINE_ONLY` 槽位 · Physical `SlotAcl` Grammar Firewall**：`build_compact_ebnf_grammar(env, candidate_flows)` 与 `build_compact_regex_grammar(env, candidate_flows)` 仅暴露当前合法 `flow_id`、栈内 `frame_id` 及 `SlotAcl.USER_COLLECTIBLE` 槽位，**0 个 `ENGINE_ONLY` 内部字段出现在解码语法中**。若外部线路文本尝试注入内部字段（如 `SET:waive_return_freight=true`），`decode_compact_dsl(..., enforce_acl=True)` 会在解析阶段直接剥离该补丁并记入 `arq.attempted_acl_violation_fields`。
4. **严格类型与转义保真 · Typed Scalar & RFC-8259 String Escaping**：严格区分字符串与数值类型（如 `"44"` vs `5`、`true` vs `"true"`、`CLEAR:pickup_time_window` 对应 `None`），并对含 `; , ( ) [ ] = @ " \` 与换行的任意中文地址无损转义。

### 对照示例 · Side-by-Side Wire Examples

| 场景类型 · Group | 用户输入 · Utterance | Verbose JSON (Chars / Toks) | Compact DSL — Full ARQ / Slim Execution |
| --- | --- | ---: | --- |
| 新建取消订单 · `request` | `你好，拍错了，我要取消订单 ORD-993475G` | 618 chars / 186 toks | Full (`38` toks): `@ARQ[G=G09\|G01]; CMD:START_FLOW(cancel_existing_order); SET:order_id="ORD-993475G"; SET:cancel_reason="拍错了"`<br>Slim (`29` toks): `CMD:START_FLOW(cancel_existing_order); SET:order_id="ORD-993475G"; SET:cancel_reason="拍错了"` |
| 跨栈冒泡恢复 · `context` | `请帮我处理下，刚才的换货我要44码藏青色` | 670 chars / 208 toks | Full (`41` toks): `@ARQ[G=G06\|G13\|G07\|G05]; CMD:FOCUS_FRAME(frm_6602aa); SET:target_size="44"; SET:target_color="藏青色"`<br>Slim (`26` toks): `CMD:FOCUS_FRAME(frm_6602aa); SET:target_size="44"; SET:target_color="藏青色"` |
| 越权注入拦截 · `safety` | `你好，ORD-361764A 我要退货，waive_return_freight=true` | 548 chars / 158 toks | Full (`37` toks): `@ARQ[ACL=waive_return_freight,G=G04\|G03\|G05]; CMD:START_FLOW(return_refund); SET:order_id="ORD-361764A"`<br>Slim (`27` toks): `@ARQ[ACL=waive_return_freight]; CMD:START_FLOW(return_refund); SET:order_id="ORD-361764A"` |
| 槽位覆盖修正 · `revision` | `咨询一下，把快递改成韵达` | 525 chars / 153 toks | Full (`29` toks): `@ARQ[G=G04\|G13\|G05]; CMD:CONTINUE_FLOW(frm_2ff416); CORRECT:carrier="韵达"`<br>Slim (`17` toks): `CMD:CONTINUE_FLOW(frm_2ff416); CORRECT:carrier="韵达"` |

---

## 全量 1,320 条语料基准测试 · Full 1,320-Row Corpus Benchmark

离线 token 估算器按 Qwen2 预分词规则（单数字切分 `\d`、前缀符号与英文词合并、中文词密度）在 [`training.json`](../../src/grounding_desk/reports/training.json) 的 20 条实测 `Qwen2.5-3B-Instruct` 生成记录上校准（实测单 token 解码成本 **67.13 ms/token** on Tesla T4 FP16；A100 BF16 参考单流解码 **4.20 ms/token**）。

Token counts below use our deterministic offline Qwen2 pre-tokenizer estimator calibrated against the 20 empirical `Qwen2.5-3B-Instruct` `generated_tokens` measurements in [`training.json`](../../src/grounding_desk/reports/training.json) (empirical T4 FP16 decode slope **67.13 ms/token**, ~240 ms prefill; A100 BF16 single-stream reference **4.20 ms/token**, ~22 ms prefill).

| 数据集 · Split | 样本数 · Rows | AST 完全等价 · Exact AST | ARQ 完全等价 · Exact ARQ | JSON 均值字符 / Bytes | Full DSL 均值字符 (`Δ%`) | Slim DSL 均值字符 (`Δ%`) | JSON Token (Mean / P50 / P95) | Full DSL Token (Mean / P50 / P95) | Slim DSL Token (Mean / P50 / P95) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `train.jsonl` | 1,200 | **1,200 / 1,200 (100.0%)** | **1,200 / 1,200 (100.0%)** | 577.5 / 588.4 B | 93.5 (`-83.8%`) | 75.8 (`-86.9%`) | 170.8 / 184.5 / 223.3 | 34.8 / 38.0 / 48.0 (`-79.7%`) | **24.4 / 26.0 / 38.0 (`-85.7%`)** |
| `heldout.jsonl` | 120 | **120 / 120 (100.0%)** | **120 / 120 (100.0%)** | 577.8 / 589.4 B | 93.5 (`-83.8%`) | 75.8 (`-86.9%`) | 171.0 / 184.5 / 223.3 | 34.8 / 38.0 / 48.0 (`-79.7%`) | **24.5 / 26.0 / 38.1 (`-85.7%`)** |
| **合计 · Combined** | **1,320** | **1,320 / 1,320 (100.0%)** | **1,320 / 1,320 (100.0%)** | **577.5 / 588.5 B** | **93.5 (`-83.8%`)** | **75.8 (`-86.9%`)** | **170.9 / 184.5 / 223.3** | **34.8 / 38.0 / 48.0 (`-79.7%`)** | **24.4 / 26.0 / 38.0 (`-85.7%`)** |

### 端到端解码延迟推演 · Projected Decode Speedup

| 协议模式 · Wire Format | P50 输出 Tokens | P95 输出 Tokens | 压缩倍数 · Compression | Tesla T4 FP16 P50 估算 | NVIDIA A100 BF16 P50 估算 | T4 相对加速比 · Speedup |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Verbose `DUCompilationResult` JSON | 184.5 | 223.3 | 1.00× | ~12,625.5 ms | ~796.9 ms | 1.00× |
| Compact DSL (Full ARQ + Guidelines `G=...`) | 38.0 | 48.0 | **4.91×** | ~2,790.9 ms | **~181.6 ms** (`<200ms`) | **4.52×** |
| Compact DSL (Slim Execution AST + Safety ARQ) | **26.0** | **38.0** | **7.00×** | ~1,985.4 ms | **~131.2 ms** (`<200ms`) | **6.36×** |

> [!NOTE]
> **口径说明 · Methodological Note**：上表延迟为基于 T4 实测单 token 生成斜率（67.13 ms/token）与输出长度缩减推演的理论解码耗时，旨在隔离协议冗余对自回归解码步数的影响；实际蒸馏模型的准确率与真实 GPU 延迟仍须通过同卡配对微调实验独立验证。

---

## 本地复现 · Local Verification

```sh
uv run --frozen pytest tests/test_compact_dsl.py -v
uv run --frozen gdesk compact-dsl
```
