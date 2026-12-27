# Distilling the dialogue compiler

[中文](../../colab/README.md) · [Saved experiment](../reports/qwen.md) · [Scoring the business replays](../../colab/MODEL_EDD.md)

## Matched second run

[Read the paired results](../reports/round2.md) or [repeat the two-adapter comparison](../../colab/ROUND2.md). The 200-step continuation uses 2,800 new decisions and 400 replay examples. The full original set lost three exact matches while the multi-turn set gained 147. Open Training → Original cases in the workbench to inspect the two strict regressions. The 16 transaction scripts are a separate cohort.

The model predicts structured dialogue commands. The sandbox still owns user identity, fee calculation, confirmation, tool execution and evidence checks. The adapter is optional. No customer data or model key is required.

## Reproduce the T4 recipe

Use a separate GPU environment with CUDA-enabled PyTorch, the source tree and enough disk for the base model. The first download requires access to Qwen/Qwen2.5-3B-Instruct. Retain the same model cache for the subsequent business run. Check `metrics.json` for the revision that actually loaded.

```sh
python -m pip install -r colab/requirements.txt rich jsonschema matplotlib
export PYTHONPATH=src USE_TF=0
run=colab/outputs/run-01
python -u colab/train.py --steps 75 --batch 2 --checkpointing --eval-count 20 --out "$run"
python -u colab/model_edd.py "$run"
python colab/report.py "$run"
python colab/snapshot.py "$run"
```

Training uses rank 16, alpha 32 and the query, value and output projections. Gradient accumulation holds the effective batch at 16 examples. AdamW uses warmup and cosine decay from a peak rate of 0.0002. The loss covers the assistant JSON and stop token. The script prefers native BF16 and uses FP16 on a T4. Use a new output directory for each run.

## Inputs and comparisons

- [Manifest](../../colab/data/manifest.json) records the seed, split counts and checksums. The 1,200 training and 120 held-out examples are synthetic. Within each block of 20, eight items are requests, five revisions, four context switches or decisions, and three safety cases. Splits share templates. Utterances and order identifiers are disjoint.
- The teacher is the deterministic compiler. Only `chosen` is used for supervised fine-tuning. `rejected` is a generated counterexample reserved for preference-learning experiments. Training reads the committed files directly. Running `python colab/generate.py` overwrites them using the current rules, which may differ from the recorded teacher.
- The first 20 held-out prompts are decoded once per model using the same weights with the adapter enabled or disabled. Use `--eval-count 120` to cover the whole split. The run uses greedy decoding, no format enforcement and no rule fallback. The parser can supply default fields. A parse failure receives zero on all quality scores. Command and patch sets are compared separately from the ARQ compliance fields.
- Latency measures one synchronized generation at a time after a warm-up. It includes prefill and up to 320 new tokens. Model loading, tokenization and transport are excluded. P95 and P99 on twenty items are descriptive.
- The second command on the GPU runs a separate business evaluation, with at most 256 new tokens per prompt. It uses the local model cache and caps inference and replay at 960 seconds. The same model can reuse a decoded result for identical prompts. Invalid commands and patches are rejected. Compare only completed pairs in `model-edd/summary.json`. A strict pass requires a successful original verdict and zero rejected generations.
- `report.py` renders SVG and PNG charts. `snapshot.py` overwrites the local UI snapshot, including business metrics when available. Archive `adapter/`, both JSONL outputs, loss, settings, business records and the exact input data before releasing the GPU.

## Trying the adapter from the CLI

The PEFT adapter requires the original model. With a compatible vLLM installation, start a loopback service in one terminal and run the client in another. This serving path uses schema-constrained generation and differs from the recorded Transformers experiment.

```sh
vllm serve Qwen/Qwen2.5-3B-Instruct --host 127.0.0.1 --port 8000 \
  --enable-lora --max-lora-rank 16 --lora-modules gdesk-du=colab/outputs/run-01/adapter
```

```sh
GDESK_MODEL=gdesk-du uv run --frozen gdesk chat --compiler vllm --json '申请 ORD-772B 价保'
```
