"""Export a finished training run to the workbench. Weights stay outside the app."""
import hashlib
import json
import sys
from pathlib import Path

run = Path(sys.argv[1])
report = json.loads((run / "metrics.json").read_text())
loss = [json.loads(line)["loss"] for line in (run / "loss.jsonl").read_text().splitlines()]
metrics = {"samples": report["base"]["samples"]}
for model in ("base", "lora"):
    row = report[model]
    for key in ("parsed", "ast_exact", "ast_f1", "arq_exact"):
        metrics[f"{model}_{key}"] = row[key]
    for key, duration in row["latency_ms"].items():
        metrics[f"{model}_{key}_ms"] = duration

snapshot = dict(
    status="已完成", model=report["settings"]["model"].split("/")[-1] + " · LoRA",
    gpu=report["gpu"], examples=report["training"]["examples"], steps=report["training"]["steps"],
    loss=loss, metrics=metrics, dtype=report["dtype"].split(".")[-1],
)
heldout = Path(__file__).parent / "data/heldout.jsonl"
if hashlib.sha256(heldout.read_bytes()).hexdigest() == report["data"]["heldout"]["sha256"]:
    examples = []
    inputs = map(json.loads, heldout.read_text().splitlines())
    base = map(json.loads, (run / "base.jsonl").read_text().splitlines())
    lora = map(json.loads, (run / "lora.jsonl").read_text().splitlines())
    for row, before, after in zip(inputs, base, lora):
        examples.append(dict(
            input=row["prompt"][-1]["content"], target=row["chosen"], base=before, lora=after,
        ))
    snapshot["examples_scored"] = examples

business = run / "model-edd/summary.json"
if business.exists():
    data = json.loads(business.read_text())
    snapshot["business"] = {key: data[key] for key in ("total_cases", "paired_cases", "paired")}

target = Path(__file__).resolve().parents[1] / "src/grounding_desk/reports/training.json"
target.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
