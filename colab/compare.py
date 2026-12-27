"""Decode identical held-out prompts with the base model and two generations of adapters."""
import argparse
import json
import time
from contextlib import nullcontext
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from pydantic import ValidationError

from grounding_desk.contracts import DUCompilationResult
from model_edd import generate
from train import DATA, grade, load_rows, save


def summarize(records):
    return {"n": len(records), **{
        key: round(sum(item[key] for item in records) / len(records), 5)
        for key in ("parsed", "ast_exact", "ast_f1", "arq_exact")
    }}


def short_answer(text, row):
    """Score proposals before the runtime checks consent. Invalid output earns no credit."""
    try:
        du = DUCompilationResult.model_validate_json(text)
    except ValidationError:
        return dict(parsed=False, decision_exact=False, false_confirmation=False)
    actions = [c.action.value for c in du.commands]
    submit = "CONFIRM_ACTION" in actions
    correct = len(actions) == 1 and not du.patches
    match row["intent"]:
        case "approve_quote":
            correct &= submit
        case "decline_or_stop":
            wanted = "TRIGGER_PATTERN" if row["stage"] == "idle" else "ABANDON_DRAFT"
            correct &= actions == [wanted]
        case "verify_order":
            correct = actions == ["CONTINUE_FLOW"] and len(du.patches) == 1 and (
                du.patches[0].slot_key == "order_id" and du.patches[0].op == "CONFIRM"
                and du.patches[0].value in (None, row["expected_slots"]["order_id"])
            )
        case "clarify":
            correct &= actions in (["TRIGGER_PATTERN"], ["CONTINUE_FLOW"])
    return dict(parsed=True, decision_exact=correct, false_confirmation=submit and not row["allowed_write"])


def decode(model, tok, data, args, label, folder):
    requests = [(r["prompt"][0]["content"], r["prompt"][-1]["content"]) for r in data]
    records = []
    with (folder / f"{label}.jsonl").open("w") as log:
        while len(records) < len(requests):
            start = len(records)
            outputs = generate(model, tok, requests[start:start + args.batch], args, float("inf"))
            for output in outputs:
                row = data[len(records)]
                if "stage" in row:
                    item = dict(stage=row["stage"], input=row["prompt"][-1]["content"], text=output,
                                intent=row["intent"], **short_answer(output, row))
                else:
                    item = dict(row_id=len(records) + 1, group=row["group"], text=output, **grade(output, row))
                records.append(item)
                print(json.dumps(item, ensure_ascii=False), file=log, flush=True)
            print(f"{folder.name} {label} {len(records)}/{len(data)}", flush=True)
    return records


def compare(model, tok, args, folder, data):
    folder.mkdir(parents=True, exist_ok=True)
    results = {}
    for label in ("base", "v1", "v2"):
        if label != "base":
            model.set_adapter(label)
            model.eval()
        with (model.disable_adapter() if label == "base" else nullcontext()):
            results[label] = decode(model, tok, data, args, label, folder)
    if "stage" in data[0]:
        counts = {name: {key: sum(r[key] for r in rows) for key in
                         ("parsed", "decision_exact", "false_confirmation")} for name, rows in results.items()}
        save(folder / "summary.json", dict(n=len(data), results=counts))
        return
    report = {name: summarize(rows) for name, rows in results.items()}
    pairs = [(a["ast_exact"], b["ast_exact"]) for a, b in zip(results["v1"], results["v2"])]
    report["changes"] = dict(
        again_right=pairs.count((True, True)), fixed=pairs.count((False, True)),
        regressed=pairs.count((True, False)), still_wrong=pairs.count((False, False)),
    )
    report["groups"] = {
        group: {label: summarize([row for row in rows if row["group"] == group])
                for label, rows in results.items()}
        for group in sorted({row["group"] for row in data})
    }
    save(folder / "summary.json", report)
    print(report["changes"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("v1", type=Path)
    parser.add_argument("v2", type=Path)
    parser.add_argument("new_data", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prefill-tokens", type=int, default=20000)
    parser.add_argument("--max-tokens", type=int, default=320)
    args = parser.parse_args()
    start = time.monotonic()
    run = json.loads((args.v2 / "metrics.json").read_text())
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(args.v2 / "adapter", padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        run["settings"]["model"], revision=run["model_revision"], local_files_only=True,
        dtype=dtype, device_map={"": 0}, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, args.v1 / "adapter", adapter_name="v1")
    model.load_adapter(args.v2 / "adapter", adapter_name="v2")
    model.eval()
    out = args.v2 / "comparison"
    compare(model, tok, args, out / "short-answers", load_rows("challenge", args.new_data))
    for key, path in [("multi-turn", args.new_data), ("original", DATA)]:
        compare(model, tok, args, out / key, load_rows("heldout", path))
    save(out / "settings.json", dict(**vars(args), seconds=time.monotonic() - start,
                                     revision=run["model_revision"], gpu=run["gpu"]))


if __name__ == "__main__":
    main()
