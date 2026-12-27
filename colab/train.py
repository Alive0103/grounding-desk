"""Single-GPU Qwen DU distillation, followed by paired held-out greedy decoding."""

import argparse
import hashlib
import json
import random
import time
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from peft import LoraConfig, PeftModel, get_peft_model
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, get_cosine_schedule_with_warmup, set_seed

from grounding_desk.compiler import evaluate_ast_equivalence
from grounding_desk.contracts import DUCompilationResult

ROOT = Path(__file__).parent
DATA = ROOT / "data"


def load_rows(split, folder=DATA):
    return [json.loads(line) for line in (folder / f"{split}.jsonl").read_text().splitlines()]


def save(path, value):
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")


def prompt_ids(tok, row):
    return tok.apply_chat_template(row["prompt"], tokenize=True, add_generation_prompt=True)


def encode(tok, row):
    prompt = prompt_ids(tok, row)
    answer = tok.encode(row["chosen"], add_special_tokens=False) + [tok.eos_token_id]
    return prompt + answer, len(answer)


def sft_loss(model, batch, pad):
    # Left-pad prompts so the LM head only projects a short suffix over Qwen's large vocabulary.
    width = max(len(ids) for ids, _ in batch)
    suffix = max(n for _, n in batch)
    inputs = torch.tensor([[pad] * (width - len(ids)) + ids for ids, _ in batch], device="cuda")
    lengths = torch.tensor([n for _, n in batch], device="cuda")
    logits = model(input_ids=inputs, attention_mask=inputs.ne(pad).long(),
                   use_cache=False, logits_to_keep=suffix + 1).logits
    mask = torch.arange(suffix, 0, -1, device="cuda") <= lengths[:, None]
    return torch.nn.functional.cross_entropy(logits[:, :-1][mask].float(), inputs[:, -suffix:][mask])


def train(model, tok, args):
    rows = [encode(tok, row) for row in load_rows("train", args.train_data)]
    print(f"Encoded {len(rows)} examples. Longest sequence {max(len(ids) for ids, _ in rows)} tokens")
    model.train()
    if args.checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, fused=True)
    scheduler = get_cosine_schedule_with_warmup(opt, max(1, args.steps // 12), args.steps)
    started = time.perf_counter()
    with (args.out / "loss.jsonl").open("w") as log:
        for step in range(1, args.steps + 1):
            start = ((step - 1) * 16) % len(rows)
            if start == 0:
                random.shuffle(rows)
            block = sorted(rows[start:start + 16], key=lambda pair: len(pair[0]))
            opt.zero_grad(set_to_none=True)
            total = torch.zeros((), device="cuda")
            for i in range(0, 16, args.batch):
                loss = sft_loss(model, block[i:i + args.batch], tok.pad_token_id) * (args.batch / 16)
                loss.backward()
                total += loss.detach()
            norm = torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            record = {"step": step, "loss": total.item(), "lr": scheduler.get_last_lr()[0],
                      "grad_norm": norm.item(), "seconds": round(time.perf_counter() - started, 2)}
            scheduler.step()
            print(json.dumps(record), file=log, flush=True)
            if args.save_every and step % args.save_every == 0 and step < args.steps:
                model.save_pretrained(args.out / f"step-{step}")
            if step == 1 or step % 5 == 0 or step == args.steps:
                print(json.dumps(record))
    model.gradient_checkpointing_disable()
    model.save_pretrained(args.out / "adapter")
    tok.save_pretrained(args.out / "adapter")
    return {"steps": args.steps, "examples": 16 * args.steps, "seconds": record["seconds"],
            "peak_memory_gb": round(torch.cuda.max_memory_allocated() / 1e9, 3)}


def grade(text, row):
    try:
        pred = DUCompilationResult.model_validate_json(text)
    except ValidationError:
        return {"parsed": False, "ast_exact": False, "ast_f1": 0.0, "arq_exact": False}
    gold = DUCompilationResult.model_validate_json(row["chosen"])
    score = evaluate_ast_equivalence(pred, gold)
    return {"parsed": True, "ast_exact": score.exact_match, "ast_f1": score.score,
            "arq_exact": pred.arq == gold.arq}


@torch.inference_mode()
def evaluate(model, tok, args, name):
    model.eval()
    scored = []
    rows = load_rows("heldout")[:args.eval_count]
    with (args.out / f"{name}.jsonl").open("w") as log:
        for row in rows:
            ids = torch.tensor([prompt_ids(tok, row)], device="cuda")
            config = dict(input_ids=ids, attention_mask=torch.ones_like(ids), do_sample=False,
                          pad_token_id=tok.pad_token_id, use_cache=True)
            if not scored:
                model.generate(**config, max_new_tokens=8)
            torch.cuda.synchronize()
            start = time.perf_counter()
            out = model.generate(**config, max_new_tokens=320)
            torch.cuda.synchronize()
            elapsed = (time.perf_counter() - start) * 1000
            generated = out[0, ids.shape[1]:]
            text = tok.decode(generated, skip_special_tokens=True)
            record = dict(group=row["group"], text=text, generated_tokens=len(generated),
                          latency_ms=round(elapsed, 3), **grade(text, row))
            print(json.dumps(record, ensure_ascii=False), file=log, flush=True)
            scored.append(record)
            print(f"{name} {len(scored)}/{len(rows)} {elapsed:.1f} ms AST={record['ast_exact']}")
    latency = [r["latency_ms"] for r in scored]
    return {
        "samples": len(scored),
        **{key: round(sum(r[key] for r in scored) / len(scored), 5)
           for key in ("parsed", "ast_exact", "ast_f1", "arq_exact", "generated_tokens")},
        "latency_ms": {f"p{k}": round(float(np.percentile(latency, k)), 3) for k in (50, 95, 99)},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", default="Qwen/Qwen2.5-3B-Instruct")
    parser.add_argument("--out", type=Path, default=ROOT / "outputs")
    parser.add_argument("--revision", help="Pin the base model and tokenizer to a Hub revision")
    parser.add_argument("--train-data", type=Path, default=DATA, help="Training split. Evaluation always uses the original heldout split.")
    parser.add_argument("--init-adapter", type=Path, help="Start a new optimizer from an existing PEFT adapter")
    parser.add_argument("--save-every", type=int, default=0)
    parser.add_argument("--steps", type=int, default=75)
    parser.add_argument("--batch", type=int, choices=[1, 2, 4, 8, 16], default=4)
    parser.add_argument("--eval-count", type=int, default=20)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=314159)
    parser.add_argument("--checkpointing", action="store_true")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    set_seed(args.seed)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    run = {"settings": vars(args), "gpu": torch.cuda.get_device_name(), "dtype": str(dtype),
           "versions": {k: version(k) for k in ("torch", "transformers", "peft", "accelerate")},
           "data": json.loads((DATA / "manifest.json").read_text())}
    if args.train_data != DATA:
        run["data"]["train"] = json.loads((args.train_data / "manifest.json").read_text())["train"]
    if args.init_adapter:
        weights = args.init_adapter / "adapter_model.safetensors"
        run["parent_sha256"] = hashlib.sha256(weights.read_bytes()).hexdigest()
    print(run)
    tok = AutoTokenizer.from_pretrained(args.model, revision=args.revision)
    base = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype, device_map={"": 0}, revision=args.revision,
                                              attn_implementation="sdpa")
    run["model_revision"] = base.config._commit_hash
    if args.init_adapter:
        model = PeftModel.from_pretrained(base, args.init_adapter, is_trainable=True)
    else:
        config = LoraConfig(task_type="CAUSAL_LM", r=16, lora_alpha=32,
                            target_modules=["q_proj", "v_proj", "o_proj"])
        model = get_peft_model(base, config)
    model.print_trainable_parameters()
    report = args.out / "metrics.json"
    save(report, run)
    run["training"] = train(model, tok, args)
    save(report, run)
    if args.eval_count:
        run["lora"] = evaluate(model, tok, args, "lora")
        save(report, run)
        with model.disable_adapter():
            run["base"] = evaluate(model, tok, args, "base")
        save(report, run)
    print(report.read_text())


if __name__ == "__main__":
    main()
