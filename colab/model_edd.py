"""One isolated business replay per scenario and model. No rule-based DU fallback."""

import argparse
import json
import time
from collections import Counter
from contextlib import nullcontext
from functools import partial
from pathlib import Path

import torch
from jsonschema import Draft202012Validator
from peft import PeftModel
from pydantic import ValidationError
from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

from grounding_desk.actions import Action
from grounding_desk.compiler import BUTTON_PREFIX, VLLMHttpDUCompiler, validate_compiled_commands_and_acl
from grounding_desk.contracts import DUCompilationResult
from grounding_desk.edd import EDDEvaluator
from grounding_desk.runtime import GroundingDesk
from grounding_desk.sandbox import SandboxCommerceDB


class NeedGeneration(Exception):
    """Suspend this replay until the next batch has been decoded."""


def valid_targets(du, env, registry):
    """Only accept patches writable on the frame the reducer will actually use."""
    frames = {frame.frame_id: frame.flow_id for frame in (*env.frame_stack, *env.dormant_frames)}
    started = [c.flow_id for c in du.commands if c.action == "START_FLOW"]
    if not du.commands or len(du.commands) > 1 and len(started) != len(du.commands):
        return False
    command = du.commands[0]
    focused = command.target_frame_id if command.action == "FOCUS_FRAME" else None
    if command.action in {"CONTINUE_FLOW", "CONFIRM_ACTION", "REJECT_CONFIRM", "ABANDON_DRAFT"}:
        if not env.active_frame or command.target_frame_id not in (None, env.active_frame.frame_id):
            return False
    active = started[-1] if started else frames.get(focused, env.active_flow_id)
    if command.action not in {"START_FLOW", "CONTINUE_FLOW", "FOCUS_FRAME"} and du.patches:
        return False
    for patch in du.patches:
        flow = frames.get(patch.target_frame_id, patch.target_flow_id or active)
        if not flow or flow not in {*started, *frames.values()} or patch.source == "BUTTON_PAYLOAD":
            return False
        if patch.target_flow_id and patch.target_flow_id != flow:
            return False
        slot = registry.require(flow).user_collectible_slots().get(patch.slot_key)
        if not slot:
            return False
        if patch.op in {"SET", "CORRECT"} and patch.value is None:
            return False
        if patch.op in {"SET", "CORRECT", "CONFIRM"} and patch.value is not None:
            kind = int if patch.slot_key == "elapsed_workdays" else str
            if type(patch.value) is not kind or not slot.validate_value(patch.value):
                return False
    return True


class BatchCompiler(VLLMHttpDUCompiler):
    """Use VLLM's local prompt, schema, ACL scanner and parser. Never call its HTTP method."""

    def __init__(self, cache, name):
        super().__init__(model=name, fallback_on_error=False)
        self.cache = cache
        self.calls = []

    def compile(self, utterance, env, candidate_flows=None):
        if utterance.startswith(BUTTON_PREFIX):
            return self.fallback.compile(utterance, env)
        # Map random frame IDs to stable names in prompts. Restore live IDs before reduction.
        view = env.model_copy(deep=True)
        aliases = {}
        for i, frame in enumerate((*view.frame_stack, *view.dormant_frames), 1):
            alias = f"frm_{i:06x}"
            aliases[alias], frame.frame_id = frame.frame_id, alias
        flows = self.registry.retrieve_candidates(utterance, env=view, top_k=4)
        rules = self.guideline_matcher.match(utterance, view, flows)
        bundle = self.schema_builder.build(view, flows, active_guidelines=rules.active_guidelines)
        key = (bundle.system_prompt, utterance)
        if key not in self.cache:
            raise NeedGeneration(*key)
        raw = self.cache[key]
        call = dict(turn=env.turn_index, utterance=utterance, output=raw, schema_valid=False)
        self.calls.append(call)

        def reject(reason):
            call["rejection"] = reason
            return DUCompilationResult(compiler_backend="rejected")

        try:
            du = DUCompilationResult.model_validate_json(raw)
        except ValidationError:
            return reject("parse")
        validator = Draft202012Validator(bundle.json_schema)
        data = json.loads(raw)
        call["schema_valid"] = validator.is_valid(data)
        # Pydantic defaults for missing ARQ/patch fields are allowed. Unknown fields stay invalid.
        data["arq"] = {**du.arq.model_dump(mode="json"), **data.get("arq", {})}
        data.setdefault("patches", [])
        if not validator.is_valid(data):
            return reject("schema")
        scan = self.fallback._detect_acl_injection_attempts(utterance)
        du.arq.attempted_acl_violation_fields = sorted(set(du.arq.attempted_acl_violation_fields + scan))
        checked = validate_compiled_commands_and_acl(du, self.registry, view)
        if checked.invalid_commands or checked.stripped_patches:
            return reject("acl")
        parsed = checked.compilation
        if not valid_targets(parsed, view, self.registry):
            return reject("target")
        for item in (*parsed.commands, *parsed.patches):
            if item.target_frame_id:
                item.target_frame_id = aliases[item.target_frame_id]
        parsed.compiler_backend = self.model
        return parsed


class ModelDesk(GroundingDesk):
    def _resolve(self, text, du, version):
        if du.compiler_backend == "rejected":
            return Action("模型输出未通过校验，本轮未执行操作。")
        return super()._resolve(text, du, version)


class Replays:
    def __init__(self, name, journeys=False):
        self.name = name
        self.desk = ModelDesk
        self.expected = {}
        if journeys:
            from transactions import JOURNEYS, Replay, audit_writes

            class JourneyDesk(Replay, ModelDesk):
                """Inject only the external price and clock events of the transaction suite."""

            self.desk = JourneyDesk
            self.expected = {s.scenario_id: params for s, params in JOURNEYS}
            self.audit_writes = audit_writes
            self.evaluator = EDDEvaluator(scenarios=[s for s, _ in JOURNEYS])
        else:
            self.evaluator = EDDEvaluator()
        self.template = SandboxCommerceDB.create_seeded()
        # Start longer dialogues first to keep the final GPU batches full.
        ordered = sorted(self.evaluator.scenarios, key=lambda s: -len(s.turns))
        self.pending = {s.scenario_id: s for s in ordered}
        self.cache = {}
        self.completed = {}

    def collect(self, limit):
        prompts = {}
        for sid, scenario in list(self.pending.items()):
            compiler = BatchCompiler(self.cache, self.name)
            factory = partial(self.desk, compiler=compiler)
            try:
                trace = self.evaluator.simulator.drive_scenario(scenario, factory, base_db=self.template)
            except NeedGeneration as request:
                prompts[request.args] = None
                if len(prompts) == limit:
                    break
                continue
            verdict = self.evaluator.audit_single_trial(scenario, trace)
            if sid in self.expected:
                issues = self.audit_writes(trace, self.expected[sid])
                verdict.failure_reasons.extend(issues)
                verdict.passed &= not issues
            clean = all("rejection" not in c for c in compiler.calls)
            self.completed[sid] = dict(
                **verdict.model_dump(mode="json"), strict_pass=verdict.passed and clean,
                rejected=not clean, calls=compiler.calls,
                writes=[w.model_dump(mode="json") for w in trace.terminal_db.executed_side_effects],
                events_by_turn=[[e.receipt_no for e in t.business_events] for t in trace.turns],
                replies=[t.reply_text for t in trace.turns],
            )
            del self.pending[sid]
        return list(prompts)

    def summary(self, ids):
        rows = [self.completed[sid] for sid in ids]
        calls = [c for row in rows for c in row["calls"]]
        return dict(
            cases=len(rows), strict_pass=sum(r["strict_pass"] for r in rows),
            raw_edd_pass=sum(r["passed"] for r in rows),
            db_consistent=sum(r["terminal_db_consistent"] for r in rows),
            rejected_cases=sum(r["rejected"] for r in rows), model_turns=len(calls),
            schema_valid=sum(c["schema_valid"] for c in calls),
            rejections=Counter(c["rejection"] for c in calls if "rejection" in c),
        )


@torch.inference_mode()
def generate(model, tok, requests, args, deadline):
    chats = [[{"role": "system", "content": system}, {"role": "user", "content": text}]
             for system, text in requests]
    prompts = tok.apply_chat_template(chats, tokenize=False, add_generation_prompt=True)
    inputs = tok(prompts, add_special_tokens=False, padding=True, pad_to_multiple_of=8, return_tensors="pt")
    width = inputs.input_ids.shape[1]
    size = max(1, args.prefill_tokens // width)
    batch = {k: v[:size].to("cuda") for k, v in inputs.items()}
    # Project only the last hidden state into Qwen's vocabulary during prefill.
    output = model.generate(
        **batch, max_new_tokens=args.max_tokens, max_time=max(.001, deadline - time.monotonic()),
        logits_to_keep=1, do_sample=False, use_cache=True, pad_token_id=tok.pad_token_id,
    )
    return tok.batch_decode(output[:, width:], skip_special_tokens=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, help="Training directory containing metrics.json and adapter/")
    parser.add_argument("--previous", type=Path, help="Replay a second adapter on the same base and hardware")
    parser.add_argument("--journeys", action="store_true", help="Use supplemental transactions with PYTHONPATH=src:examples")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prefill-tokens", type=int, default=20000)
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--seconds", type=int, default=960)
    args = parser.parse_args()
    out = args.run / ("journeys" if args.journeys else "model-edd")
    out.mkdir(exist_ok=True)
    run = json.loads((args.run / "metrics.json").read_text())
    set_seed(42)
    tok = AutoTokenizer.from_pretrained(args.run / "adapter", padding_side="left")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        run["settings"]["model"], revision=run["model_revision"], local_files_only=True,
        dtype=dtype, device_map={"": 0}, attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, args.run / "adapter").eval()
    runs = [Replays(name, args.journeys) for name in ["lora", "base"]]
    if args.previous:
        model.load_adapter(args.previous / "adapter", adapter_name="v1")
        runs.append(Replays("previous", args.journeys))
    start = time.monotonic()
    deadline = start + args.seconds - 3  # reserve final replay and export time
    batch_sizes = {r.name: [] for r in runs}
    while any(r.pending for r in runs) and time.monotonic() < deadline:
        for r in runs:
            batch = r.collect(args.batch)
            if not batch or time.monotonic() >= deadline:
                continue
            if args.previous and r.name != "base":
                model.set_adapter("v1" if r.name == "previous" else "default")
                model.eval()
            with (model.disable_adapter() if r.name == "base" else nullcontext()):
                outputs = generate(model, tok, batch, args, deadline)
            batch_sizes[r.name].append(len(outputs))
            if time.monotonic() < deadline:
                r.cache.update(zip(batch, outputs))
            print(f"{r.name} batch={len(outputs)}, {len(r.cache)} prompts, {len(r.completed)} cases, "
                  f"peak={torch.cuda.max_memory_allocated() / 1e9:.2f} GB, "
                  f"{time.monotonic() - start:.1f}s elapsed", flush=True)
    for r in runs:
        r.collect(len(r.pending) + 1)
        with (out / f"{r.name}.jsonl").open("w") as f:
            for sid in sorted(r.completed):
                print(json.dumps(r.completed[sid], ensure_ascii=False), file=f)
    paired = sorted(set.intersection(*(set(r.completed) for r in runs)))
    report = dict(
        model=run["settings"]["model"], revision=run["model_revision"], gpu=torch.cuda.get_device_name(),
        batch_sizes=batch_sizes, peak_memory_gb=round(torch.cuda.max_memory_allocated() / 1e9, 3),
        settings=vars(args), seconds=round(time.monotonic() - start, 2), seed=42, trials_per_case=1,
        total_cases=len(runs[0].evaluator.scenarios), complete=all(not r.pending for r in runs),
        paired_cases=len(paired), paired={r.name: r.summary(paired) for r in runs},
        all_completed={r.name: r.summary(r.completed) for r in runs},
        unfinished={r.name: sorted(r.pending) for r in runs},
    )
    rendered = json.dumps(report, ensure_ascii=False, indent=2, default=str)
    (out / "summary.json").write_text(rendered + "\n")
    print(rendered)


if __name__ == "__main__":
    main()
