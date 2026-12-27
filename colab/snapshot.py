"""Export a finished training run to the workbench. Weights stay outside the app."""
import hashlib
import json
import sys
from pathlib import Path


def export(run):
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
                row_id=len(examples) + 1, input=row["prompt"][-1]["content"], target=row["chosen"], base=before, lora=after,
            ))
        snapshot["examples_scored"] = examples

    business = run / "model-edd/summary.json"
    if business.exists():
        data = json.loads(business.read_text())
        snapshot["business"] = {key: data[key] for key in ("total_cases", "paired_cases", "paired", "gpu", "complete")}
        snapshot["business"]["matched_previous"] = "previous" in data["paired"]
    return snapshot


def lines(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def compact(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


def proposal(row):
    decision = ""
    if row["parsed"]:
        du = json.loads(row["text"])
        decision = compact(dict(commands=du.get("commands", []), patches=du.get("patches", [])))
    return dict(exact=row["decision_exact"], false_confirmation=row["false_confirmation"], decision=decision)


def context_arm(row):
    return {**{arm: compact(row[arm]["decision"]) if row[arm]["parsed"] else ""
               for arm in ("current", "conflict")},
            "current_exact": row["current"]["decision_exact"], "conflict_exact": row["conflict"]["decision_exact"]}


def user_inputs(scenario):
    # The simulator coalesces rapid messages into one customer turn.
    burst = []
    for turn in scenario.turns:
        burst.append(turn.user_utterance)
        if not turn.is_burst_continuation:
            yield "，".join(burst)
            burst.clear()


def journey_trial(inputs, row):
    # Human-only turns and structured buttons have no generation. Align by dialogue order.
    turns = iter(enumerate(inputs, 1))
    calls = []
    for call in row["calls"]:
        i = next(i for i, t in turns if call["utterance"] ==
                 ("确认" if t == "确认提交" else t))
        calls.append(dict(call, turn=i))
    return dict(
        strict_pass=row["strict_pass"], db_consistent=row["terminal_db_consistent"],
        failures=row["failure_reasons"], calls=calls, replies=row["replies"], cross_order=row["cross_order_leak"],
        events_by_turn=row["events_by_turn"],
        writes=[dict(tool=w["tool_name"], receipt=w["receipt_no"]) for w in row["writes"]],
    )


def replays(folder, scripts):
    models = {"base": "base", "v1": "previous", "v2": "lora"}
    runs = {model: {r["scenario_id"]: r for r in lines(folder / f"{file}.jsonl")}
            for model, file in models.items()}
    paired = set.intersection(*(set(rows) for rows in runs.values()))
    for scenario, expected in scripts:
        sid = scenario.scenario_id
        if sid in paired:
            inputs = list(user_inputs(scenario))
            yield dict(id=sid, title=scenario.title, expected=expected, turns=inputs,
                       **{model: journey_trial(inputs, rows[sid]) for model, rows in runs.items()})


def study(run):
    from grounding_desk.edd.scenarios import ALL_105_SCENARIOS
    from transactions import JOURNEYS

    folder = run / "comparison"
    splits = []
    for name in ("multi-turn", "original"):
        data = json.loads((folder / name / "summary.json").read_text())
        counts = {k: round(data[k]["ast_exact"] * data[k]["n"]) for k in ("base", "v1", "v2")}
        splits.append(dict(name=name, n=data["base"]["n"], **counts, fixed=data["changes"]["fixed"],
                           regressed=data["changes"]["regressed"]))

    first, second = [lines(folder / "short-answers" / f"{v}.jsonl") for v in ("v1", "v2")]
    short = [dict(stage=a["stage"], input=a["input"], intent=a["intent"], v1=proposal(a), v2=proposal(b))
             for a, b in zip(first, second, strict=True)]
    old, new = [{r["id"]: r for r in lines(run / f"context-{v}/pairs.jsonl")} for v in ("v1", "v2")]
    context = [dict(id=key, user=r["user"], example=compact(r["example"]), gold=compact(r["gold"]),
                    v1=context_arm(r), v2=context_arm(new[key])) for key, r in old.items() if key in new]
    return dict(splits=splits, short=short, context=context,
                cases=list(replays(run / "model-edd", ((s, None) for s in ALL_105_SCENARIOS))),
                journeys=list(replays(run / "journeys", ((s, list(writes)) for s, writes in JOURNEYS))))


snapshot = export(Path(sys.argv[1]))
snapshot["experiments"] = [
    dict(export(Path(path)), id=f"v{i}", label="Multi-turn SFT")
    for i, path in enumerate(sys.argv[2:], 2)
]
if snapshot["experiments"]:
    run = Path(sys.argv[-1])
    if (run / "comparison/settings.json").exists():
        snapshot["study"] = study(run)
    # Use the matched second-run cohort for comparisons, even if the pilot timed out.
    latest = snapshot["experiments"][-1].get("business")
    if latest and "previous" in latest["paired"]:
        pair = latest["paired"]
        snapshot["business"] = {**latest, "paired": {"base": pair["base"], "lora": pair["previous"]}}
target = Path(__file__).resolve().parents[1] / "src/grounding_desk/reports/training.json"
target.write_text(json.dumps(snapshot, ensure_ascii=False, indent=2) + "\n")
