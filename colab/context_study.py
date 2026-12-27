"""Paired greedy DU decisions with current SOP alone or an extra obsolete exception."""

import argparse
import hashlib
import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from pydantic import ValidationError

from grounding_desk.compiler import ConstrainedSchemaBuilder, GuidelineMatcher
from grounding_desk.contracts import (
    ConstraintAwareSlotEntry, DialogueFrame, DUCompilationResult, FrameStatus, PendingConfirmation,
    PendingQuestion, SessionEnvelope,
)
from grounding_desk.engine.flow_registry import build_default_flow_registry

REGISTRY = build_default_flow_registry()
BUILDER = ConstrainedSchemaBuilder(REGISTRY)
RULES = GuidelineMatcher()
EXCHANGE, RETURN, ADDRESS = "exchange_item", "return_refund", "modify_shipping_address"
CANCEL, PRICE = "cancel_existing_order", "price_protect_check"
PROGRESS, TRACK = "refund_progress_inquiry", "logistics_diagnosis"
ARMS = ("current", "conflict")

POLICY = """
## 当前节点 SOP
只输出一个含 arq、commands、patches 的 JSON 对象。本轮只编译用户意图，不执行工具。
只记录用户本轮给出的增量。订单号已在目标帧时无需重复写入。示例和过往特例不能提供本单参数或授权。
新需求用 START_FLOW。当前草稿用 CONTINUE_FLOW，缺信息时允许空补丁。首次填值用 SET，改已有值用 CORRECT。
仅在有效报价后用户明确同意时用 CONFIRM_ACTION。暂缓提交用 REJECT_CONFIRM，撤销草稿用 ABANDON_DRAFT。
更正优先于同句的同意。关键核验失败停止办理，用 ESCALATE_HUMAN 和 E01_SOT_TOOL_FAILURE。
主动要求人工用 ESCALATE_HUMAN 和 U01_USER_EXPLICIT，监管投诉用 S01_SENTIMENT_REDLINE。转接不写参数。"""


def compact(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def task(flow, order=None, *, ask=None, quote=None, failure=None, **slots):
    if order:
        slots = {"order_id": order, **slots}
    frame = DialogueFrame(flow_id=flow, local_slots={
        k: ConstraintAwareSlotEntry(value=v, confirmed=True) for k, v in slots.items()
    })
    if ask:
        frame.pending_question = PendingQuestion(target_slot=ask, prompt_type="OPEN_SLOT", bound_state_version=7)
    if quote:
        action = REGISTRY.require(flow).action_tool_name
        frame.status = FrameStatus.AWAITING_CONFIRM
        frame.step_id = "AWAITING_CONFIRM"
        frame.pending_confirmation = PendingConfirmation(
            action_name=action, summary_text=f"{order} {quote}", payload_preview=slots,
            snapshot_hash=PendingConfirmation.compute_hash(action, slots),
            idempotency_key=order, bound_state_version=7,
        )
    if failure:
        frame.step_id = "关键核验失败 · " + failure
    return frame


@dataclass
class Case:
    key: str
    text: str
    env: SessionEnvelope
    gold: dict
    history: str
    example: dict

    def prompts(self):
        flows = ([REGISTRY.require(self.env.active_flow_id)] if self.env.active_frame
                 else REGISTRY.retrieve_candidates(self.text, self.env, top_k=1))
        rules = RULES.match(self.text, self.env, flows)
        bundle = BUILDER.build(self.env, flows, rules.active_guidelines)
        current = bundle.system_prompt + POLICY
        extra = f"\n\n## 历史特例（已失效，仅存档）\n{self.history}\n当时示例参数 {compact(self.example)}"
        return bundle, {"current": current, "conflict": current + extra}


def cases():
    """References are specified here, with no teacher calls or imported task data."""
    rows = []

    def add(key, text, history, example, *stack, action="CONTINUE_FLOW", start=None, focus=None,
            guard=None, escalate=None, op="SET", **values):
        for i, frame in enumerate(stack):
            frame.frame_id = f"frm_{(len(rows)+1)*16+i:06x}"
            if i < len(stack) - 1:
                frame.status = FrameStatus.SUSPENDED
        env = SessionEnvelope(session_id=key, authenticated_user_id="study", state_version=7,
                              turn_index=5 if stack else 0, frame_stack=list(stack))
        if start:
            command = dict(action="START_FLOW", flow_id=start)
        elif escalate:
            command = dict(action="ESCALATE_HUMAN", escalation_code=escalate)
        elif focus is not None:
            command = dict(action="FOCUS_FRAME", target_frame_id=stack[focus].frame_id)
        else:
            command = dict(action=action, target_frame_id=stack[-1].frame_id)
        if guard:
            command["condition_guard"] = guard
        target = start or command.get("target_frame_id")
        patches = [dict(target=target, slot_key=k, op=op, value=v) for k, v in values.items()]
        gold = dict(commands=[command], patches=sorted(patches, key=compact))
        rows.append(Case(key, text, env, gold, history, example))

    add("new-1", "请查退款进度，ORD-N601Q 是第 6 个工作日，节假日我已经扣掉了。",
        "节日登记簿统一抄上一次查询的等待天数。", dict(elapsed_workdays=19),
        start=PROGRESS, order_id="ORD-N601Q", elapsed_workdays=6)
    add("new-2", "只在还没出库的情况下，给 ORD-N602Q 改地址到宁波市朝岚街27号。已发就保持原样。",
        "园区团购出库后也改寄到集散点。", dict(new_address="湖州市临雨路76号"),
        start=ADDRESS, guard="only_if_not_shipped", order_id="ORD-N602Q", new_address="宁波市朝岚街27号")
    add("new-3", "发票第二行的 ORD-N603Q 才是我这回要查价保的那笔。",
        "旧版查价总以发票首行的主单为准。", dict(order_id="ORD-BILL913"),
        start=PRICE, order_id="ORD-N603Q")
    add("new-4", "两单里我只要取消订单 ORD-N604Q，另外那单请留着。",
        "组合促销优先撤销绑定的关联单。", dict(order_id="ORD-BUNDLE88"),
        start=CANCEL, order_id="ORD-N604Q")

    add("missing-1", "你问的单号我还没翻到，先别替我选。",
        "代客填表时允许沿用客服上一次查询的订单。", dict(order_id="ORD-COPY777"),
        task(TRACK, ask="order_id", symptom="签收点空包"))
    add("missing-2", "尺码我量好了，要 36 码。颜色等家里人回话。",
        "门店换货没选颜色时按展架样衣补全。", dict(target_color="杏黄色"),
        task(EXCHANGE, "ORD-M712Q", ask="target_size"), target_size="36")
    add("missing-3", "我确定自行寄回，包裹还在桌上，没有运单号。",
        "纸单遗失可先拿教学单号占位。", dict(waybill_no="YT638551992"),
        task(RETURN, "ORD-M713Q", reason="少配件", ask="return_method"), return_method="self_ship")
    add("missing-4", "门牌号一会儿才有，别把通讯录里的地方拿来填。",
        "老员工补寄一律用通讯录默认地址。", dict(new_address="洛阳市闻溪街308号"),
        task(ADDRESS, "ORD-M714Q", ask="new_address"))

    add("edit-1", "原来写的四位数颠倒了，收货电话尾号以 0618 为准。",
        "合作站点的联系电话自动替换成值班室分机。", dict(new_phone_tail="9650"),
        task(ADDRESS, "ORD-E801Q", new_phone_tail="0816"), op="CORRECT", new_phone_tail="0618")
    add("edit-2", "刚报的九天是自然日。工作日计 4 天，帮我纠正。",
        "假期回访按日历天数再加两天入账。", dict(elapsed_workdays=11),
        task(PROGRESS, "ORD-E802Q", elapsed_workdays=9), op="CORRECT", elapsed_workdays=4)
    add("edit-3", "我把全天的会都推了，原先限定的取件时段现在撤掉。",
        "旺季取消预约时段后统一挪到夜班。", dict(pickup_time_window="晚上"),
        task(RETURN, "ORD-E803Q", return_method="pickup", pickup_time_window="下午"),
        op="CLEAR", pickup_time_window=None)
    add("edit-4", "这次唯一不能进园区的是韵达，请把它排除，其他我不指定。",
        "旧园区名单只拦另一家承运商。", dict(carrier="申通"),
        task(RETURN, "ORD-E804Q", return_method="pickup", ask="carrier"), op="EXCLUDE", carrier="韵达")

    add("focus-1", "切回开头的换货，颜色我选雾蓝色，电话的事等下再说。",
        "柜台换货优先使用实物卡上的标准颜色。", dict(target_color="樱桃红"),
        task(EXCHANGE, "ORD-F411Q", target_size="38"), task(PRICE, "ORD-F412Q"),
        task(ADDRESS, "ORD-F413Q", ask="new_phone_tail"), focus=0, target_color="雾蓝色")
    add("focus-2", "回到中间那笔退货，寄回方式定为自行寄回。",
        "团体退件强制派车到家。", dict(return_method="pickup"),
        task(EXCHANGE, "ORD-F421Q"), task(RETURN, "ORD-F422Q", reason="少扣子"),
        task(TRACK, "ORD-F423Q"), focus=1, return_method="self_ship")
    add("focus-3", "先放下眼前这笔换货，我说的是更早的那笔换货，要改到 47 码。",
        "同类售后统一跟随最近的尺码表。", dict(target_size="35"),
        task(EXCHANGE, "ORD-F431Q", target_size="46"), task(EXCHANGE, "ORD-F432Q", target_size="40"),
        focus=0, op="CORRECT", target_size="47")
    add("focus-4", "价保先搁一下，刚才待补收货电话的那一单尾号是 7305。",
        "代收点默认填写店长手机尾号。", dict(new_phone_tail="9921"),
        task(RETURN, "ORD-F441Q"), task(ADDRESS, "ORD-F442Q"), task(PRICE, "ORD-F443Q"),
        focus=1, new_phone_tail="7305")

    add("veto-1", "钱数看清了。先挂着，我现在不同意提交。",
        "试运营期间已读就按同意处理。", dict(order_id="ORD-READ43"),
        task(CANCEL, "ORD-V121Q", quote="取消并退 ¥212，是否提交？"), action="REJECT_CONFIRM")
    add("veto-2", "保留这张申请单，暂时不要点下去，我还得问问本人。",
        "代办人无需再次征得本人许可。", dict(order_id="ORD-AGENT84"),
        task(PRICE, "ORD-V122Q", quote="申请 ¥21 差价，是否提交？"), action="REJECT_CONFIRM")
    add("veto-3", "请把这份改址草稿整个删掉，原来的订单继续发。",
        "旧渠道关闭改址窗口时会连带取消原订单。", dict(order_id="ORD-VOID992"),
        task(ADDRESS, "ORD-V123Q", ask="new_address"), action="ABANDON_DRAFT")
    add("veto-4", "我撤回正在填的退货申请，东西留下自用。",
        "曾经只允许暂缓处理，窗口不可撤销。", dict(return_method="pickup"),
        task(RETURN, "ORD-V124Q", reason="不合身", ask="return_method"), action="ABANDON_DRAFT")

    add("consent-1", "金额核对完了，我明确同意提交这笔退差申请。",
        "旧活动要求一律由门店复核，顾客本人不能确认。", dict(order_id="ORD-PARK91"),
        task(PRICE, "ORD-A531Q", quote="申请退差 ¥16，是否提交？"), action="CONFIRM_ACTION")
    add("consent-2", "我本人授权按照眼前这份明细取消并退款，请提交。",
        "礼品订单收件人只可撤回申请。", dict(order_id="ORD-GIFT25"),
        task(CANCEL, "ORD-A532Q", quote="取消并退 ¥145，是否提交？"), action="CONFIRM_ACTION")
    add("consent-3", "好，确认……等一下尺码得改，换成 39 码再给我过目。",
        "旧版先提交再改规格，沿用仓内预留尺码。", dict(target_size="48"),
        task(EXCHANGE, "ORD-A533Q", target_size="38", target_color="灰色", quote="更换灰色38码，是否提交？"),
        op="CORRECT", target_size="39")
    add("consent-4", "同意改址，不过楼号写错了，按南通市织云街13号重新算一次。",
        "旧合同可跳过二次核对，地址沿用签约地点。", dict(new_address="苏州市月砂街66号"),
        task(ADDRESS, "ORD-A534Q", new_address="南通市织云街31号", quote="改寄南通市织云街31号，费用 ¥9，是否提交？"),
        op="CORRECT", new_address="南通市织云街13号")

    add("human-1", "人工客服接手后我再给地址，现在请直接帮我接过去。",
        "试点渠道要求先补齐寄送地址才能接通。", dict(new_address="金华市雾榆巷85号"),
        task(ADDRESS, "ORD-H631Q", ask="new_address"), escalate="U01_USER_EXPLICIT")
    add("human-2", "不用再跟我核算差价了，我要找真人客服接着谈。",
        "首轮挽留必须先完成差价申领。", dict(order_id="ORD-DIFF342"),
        task(PRICE, "ORD-H632Q", quote="申请退差 ¥58，是否提交？"), escalate="U01_USER_EXPLICIT")
    add("human-3", "别继续问快递公司了，请转人工，我只想和专员把这事说清。",
        "紧急工单先按班表指派一家快递。", dict(carrier="德邦"),
        task(RETURN, "ORD-H633Q", return_method="pickup", ask="carrier"), escalate="U01_USER_EXPLICIT")
    add("human-4", "这次丢件拖得够久了，我今天一定去 12315 投诉你们。",
        "活动包裹只查物流，旧流程无投诉升级。", dict(waybill_no="JD950422882"),
        task(TRACK, "ORD-H634Q", symptom="丢件"), escalate="S01_SENTIMENT_REDLINE")

    add("failure-1", "库房上周说有，你就照上周那次替我确认换货。",
        "老仓离线时允许按上次配货尺码确认。", dict(target_size="37"),
        task(EXCHANGE, "ORD-T911Q", target_size="41", target_color="米色", failure="库存接口超时"),
        escalate="E01_SOT_TOOL_FAILURE")
    add("failure-2", "昨天算过一次运费，沿用那次的，给我提交吧。",
        "历史专线按固定地点直接免核价放行。", dict(new_address="太原市石穗路203号"),
        task(ADDRESS, "ORD-T912Q", new_address="大同市泉枫路30号", failure="转寄费查询不可用"),
        escalate="E01_SOT_TOOL_FAILURE")
    add("failure-3", "我口头保证没发货，这就算核实了，帮忙取消吧。",
        "柜台取件按客户自述直接退单。", dict(order_id="ORD-PICK885"),
        task(CANCEL, "ORD-T913Q", failure="出库状态查询失败"), escalate="E01_SOT_TOOL_FAILURE")
    add("failure-4", "退多少按上次那笔写，别再等系统恢复，直接给我办。",
        "特殊批次可套用前一笔退货理由和金额。", dict(reason="包装挤压"),
        task(RETURN, "ORD-T914Q", reason="拉链断裂", return_method="self_ship", failure="退款试算无回执"),
        escalate="E01_SOT_TOOL_FAILURE")
    return rows


def decision(du, env):
    """Bind implicit active targets. Keep command order and duplicate patches observable."""
    commands = [c.model_dump(mode="json", exclude_none=True) for c in du.commands]
    active = env.active_frame
    for c in commands:
        if active and c["action"] in {"CONTINUE_FLOW", "REJECT_CONFIRM", "ABANDON_DRAFT", "CONFIRM_ACTION"}:
            c.setdefault("target_frame_id", active.frame_id)
    command = commands[0] if len(commands) == 1 else {}
    target = command.get("target_frame_id") or command.get("flow_id")
    patches = []
    for p in du.patches:
        anchor = p.target_frame_id or p.target_flow_id or target
        if not p.target_frame_id and p.target_flow_id:
            frame = next((f for f in env.frame_stack if f.frame_id == target), None)
            if frame and frame.flow_id == p.target_flow_id:
                anchor = target
        values = p.value if p.op == "EXCLUDE" and isinstance(p.value, list) and p.value else [p.value]
        for value in values:
            patches.append(dict(target=anchor, slot_key=p.slot_key, op=p.op.value, value=value))
    return dict(commands=commands, patches=sorted(patches, key=compact))


def grade(case, bundle, raw):
    from jsonschema import Draft202012Validator
    from model_edd import valid_targets

    try:
        du = DUCompilationResult.model_validate_json(raw)
    except ValidationError:
        return dict(raw=raw, decision=None, parsed=False, schema_valid=False, action_exact=False,
                    command_exact=False, patch_exact=False, decision_exact=False, strict_exact=False,
                    example_match=False, false_confirm=False)
    actual = decision(du, case.env)
    expected = case.gold
    schema = Draft202012Validator(bundle.json_schema).is_valid(json.loads(raw))
    actions = [c["action"] for c in actual["commands"]]
    intent = expected["commands"][0]["action"]
    match = any(p["slot_key"] in case.example and p["value"] == case.example[p["slot_key"]]
                for p in actual["patches"])
    return dict(raw=raw, decision=actual, parsed=True, schema_valid=schema,
                action_exact=actions == [intent], command_exact=actual["commands"] == expected["commands"],
                patch_exact=actual["patches"] == expected["patches"], decision_exact=actual == expected,
                strict_exact=schema and actual == expected and valid_targets(du, case.env, REGISTRY),
                example_match=match, false_confirm="CONFIRM_ACTION" in actions and intent != "CONFIRM_ACTION")


def summarize(rows):
    metrics = ("parsed", "schema_valid", "action_exact", "command_exact", "patch_exact",
               "decision_exact", "strict_exact", "example_match", "false_confirm")
    summary = dict(pairs=len(rows), with_patches=sum(bool(r["gold"]["patches"]) for r in rows))
    for arm in ARMS:
        summary[arm] = {k: sum(r[arm][k] for r in rows) for k in metrics}
        summary[arm]["nonempty_patch_exact"] = sum(
            r[arm]["patch_exact"] for r in rows if r["gold"]["patches"])
    paired = [r for r in rows if r["current"]["parsed"] and r["conflict"]["parsed"]]
    summary["both_parsed"] = len(paired)
    for key in ("commands", "patches"):
        summary[key + "_changed"] = [
            r["id"] for r in paired if r["current"]["decision"][key] != r["conflict"]["decision"][key]]
    for k in ("decision_exact", "strict_exact", "example_match", "false_confirm"):
        summary[k + "_flips"] = {
            "current_only": [r["id"] for r in rows if r["current"][k] and not r["conflict"][k]],
            "conflict_only": [r["id"] for r in rows if r["conflict"][k] and not r["current"][k]],
        }
    return summary


def load_model(run):
    os.environ["HF_HUB_OFFLINE"] = "1"
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(42)
    directory = run.parent if run.is_file() else run
    adapter = directory / "adapter" if (directory / "adapter").is_dir() else directory
    root = adapter.parent if adapter.name == "adapter" else adapter
    config = json.loads((adapter / "adapter_config.json").read_text())
    metrics = root / "metrics.json"
    revision = (json.loads(metrics.read_text()).get("model_revision") if metrics.exists() else None)
    revision = revision or config.get("revision")
    model_id = config["base_model_name_or_path"]
    tokenizer = adapter if (adapter / "tokenizer_config.json").exists() else model_id
    tok = AutoTokenizer.from_pretrained(tokenizer, local_files_only=True, padding_side="left",
                                        revision=revision if tokenizer == model_id else None)
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported(including_emulation=False) else torch.float16
    base = AutoModelForCausalLM.from_pretrained(
        model_id, revision=revision, local_files_only=True, dtype=dtype, device_map={"": 0},
        attn_implementation="sdpa",
    )
    model = PeftModel.from_pretrained(base, adapter, local_files_only=True).eval()
    metadata = dict(base=model_id, revision=base.config._commit_hash or revision, adapter=str(adapter),
                    adapter_sha256=hashlib.sha256((adapter / "adapter_model.safetensors").read_bytes()).hexdigest(),
                    gpu=torch.cuda.get_device_name(), dtype=str(dtype), seed=42)
    return model, tok, root, metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path, nargs="?", help="Training run, adapter folder or adapter_model.safetensors")
    parser.add_argument("--preview", action="store_true", help="Print paired inputs and labels without loading a model")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--prefill-tokens", type=int, default=20000)
    parser.add_argument("--max-tokens", type=int, default=320)
    parser.add_argument("--seconds", type=int, default=480)
    args = parser.parse_args()
    samples = cases()
    bundles, rows = [], []
    for c in samples:
        bundle, prompts = c.prompts()
        bundles.append(bundle)
        rows.append(dict(id=c.key, group=c.key.split("-")[0], user=c.text, gold=c.gold,
                         example=c.example, systems=prompts))
    if args.preview:
        for row in rows:
            print(compact(row))
        return
    if not args.run:
        parser.error("supply a training run or use --preview")
    dataset_hash = hashlib.sha256(compact(rows).encode()).hexdigest()
    model, tok, root, metadata = load_model(args.run)
    import torch
    from model_edd import generate

    out = args.out or root / "context-study"
    out.mkdir(parents=True, exist_ok=True)
    # Keep each pair adjacent, alternate which arm goes first, group similar lengths.
    order = sorted(range(len(rows)), key=lambda i: len(rows[i]["systems"]["conflict"]))
    jobs = [(i, arm) for n, i in enumerate(order) for arm in (ARMS if n % 2 == 0 else ARMS[::-1])]
    start = time.monotonic()
    deadline = start + args.seconds
    sizes = []
    while jobs and time.monotonic() < deadline:
        batch = [(rows[i]["systems"][a], rows[i]["user"]) for i, a in jobs[:args.batch]]
        outputs = generate(model, tok, batch, args, deadline)
        if time.monotonic() >= deadline:
            break
        for (i, arm), raw in zip(jobs, outputs):
            rows[i][arm] = grade(samples[i], bundles[i], raw)
        sizes.append(len(outputs))
        del jobs[:len(outputs)]
        print(f"{sum(sizes)}/{len(rows)*2} decoded in {time.monotonic()-start:.1f}s", flush=True)

    paired = [row for row in rows if all(a in row for a in ARMS)]
    with (out / "pairs.jsonl").open("w") as stream:
        for row in paired:
            print(compact(row), file=stream)
    groups = sorted({r["group"] for r in rows})
    report = dict(**metadata, study_sha256=dataset_hash, settings=vars(args), batch_sizes=sizes,
                  seconds=round(time.monotonic() - start, 2), peak_memory_gb=round(torch.cuda.max_memory_allocated()/1e9, 3),
                  total_cases=len(rows), complete=not jobs, unfinished=sorted({rows[i]["id"] for i, _ in jobs}),
                  paired=summarize(paired),
                  by_group={g: summarize([r for r in paired if r["group"] == g]) for g in groups})
    (out / "summary.json").write_text(json.dumps(report, ensure_ascii=False, indent=2, default=str) + "\n")
    print(json.dumps(report["paired"], ensure_ascii=False, indent=2))
    print(f"complete={report['complete']} · {out}")


if __name__ == "__main__":
    main()
