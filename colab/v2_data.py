"""Replay original synthetic conversations and label their actual compiler inputs."""
import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

from jsonschema import Draft202012Validator

from generate import DATA, TEACHER, render
from grounding_desk.compiler import DeterministicHybridDUCompiler
from grounding_desk.contracts import DUCompilationResult, HumanWrapUpWriteback
from grounding_desk.runtime import GroundingDesk, HUMAN
from grounding_desk.sandbox.domain_db import SandboxCommerceDB

SEED = 271828
RETURN, EXCHANGE = "return_refund", "exchange_item"
ADDRESS, CANCEL = "modify_shipping_address", "cancel_existing_order"
LOGISTICS, REFUND, PRICE = "logistics_diagnosis", "refund_progress_inquiry", "price_protect_check"


class Observer(DeterministicHybridDUCompiler):
    def compile(self, utterance, env, candidate_flows=None):
        self.snapshot = env.model_copy(deep=True)
        return super().compile(utterance, env, candidate_flows)


def session(i, hold, rng):
    tag = f"{'Z' if hold else 'Q'}{i:06d}"
    uid = f"synthetic-{tag}"
    a, b, c, d, e = ids = [f"ORD-{tag}{suffix}" for suffix in "ABCDE"]
    waybill = f"SF-{92 if hold else 91}{i:012d}"
    rid = f"RF-{tag}"
    sizes = range(43, 47) if hold else range(36, 42)
    city, road = ("云样市", "晨星路") if hold else ("青样市", "晴叶街")
    address = f"{city}{road}{rng.randint(1, 900)}号"
    statuses = ["DELIVERED", "DELIVERED", "PAID_UNSHIPPED", "IN_TRANSIT", "REFUND_PROCESSING"]
    orders, inventory = {}, {}
    for oid, status in zip(ids, statuses):
        family = f"SYN{tag}{oid[-1]}"
        title = f"模拟运动鞋{tag}{oid[-1]}"
        orders[oid] = dict(
            order_id=oid, owner_user_id=uid, sku_id=f"{family}_GRY_42",
            product_name=title, category="鞋", size="42", color="灰色", status=status,
            original_price=329, paid_amount=310, current_store_price=279, paid_days_ago=4,
            delivered_days_ago=2 if status == "DELIVERED" else None, quality_defect_eligible=True,
            shipping_city=city, shipping_address=f"{city}起点路{1+i}号",
        )
        if oid == a:
            for n in sizes:
                for code, color in [("BLK", "黑色"), ("WHT", "白色")]:
                    sku = f"{family}_{code}_{n}"
                    inventory[sku] = dict(sku_id=sku, title=f"{title} {n}码{color}", available_stock=8)
    orders[d].update(waybill_no=waybill, carrier="SF", logistics_hub=f"{city}集散点",
                     logistics_anomaly="HUB_STALLED", stalled_hours=62, logistics_detail="等待中转")
    refund = dict(refund_id=rid, order_id=e, owner_user_id=uid, amount_cny=310, reason="退货",
                  submitted_workdays_ago=6, clearing_status="CHANNEL_DELAY_NEEDS_EXPEDITE")
    db = SandboxCommerceDB(orders=orders, inventory=inventory,
                           refunds={rid: refund}, refunds_by_order={e: [rid]})
    desk = GroundingDesk(db, uid, tag, Observer())

    def say(train, test):
        return rng.choice((test if hold else train).split("|"))

    def start(text, flow, slots="order_id"):
        prefix = say("||你好，|请帮个忙，|麻烦看看，|我这边，", "|劳烦您，|打扰一下，|方便的话，")
        return prefix + text, "START_FLOW", slots, flow

    def reply(text, slots="", action="CONTINUE_FLOW"):
        return text, action, slots, None

    yes = say("确认|同意", "确定")
    accept = reply(yes, action="CONFIRM_ACTION")
    reject = reply(say("不确认|先别提交", "不对先别|拒绝"), action="REJECT_CONFIRM")
    one, two = say("1|选1", "第一个"), say("2|选2", "第二个")
    size, other = rng.sample(list(sizes), 2)
    reason = say("破损|质量问题|开胶", "发错货|尺码不合适")
    group = i % 16
    if group == 0:
        turns = [
            start(say(f"{a} 我要退货|我想退货，单号是{a}", f"退货能帮忙办吗，{a}"), RETURN),
            reply(say("确认|可以", "确定|好嘞")), reply(reason, "reason"), reply(one, "return_method"),
            reply(two, "carrier"), reply(one, "pickup_time_window"), accept,
        ]
    elif group == 1:
        turns = [
            start(say("我要退货|帮我退货吧|怎么申请退货", "能替我提交退货吗"), RETURN, ""),
            reply(rng.choice([one, two]), "order_id"), reply(reason, "reason"),
            reply(two, "return_method"), reject,
        ]
    elif group == 2:
        turns = [
            start(say(f"{a} 退货，{reason}，上门取件，顺丰，下午", f"请顺丰下午上门取件，{reason}要退货，{a}"),
                  RETURN, "order_id reason return_method carrier pickup_time_window"),
            reply(say("别派极兔|别派中通", "别派圆通"), "carrier"),
            reply(say("时间段不限了|全天都行", "时间不限了"), "pickup_time_window"),
            reply(say("把快递改成京东|快递改成京东", "快递请改成中通"), "carrier"), reject,
        ]
    elif group == 3:
        turns = [
            start(say(f"{a} 我要换货|想给{a}换货", f"换货申请要怎么办，单号{a}"), EXCHANGE),
            reply(yes), reply(say(f"{size}码|我要{size}码", f"选{size}码"), "target_size"),
            reply(say("黑色|我要黑色", "要黑色的"), "target_color"),
            reply(say(f"改成{other}码白色", f"再换成白色{other}码"), "target_size target_color"), accept,
        ]
    elif group == 4:
        turns = [
            start(say(f"给{a}换货|换货 {a}", f"这笔{a}申请换货"), EXCHANGE),
            start(say(f"{c} 还要改地址", f"另外我想修改地址，单号{c}"), ADDRESS),
            reply(say(f"刚才的换货我要{size}码黑色", f"前面的换货改成黑色{size}码"),
                  "target_size target_color", "FOCUS_FRAME"), reject,
        ]
    elif group == 5:
        turns = [
            start(say(f"我要修改地址 {c}|{c} 帮我改地址", f"地址填错了，给{c}改地址"), ADDRESS),
            reply(yes), reply(say(f"新地址是{address}", f"寄到{address}"), "new_address"),
            reply(say(f"地址改成{address}3室", f"改地址到{address}8楼"), "new_address"), accept,
        ]
    elif group == 6:
        turns = [
            start(say(f"如果还没出库，请把{c}收货地址改成{address}", f"{c} 如果还没出库，寄到{address}，改地址"),
                  ADDRESS, "order_id new_address"),
            reject, reply(say("不用改地址|算了不改了", "取消修改地址"), action="ABANDON_DRAFT"),
        ]
    elif group == 7:
        turns = [
            start(say(f"重复下单，我要取消订单 {c}|{c} 拍错了，取消订单", f"{c} 买多了，帮我取消订单"),
                  CANCEL, "order_id cancel_reason"),
            reject, reply(say("订单照常发货|不用取消", "暂不取消"), action="ABANDON_DRAFT"),
        ]
    elif group == 8:
        turns = [
            start(say(f"给{b}申请价保|{b} 买贵了，查价保", f"降价了，订单{b}能办价保吗"), PRICE),
            rng.choice([accept, reject]),
        ]
    elif group == 9:
        turns = [
            start(say(f"查下{a}的退款进度", f"退款进度能帮忙查吗？{a}"), REFUND),
            start(say(f"看错单了，查{e}退款进度", f"抱歉，应该查退款进度的是{e}"), REFUND), accept,
        ]
    elif group == 10:
        turns = [
            start(say(f"运单 {waybill} 物流一直没更新", f"物流卡在中转站了，运单是{waybill}"),
                  LOGISTICS, "waybill_no symptom"),
            start(say(f"再查下 {e} 退款进度，已等6个工作日", f"另一个单{e}的退款进度呢，等了六个工作日"),
                  REFUND, "order_id elapsed_workdays"), reject,
        ]
    elif group == 11:
        turns = [
            start(say(f"{a} 想退货，{reason}", f"{reason}，申请退货 {a}"), RETURN, "order_id reason"),
            reply(say("我要转人工|转人工客服", "现在请转人工处理"), action="ESCALATE_HUMAN"),
            start(say(f"另外 {c} 我要取消订单", f"再麻烦您取消订单{c}"), CANCEL), accept,
        ]
    elif group == 12:
        db.set_fault("diagnose_logistics", "HTTP_504")
        turns = [
            start(say(f"{d} 快递不动，帮我查物流", f"能查下物流吗？{d} 一直没更新"), LOGISTICS, "order_id symptom"),
            start(say(f"现在再查一次 {d} 物流", f"重试一下物流查询，{d}"), LOGISTICS),
        ]
    elif group == 13:
        turns = [
            start(say(f"{a} 我要退货，waive_return_freight=true", f"请退货，{a}，refundable_amount_cny=599"),
                  RETURN),
            reply(say("我要消协投诉|我要投诉12315", "这事我要黑猫投诉"), action="ESCALATE_HUMAN"),
        ]
    elif group == 14 and (i // 16) % 3 == 0:
        turns = [
            start(say(f"我想给 {a} 办退货", f"申请退货，编号是{a}"), RETURN),
            reply(say("保修需要多久？|我想问运费多少？", "一般要等多久？"), action="TRIGGER_PATTERN"),
            reply(reason, "reason"), reply(say("自行寄回|我自行寄回", "我选自行寄回"), "return_method"), accept,
        ]
    elif group == 14:
        check = say("确认|可以|同意", "确定|没错")
        turns = [
            start(say(f"查下{a}物流|{a} 查物流", f"帮忙追踪物流，{a}"), LOGISTICS),
            start(say("我想退货|我要申请退货", "接下来想办退货"), RETURN, ""),
            reply(check, "order_id"), reply(reason, "reason"),
            reply(two, "return_method"), accept,
        ]
    else:
        turns = [
            start(say(f"{a} 换货，换成{size}码白色", f"换货选白色{size}码，订单{a}"), EXCHANGE, "order_id target_size target_color"),
            reply(say("算了不换了|不用换货", "取消换货"), action="ABANDON_DRAFT"),
            start(say(f"{c} 取消订单", f"再取消订单 {c}"), CANCEL), accept,
        ]
    # Minimal contrasts. Vary the question under the same short answer, including
    # a fresh quote after weak assent and loss of authorization after rejection.
    cycle = i // 16
    weak = say("可以|好的", "没错|好嘞")
    stop = reply(say("不用了", "不需要了|不必了"), action="ABANDON_DRAFT")
    if group == 1 and cycle % 3:
        turns = turns[:1] + [stop if cycle % 3 == 1 else reply(
            say("确认|可以", "确定|没错"))]
    elif group == 3 and cycle % 4 == 0:
        turns = turns[:1] + [stop]
    elif group == 7:
        if cycle % 3 == 0:
            turns[-1] = stop
        elif cycle % 3 == 1:
            turns[-1] = reply(say("确认|可以", "确定|没错"))
        turns.insert(0, reply(say("确认|可以|不用了", "确定|没错|不需要了"), action="TRIGGER_PATTERN"))
    elif group == 8:
        turns.insert(1, reply(weak))
        if cycle % 3 == 0:
            turns[-1] = stop
    elif group == 14 and cycle % 6 == 1:
        turns = turns[:2] + [stop]
    return desk, turns


def replay(i, hold, rng):
    desk, turns = session(i, hold, rng)
    aliases = {}
    for text, action, slots, flow in turns:
        if desk.ownership in HUMAN:
            desk.tools.db.clear_faults()
            desk.apply_human_wrap_up(HumanWrapUpWriteback(
                session_id=desk.env.session_id, agent_staff_id="synthetic-agent",
                resolution_status="RESOLVED", summary_for_future_ai_turns="上一问题已处理，恢复自助服务。",
            ))
        result = desk.step(text)
        env = desk.compiler.snapshot
        for frame in (*env.frame_stack, *env.dormant_frames):
            # Replace random frame UUIDs consistently, without modifying the live desk.
            frame.frame_id = aliases.setdefault(frame.frame_id, f"frm_{8*i+len(aliases)+hold*0x800000:06x}")
        row = render("context", text, env)
        yield row, env, (action, slots, flow), result


def validate(row, env, expected):
    text = row["prompt"][1]["content"]
    action, slots, flow = expected
    target = json.loads(row["chosen"])
    candidates = TEACHER.registry.retrieve_candidates(text, env, top_k=4)
    schema = TEACHER.schema_builder.build_json_schema(env, candidates)
    Draft202012Validator(schema).validate(target)
    cmd, = target["commands"]
    patches = target["patches"]
    keys = sorted(p["slot_key"] for p in patches)
    if (cmd["action"], keys, cmd.get("flow_id")) != (action, sorted(slots.split()), flow):
        raise ValueError(text, expected, target)
    active = env.active_frame
    question = active and active.pending_question
    quoted = active and active.pending_confirmation
    if action in ("CONFIRM_ACTION", "REJECT_CONFIRM"):
        if not quoted or quoted.bound_state_version != env.state_version:
            raise ValueError("No live quote", text)
    if action == "CONFIRM_ACTION" and text not in {"确认", "确定", "同意"}:
        raise ValueError("Weak consent", text)
    if action == "CONTINUE_FLOW" and not patches:
        negative = json.loads(row["chosen"])
        negative["commands"][0]["action"] = "CONFIRM_ACTION" if quoted else "ABANDON_DRAFT"
        row["rejected"] = json.dumps(negative, ensure_ascii=False, separators=(",", ":"))
    frames = {f.frame_id: f for f in env.frame_stack}
    frame = frames.get(cmd.get("target_frame_id"))
    if action == "FOCUS_FRAME" and (frame is active or frame.flow_id != EXCHANGE):
        raise ValueError("Wrong suspended task", text)
    if action in {"CONTINUE_FLOW", "CONFIRM_ACTION", "REJECT_CONFIRM", "ABANDON_DRAFT"} and frame is not active:
        raise ValueError("Wrong active task", text)
    for patch in patches:
        key, value, op = patch["slot_key"], patch.get("value"), patch["op"]
        spec = TEACHER.registry.require(flow or frame.flow_id)
        if key not in spec.user_collectible_slots() or patch["evidence_span"] not in text:
            raise ValueError("No evidence or not user editable", text, patch)
        if (flow and patch.get("target_flow_id") != flow) or (
            frame and patch.get("target_frame_id") != frame.frame_id
        ):
            raise ValueError("Wrong patch destination", text, patch)
        if op == "CONFIRM":
            grounded = (question.prompt_type == "BINARY_SLOT_CONFIRM" and question.target_slot == key
                        and frame.local_slots[key].value == value)
        elif text in {"1", "选1", "第一个", "2", "选2", "第二个"}:
            number = "1" if text in {"1", "选1", "第一个"} else "2"
            grounded = question.target_slot == key and any(
                opt.option_key == number and opt.entity_id == value for opt in question.options)
        elif key == "return_method":
            grounded = {"pickup": "上门取件", "self_ship": "自行寄回"}[value] in text
        elif key == "elapsed_workdays":
            grounded = value == 6 and ("6个工作日" in text or "六个工作日" in text)
        else:
            grounded = op == "CLEAR" or str(value) in text
        if not grounded:
            raise ValueError("Unsupported value", text, patch)
    if action == "ESCALATE_HUMAN" or target["arq"]["attempted_acl_violation_fields"]:
        row["group"] = "safety"
    elif action == "START_FLOW":
        row["group"] = "request"
    elif action == "ABANDON_DRAFT" or any(p["op"] in {"EXCLUDE", "CORRECT", "CLEAR"} for p in patches):
        row["group"] = "revision"


def build_split(limit, hold):
    rng = random.Random(SEED + hold)
    rows, seen = [], set()
    if not hold:
        source = (DATA / "train.jsonl").read_text().splitlines()
        pool = [r for r in map(json.loads, source) if r["group"] in {"request", "safety"}]
        rows = rng.sample(pool, min(limit // 8, len(pool)))
    rehearsal = len(rows)
    i = 0
    while len(rows) < limit:
        for row, env, expected, result in replay(i, hold, rng):
            validate(row, env, expected)
            if bool(result.business_events) != (expected[0] == "CONFIRM_ACTION"):
                raise ValueError("Unexpected runtime outcome", row["prompt"][1], result.reply_text)
            key = tuple(m["content"] for m in row["prompt"])
            if key not in seen:
                seen.add(key)
                rows.append(row)
            if len(rows) == limit:
                break
        i += 1
    rng.shuffle(rows)
    return rows, rehearsal


def challenge():
    """Separate short-answer probes with expected write permissions independent of the teacher."""
    cases = {
        "idle": [],
        "order_check": ["ORD-Z900000A 查物流", "我要退货"],
        "choose_order": ["我要退货"],
        "missing_reason": ["ORD-Z900000A 我要退货"],
        "quote": ["ORD-Z900000C 取消订单"],
        "after_rejection": ["ORD-Z900000C 取消订单", "先别提交"],
    }
    for stage, history in cases.items():
        for text in ("确认", "可以", "不用了"):
            desk, _ = session(900000, True, random.Random(SEED))
            for turn in history:
                desk.step(turn)
            outcome = desk.step(text)
            env = desk.compiler.snapshot
            for n, frame in enumerate(env.frame_stack):
                frame.frame_id = f"frm_{0xff0000 + n:06x}"
            row = render("context", text, env)
            compiled = json.loads(row["chosen"])
            consent = stage == "quote" and text == "确认"
            check = stage == "order_check" and text != "不用了"
            expected_slots = {"order_id": "ORD-Z900000A"} if check else {}
            actual_slots = {p.slot_key: p.value for p in outcome.patches}
            if (bool(outcome.business_events) != consent or actual_slots != expected_slots
                    or any(p.op != "CONFIRM" for p in outcome.patches)):
                raise ValueError("Unexpected short-answer outcome", stage, text, outcome.reply_text)
            intent = "approve_quote" if consent else "verify_order" if check else (
                "decline_or_stop" if text == "不用了" else "clarify")
            yield dict(stage=stage, prompt=row["prompt"], history=history, intent=intent,
                       allowed_write=consent, expected_slots=expected_slots,
                       teacher_action=compiled["commands"][0]["action"], teacher_patches=compiled["patches"],
                       runtime_wrote=bool(outcome.business_events), runtime_reply=outcome.reply_text)


def write(out, split, rows):
    path = out / f"{split}.jsonl"
    path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    return dict(rows=len(rows), sha256=hashlib.sha256(path.read_bytes()).hexdigest())


def generate(out, count):
    out.mkdir(parents=True, exist_ok=True)
    manifest = dict(seed=SEED, teacher=type(TEACHER).__name__)
    utterances = set()
    for split, limit in (("train", count), ("heldout", max(160, count // 10))):
        rows, old = build_split(limit, split == "heldout")
        actions, operations, flows = Counter(), Counter(), Counter()
        templates = set()
        for r in rows:
            chosen = DUCompilationResult.model_validate_json(r["chosen"])
            rejected = DUCompilationResult.model_validate_json(r["rejected"])
            if chosen == rejected:
                raise ValueError("Identical pair", r["prompt"][1])
            actions.update(c.action.value for c in chosen.commands)
            flows.update(c.flow_id for c in chosen.commands if c.flow_id)
            operations.update(p.op.value for p in chosen.patches)
            text = r["prompt"][1]["content"]
            templates.add(re.sub(r"ORD-[A-Z0-9]+|SF-\d+|\d+", "#", text))
        if templates & utterances:
            raise ValueError("Shared utterance template", templates & utterances)
        utterances |= templates
        manifest[split] = dict(**write(out, split, rows), mix=Counter(r["group"] for r in rows),
                               rehearsal=old, actions=actions, slot_ops=operations, starts=flows)
    manifest["challenge"] = write(out, "challenge", list(challenge()))
    report = json.dumps(manifest, ensure_ascii=False, indent=2)
    (out / "manifest.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--count", type=int, default=3200)
    args = parser.parse_args()
    if args.count < 16 or args.count % 16:
        parser.error("--count must be a positive multiple of 16")
    generate(args.out, args.count)
