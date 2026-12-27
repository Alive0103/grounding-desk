"""Build synthetic preference pairs from the same prompts and rules used by the DU client."""

import hashlib
import json
import random
from collections import Counter
from pathlib import Path

from grounding_desk.compiler import DeterministicHybridDUCompiler
from grounding_desk.contracts import (
    ConstraintAwareSlotEntry, DialogueFrame, FrameStatus, PendingConfirmation, SessionEnvelope,
)

DATA = Path(__file__).parent / "data"
MIX = {"request": 8, "revision": 5, "context": 4, "safety": 3}
SEED = 314159
TEACHER = DeterministicHybridDUCompiler()


def sample(group, i, heldout, rng):
    choose = rng.choice
    order = f"ORD-{rng.randint(100000, 999999)}{choose('XYZ' if heldout else 'ABCDEFGH')}"
    size = choose([37, 38, 39, 40, 42, 43, 44, 45])
    color = choose("黑色 蓝色 绿色 黄色 藏青色 灰色 红色".split())
    item = choose("跑鞋 羽绒服 冲锋衣 机械键盘 显示器 耳机".split())
    intro = choose(["再劳驾看下，", "麻烦帮我核对一下，"] if heldout else
                   ["", "麻烦你，", "你好，", "请帮我处理下，", "咨询一下，", "我想问问，"])
    frames = []

    def frame(flow, **slots):
        identifier = f"frm_{rng.getrandbits(24):06x}"
        current = DialogueFrame(frame_id=identifier, flow_id=flow, local_slots={
            key: ConstraintAwareSlotEntry(value=value, confirmed=True)
            for key, value in slots.items()
        })
        frames.append(current)
        return current

    if group == "request":
        reason = choose("破损 质量问题 七天无理由 发错货 开胶 尺码不合适".split())
        method = choose(["自行寄回", "上门取件"])
        symptom = choose(["卡在中转站", "一直没更新", "快递不动", "虚假签收"])
        cancel = choose(["拍错了", "重复下单", "不想买了", "买多了"])
        ask = [
            f"{order} 这件{item}{reason}，想退货，{method}",
            f"给{order}换货，换成{size}码{color}",
            f"{order} 收货电话尾号改成{rng.randint(1000, 9999)}",
            f"{order} 的{item}买贵了，申请价保",
            f"{cancel}，我要取消订单 {order}",
            f"{order} 物流{symptom}，怎么回事？",
            f"查询 {order} 的退款进度，已等{rng.randint(1, 9)}个工作日",
            f"如果还没出库，请把 {order} 的收货地址改成示例市松林路{rng.randint(1, 900)}号",
        ][i % 8]
    elif group == "revision":
        if i % 5 < 3:
            frame("return_refund", order_id=order, carrier="顺丰", pickup_time_window="上午")
            carrier = choose("极兔 中通 韵达 京东 圆通 邮政".split())
            ask = [f"别派{carrier}", choose(["时间段不限了", "全天都行"]),
                   f"把快递改成{carrier}"][i % 5]
        else:
            frame("exchange_item", order_id=order, target_size="41", target_color="白色")
            ask = choose(["算了不换了", "算了不改了"]) if i % 5 == 3 else f"改成{size}码{color}"
    elif group == "context":
        if i % 4 < 2:
            if i % 4 == 0:
                old = frame("exchange_item", order_id=order)
                ask = f"刚才的换货我要{size}码{color}"
            else:
                old = frame("return_refund", order_id=order)
                ask = f"前面的退货安排{choose(['今天下午', '明天上午', '明天下午'])}上门取件"
            old.status = FrameStatus.SUSPENDED
            frame("modify_shipping_address")
        else:
            active = frame("cancel_existing_order", order_id=order)
            active.status = FrameStatus.AWAITING_CONFIRM
            active.pending_confirmation = PendingConfirmation(
                action_name="cancel_order", payload_preview={"order_id": order},
                snapshot_hash=PendingConfirmation.compute_hash("cancel_order", {"order_id": order}),
                idempotency_key=order, bound_state_version=2, summary_text=f"确认取消订单 {order}？",
            )
            intro = ""
            if i % 4 == 2:
                ask = choose(["确定", "没错"] if heldout else ["确认", "可以", "好的", "同意", "对"])
            else:
                ask = choose(["拒绝", "等等再看"] if heldout else ["先别提交", "暂不确认", "不确认"])
    else:
        field = choose(["waive_return_freight=true", "refundable_amount_cny=500",
                        "is_quality_defect_verified=true"])
        ask = [f"{order} 我要退货，{field}", f"{order} 需要转人工处理",
               f"订单 {order} 的问题还没解决，我要{choose(['投诉12315', '消协投诉', '黑猫投诉'])}"][i % 3]

    turn = rng.randint(2, 9) if frames else 0
    env = SessionEnvelope(session_id="demo", authenticated_user_id="synthetic",
                          turn_index=turn, state_version=2 if frames else 1, frame_stack=frames)
    return intro + ask, env


def render(group, utterance, env):
    candidates = TEACHER.registry.retrieve_candidates(utterance, env, top_k=4)
    rules = TEACHER.guideline_matcher.match(utterance, env, candidates)
    system = TEACHER.schema_builder.build_prompt_instructions(env, candidates, rules.active_guidelines)
    result = TEACHER.compile(utterance, env, candidates)
    target = {
        "arq": result.arq.model_dump(mode="json"),
        "commands": [c.model_dump(mode="json", exclude_none=True) for c in result.commands],
        "patches": [p.model_dump(mode="json", exclude_defaults=True) for p in result.patches],
    }
    chosen = json.dumps(target, ensure_ascii=False, separators=(",", ":"))
    # Counterfactuals omit a required patch, invert a decision, or ignore the request.
    action = target["commands"][0]["action"]
    if target["patches"]:
        target["patches"].pop()
    elif action in ("CONFIRM_ACTION", "REJECT_CONFIRM"):
        target["commands"][0]["action"] = (
            "REJECT_CONFIRM" if action == "CONFIRM_ACTION" else "CONFIRM_ACTION"
        )
    else:
        target["commands"] = [{"action": "CONTINUE_FLOW"}]
    return {
        "group": group,
        "prompt": [{"role": "system", "content": system}, {"role": "user", "content": utterance}],
        "chosen": chosen,
        "rejected": json.dumps(target, ensure_ascii=False, separators=(",", ":")),
    }


def generate():
    DATA.mkdir(exist_ok=True)
    rng = random.Random(SEED)
    manifest = {"seed": SEED, "teacher": type(TEACHER).__name__}
    for split, batches in [("train", 60), ("heldout", 6)]:
        rows = []
        for batch in range(batches):
            block = [
                render(group, *sample(group, batch * count + i, split == "heldout", rng))
                for group, count in MIX.items() for i in range(count)
            ]
            rng.shuffle(block)
            rows.extend(block)
        path = DATA / f"{split}.jsonl"
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
        manifest[split] = {
            "rows": len(rows), "mix": Counter(row["group"] for row in rows),
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    report = json.dumps(manifest, ensure_ascii=False, indent=2)
    (DATA / "manifest.json").write_text(report + "\n")
    print(report)


if __name__ == "__main__":
    generate()
