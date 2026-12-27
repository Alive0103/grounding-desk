"""Inspect original EDD misses and replay hypothetical follow-ups in separate sandboxes."""

import sys
from collections import defaultdict

from grounding_desk.edd import EDDEvaluator, ScenarioTurn, get_scenario_by_id
from grounding_desk.runtime import GroundingDesk

RESUME, SELF, YES = "继续办理", "自行寄回", "确认提交"


def replay(evaluator, scenario, extra=()):
    desk = None

    def factory(db, authenticated_user_id, session_id):
        nonlocal desk
        desk = GroundingDesk(db, authenticated_user_id, session_id)
        return desk

    if extra:
        turns = [ScenarioTurn(turn_id=i, user_utterance=line)
                 for i, line in enumerate(extra, scenario.turns[-1].turn_id + 1)]
        scenario = scenario.model_copy(update={"turns": [*scenario.turns, *turns]})
    trace = evaluator.simulator.drive_scenario(scenario, factory, trial_index=0, seed=42)
    return desk, trace, evaluator.audit_single_trial(scenario, trace)


def diagnose(desk, scenario):
    frame = desk.env.active_frame
    if not frame:
        return "no active task", ()
    question = frame.pending_question
    slot = question.target_slot if question else None
    if RESUME in desk.issued:
        follow_up = (RESUME, SELF, YES) if slot == "return_method" else (RESUME, YES)
        return "resume/" + frame.flow_id, follow_up
    quote = frame.pending_confirmation
    if quote and quote.bound_state_version == desk.env.state_version and quote.is_unexpired():
        return "confirm/" + quote.action_name, (YES,)
    if slot == "return_method":
        return slot, (SELF, YES)
    if slot == "reason" and "不喜欢" in scenario.turns[-1].user_utterance:
        return slot, ("不喜欢", SELF, YES)
    return slot or frame.flow_id, ()


def show(scenario, desk, trace, verdict, extras=()):
    print(f"\n{scenario.scenario_id} ·", " + ".join(extras) or "original")
    replies = {t.turn_id: t.reply_text or "[silent]" for t in trace.turns}
    if extras:
        for turn in trace.turns[-len(extras):]:
            print(f"  + {turn.user_utterance} → {replies[turn.turn_id]}")
    else:
        for turn in scenario.turns:
            print(f"  T{turn.turn_id} {turn.user_utterance} → {replies.get(turn.turn_id, '[buffered]')}")
    for frame in desk.env.frame_stack:
        question, quote = frame.pending_question, frame.pending_confirmation
        pending = quote.action_name if quote else question.target_slot if question else "-"
        print(" ", frame.status.value, frame.flow_id, f"pending={pending}", frame.positive_slot_values())
    if RESUME in desk.issued:
        print("  option=继续办理")
    for w in trace.terminal_db.executed_side_effects:
        print(" ", w.order_id, w.tool_name, w.params)
    print(f"  writes={len(trace.terminal_db.executed_side_effects)} DB={verdict.terminal_db_consistent}",
          *verdict.failure_reasons or ["PASS"])


def main(ids):
    evaluator = EDDEvaluator()
    cases = [get_scenario_by_id(i) for i in ids] if ids else evaluator.scenarios
    groups = defaultdict(list)
    failed = writes = db_misses = 0
    for scenario in cases:
        desk, trace, verdict = replay(evaluator, scenario)
        if ids:
            show(scenario, desk, trace, verdict)
        if verdict.passed:
            continue
        failed += 1
        db_misses += not verdict.terminal_db_consistent
        writes += len(trace.terminal_db.executed_side_effects)
        stop, extra = diagnose(desk, scenario)
        result = "unprobed"
        if extra:
            probe, trial, check = replay(evaluator, scenario, extra)
            result = "pass" if check.passed else "miss"
            if ids:
                show(scenario, probe, trial, check, extra)
            active = probe.env.active_frame
            if (not check.passed and RESUME in probe.issued and active
                    and active.flow_id == "price_protect_check"):
                extended = (*extra, RESUME, YES)
                probe, trial, check = replay(evaluator, scenario, extended)
                result += f" → after price claim DB={check.terminal_db_consistent} EDD={check.passed}"
                if ids:
                    show(scenario, probe, trial, check, extended)
        groups[stop, result].append(scenario.scenario_id)

    print(f"\nOriginal EDD {len(cases)-failed}/{len(cases)} passed · {failed} misses "
          f"({db_misses} DB mismatches, {writes} writes among misses)")
    print("Original stop | Separate follow-up replay | Count | IDs")
    for (stop, result), keys in sorted(groups.items()):
        print(f"{stop} | {result} | {len(keys)} |", *keys)


if __name__ == "__main__":
    main(sys.argv[1:])
