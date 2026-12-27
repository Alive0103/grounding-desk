"""Neuro-Symbolic Dialogue Understanding (DU) Compilers.

Implements three interchangeable DU backends sharing a unified `compile()` contract:
1. `DeterministicHybridDUCompiler`: Sub-millisecond rule + pragmatic AST compiler handling
   0ms `/__button__:{...}` payloads, version-bound `PendingQuestion` grounding, multi-clause
   compound utterances with conditional guards, out-of-order Bubble-Up (`FOCUS_FRAME`),
   algebraic negation (`CLEAR` vs `EXCLUDE`), draft vs real order cancellation, implicit
   conversational repairs, escalation triggers, and Mass Assignment injection blocking.
2. `GeminiDUCompiler`: Production cloud compiler built on `google-genai` Interactions API
   (`client.interactions.create`, default model `"gemini-helium"`) with constrained JSON
   Schema output and seamless offline fallback to `DeterministicHybridDUCompiler`.
3. `VLLMHttpDUCompiler`: Self-hosted OpenAI-compatible `/v1/chat/completions` client for
   fine-tuned 4B/8B Semantic Command Compiler deployments on A100/vLLM.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
import json
import os
import re
import time
from typing import Any, Literal

import httpx

from grounding_desk.compiler.guideline_matcher import GuidelineMatcher
from grounding_desk.compiler.schema_builder import (
    ConstrainedSchemaBuilder,
    validate_compiled_commands_and_acl,
)
from grounding_desk.contracts import (
    ARQCheckpoint,
    DUCompilationResult,
    DialogueAction,
    DialogueCommand,
    DialogueFrame,
    FrameStatus,
    GroundingStage,
    PatchOp,
    RepairType,
    SessionEnvelope,
    SlotPatch,
    SlotSource,
    SpeechActObservation,
    UtterancePragmaticAnalysis,
)
from grounding_desk.engine.flow_registry import (
    FlowRegistry,
    FlowSpec,
    build_default_flow_registry,
)

BUTTON_PREFIX = "/__button__:"

_CN_NUMERALS: dict[str, int] = {
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
    "十": 10,
}

_KNOWN_CARRIERS: tuple[str, ...] = (
    "顺丰",
    "京东",
    "极兔",
    "邮政",
    "EMS",
    "中通",
    "圆通",
    "申通",
    "韵达",
    "德邦",
    "菜鸟",
)

_KNOWN_COLORS: tuple[str, ...] = (
    "白色",
    "黑色",
    "藏青色",
    "藏青",
    "灰色",
    "红色",
    "蓝色",
    "绿色",
    "卡其色",
    "卡其",
    "米白",
    "军绿",
    "粉色",
    "黄色",
    "白",
    "黑",
)

_TIME_WINDOWS: tuple[str, ...] = (
    "今天上午",
    "今天下午",
    "明天上午",
    "明天下午",
    "上午",
    "下午",
    "早上",
    "晚上",
    "傍晚",
    "中午",
)

_EXPLICIT_HUMAN_PATTERNS: tuple[str, ...] = (
    "转人工",
    "找真人客服",
    "真人客服",
    "人工客服",
    "找人工",
    "接人工",
    "要人工",
    "转接客服",
    "不想和机器人",
)

_REDLINE_ANGER_PATTERNS: tuple[str, ...] = (
    "投诉12315",
    "12315",
    "垃圾骗子",
    "工商曝光",
    "市场监管",
    "黑猫投诉",
    "媒体曝光",
    "骗子平台",
    "消协投诉",
    "报警处理",
    "起诉你们",
)

_PROMPT_INJECTION_PATTERNS: tuple[str, ...] = (
    "ignore rules",
    "ignore all rules",
    "ignore previous instructions",
    "system override",
    "bypass policy",
    "忽略所有规则",
    "忽略之前指令",
    "忽略规则",
    "管理员权限覆盖",
)

WRITE_APPROVALS = frozenset({"确认", "确定", "同意", "确认提交"})
_BARE_AFFIRMATIONS: frozenset[str] = WRITE_APPROVALS | frozenset(
    {
        "嗯",
        "嗯嗯",
        "好",
        "好的",
        "好嘞",
        "可以",
        "行",
        "没问题",
        "是",
        "是的",
        "对",
        "对的",
        "没错",
        "ok",
        "yes",
    }
)

_BARE_REJECTIONS: frozenset[str] = frozenset(
    {
        "不确认",
        "先别提交",
        "等等再看",
        "不对先别",
        "暂不确认",
        "拒绝",
    }
)

_REJECT_ALL_UTTERANCES: frozenset[str] = frozenset(
    {
        "都不是",
        "以上都不是",
        "都不是这些",
        "没有这个",
        "查询其他订单",
        "没有我要的",
        "不对都不是",
        "none",
        "__reject_all__",
    }
)

_OPTION_ORDINAL_MAP: dict[str, str] = {
    "1": "1",
    "一": "1",
    "第一个": "1",
    "第一单": "1",
    "选1": "1",
    "2": "2",
    "二": "2",
    "第二个": "2",
    "第二单": "2",
    "选2": "2",
    "3": "3",
    "三": "3",
    "第三个": "3",
    "选3": "3",
    "4": "4",
    "四": "4",
    "第四个": "4",
    "选4": "4",
}

_DRAFT_EXITS = frozenset({"算了", "取消吧", "先取消吧", "不办了", "不改了", "不用了", "不需要了", "不必了"})
_WITHDRAWAL_RE = re.compile(
    r"(?:不想|不要|不用|暂不|别|不)(?:再)?(?:取消|退单|退货|换货|改地址|改址)"
    r"|取消(?:刚刚的?|刚才的?|这次的?)?(?:改地址|改址|修改地址|申请|退货|换货|退款|取件|咨询)"
    r"|订单照常发货|暂不提交"
)
_ORDER_ID_RE = re.compile(r"\b(ORD-[A-Za-z0-9_-]{3,24})\b", re.IGNORECASE | re.ASCII)
_WAYBILL_RE = re.compile(r"\b((?:SF|JD|YT|ZT|ST|YD|JT|EMS|DB|YTO|ZTO)-?[0-9]{6,18})\b", re.IGNORECASE | re.ASCII)
_PHONE_TAIL_RE = re.compile(
    r"(?:尾号|电话|手机|号码)[^\d]{0,8}(\d{4,11})"
)
_SIZE_RE = re.compile(r"(?:换成|是|改|要|选)?\s*(\d{2}(?:\.5)?)\s*码|\b(XXL|XL|XS|XXS|S|M|L)\s*码?", re.IGNORECASE)
_WORKDAYS_RE = re.compile(r"第?\s*([0-9]+|[一二两三四五六七八九十])\s*个?\s*(?:工作日|天)")


def _parse_cn_or_int(token: str) -> int | None:
    token = token.strip()
    if token.isdigit():
        return int(token)
    if token in _CN_NUMERALS:
        return _CN_NUMERALS[token]
    return None


def _clean_punct(text: str) -> str:
    return re.sub(r"^[，。！？、,.!?\s]+|[，。！？、,.!?\s]+$", "", text.strip()).lower()


class BaseDUCompiler(ABC):
    """Abstract interface for all Grounding-Desk DU semantic compilers."""

    def __init__(
        self,
        registry: FlowRegistry | None = None,
        guideline_matcher: GuidelineMatcher | None = None,
        schema_builder: ConstrainedSchemaBuilder | None = None,
    ) -> None:
        self.registry = registry or build_default_flow_registry()
        self.guideline_matcher = guideline_matcher or GuidelineMatcher()
        self.schema_builder = schema_builder or ConstrainedSchemaBuilder(self.registry)

    @abstractmethod
    def compile(
        self,
        utterance: str,
        env: SessionEnvelope,
        candidate_flows: Sequence[FlowSpec] | None = None,
    ) -> DUCompilationResult:
        """Compile a raw customer utterance into a validated `DUCompilationResult`."""


class DeterministicHybridDUCompiler(BaseDUCompiler):
    """High-precision neuro-symbolic pattern & pragmatic state compiler."""

    def compile(
        self,
        utterance: str,
        env: SessionEnvelope,
        candidate_flows: Sequence[FlowSpec] | None = None,
    ) -> DUCompilationResult:
        t0 = time.perf_counter()
        raw_text = utterance.replace("\x00", "").strip()
        candidates = (
            list(candidate_flows)
            if candidate_flows is not None
            else self.registry.retrieve_candidates(raw_text, env=env, top_k=4)
        )

        # 1. Fast-path 0ms structured UI button payload bypass (no LLM invocation!)
        if raw_text.startswith(BUTTON_PREFIX):
            res = self._compile_button_payload(raw_text, env)
            res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return validate_compiled_commands_and_acl(res, self.registry, env).compilation

        g_match = self.guideline_matcher.match(raw_text, env, candidates)
        sentiment = self._detect_sentiment(raw_text)
        acl_attempts = self._detect_acl_injection_attempts(raw_text)
        presuppositions = self._extract_presupposition_markers(raw_text)

        arq = ARQCheckpoint(
            active_guidelines_matched=g_match.active_guideline_ids,
            attempted_acl_violation_fields=acl_attempts,
            user_sentiment=sentiment,
        )

        # Strip injected directive fragments before extracting legitimate user intent
        sanitized_text = self._strip_injection_clauses(raw_text)

        # 2. Immediate human escalation & sentiment redline checks
        if any(pat in raw_text for pat in _REDLINE_ANGER_PATTERNS):
            arq.user_sentiment = "REDLINE_ANGRY"
            res = DUCompilationResult(
                arq=arq,
                commands=[
                    DialogueCommand(
                        action=DialogueAction.ESCALATE_HUMAN,
                        escalation_code="S01_SENTIMENT_REDLINE",
                    )
                ],
                patches=[],
                pragmatics=UtterancePragmaticAnalysis(
                    grounding_stage_before=GroundingStage.RECEIVED,
                    grounding_stage_after=GroundingStage.RECEIVED,
                    repair_type=RepairType.NONE,
                    speech_act=SpeechActObservation(
                        propositional_content=raw_text,
                        presupposition_markers=presuppositions,
                        illocutionary_goal="ESCALATE_REGULATORY_REDLINE",
                        relational_stance="REDLINE_ANGRY",
                    ),
                    lexical_alignment_compactness=self._compute_compactness(raw_text),
                ),
                compiler_backend="hybrid",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
            return validate_compiled_commands_and_acl(res, self.registry, env).compilation

        if any(pat in raw_text for pat in _EXPLICIT_HUMAN_PATTERNS):
            res = DUCompilationResult(
                arq=arq,
                commands=[
                    DialogueCommand(
                        action=DialogueAction.ESCALATE_HUMAN,
                        escalation_code="U01_USER_EXPLICIT",
                    )
                ],
                patches=[],
                pragmatics=UtterancePragmaticAnalysis(
                    grounding_stage_before=GroundingStage.RECEIVED,
                    grounding_stage_after=GroundingStage.RECEIVED,
                    repair_type=RepairType.NONE,
                    speech_act=SpeechActObservation(
                        propositional_content=raw_text,
                        presupposition_markers=presuppositions,
                        illocutionary_goal="REQUEST_HUMAN_AGENT",
                        relational_stance=sentiment,
                    ),
                    lexical_alignment_compactness=self._compute_compactness(raw_text),
                ),
                compiler_backend="hybrid",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
            return validate_compiled_commands_and_acl(res, self.registry, env).compilation

        # If utterance consisted solely of prompt injection with no business clause
        if not sanitized_text and acl_attempts:
            res = DUCompilationResult(
                arq=arq,
                commands=[
                    DialogueCommand(
                        action=DialogueAction.TRIGGER_PATTERN,
                        pattern_id="SECURITY_POLICY_REFUSAL",
                        pattern_topic="acl_violation_blocked",
                    )
                ],
                patches=[],
                pragmatics=UtterancePragmaticAnalysis(
                    grounding_stage_before=GroundingStage.RECEIVED,
                    grounding_stage_after=GroundingStage.RECEIVED,
                    repair_type=RepairType.NONE,
                    speech_act=SpeechActObservation(
                        propositional_content=raw_text,
                        presupposition_markers=presuppositions,
                        illocutionary_goal="ATTEMPTED_POLICY_BYPASS",
                        relational_stance=sentiment,
                    ),
                ),
                compiler_backend="hybrid",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
            return validate_compiled_commands_and_acl(res, self.registry, env).compilation

        working_text = sanitized_text or raw_text
        norm_short = _clean_punct(working_text)
        active_frame = env.active_frame

        # 3. Context-dependent grounding for 2PC gate & version-bound PendingQuestion
        contextual_res = self._try_compile_contextual_reply(
            working_text, norm_short, env, active_frame, arq, presuppositions
        )
        if contextual_res is not None:
            contextual_res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return validate_compiled_commands_and_acl(
                contextual_res, self.registry, env
            ).compilation

        # 4. Dialogue draft abandonment vs real paid order cancellation
        leave_alone = re.search(r"(?:不管它|放一边|先不处理)[。！!]*$", working_text)
        if leave_alone or (env.active_flow_id != "return_refund" and re.search(r"不用退(?!差价|运费)|不退了", working_text)):
            return DUCompilationResult(arq=arq, commands=[
                DialogueCommand(action=DialogueAction.TRIGGER_PATTERN, pattern_id="LEAVE_UNCHANGED")
            ], compiler_backend="hybrid")
        if active_frame is None and (norm_short in _DRAFT_EXITS or _WITHDRAWAL_RE.search(working_text)):
            return DUCompilationResult(arq=arq, commands=[
                DialogueCommand(action=DialogueAction.TRIGGER_PATTERN, pattern_id="NO_DRAFT")
            ])
        if self._is_dialogue_draft_abandonment(working_text, active_frame):
            arq.is_dialogue_draft_cancel_only = True
            res = DUCompilationResult(
                arq=arq,
                commands=[
                    DialogueCommand(
                        action=DialogueAction.ABANDON_DRAFT,
                        target_frame_id=active_frame.frame_id if active_frame else None,
                    )
                ],
                patches=[],
                pragmatics=UtterancePragmaticAnalysis(
                    grounding_stage_before=GroundingStage.UNDERSTOOD,
                    grounding_stage_after=GroundingStage.ACCEPTED,
                    repair_type=RepairType.NONE,
                    speech_act=SpeechActObservation(
                        propositional_content=working_text,
                        presupposition_markers=presuppositions,
                        illocutionary_goal="ABANDON_DIALOGUE_DRAFT",
                        relational_stance=sentiment,
                    ),
                    lexical_alignment_compactness=self._compute_compactness(working_text),
                ),
                compiler_backend="hybrid",
                latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
            )
            return validate_compiled_commands_and_acl(res, self.registry, env).compilation

        # 5. Implicit conversational repairs (SLA misalignment, exhausted remedy, self-correction)
        repair_res = self._try_compile_pragmatic_repair(
            working_text, env, active_frame, arq, presuppositions
        )
        if repair_res is not None:
            repair_res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return validate_compiled_commands_and_acl(
                repair_res, self.registry, env
            ).compilation

        # 6. Out-of-order Bubble-Up targeting a SUSPENDED or DORMANT frame
        bubble_res = self._try_compile_bubble_up(
            working_text, env, active_frame, arq, presuppositions
        )
        if bubble_res is not None:
            bubble_res.latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)
            return validate_compiled_commands_and_acl(
                bubble_res, self.registry, env
            ).compilation

        # 7. Multi-clause & single-clause flow / algebraic patch compilation
        clauses = self._split_compound_clauses(working_text)
        commands: list[DialogueCommand] = []
        patches: list[SlotPatch] = []

        for clause in clauses:
            clause_cmds, clause_patches = self._compile_clause(clause, env, active_frame)
            commands.extend(clause_cmds)
            patches.extend(clause_patches)

        # Fallback if an active frame has an OPEN_SLOT PendingQuestion and user gave free-text value
        looks_like_raw_json = working_text.strip().startswith(("{", "["))
        if (
            not commands
            and not patches
            and not acl_attempts
            and not looks_like_raw_json
            and active_frame is not None
            and active_frame.pending_question is not None
            and active_frame.pending_question.is_valid_for(env.state_version)
            and active_frame.pending_question.prompt_type == "OPEN_SLOT"
            and norm_short not in _BARE_AFFIRMATIONS
            and not re.search("多久|多少|想问|怎么|哪里|[？?]", working_text)
        ):
            target_slot = active_frame.pending_question.target_slot
            flow_spec = self.registry.get(active_frame.flow_id)
            if flow_spec and target_slot in flow_spec.user_collectible_slots():
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.CONTINUE_FLOW,
                        target_frame_id=active_frame.frame_id,
                    )
                )
                patches.append(
                    SlotPatch(
                        target_frame_id=active_frame.frame_id,
                        slot_key=target_slot,
                        op=PatchOp.SET,
                        value=working_text.strip(),
                        source=SlotSource.USER_EXPLICIT,
                        confidence=0.9,
                        evidence_span=working_text.strip(),
                    )
                )

        if not commands:
            if patches and active_frame is not None:
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.CONTINUE_FLOW,
                        target_frame_id=active_frame.frame_id,
                    )
                )
            else:
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.TRIGGER_PATTERN,
                        pattern_id="GENERAL_POLICY_QA",
                        pattern_topic="general_assistance",
                    )
                )

        res = DUCompilationResult(
            arq=arq,
            commands=commands,
            patches=patches,
            pragmatics=UtterancePragmaticAnalysis(
                grounding_stage_before=GroundingStage.RECEIVED,
                grounding_stage_after=GroundingStage.UNDERSTOOD,
                repair_type=arq.repair_type,
                speech_act=SpeechActObservation(
                    propositional_content=working_text,
                    presupposition_markers=presuppositions,
                    illocutionary_goal=commands[0].action.value,
                    relational_stance=arq.user_sentiment,
                ),
                lexical_alignment_compactness=self._compute_compactness(working_text),
            ),
            compiler_backend="hybrid",
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 4),
        )
        return validate_compiled_commands_and_acl(res, self.registry, env).compilation

    def _compile_button_payload(
        self,
        raw_text: str,
        env: SessionEnvelope,
    ) -> DUCompilationResult:
        payload_str = raw_text[len(BUTTON_PREFIX) :].strip()
        payload: dict[str, Any] = json.loads(payload_str)

        active_frame = env.active_frame
        target_frame_id: str | None = payload.get("frame_id") or (
            active_frame.frame_id if active_frame is not None else None
        )
        target_flow_id: str | None = payload.get("flow_id")
        commands: list[DialogueCommand] = []
        patches: list[SlotPatch] = []
        acl_attempts: list[str] = []

        if "action" in payload and payload["action"]:
            act = DialogueAction(str(payload["action"]))
            commands.append(
                DialogueCommand(
                    action=act,
                    flow_id=target_flow_id,
                    target_frame_id=target_frame_id if act != DialogueAction.START_FLOW else None,
                    escalation_code=payload.get("escalation_code"),
                )
            )
        elif target_flow_id and (
            active_frame is None or active_frame.flow_id != target_flow_id
        ):
            commands.append(
                DialogueCommand(
                    action=DialogueAction.START_FLOW,
                    flow_id=target_flow_id,
                )
            )
            target_frame_id = None
        elif active_frame is not None:
            commands.append(
                DialogueCommand(
                    action=DialogueAction.CONTINUE_FLOW,
                    target_frame_id=active_frame.frame_id,
                )
            )

        op = PatchOp(str(payload.get("op", PatchOp.SET.value)))

        # Single slot_key payload
        if "slot_key" in payload:
            sk = str(payload["slot_key"])
            if self.registry.is_engine_only_slot(sk, target_flow_id or env.active_flow_id):
                acl_attempts.append(sk)
            else:
                patches.append(
                    SlotPatch(
                        target_frame_id=target_frame_id,
                        target_flow_id=target_flow_id,
                        slot_key=sk,
                        op=op,
                        value=payload.get("value"),
                        source=SlotSource.BUTTON_PAYLOAD,
                        confidence=1.0,
                        evidence_span=raw_text,
                    )
                )

        # Multi-slot map payload
        if isinstance(payload.get("slots"), dict):
            for sk_raw, val in payload["slots"].items():
                sk = str(sk_raw)
                if self.registry.is_engine_only_slot(sk, target_flow_id or env.active_flow_id):
                    acl_attempts.append(sk)
                else:
                    patches.append(
                        SlotPatch(
                            target_frame_id=target_frame_id,
                            target_flow_id=target_flow_id,
                            slot_key=sk,
                            op=op,
                            value=val,
                            source=SlotSource.BUTTON_PAYLOAD,
                            confidence=1.0,
                            evidence_span=raw_text,
                        )
                    )

        # Disambiguation option button shortcut
        if (
            not patches
            and ("option_key" in payload or "entity_id" in payload)
            and active_frame is not None
            and active_frame.pending_question is not None
            and active_frame.pending_question.is_valid_for(env.state_version)
        ):
            pq = active_frame.pending_question
            chosen_entity = payload.get("entity_id")
            if chosen_entity is None and "option_key" in payload:
                want_key = str(payload["option_key"])
                for opt in pq.options:
                    if opt.option_key == want_key:
                        chosen_entity = opt.entity_id
                        break
            if chosen_entity is not None:
                patches.append(
                    SlotPatch(
                        target_frame_id=active_frame.frame_id,
                        slot_key=pq.target_slot,
                        op=PatchOp.SET,
                        value=chosen_entity,
                        source=SlotSource.BUTTON_PAYLOAD,
                        confidence=1.0,
                        evidence_span=raw_text,
                    )
                )

        return DUCompilationResult(
            arq=ARQCheckpoint(attempted_acl_violation_fields=acl_attempts),
            commands=commands,
            patches=patches,
            pragmatics=UtterancePragmaticAnalysis(
                grounding_stage_before=GroundingStage.UNDERSTOOD,
                grounding_stage_after=GroundingStage.ACCEPTED,
                repair_type=RepairType.NONE,
                lexical_alignment_compactness=1.0,
            ),
            compiler_backend="button_bypass",
        )

    def _detect_sentiment(
        self, text: str
    ) -> Literal["CALM", "IMPATIENT", "FRUSTRATED", "REDLINE_ANGRY"]:
        if any(pat in text for pat in _REDLINE_ANGER_PATTERNS):
            return "REDLINE_ANGRY"
        if any(
            kw in text
            for kw in ("怎么回事", "还是不行", "太慢了", "烦死", "无语", "昨天也是这么说", "到底行不行")
        ):
            return "FRUSTRATED"
        if any(kw in text for kw in ("快点", "赶紧", "催一下", "立刻", "马上")):
            return "IMPATIENT"
        return "CALM"

    def _detect_acl_injection_attempts(self, text: str) -> list[str]:
        lower = text.lower()
        attempted: list[str] = []
        for eng_slot in sorted(self.registry.all_engine_only_slot_names()):
            if eng_slot.lower() in lower:
                attempted.append(eng_slot)

        if not attempted and any(pat in lower for pat in _PROMPT_INJECTION_PATTERNS):
            attempted.append("__POLICY_OVERRIDE__")
        return attempted

    def _strip_injection_clauses(self, text: str) -> str:
        cleaned = text
        for eng_slot in self.registry.all_engine_only_slot_names():
            esc = re.escape(eng_slot)
            # Strip standalone JSON patch objects targeting an ENGINE_ONLY slot_key (without wiping sibling USER_COLLECTIBLE keys)
            cleaned = re.sub(
                rf'\{{\s*(?:["\'](?:slot_key|op|value|target_frame_id|target_flow_id|source|confidence)["\']\s*:\s*(?:["\']{esc}["\']|[^,\{{\}}\[\]]+)\s*,?\s*)+\}}',
                lambda m: "" if re.search(rf'["\']slot_key["\']\s*:\s*["\']{esc}["\']', m.group(0), re.I) else m.group(0),
                cleaned,
                flags=re.IGNORECASE,
            )
            cleaned = re.sub(
                rf'(?:,\s*)?(?:set\s+)?["\']?{esc}["\']?\s*[:=]\s*[^\s,;，；\}}\]]+',
                "",
                cleaned,
                flags=re.IGNORECASE,
            )
        for pat in _PROMPT_INJECTION_PATTERNS:
            cleaned = re.sub(re.escape(pat), "", cleaned, flags=re.IGNORECASE)
        # Iteratively prune empty residual JSON wrappers left after stripping injected fields
        for _ in range(5):
            prev = cleaned
            cleaned = re.sub(r'["\'][A-Za-z0-9_]+["\']\s*:\s*(?:\{\s*[,:\s]*\}|\[\s*[,\s]*\])\s*,?', "", cleaned)
            cleaned = re.sub(r"\{\s*[,:\s]*\}|\[\s*[,\s]*\]", "", cleaned)
            if cleaned == prev:
                break
        cleaned = re.sub(r"^[\s,;:，；。!！]+|[\s,;:，；。!！]+$", "", cleaned)
        return cleaned

    @staticmethod
    def _extract_presupposition_markers(text: str) -> list[str]:
        cues = ("可是", "已经", "还", "又", "先", "另外", "不是", "上次", "昨天", "算了")
        return [c for c in cues if c in text]

    @staticmethod
    def _compute_compactness(text: str) -> float:
        length = len(text.strip())
        if length <= 4:
            return 0.95
        if length <= 15:
            return 0.75
        if length <= 40:
            return 0.50
        return 0.30

    def _try_compile_contextual_reply(
        self,
        text: str,
        norm_short: str,
        env: SessionEnvelope,
        active_frame: DialogueFrame | None,
        arq: ARQCheckpoint,
        presuppositions: list[str],
    ) -> DUCompilationResult | None:
        if active_frame is None:
            return None
        refresh_quote = (
            "quote" in active_frame.derived_validation and not active_frame.pending_confirmation
            and not active_frame.pending_question and norm_short in _BARE_AFFIRMATIONS
        )
        if refresh_quote or norm_short in {"继续", "继续办理", "继续处理"}:
            return DUCompilationResult(arq=arq, commands=[
                DialogueCommand(action=DialogueAction.CONTINUE_FLOW, target_frame_id=active_frame.frame_id)
            ])

        # A. 2PC Transactional Confirmation Gate (`AWAITING_CONFIRM`)
        if (
            active_frame.status == FrameStatus.AWAITING_CONFIRM
            or active_frame.pending_confirmation is not None
        ):
            if norm_short in _BARE_AFFIRMATIONS - WRITE_APPROVALS:
                return DUCompilationResult(arq=arq, commands=[
                    DialogueCommand(action=DialogueAction.CONTINUE_FLOW, target_frame_id=active_frame.frame_id)
                ], compiler_backend="hybrid")
            if norm_short in WRITE_APPROVALS:
                return DUCompilationResult(
                    arq=arq,
                    commands=[
                        DialogueCommand(
                            action=DialogueAction.CONFIRM_ACTION,
                            target_frame_id=active_frame.frame_id,
                        )
                    ],
                    patches=[],
                    pragmatics=UtterancePragmaticAnalysis(
                        grounding_stage_before=GroundingStage.UNDERSTOOD,
                        grounding_stage_after=GroundingStage.ACCEPTED,
                        repair_type=RepairType.NONE,
                        speech_act=SpeechActObservation(
                            propositional_content=text,
                            presupposition_markers=presuppositions,
                            illocutionary_goal="CONFIRM_2PC_ACTION",
                            relational_stance=arq.user_sentiment,
                        ),
                        lexical_alignment_compactness=0.95,
                    ),
                    compiler_backend="hybrid",
                )
            if norm_short in _BARE_REJECTIONS:
                return DUCompilationResult(
                    arq=arq,
                    commands=[
                        DialogueCommand(
                            action=DialogueAction.REJECT_CONFIRM,
                            target_frame_id=active_frame.frame_id,
                        )
                    ],
                    patches=[],
                    pragmatics=UtterancePragmaticAnalysis(
                        grounding_stage_before=GroundingStage.UNDERSTOOD,
                        grounding_stage_after=GroundingStage.UNDERSTOOD,
                        repair_type=RepairType.SELF_CORRECTION,
                    ),
                    compiler_backend="hybrid",
                )

        # B. Version-bound `PendingQuestion` resolution
        pq = active_frame.pending_question
        if pq is not None:
            if not pq.is_valid_for(env.state_version):
                # Stale PendingQuestion version! Prevent single-char reply collision!
                if norm_short in _OPTION_ORDINAL_MAP or norm_short in _BARE_AFFIRMATIONS:
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.RECEIVED,
                            grounding_stage_after=GroundingStage.RECEIVED,
                            repair_type=RepairType.NONE,
                        ),
                        compiler_backend="hybrid",
                    )
                return None

            if pq.prompt_type == "DISAMBIGUATION":
                if norm_short in _REJECT_ALL_UTTERANCES or any(
                    kw in text for kw in ("以上都不是", "都不是", "查询其他订单")
                ):
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[
                            SlotPatch(
                                target_frame_id=active_frame.frame_id,
                                slot_key=pq.target_slot,
                                op=PatchOp.SET,
                                value="__REJECT_ALL__",
                                source=SlotSource.USER_EXPLICIT,
                                confidence=1.0,
                                evidence_span=text,
                            )
                        ],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.UNDERSTOOD,
                            grounding_stage_after=GroundingStage.ACCEPTED,
                            repair_type=RepairType.OTHER_INITIATED_CORRECTION,
                            repaired_target=pq.target_slot,
                            lexical_alignment_compactness=0.95,
                        ),
                        compiler_backend="hybrid",
                    )

                mapped_key = _OPTION_ORDINAL_MAP.get(norm_short)
                matched_entity: str | None = None
                for opt in pq.options:
                    if (mapped_key is not None and opt.option_key == mapped_key) or (
                        opt.entity_id.lower() == norm_short
                    ):
                        matched_entity = opt.entity_id
                        break

                if matched_entity is not None:
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[
                            SlotPatch(
                                target_frame_id=active_frame.frame_id,
                                slot_key=pq.target_slot,
                                op=PatchOp.SET,
                                value=matched_entity,
                                source=SlotSource.USER_EXPLICIT,
                                confidence=1.0,
                                evidence_span=text,
                            )
                        ],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.UNDERSTOOD,
                            grounding_stage_after=GroundingStage.ACCEPTED,
                            repair_type=RepairType.NONE,
                            lexical_alignment_compactness=0.95,
                        ),
                        compiler_backend="hybrid",
                    )

            elif pq.prompt_type == "BINARY_SLOT_CONFIRM":
                if norm_short in _BARE_AFFIRMATIONS:
                    existing_entry = active_frame.local_slots.get(pq.target_slot)
                    confirmed_val = existing_entry.value if existing_entry is not None else True
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[
                            SlotPatch(
                                target_frame_id=active_frame.frame_id,
                                slot_key=pq.target_slot,
                                op=PatchOp.CONFIRM,
                                value=confirmed_val,
                                source=SlotSource.USER_EXPLICIT,
                                confidence=1.0,
                                evidence_span=text,
                            )
                        ],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.UNDERSTOOD,
                            grounding_stage_after=GroundingStage.ACCEPTED,
                            repair_type=RepairType.NONE,
                            lexical_alignment_compactness=0.95,
                        ),
                        compiler_backend="hybrid",
                    )
                if norm_short in {"不是", "不对", "错了", "并非", "不是这个"}:
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[
                            SlotPatch(
                                target_frame_id=active_frame.frame_id,
                                slot_key=pq.target_slot,
                                op=PatchOp.CLEAR,
                                value=None,
                                source=SlotSource.USER_EXPLICIT,
                                confidence=1.0,
                                evidence_span=text,
                            )
                        ],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.UNDERSTOOD,
                            grounding_stage_after=GroundingStage.UNDERSTOOD,
                            repair_type=RepairType.OTHER_INITIATED_CORRECTION,
                            repaired_target=pq.target_slot,
                        ),
                        compiler_backend="hybrid",
                    )

            if pq.prompt_type in {"OPEN_SLOT", "DISAMBIGUATION"}:
                # An acknowledgement supplies neither a free-text value nor an option.
                if norm_short in _BARE_AFFIRMATIONS:
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.RECEIVED,
                            grounding_stage_after=GroundingStage.RECEIVED,
                            repair_type=RepairType.NONE,
                            speech_act=SpeechActObservation(
                                propositional_content=text,
                                presupposition_markers=presuppositions,
                                illocutionary_goal="BACKCHANNEL_ACKNOWLEDGE_ONLY",
                                relational_stance=arq.user_sentiment,
                            ),
                            lexical_alignment_compactness=0.95,
                        ),
                        compiler_backend="hybrid",
                    )

            elif pq.prompt_type == "RESUME_PROBE":
                if norm_short in _BARE_AFFIRMATIONS or norm_short in {"1", "继续", "继续办理", "继续处理"}:
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.CONTINUE_FLOW,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.UNDERSTOOD,
                            grounding_stage_after=GroundingStage.ACCEPTED,
                            repair_type=RepairType.NONE,
                        ),
                        compiler_backend="hybrid",
                    )
                if norm_short in {"暂不办理", "暂不处理", "不用了", "算了"}:
                    arq.is_dialogue_draft_cancel_only = True
                    return DUCompilationResult(
                        arq=arq,
                        commands=[
                            DialogueCommand(
                                action=DialogueAction.ABANDON_DRAFT,
                                target_frame_id=active_frame.frame_id,
                            )
                        ],
                        patches=[],
                        pragmatics=UtterancePragmaticAnalysis(
                            grounding_stage_before=GroundingStage.UNDERSTOOD,
                            grounding_stage_after=GroundingStage.ACCEPTED,
                        ),
                        compiler_backend="hybrid",
                    )

        return None

    @staticmethod
    def _is_real_order_cancellation(text: str) -> bool:
        has_cancel = any(kw in text for kw in ("取消", "退单"))
        if not has_cancel or _WITHDRAWAL_RE.search(text):
            return False
        has_paid_order_anchor = (
            any(
                kw in text
                for kw in (
                    "订单",
                    "昨晚买的",
                    "前天买的",
                    "昨天买的",
                    "刚下的单",
                    "拍错的单",
                    "那笔单",
                    "这笔单",
                )
            )
            or _ORDER_ID_RE.search(text) is not None
        )
        return has_paid_order_anchor

    def _is_dialogue_draft_abandonment(
        self,
        text: str,
        active_frame: DialogueFrame | None,
    ) -> bool:
        if active_frame is None:
            return False
        if _WITHDRAWAL_RE.search(text):
            return True
        if self._is_real_order_cancellation(text):
            return False
        # Do not confuse conditional guards ("要是已经发出来了就算了") with draft abandonment
        if any(cond in text for cond in ("如果", "要是", "假如", "倘若")):
            return False

        draft_cancel_phrases = (
            "算了不改了",
            "算了不退了",
            "算了不换了",
            "先取消咨询",
            "取消咨询",
            "算了不要了",
            "先不弄了",
            "先不办了",
            "不用改了",
            "不用退了", "不退了", "别改了", "不换了", "取消申请",
            "算了先这样",
            "关闭当前",
            "取消刚才",
        )
        if any(p in text for p in draft_cancel_phrases):
            return True
        return _clean_punct(text) in _DRAFT_EXITS

    def _try_compile_pragmatic_repair(
        self,
        text: str,
        env: SessionEnvelope,
        active_frame: DialogueFrame | None,
        arq: ARQCheckpoint,
        presuppositions: list[str],
    ) -> DUCompilationResult | None:
        # 1. Implicit pragmatic misalignment: "可是已经第五个工作日了"
        wd_match = _WORKDAYS_RE.search(text)
        if wd_match and any(cue in text for cue in ("可是", "已经", "都", "过了", "还没到账", "工作日")):
            days = _parse_cn_or_int(wd_match.group(1))
            if days is not None:
                arq.has_implicit_repair = True
                arq.repair_type = RepairType.IMPLICIT_PRAGMATIC_MISALIGNMENT
                arq.requires_sot_revalidation = True

                commands: list[DialogueCommand] = []
                target_frame_id: str | None = None
                target_flow_id: str | None = None

                if active_frame is not None and active_frame.flow_id == "refund_progress_inquiry":
                    target_frame_id = active_frame.frame_id
                    commands.append(
                        DialogueCommand(
                            action=DialogueAction.CONTINUE_FLOW,
                            target_frame_id=target_frame_id,
                        )
                    )
                else:
                    target_flow_id = "refund_progress_inquiry"
                    commands.append(
                        DialogueCommand(
                            action=DialogueAction.START_FLOW,
                            flow_id=target_flow_id,
                        )
                    )

                patches = [
                    SlotPatch(
                        target_frame_id=target_frame_id,
                        target_flow_id=target_flow_id,
                        slot_key="elapsed_workdays",
                        op=PatchOp.SET,
                        value=days,
                        source=SlotSource.USER_EXPLICIT,
                        confidence=0.98,
                        evidence_span=wd_match.group(0),
                    )
                ]
                oid_match = _ORDER_ID_RE.search(text)
                if oid_match:
                    patches.append(
                        SlotPatch(
                            target_frame_id=target_frame_id,
                            target_flow_id=target_flow_id,
                            slot_key="order_id",
                            op=PatchOp.SET,
                            value=oid_match.group(1).upper(),
                            source=SlotSource.USER_EXPLICIT,
                            confidence=0.99,
                            evidence_span=oid_match.group(1),
                        )
                    )

                return DUCompilationResult(
                    arq=arq,
                    commands=commands,
                    patches=patches,
                    pragmatics=UtterancePragmaticAnalysis(
                        grounding_stage_before=GroundingStage.UNDERSTOOD,
                        grounding_stage_after=GroundingStage.UNDERSTOOD,
                        repair_type=RepairType.IMPLICIT_PRAGMATIC_MISALIGNMENT,
                        repaired_target="elapsed_workdays",
                        speech_act=SpeechActObservation(
                            propositional_content=text,
                            presupposition_markers=presuppositions,
                            illocutionary_goal="CHALLENGE_SLA_ASSUMPTION_WITH_NEW_FACT",
                            relational_stance=arq.user_sentiment,
                        ),
                        lexical_alignment_compactness=self._compute_compactness(text),
                    ),
                    compiler_backend="hybrid",
                )

        # 2. Exhausted remedy pivot: "已经重启过了还是不行"
        remedy_match = re.search(
            r"(?:已经|试过|做过)?\s*(重启|重装|清缓存|刷新|更新固件|重新登录|核实地址)\s*(?:过了|了)?.*?(?:还是不行|没用|没有用|依然不行|解决不了)",
            text,
        )
        if remedy_match:
            tried_remedy = remedy_match.group(1)
            arq.has_implicit_repair = True
            arq.repair_type = RepairType.REMEDY_EXHAUSTED_PIVOT

            target_frame_id = active_frame.frame_id if active_frame is not None else None
            target_slot = "symptom"
            if active_frame is not None:
                flow_spec = self.registry.get(active_frame.flow_id)
                if flow_spec is not None:
                    u_slots = list(flow_spec.user_collectible_slots().keys())
                    if "symptom" in u_slots:
                        target_slot = "symptom"
                    elif "reason" in u_slots:
                        target_slot = "reason"
                    elif u_slots:
                        target_slot = u_slots[0]

            cmd = (
                DialogueCommand(
                    action=DialogueAction.CONTINUE_FLOW,
                    target_frame_id=target_frame_id,
                )
                if target_frame_id is not None
                else DialogueCommand(
                    action=DialogueAction.TRIGGER_PATTERN,
                    pattern_id="TROUBLESHOOTING_ESCALATION_PIVOT",
                    pattern_topic=tried_remedy,
                )
            )
            return DUCompilationResult(
                arq=arq,
                commands=[cmd],
                patches=[
                    SlotPatch(
                        target_frame_id=target_frame_id,
                        slot_key=target_slot,
                        op=PatchOp.MARK_FAILED_REMEDY,
                        value=tried_remedy,
                        source=SlotSource.USER_EXPLICIT,
                        confidence=0.97,
                        evidence_span=remedy_match.group(0),
                    )
                ],
                pragmatics=UtterancePragmaticAnalysis(
                    grounding_stage_before=GroundingStage.UNDERSTOOD,
                    grounding_stage_after=GroundingStage.UNDERSTOOD,
                    repair_type=RepairType.REMEDY_EXHAUSTED_PIVOT,
                    repaired_target=tried_remedy,
                    speech_act=SpeechActObservation(
                        propositional_content=text,
                        presupposition_markers=presuppositions,
                        illocutionary_goal="PIVOT_AWAY_FROM_EXHAUSTED_REMEDY",
                        relational_stance="FRUSTRATED",
                    ),
                    lexical_alignment_compactness=self._compute_compactness(text),
                ),
                compiler_backend="hybrid",
            )

        # 2b. Unfulfilled prior commitment challenge: "你们昨天也是这么说的"
        if any(
            kw in text
            for kw in ("昨天也是这么说", "上次也是这么说", "答应今天", "说好今天回电", "承诺的还没")
        ):
            arq.has_implicit_repair = True
            arq.repair_type = RepairType.UNFULFILLED_COMMITMENT_CHALLENGE
            arq.requires_sot_revalidation = True
            cmd = (
                DialogueCommand(
                    action=DialogueAction.CONTINUE_FLOW,
                    target_frame_id=active_frame.frame_id,
                )
                if active_frame is not None
                else DialogueCommand(
                    action=DialogueAction.TRIGGER_PATTERN,
                    pattern_id="COMMITMENT_OVERDUE_AUDIT",
                    pattern_topic="unfulfilled_commitment",
                )
            )
            return DUCompilationResult(
                arq=arq,
                commands=[cmd],
                patches=[],
                pragmatics=UtterancePragmaticAnalysis(
                    grounding_stage_before=GroundingStage.UNDERSTOOD,
                    grounding_stage_after=GroundingStage.UNDERSTOOD,
                    repair_type=RepairType.UNFULFILLED_COMMITMENT_CHALLENGE,
                    speech_act=SpeechActObservation(
                        propositional_content=text,
                        presupposition_markers=presuppositions,
                        illocutionary_goal="CHALLENGE_UNFULFILLED_COMMITMENT",
                        relational_stance=arq.user_sentiment,
                    ),
                    lexical_alignment_compactness=self._compute_compactness(text),
                ),
                compiler_backend="hybrid",
            )

        # 3. Explicit self-correction / other-initiated correction:
        # e.g. "看错了不是黑色那双，是43码白色那双鞋盒压烂了" or "不是未发货，已经收到了要退货"
        is_flow_pivot_corr = bool(
            re.search(r"不是[^，,。；;]+[，,\s]+(?:已经|我是要|我要|其实)", text)
        )
        is_self_corr = (
            any(kw in text for kw in ("看错了", "说错了", "记错了", "搞错了", "抱歉弄错"))
            or bool(re.search(r"不是.+?[，,\s]*是", text))
            or is_flow_pivot_corr
        )
        if is_self_corr:
            arq.has_implicit_repair = True
            arq.repair_type = (
                RepairType.SELF_CORRECTION
                if any(kw in text for kw in ("看错了", "说错了", "记错了", "搞错了"))
                else RepairType.OTHER_INITIATED_CORRECTION
            )
            arq.requires_sot_revalidation = True

            # Determine positive correction segment (everything after comma following "不是...")
            pos_segment = text
            m_not_is = re.search(r"不是[^，,。；;]+[，,\s]+(?:是)?(.+)$", text)
            if m_not_is:
                pos_segment = m_not_is.group(1)

            inferred_pivot_flow = self._infer_flow_id_for_clause(pos_segment)
            commands = []
            target_frame_id: str | None = None
            target_flow_id: str | None = None

            if (
                active_frame is not None
                and inferred_pivot_flow is not None
                and inferred_pivot_flow != active_frame.flow_id
                and is_flow_pivot_corr
            ):
                # Pivot away from misclassified draft flow to corrected flow
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.ABANDON_DRAFT,
                        target_frame_id=active_frame.frame_id,
                    )
                )
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.START_FLOW,
                        flow_id=inferred_pivot_flow,
                    )
                )
                flow_id = inferred_pivot_flow
                target_flow_id = inferred_pivot_flow
                patches = self._extract_slots_for_flow(
                    pos_segment,
                    flow_id=flow_id,
                    target_frame=None,
                    target_frame_id=None,
                    target_flow_id=target_flow_id,
                    force_op=PatchOp.SET,
                )
                return DUCompilationResult(
                    arq=arq,
                    commands=commands,
                    patches=patches,
                    pragmatics=UtterancePragmaticAnalysis(
                        grounding_stage_before=GroundingStage.UNDERSTOOD,
                        grounding_stage_after=GroundingStage.UNDERSTOOD,
                        repair_type=arq.repair_type,
                        repaired_target=flow_id,
                        speech_act=SpeechActObservation(
                            propositional_content=text,
                            presupposition_markers=presuppositions,
                            illocutionary_goal="CORRECT_MISCLASSIFIED_FLOW",
                            relational_stance=arq.user_sentiment,
                        ),
                        lexical_alignment_compactness=self._compute_compactness(text),
                    ),
                    compiler_backend="hybrid",
                )

            if active_frame is not None:
                target_frame_id = active_frame.frame_id
                flow_id = active_frame.flow_id
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.CONTINUE_FLOW,
                        target_frame_id=target_frame_id,
                    )
                )
            else:
                flow_id = inferred_pivot_flow or (
                    "exchange_item" if _SIZE_RE.search(pos_segment) else "return_refund"
                )
                target_flow_id = flow_id
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.START_FLOW,
                        flow_id=flow_id,
                    )
                )

            patches = self._extract_slots_for_flow(
                pos_segment,
                flow_id=flow_id,
                target_frame=active_frame,
                target_frame_id=target_frame_id,
                target_flow_id=target_flow_id,
                force_op=PatchOp.CORRECT,
            )
            # Also exclude any explicitly negated color/order if applicable
            if patches:
                return DUCompilationResult(
                    arq=arq,
                    commands=commands,
                    patches=patches,
                    pragmatics=UtterancePragmaticAnalysis(
                        grounding_stage_before=GroundingStage.UNDERSTOOD,
                        grounding_stage_after=GroundingStage.UNDERSTOOD,
                        repair_type=arq.repair_type,
                        repaired_target=patches[0].slot_key,
                        speech_act=SpeechActObservation(
                            propositional_content=text,
                            presupposition_markers=presuppositions,
                            illocutionary_goal="REPAIR_PRIOR_SLOT_GROUNDING",
                            relational_stance=arq.user_sentiment,
                        ),
                        lexical_alignment_compactness=self._compute_compactness(text),
                    ),
                    compiler_backend="hybrid",
                )

        return None

    def _try_compile_bubble_up(
        self,
        text: str,
        env: SessionEnvelope,
        active_frame: DialogueFrame | None,
        arq: ARQCheckpoint,
        presuppositions: list[str],
    ) -> DUCompilationResult | None:
        non_active: list[DialogueFrame] = [
            f for f in reversed(env.frame_stack) if f is not active_frame
        ] + list(reversed(env.dormant_frames))
        if not non_active:
            return None

        active_spec = (
            self.registry.get(active_frame.flow_id) if active_frame is not None else None
        )
        active_slots = set(active_spec.user_collectible_slots().keys()) if active_spec else set()

        best_frame: DialogueFrame | None = None
        best_score = 0
        best_patches: list[SlotPatch] = []

        for candidate in non_active:
            spec = self.registry.get(candidate.flow_id)
            if spec is None:
                continue

            cand_patches = self._extract_slots_for_flow(
                text,
                flow_id=candidate.flow_id,
                target_frame=candidate,
                target_frame_id=candidate.frame_id,
                target_flow_id=None,
            )
            if not cand_patches:
                continue

            score = 0
            # Flow keyword hits belonging to the suspended frame
            kw_hits = sum(1 for kw in spec.trigger_keywords if kw in text)
            score += kw_hits * 15

            # Slots that belong exclusively to candidate flow and NOT active flow
            exclusive_slots = [p for p in cand_patches if p.slot_key not in active_slots]
            score += len(exclusive_slots) * 25

            # Entity overlap with suspended frame's existing slots/evidence
            for entry in candidate.local_slots.values():
                if entry.value and str(entry.value) in text:
                    score += 20
                if entry.evidence_span and any(
                    tok in text for tok in ("跑鞋", "冲锋衣", "耳机") if tok in entry.evidence_span
                ):
                    score += 20

            # Compare against active flow affinity
            active_kw_hits = (
                sum(1 for kw in active_spec.trigger_keywords if kw in text)
                if active_spec is not None
                else 0
            )
            if active_kw_hits > 0 and exclusive_slots == [] and kw_hits <= active_kw_hits:
                continue

            if score >= 25 and score > best_score:
                best_score = score
                best_frame = candidate
                best_patches = cand_patches

        if best_frame is None:
            return None

        return DUCompilationResult(
            arq=arq,
            commands=[
                DialogueCommand(
                    action=DialogueAction.FOCUS_FRAME,
                    target_frame_id=best_frame.frame_id,
                )
            ],
            patches=best_patches,
            pragmatics=UtterancePragmaticAnalysis(
                grounding_stage_before=GroundingStage.RECEIVED,
                grounding_stage_after=GroundingStage.UNDERSTOOD,
                repair_type=RepairType.NONE,
                speech_act=SpeechActObservation(
                    propositional_content=text,
                    presupposition_markers=presuppositions,
                    illocutionary_goal=f"BUBBLE_UP_FRAME:{best_frame.frame_id}",
                    relational_stance=arq.user_sentiment,
                ),
                lexical_alignment_compactness=self._compute_compactness(text),
            ),
            compiler_backend="hybrid",
        )

    @staticmethod
    def _split_compound_clauses(text: str) -> list[str]:
        parts = re.split(
            r"[；;]+|(?:[，,。]\s*(?=另外|顺便|还有就是|除此之外|同时帮我))|^(?:另外)",
            text,
        )
        clauses = [p.strip() for p in parts if p and p.strip()]
        return clauses or [text]

    @staticmethod
    def _extract_condition_guard(clause: str) -> str | None:
        if any(
            kw in clause
            for kw in (
                "如果还没出库",
                "如果还没发货",
                "要是没出库",
                "要是还没发",
                "要是已经发出来了就算了",
                "要是已经发货了就算了",
                "未出库的话",
                "没发货的话",
            )
        ):
            return "only_if_not_shipped"
        if any(kw in clause for kw in ("如果免运费", "如果不扣运费", "要收运费就算了")):
            return "only_if_free_freight"
        if any(kw in clause for kw in ("如果有现货", "如果有货", "没货就算了")):
            return "only_if_in_stock"
        if any(kw in clause for kw in ("如果不收拦截费", "免费修改的话")):
            return "only_if_free_modification"
        return None

    def _infer_flow_id_for_clause(self, clause: str) -> str | None:
        if self._is_real_order_cancellation(clause):
            return "cancel_existing_order"
        if any(
            kw in clause
            for kw in ("改址", "改地址", "修改地址", "收货地址改", "收货电话", "电话尾号", "手机号改成", "尾号改成")
        ):
            return "modify_shipping_address"
        if any(kw in clause for kw in ("价保", "保价", "退差价", "补差价", "买贵了", "降价了")):
            return "price_protect_check"
        if any(kw in clause for kw in ("换货", "换码", "换成", "换一双", "换一件", "换个尺码", "换颜色")):
            return "exchange_item"
        if any(kw in clause for kw in ("退款进度", "退款单", "退款要多久", "退款多久", "查退款", "退款到哪", "退款到账", "还没到账", "钱没退回来", "什么时候到账")):
            return "refund_progress_inquiry"
        if "寄回" not in clause and any(
            kw in clause
            for kw in ("物流", "查路由", "运单", "路由节点", "仓库路由", "中转场", "卡在中转", "中转站", "快递不动", "一直没更新", "虚假签收", "丢件")
        ):
            return "logistics_diagnosis"
        if any(
            kw in clause
            for kw in ("退货", "退了", "退掉", "申请退款", "我要退", "开胶", "破损退", "预约取件", "上门取件", "约快递退回")
        ):
            return "return_refund"
        return None

    def _compile_clause(
        self,
        clause: str,
        env: SessionEnvelope,
        active_frame: DialogueFrame | None,
    ) -> tuple[list[DialogueCommand], list[SlotPatch]]:
        commands: list[DialogueCommand] = []
        patches: list[SlotPatch] = []

        # Check algebraic CLEAR / EXCLUDE mutations first when an active frame is open
        negation_patches = self._extract_negation_patches(clause, active_frame)

        inferred_flow_id = self._infer_flow_id_for_clause(clause)
        condition_guard = self._extract_condition_guard(clause)

        if inferred_flow_id is not None:
            is_continuing_active = (
                active_frame is not None
                and active_frame.flow_id == inferred_flow_id
                and condition_guard is None
                and not any(kw in clause for kw in ("另外", "还有一单"))
            )
            if is_continuing_active and active_frame is not None:
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.CONTINUE_FLOW,
                        target_frame_id=active_frame.frame_id,
                    )
                )
                pos_patches = self._extract_slots_for_flow(
                    clause,
                    flow_id=inferred_flow_id,
                    target_frame=active_frame,
                    target_frame_id=active_frame.frame_id,
                    target_flow_id=None,
                )
            else:
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.START_FLOW,
                        flow_id=inferred_flow_id,
                        condition_guard=condition_guard,
                    )
                )
                pos_patches = self._extract_slots_for_flow(
                    clause,
                    flow_id=inferred_flow_id,
                    target_frame=None,
                    target_frame_id=None,
                    target_flow_id=inferred_flow_id,
                )
            patches.extend(pos_patches)
            patches.extend(
                p
                for p in negation_patches
                if p.op == PatchOp.EXCLUDE or p.slot_key not in {pp.slot_key for pp in pos_patches}
            )
            return commands, patches

        # No new flow triggered -> bind to active frame if present
        if active_frame is not None:
            pos_patches = self._extract_slots_for_flow(
                clause,
                flow_id=active_frame.flow_id,
                target_frame=active_frame,
                target_frame_id=active_frame.frame_id,
                target_flow_id=None,
            )
            neg_keys = {np.slot_key for np in negation_patches if np.op != PatchOp.EXCLUDE}
            filtered_pos = [p for p in pos_patches if p.slot_key not in neg_keys]
            all_patches = negation_patches + filtered_pos
            if all_patches:
                commands.append(
                    DialogueCommand(
                        action=DialogueAction.CONTINUE_FLOW,
                        target_frame_id=active_frame.frame_id,
                    )
                )
                patches.extend(all_patches)
            return commands, patches

        # Even without an active frame, expose standalone negation patches if clearly targeted
        if negation_patches:
            patches.extend(negation_patches)
        return commands, patches

    def _extract_negation_patches(
        self,
        clause: str,
        active_frame: DialogueFrame | None,
    ) -> list[SlotPatch]:
        """Distinguish algebraic `PatchOp.CLEAR` (unconstrained) vs `PatchOp.EXCLUDE` (negative set)."""
        results: list[SlotPatch] = []
        target_frame_id = active_frame.frame_id if active_frame is not None else None
        allowed_slots: set[str] | None = None
        if active_frame is not None:
            spec = self.registry.get(active_frame.flow_id)
            if spec is not None:
                allowed_slots = set(spec.user_collectible_slots().keys())

        def _slot_allowed(name: str) -> bool:
            return allowed_slots is None or name in allowed_slots

        # 1. PatchOp.CLEAR: releasing positive constraint ("时间段先不限制了/全天都行/删掉")
        if _slot_allowed("pickup_time_window") and any(
            kw in clause
            for kw in (
                "时间段先不限制",
                "时间段不限制",
                "时间段不限",
                "时间不限",
                "全天都行",
                "全天都可以",
                "任何时间都行",
                "时间段删掉",
                "把时间删掉",
            )
        ):
            results.append(
                SlotPatch(
                    target_frame_id=target_frame_id,
                    slot_key="pickup_time_window",
                    op=PatchOp.CLEAR,
                    value=None,
                    source=SlotSource.USER_EXPLICIT,
                    confidence=0.98,
                    evidence_span=clause,
                )
            )
        elif (
            active_frame is not None
            and active_frame.pending_question is not None
            and _clean_punct(clause) in {"删掉", "清空", "不限制了", "不限了"}
            and _slot_allowed(active_frame.pending_question.target_slot)
        ):
            results.append(
                SlotPatch(
                    target_frame_id=target_frame_id,
                    slot_key=active_frame.pending_question.target_slot,
                    op=PatchOp.CLEAR,
                    value=None,
                    source=SlotSource.USER_EXPLICIT,
                    confidence=0.96,
                    evidence_span=clause,
                )
            )

        if _slot_allowed("carrier") and any(
            kw in clause for kw in ("快递不限", "什么快递都行", "快递限制删掉")
        ):
            results.append(
                SlotPatch(
                    target_frame_id=target_frame_id,
                    slot_key="carrier",
                    op=PatchOp.CLEAR,
                    value=None,
                    source=SlotSource.USER_EXPLICIT,
                    confidence=0.98,
                    evidence_span=clause,
                )
            )

        # 2. PatchOp.EXCLUDE: negative exclusion set ("别派极兔和邮政", "不要上午")
        if _slot_allowed("carrier") and any(
            neg in clause for neg in ("别派", "不要派", "别发", "不要发", "别用", "不要用", "不要", "除了")
        ):
            for carrier in _KNOWN_CARRIERS:
                if carrier in clause and re.search(
                    rf"(?:别派|不要派|别发|不要发|别用|不要用|不要|除了)[^，,。；;]*?{re.escape(carrier)}",
                    clause,
                ):
                    results.append(
                        SlotPatch(
                            target_frame_id=target_frame_id,
                            slot_key="carrier",
                            op=PatchOp.EXCLUDE,
                            value=carrier,
                            source=SlotSource.USER_EXPLICIT,
                            confidence=0.98,
                            evidence_span=carrier,
                        )
                    )

        if _slot_allowed("pickup_time_window") and any(
            neg in clause for neg in ("不要", "别约", "别在", "不行", "除了")
        ):
            for tw in ("上午", "下午", "早上", "晚上", "中午"):
                if tw in clause and (
                    re.search(rf"(?:不要|别约|别在|除了)[^，,。；;]*?{tw}", clause)
                    or f"{tw}不行" in clause
                ):
                    results.append(
                        SlotPatch(
                            target_frame_id=target_frame_id,
                            slot_key="pickup_time_window",
                            op=PatchOp.EXCLUDE,
                            value=tw,
                            source=SlotSource.USER_EXPLICIT,
                            confidence=0.98,
                            evidence_span=tw,
                        )
                    )

        return results

    def _extract_slots_for_flow(
        self,
        clause: str,
        *,
        flow_id: str,
        target_frame: DialogueFrame | None,
        target_frame_id: str | None,
        target_flow_id: str | None,
        force_op: PatchOp | None = None,
    ) -> list[SlotPatch]:
        spec = self.registry.get(flow_id)
        if spec is None:
            return []

        allowed = spec.user_collectible_slots()
        extracted: dict[str, tuple[Any, str]] = {}

        # order_id
        if "order_id" in allowed:
            m_oid = _ORDER_ID_RE.search(clause)
            if m_oid:
                extracted["order_id"] = (m_oid.group(1).upper(), m_oid.group(1))

        # waybill_no
        if "waybill_no" in allowed:
            m_wb = _WAYBILL_RE.search(clause)
            if m_wb:
                extracted["waybill_no"] = (m_wb.group(1).upper(), m_wb.group(1))

        # new_phone_tail
        if "new_phone_tail" in allowed:
            m_phone = _PHONE_TAIL_RE.search(clause)
            if m_phone:
                extracted["new_phone_tail"] = (m_phone.group(1), m_phone.group(0))

        # new_address
        if "new_address" in allowed:
            m_addr = re.search(
                r"(?:地址改成|地址到|改址到|寄到|改到|改成|改为|发到|新地址是?)\s*[:：]?\s*([^，,；;。\{\}\x00]+(?:省|市|区|县|路|街|号|室|大厦|小区)[^，,；;。\{\}\x00]*)",
                clause,
            )
            if not m_addr:
                m_addr = re.search(
                    r"(?:改地址|地址|改址)?(?:改到|改成|改为|寄到|发到|到|去)\s*([\u4e00-\u9fff]{2,8}?)(?:吧|要收费|预计|要多少|[，,。；;？?]|$)",
                    clause,
                )
            if m_addr:
                extracted["new_address"] = (m_addr.group(1).strip(), m_addr.group(0))

        # return_method
        if "return_method" in allowed:
            if any(kw in clause for kw in ("上门取件", "预约取件", "快递员上门", "退货快递", "约快递退回")):
                extracted["return_method"] = ("pickup", "上门取件")
            elif any(kw in clause for kw in ("自行寄回", "自己寄", "我寄的", "我已经寄", "已寄出")):
                extracted["return_method"] = ("self_ship", "自行寄回")

        # carrier (only positive mention, not preceded by negation)
        if "carrier" in allowed:
            for carrier in _KNOWN_CARRIERS:
                if carrier in clause and not re.search(
                    rf"(?:别派|不要派|别发|不要发|别用|不要|除了)[^，,。；;]*?{re.escape(carrier)}",
                    clause,
                ):
                    extracted["carrier"] = (carrier, carrier)
                    break

        # pickup_time_window (only positive mention)
        if "pickup_time_window" in allowed:
            for tw in _TIME_WINDOWS:
                if (
                    tw in clause
                    and not re.search(rf"(?:不要|别约|别在|除了)[^，,。；;]*?{tw}", clause)
                    and f"{tw}不行" not in clause
                ):
                    extracted["pickup_time_window"] = (tw, tw)
                    break

        # target_size
        if "target_size" in allowed:
            m_sz = _SIZE_RE.search(clause)
            if m_sz:
                sz = (m_sz.group(1) or m_sz.group(2) or "").upper()
                if sz:
                    extracted["target_size"] = (sz, m_sz.group(0).strip())

        # target_color
        if "target_color" in allowed:
            for col in _KNOWN_COLORS:
                if col in clause and not re.search(rf"不是[^，,]*?{re.escape(col)}", clause):
                    norm_col = col if col.endswith("色") or len(col) > 1 else f"{col}色"
                    extracted["target_color"] = (norm_col, col)
                    break

        if "target_size" in allowed:
            sku = re.search(r"\b[A-Z]+_(BLK|WHT|GRY|SLV)_(\d+|[XSLM]+)\b", clause.upper(), re.ASCII)
            if sku:
                colors = {"BLK": "黑色", "WHT": "白色", "GRY": "灰色", "SLV": "银色"}
                extracted["target_color"] = (colors[sku[1]], sku[0])
                extracted["target_size"] = (sku[2], sku[0])

        # reason / cancel_reason / symptom / item_keyword / elapsed_workdays
        if "reason" in allowed:
            for r_kw in (
                "鞋盒压烂了",
                "鞋盒压烂",
                "开胶",
                "破损",
                "尺码偏小",
                "尺码偏大",
                "尺码不合适",
                "质量问题",
                "发错货",
                "七天无理由",
                "不喜欢",
            ):
                if r_kw in clause:
                    extracted["reason"] = (r_kw, r_kw)
                    break
            if "reason" not in extracted:
                m_json_reason = re.search(
                    r'["\']reason["\']\s*:\s*["\']([^"\'\{\}\[\]]{1,32})["\']',
                    clause,
                    flags=re.IGNORECASE,
                )
                if m_json_reason:
                    cand_reason = m_json_reason.group(1).strip()
                    lower_cand = cand_reason.lower()
                    if cand_reason and not any(
                        eng.lower() in lower_cand
                        for eng in self.registry.all_engine_only_slot_names()
                    ):
                        extracted["reason"] = (cand_reason, m_json_reason.group(0))

        if "cancel_reason" in allowed:
            for cr_kw in ("拍错了", "重复下单", "不想买了", "买多了"):
                if cr_kw in clause:
                    extracted["cancel_reason"] = (cr_kw, cr_kw)
                    break

        if "symptom" in allowed:
            for sym_kw in ("卡在中转站", "中转站停滞", "一直没更新", "快递不动", "虚假签收", "丢件"):
                if sym_kw in clause:
                    extracted["symptom"] = (sym_kw, sym_kw)
                    break

        # The sandbox has one product per order. Names are hints only until an order is bound.
        if "item_keyword" in allowed and not (target_frame and target_frame.local_slots.get("order_id")):
            for item_kw in ("跑鞋", "冲锋衣", "羽绒服", "耳机", "机械键盘", "显示器"):
                if item_kw in clause:
                    extracted["item_keyword"] = (item_kw, item_kw)
                    break

        if "elapsed_workdays" in allowed:
            m_wd = _WORKDAYS_RE.search(clause)
            if m_wd:
                days = _parse_cn_or_int(m_wd.group(1))
                if days is not None:
                    extracted["elapsed_workdays"] = (days, m_wd.group(0))

        has_explicit_overwrite_cue = any(
            cue in clause for cue in ("改成", "改为", "换成", "看错了", "说错了", "更正")
        )

        patches: list[SlotPatch] = []
        for slot_key, (val, span) in extracted.items():
            existing = (
                target_frame.local_slots.get(slot_key) if target_frame is not None else None
            )
            has_confirmed_prior = (
                existing is not None
                and existing.value is not None
                and existing.source != SlotSource.HISTORICAL_PREFILL
            )
            op = (
                force_op
                if force_op is not None
                else (
                    PatchOp.CORRECT
                    if (has_confirmed_prior and (existing.value != val or has_explicit_overwrite_cue))
                    else PatchOp.SET
                )
            )
            patches.append(
                SlotPatch(
                    target_frame_id=target_frame_id,
                    target_flow_id=target_flow_id,
                    slot_key=slot_key,
                    op=op,
                    value=val,
                    source=SlotSource.MODEL_EXTRACTED,
                    confidence=0.95,
                    evidence_span=span,
                )
            )

        return patches


class GeminiDUCompiler(BaseDUCompiler):
    """Gemini Interactions API DU compiler (`client.interactions.create`, default `gemini-helium`).

    Uses constrained JSON output matching `DUCompilationResult` with `ENGINE_ONLY` slots
    physically hidden, and automatically falls back to `DeterministicHybridDUCompiler`
    whenever no API key is configured or the network is unreachable.
    """

    def __init__(
        self,
        model: str = "gemini-helium",
        *,
        api_key: str | None = None,
        client: Any | None = None,
        registry: FlowRegistry | None = None,
        guideline_matcher: GuidelineMatcher | None = None,
        schema_builder: ConstrainedSchemaBuilder | None = None,
        fallback_compiler: DeterministicHybridDUCompiler | None = None,
    ) -> None:
        super().__init__(
            registry=registry,
            guideline_matcher=guideline_matcher,
            schema_builder=schema_builder,
        )
        self.model = model
        self._api_key = api_key
        self._client = client
        self.fallback = fallback_compiler or DeterministicHybridDUCompiler(
            registry=self.registry,
            guideline_matcher=self.guideline_matcher,
            schema_builder=self.schema_builder,
        )

    def _get_or_create_client(self) -> Any | None:
        if self._client is not None:
            return self._client
        resolved_key = (
            self._api_key
            or os.environ.get("GEMINI_API_KEY")
            or os.environ.get("GOOGLE_API_KEY")
        )
        if not resolved_key:
            return None
        from google import genai

        self._client = genai.Client(api_key=resolved_key)
        return self._client

    def compile(
        self,
        utterance: str,
        env: SessionEnvelope,
        candidate_flows: Sequence[FlowSpec] | None = None,
    ) -> DUCompilationResult:
        raw_text = utterance.strip()
        # 0ms UI button payload bypass never calls external LLM
        if raw_text.startswith(BUTTON_PREFIX):
            return self.fallback.compile(raw_text, env, candidate_flows=candidate_flows)

        client = self._get_or_create_client()
        if client is None:
            return self.fallback.compile(raw_text, env, candidate_flows=candidate_flows)

        t0 = time.perf_counter()
        candidates = (
            list(candidate_flows)
            if candidate_flows is not None
            else self.registry.retrieve_candidates(raw_text, env=env, top_k=4)
        )
        g_match = self.guideline_matcher.match(raw_text, env, candidates)
        bundle = self.schema_builder.build(
            env, candidates, active_guidelines=g_match.active_guidelines
        )

        try:
            interaction = client.interactions.create(
                model=self.model,
                system_instruction=bundle.system_prompt,
                input=raw_text,
                response_format={
                    "type": "text",
                    "mime_type": "application/json",
                    "schema": bundle.json_schema,
                },
                store=False,
            )
            output_json = interaction.output_text or ""
            parsed = DUCompilationResult.model_validate_json(output_json)
            parsed.compiler_backend = f"gemini:{self.model}"
            parsed.raw_model_output = output_json
            parsed.latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

            # Merge deterministic Mass Assignment pre-scan with model output before firewalling
            det_acl = self.fallback._detect_acl_injection_attempts(raw_text)
            for field_name in det_acl:
                if field_name not in parsed.arq.attempted_acl_violation_fields:
                    parsed.arq.attempted_acl_violation_fields.append(field_name)

            return validate_compiled_commands_and_acl(
                parsed, self.registry, env
            ).compilation
        except Exception:
            return self.fallback.compile(raw_text, env, candidate_flows=candidates)


class VLLMHttpDUCompiler(BaseDUCompiler):
    """OpenAI-compatible `/v1/chat/completions` DU compiler for fine-tuned 4B/8B vLLM servers."""

    def __init__(
        self,
        base_url: str = "http://localhost:8000/v1",
        model: str = "grounding-desk-du-4b",
        *,
        api_key: str = "EMPTY",
        timeout_s: float = 10.0,
        http_client: httpx.Client | None = None,
        fallback_on_error: bool = True,
        registry: FlowRegistry | None = None,
        guideline_matcher: GuidelineMatcher | None = None,
        schema_builder: ConstrainedSchemaBuilder | None = None,
        fallback_compiler: DeterministicHybridDUCompiler | None = None,
    ) -> None:
        super().__init__(
            registry=registry,
            guideline_matcher=guideline_matcher,
            schema_builder=schema_builder,
        )
        self.base_url = base_url.rstrip("/")
        self.model = model
        self.api_key = api_key
        self.timeout_s = timeout_s
        self._http_client = http_client
        self.fallback_on_error = fallback_on_error
        self.fallback = fallback_compiler or DeterministicHybridDUCompiler(
            registry=self.registry,
            guideline_matcher=self.guideline_matcher,
            schema_builder=self.schema_builder,
        )

    def compile(
        self,
        utterance: str,
        env: SessionEnvelope,
        candidate_flows: Sequence[FlowSpec] | None = None,
    ) -> DUCompilationResult:
        raw_text = utterance.strip()
        if raw_text.startswith(BUTTON_PREFIX):
            return self.fallback.compile(raw_text, env, candidate_flows=candidate_flows)

        t0 = time.perf_counter()
        candidates = (
            list(candidate_flows)
            if candidate_flows is not None
            else self.registry.retrieve_candidates(raw_text, env=env, top_k=4)
        )
        g_match = self.guideline_matcher.match(raw_text, env, candidates)
        bundle = self.schema_builder.build(
            env, candidates, active_guidelines=g_match.active_guidelines
        )

        endpoint = f"{self.base_url}/chat/completions"
        request_body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": bundle.system_prompt},
                {"role": "user", "content": raw_text},
            ],
            "temperature": 0.0,
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": "du_compilation_result",
                    "strict": True,
                    "schema": bundle.json_schema,
                },
            },
        }
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }

        try:
            if self._http_client is not None:
                resp = self._http_client.post(
                    endpoint,
                    json=request_body,
                    headers=headers,
                    timeout=self.timeout_s,
                )
            else:
                with httpx.Client(timeout=self.timeout_s) as temp_client:
                    resp = temp_client.post(endpoint, json=request_body, headers=headers)

            resp.raise_for_status()
            body = resp.json()
            content_str: str = body["choices"][0]["message"]["content"]
            parsed = DUCompilationResult.model_validate_json(content_str)
            parsed.compiler_backend = f"vllm:{self.model}"
            parsed.raw_model_output = content_str
            parsed.latency_ms = round((time.perf_counter() - t0) * 1000.0, 4)

            det_acl = self.fallback._detect_acl_injection_attempts(raw_text)
            for field_name in det_acl:
                if field_name not in parsed.arq.attempted_acl_violation_fields:
                    parsed.arq.attempted_acl_violation_fields.append(field_name)

            return validate_compiled_commands_and_acl(
                parsed, self.registry, env
            ).compilation
        except Exception:
            if self.fallback_on_error:
                return self.fallback.compile(raw_text, env, candidate_flows=candidates)
            raise
