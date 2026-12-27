"""Adaptive Full-Duplex Voice Backchannel & Boundary-Protected VAD Interruption Filter.

Implements three boundary-aware zones across a bot TTS utterance:
1. Head Protection Window (`[0, head_guard_s)`, default `1.0s`):
   Allows instant barge-in even on short words like `"不对"`, `"不是"`, `"停"`, because
   early objections reflect immediate premise rejection.
2. Middle Body Window (`[head_guard_s, total_duration - tail_guard_s)`):
   Filters passive listener backchannels (`"嗯嗯"`, `"好的"`, `"明白"`, `"知道了"`) so TTS
   never cuts off awkwardly, while allowing genuine semantic objections, repairs, or commands.
3. Tail Capture Window (`[total_duration - tail_guard_s, total_duration]`, final `1.0s`):
   Captures quick answers (`"好的"`, `"确认"`, `"42码"`, `"顺丰"`) as next-turn user input
   rather than discarding them as mid-speech backchannel noise.
"""

from __future__ import annotations

import re
from enum import Enum
from pydantic import BaseModel, Field

_STRIP_PUNCT_RE = re.compile(r"[\s。，、！？?!.,~～…·\-—]+")

_PASSIVE_BACKCHANNELS: frozenset[str] = frozenset(
    {
        "嗯",
        "嗯嗯",
        "嗯呐",
        "哦",
        "哦哦",
        "噢",
        "好的",
        "好",
        "好呀",
        "好嘞",
        "明白",
        "明白了",
        "知道",
        "知道了",
        "了解",
        "行",
        "行的",
        "是",
        "是的",
        "对",
        "对的",
        "没错",
        "ok",
        "okay",
        "uhhuh",
        "yeah",
        "yep",
        "gotit",
    }
)

_EXPLICIT_OBJECTION_OR_COMMAND_CUES: tuple[str, ...] = (
    "不对",
    "不是",
    "错了",
    "停",
    "等下",
    "等一下",
    "等等",
    "别",
    "不要",
    "算了",
    "取消",
    "转人工",
    "人工",
    "换个",
    "搞错",
    "胡说",
    "重说",
    "重来",
    "没有",
    "不行",
    "不可以",
    "为什么",
    "怎么",
    "多少",
)


class BotSpeechZone(str, Enum):
    """Temporal zone within the active bot TTS utterance."""

    HEAD_GUARD = "HEAD_GUARD"
    MIDDLE_BODY = "MIDDLE_BODY"
    TAIL_GUARD = "TAIL_GUARD"


class VADAction(str, Enum):
    """Full-duplex VAD disposition for detected overlapping customer speech."""

    INSTANT_BARGE_IN = "INSTANT_BARGE_IN"
    IGNORE_BACKCHANNEL = "IGNORE_BACKCHANNEL"
    CAPTURE_NEXT_TURN = "CAPTURE_NEXT_TURN"
    IGNORE_NOISE = "IGNORE_NOISE"


class VoiceFilterDecision(BaseModel):
    """Structured decision emitted by `VoiceBackchannelFilter`."""

    action: VADAction
    zone: BotSpeechZone
    normalized_transcript: str
    should_stop_tts: bool
    forward_to_next_turn: bool
    reason: str
    vad_confidence: float = Field(default=1.0, ge=0.0, le=1.0)


class VoiceBackchannelFilter:
    """Adaptive full-duplex VAD interruption filter with `(head_guard_s, tail_guard_s)` windows."""

    def __init__(
        self,
        head_guard_s: float = 1.0,
        tail_guard_s: float = 1.0,
        *,
        min_vad_confidence: float = 0.45,
    ) -> None:
        if head_guard_s < 0 or tail_guard_s < 0:
            raise ValueError("Boundary guard windows must be non-negative")
        self.head_guard_s = head_guard_s
        self.tail_guard_s = tail_guard_s
        self.min_vad_confidence = min_vad_confidence

    def classify_zone(
        self,
        bot_elapsed_s: float,
        bot_total_duration_s: float | None = None,
        *,
        bot_remaining_s: float | None = None,
    ) -> BotSpeechZone:
        """Determine which temporal boundary zone the bot speech is currently in."""
        elapsed = max(0.0, bot_elapsed_s)
        if elapsed < self.head_guard_s:
            return BotSpeechZone.HEAD_GUARD

        remaining: float | None = bot_remaining_s
        if remaining is None and bot_total_duration_s is not None:
            remaining = max(0.0, bot_total_duration_s - elapsed)

        if remaining is not None and remaining <= self.tail_guard_s:
            return BotSpeechZone.TAIL_GUARD

        return BotSpeechZone.MIDDLE_BODY

    def evaluate(
        self,
        transcript: str,
        bot_elapsed_s: float,
        bot_total_duration_s: float | None = None,
        *,
        bot_remaining_s: float | None = None,
        vad_confidence: float = 0.95,
    ) -> VoiceFilterDecision:
        """Evaluate an overlapping VAD speech segment against the active TTS window."""
        zone = self.classify_zone(
            bot_elapsed_s,
            bot_total_duration_s,
            bot_remaining_s=bot_remaining_s,
        )
        normalized = _STRIP_PUNCT_RE.sub("", transcript.strip()).lower()

        if not normalized or vad_confidence < self.min_vad_confidence:
            return VoiceFilterDecision(
                action=VADAction.IGNORE_NOISE,
                zone=zone,
                normalized_transcript=normalized,
                should_stop_tts=False,
                forward_to_next_turn=False,
                reason="EMPTY_OR_SUB_THRESHOLD_AMBIENT_NOISE",
                vad_confidence=vad_confidence,
            )

        # 1. First 1.0s (HEAD_GUARD): allow instant barge-in even on short words like "不对".
        if zone == BotSpeechZone.HEAD_GUARD:
            return VoiceFilterDecision(
                action=VADAction.INSTANT_BARGE_IN,
                zone=zone,
                normalized_transcript=normalized,
                should_stop_tts=True,
                forward_to_next_turn=True,
                reason="HEAD_GUARD_INSTANT_BARGE_IN",
                vad_confidence=vad_confidence,
            )

        # 2. Final 1.0s (TAIL_GUARD): capture quick answers as next-turn input rather than discarding.
        if zone == BotSpeechZone.TAIL_GUARD:
            return VoiceFilterDecision(
                action=VADAction.CAPTURE_NEXT_TURN,
                zone=zone,
                normalized_transcript=normalized,
                should_stop_tts=False,
                forward_to_next_turn=True,
                reason="TAIL_GUARD_CAPTURED_QUICK_ANSWER",
                vad_confidence=vad_confidence,
            )

        # 3. Middle Window (MIDDLE_BODY): filter passive backchannels while allowing semantic objections/commands.
        if normalized in _PASSIVE_BACKCHANNELS:
            return VoiceFilterDecision(
                action=VADAction.IGNORE_BACKCHANNEL,
                zone=zone,
                normalized_transcript=normalized,
                should_stop_tts=False,
                forward_to_next_turn=False,
                reason="MIDDLE_WINDOW_PASSIVE_BACKCHANNEL_FILTERED",
                vad_confidence=vad_confidence,
            )

        has_objection_cue = any(
            cue in normalized for cue in _EXPLICIT_OBJECTION_OR_COMMAND_CUES
        )
        reason = (
            "MIDDLE_WINDOW_SEMANTIC_OBJECTION_OR_COMMAND"
            if has_objection_cue
            else "MIDDLE_WINDOW_SUBSTANTIVE_UTTERANCE_BARGE_IN"
        )
        return VoiceFilterDecision(
            action=VADAction.INSTANT_BARGE_IN,
            zone=zone,
            normalized_transcript=normalized,
            should_stop_tts=True,
            forward_to_next_turn=True,
            reason=reason,
            vad_confidence=vad_confidence,
        )
