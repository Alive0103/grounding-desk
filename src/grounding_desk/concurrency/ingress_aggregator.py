"""Adaptive multi-modal ingress turn aggregation with sliding quiet windows and starvation caps.

Solves fragmented mobile IM typing bursts ("嗯" -> "帮我退昨天买的那双" -> [IMAGE]) without
penalizing complete single-message utterances (0ms End-of-Utterance bypass).
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable, Literal
from pydantic import BaseModel, Field

InboundModality = Literal["TEXT", "IMAGE", "FILE", "QUOTE", "COMMAND", "BUTTON"]

FlushReason = Literal[
    "EOU_TERMINAL_PUNCT",
    "EOU_LONG_UTTERANCE",
    "EOU_COMPLETE_QUESTION",
    "EOU_BUTTON",
    "SLASH_COMMAND_PRE_FLUSH",
    "SLASH_COMMAND_ATOMIC",
    "CROSS_MODAL_INSTANT_FLUSH",
    "QUIET_WINDOW_EXPIRED",
    "MAX_WAIT_STARVATION_CAP",
    "MANUAL_FLUSH",
]

_TERMINAL_PUNCT_SUFFIXES: tuple[str, ...] = ("。", "！", "？", "?", "!", "…", "...")
_SLASH_CMD_RE = re.compile(r"^/[A-Za-z_\u4e00-\u9fff][\w\-\u4e00-\u9fff]*(?:\s+.*)?$")
_INTERROGATIVE_CUES: tuple[str, ...] = (
    "吗",
    "多少",
    "怎么",
    "为什么",
    "什么时候",
    "何时",
    "多久",
    "哪里",
    "哪儿",
    "能不能",
    "是不是",
    "有没有",
    "可以吗",
)


class RawInboundEvent(BaseModel):
    """Single raw inbound event arriving from an IM, voice-transcript, or card webhook."""

    msg_id: str = Field(default_factory=lambda: f"msg_{uuid.uuid4().hex[:8]}")
    bucket_key: str
    modality: InboundModality = "TEXT"
    content: str = ""
    metadata: dict[str, Any] = Field(default_factory=dict)
    arrived_ts: float = Field(default_factory=time.time)

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        if args:
            field_names = ("msg_id", "bucket_key", "modality", "content", "metadata", "arrived_ts")
            for idx, val in enumerate(args):
                if idx < len(field_names) and field_names[idx] not in kwargs:
                    kwargs[field_names[idx]] = val
        super().__init__(**kwargs)


class AggregatedTurnBatch(BaseModel):
    """Coalesced multi-fragment / multi-modal turn ready for DU compilation."""

    batch_id: str = Field(default_factory=lambda: f"bat_{uuid.uuid4().hex[:8]}")
    bucket_key: str
    events: list[RawInboundEvent]
    combined_text: str
    primary_modality: InboundModality
    attachments: list[RawInboundEvent] = Field(default_factory=list)
    flush_reason: FlushReason
    first_arrived_ts: float
    flushed_at_ts: float = Field(default_factory=time.time)
    metadata: dict[str, Any] = Field(default_factory=dict)

    @property
    def msg_ids(self) -> list[str]:
        return [e.msg_id for e in self.events]


@dataclass
class _BucketBuffer:
    """Internal per-session mutable aggregation state."""

    bucket_key: str
    events: list[RawInboundEvent] = field(default_factory=list)
    seen_msg_ids: set[str] = field(default_factory=set)
    first_arrived_ts: float = 0.0
    first_mono_ts: float = 0.0
    timer_task: asyncio.Task[None] | None = None


def _compact_char_len(text: str) -> int:
    """Count non-whitespace characters for quiet-window & EoU length heuristics."""
    return len("".join(text.split()))


def _is_slash_command(event: RawInboundEvent) -> bool:
    if event.modality == "COMMAND":
        return True
    if event.modality == "TEXT":
        stripped = event.content.strip()
        return bool(_SLASH_CMD_RE.match(stripped))
    return False


class AdaptiveIngressAggregator:
    """Adaptive ingress debouncer combining 0ms EoU bypass, cross-modal instant bundling,
    slash-command atomicity, and sliding quiet windows strictly bounded by a max starvation cap.
    """

    def __init__(
        self,
        on_flush: Callable[[AggregatedTurnBatch], Awaitable[None] | None] | None = None,
        *,
        fragment_quiet_ms: float = 5000.0,
        tiny_quiet_ms: float = 6000.0,
        max_wait_ms: float = 15000.0,
        time_scale: float = 1.0,
        tiny_max_chars: int = 6,
        long_eou_chars: int = 40,
        question_min_chars: int = 12,
    ) -> None:
        if time_scale <= 0:
            raise ValueError("time_scale must be strictly positive")
        self._on_flush = on_flush
        self.fragment_quiet_ms = fragment_quiet_ms
        self.tiny_quiet_ms = tiny_quiet_ms
        self.max_wait_ms = max_wait_ms
        self.time_scale = time_scale
        self.tiny_max_chars = tiny_max_chars
        self.long_eou_chars = long_eou_chars
        self.question_min_chars = question_min_chars

        self._buckets: dict[str, _BucketBuffer] = {}
        self._seen_global_ids: dict[str, set[str]] = {}
        self.flushed_queue: asyncio.Queue[AggregatedTurnBatch] = asyncio.Queue()

    @property
    def fragment_quiet_s(self) -> float:
        return (self.fragment_quiet_ms / 1000.0) * self.time_scale

    @property
    def tiny_quiet_s(self) -> float:
        return (self.tiny_quiet_ms / 1000.0) * self.time_scale

    @property
    def max_wait_s(self) -> float:
        return (self.max_wait_ms / 1000.0) * self.time_scale

    def pending_count(self, bucket_key: str) -> int:
        bucket = self._buckets.get(bucket_key)
        return len(bucket.events) if bucket else 0

    async def submit(self, event: RawInboundEvent) -> list[AggregatedTurnBatch]:
        """Ingest a single inbound event.

        Returns any batches flushed synchronously (0ms EoU, cross-modal flush,
        slash-command pre-flush + atomic command, or synthetic deadline expiry).
        Asynchronous quiet-window / deadline expirations push into `flushed_queue`
        and invoke `on_flush`.
        """
        seen = self._seen_global_ids.setdefault(event.bucket_key, set())
        if event.msg_id in seen:
            return []
        seen.add(event.msg_id)

        immediate_batches: list[AggregatedTurnBatch] = []

        # 1. Slash Command Atomicity: flush buffered text FIRST, then dispatch command separately (0ms).
        if _is_slash_command(event):
            pre_batch = await self._flush_bucket_now(
                event.bucket_key, reason="SLASH_COMMAND_PRE_FLUSH"
            )
            if pre_batch is not None:
                immediate_batches.append(pre_batch)
            cmd_event = (
                event
                if event.modality == "COMMAND"
                else event.model_copy(update={"modality": "COMMAND"})
            )
            cmd_batch = self._build_batch(
                bucket_key=event.bucket_key,
                events=[cmd_event],
                first_arrived_ts=event.arrived_ts,
                reason="SLASH_COMMAND_ATOMIC",
            )
            await self._emit_batch(cmd_batch)
            immediate_batches.append(cmd_batch)
            return immediate_batches

        # 2. BUTTON modality: 0ms EoU bypass (flush any dangling text separately so button payload stays atomic).
        if event.modality == "BUTTON":
            pre_batch = await self._flush_bucket_now(
                event.bucket_key, reason="MANUAL_FLUSH"
            )
            if pre_batch is not None:
                immediate_batches.append(pre_batch)
            btn_batch = self._build_batch(
                bucket_key=event.bucket_key,
                events=[event],
                first_arrived_ts=event.arrived_ts,
                reason="EOU_BUTTON",
            )
            await self._emit_batch(btn_batch)
            immediate_batches.append(btn_batch)
            return immediate_batches

        bucket = self._get_or_create_bucket(event)
        self._cancel_bucket_timer(bucket)
        bucket.events.append(event)

        # 3. Cross-Modal Instant Flush: IMAGE, FILE, QUOTE bundles all buffered fragments in 0ms.
        if event.modality in ("IMAGE", "FILE", "QUOTE"):
            batch = await self._flush_bucket_now(
                event.bucket_key, reason="CROSS_MODAL_INSTANT_FLUSH"
            )
            if batch is not None:
                immediate_batches.append(batch)
            return immediate_batches

        # 4. Text 0ms End-of-Utterance (EoU) evaluation.
        eou_reason = self._detect_text_eou(bucket, event)
        if eou_reason is not None:
            batch = await self._flush_bucket_now(event.bucket_key, reason=eou_reason)
            if batch is not None:
                immediate_batches.append(batch)
            return immediate_batches

        # 5. Check if 15000ms max starvation deadline from first_arrived_ts has already elapsed.
        now_mono = time.monotonic()
        elapsed_mono = now_mono - bucket.first_mono_ts
        elapsed_event_unscaled_ms = max(0.0, (event.arrived_ts - bucket.first_arrived_ts) * 1000.0)
        if elapsed_mono >= self.max_wait_s or elapsed_event_unscaled_ms >= self.max_wait_ms:
            batch = await self._flush_bucket_now(
                event.bucket_key, reason="MAX_WAIT_STARVATION_CAP"
            )
            if batch is not None:
                immediate_batches.append(batch)
            return immediate_batches

        # 6. Schedule sliding quiet window strictly capped by max_wait_s from first_arrived_ts.
        combined_text = " ".join(e.content.strip() for e in bucket.events if e.content.strip())
        compact_len = _compact_char_len(combined_text)
        quiet_s = self.tiny_quiet_s if compact_len <= self.tiny_max_chars else self.fragment_quiet_s
        remaining_max_s = max(0.0, self.max_wait_s - elapsed_mono)

        if remaining_max_s <= quiet_s:
            delay_s = remaining_max_s
            scheduled_reason: FlushReason = "MAX_WAIT_STARVATION_CAP"
        else:
            delay_s = quiet_s
            scheduled_reason = "QUIET_WINDOW_EXPIRED"

        bucket.timer_task = asyncio.create_task(
            self._delayed_flush(event.bucket_key, delay_s, scheduled_reason)
        )
        return immediate_batches

    # Alias for ergonomic usage
    ingest = submit

    async def flush_bucket(
        self, bucket_key: str, *, reason: FlushReason = "MANUAL_FLUSH"
    ) -> AggregatedTurnBatch | None:
        """Force-flush any buffered fragments in `bucket_key`."""
        return await self._flush_bucket_now(bucket_key, reason=reason)

    async def close(self) -> None:
        """Cancel all outstanding background quiet-window timers cleanly."""
        for bucket in list(self._buckets.values()):
            self._cancel_bucket_timer(bucket)
        self._buckets.clear()

    def _get_or_create_bucket(self, event: RawInboundEvent) -> _BucketBuffer:
        bucket = self._buckets.get(event.bucket_key)
        if bucket is None or not bucket.events:
            bucket = _BucketBuffer(
                bucket_key=event.bucket_key,
                first_arrived_ts=event.arrived_ts,
                first_mono_ts=time.monotonic(),
            )
            self._buckets[event.bucket_key] = bucket
        return bucket

    def _detect_text_eou(
        self, bucket: _BucketBuffer, latest_event: RawInboundEvent
    ) -> FlushReason | None:
        latest_stripped = latest_event.content.strip()
        if not latest_stripped:
            return None

        if latest_stripped.endswith(_TERMINAL_PUNCT_SUFFIXES):
            return "EOU_TERMINAL_PUNCT"

        combined_stripped = " ".join(
            e.content.strip() for e in bucket.events if e.content.strip()
        )
        latest_compact_len = _compact_char_len(latest_stripped)
        combined_compact_len = _compact_char_len(combined_stripped)

        if (
            latest_compact_len >= self.long_eou_chars
            or combined_compact_len >= self.long_eou_chars
        ):
            return "EOU_LONG_UTTERANCE"

        if (
            latest_compact_len >= self.question_min_chars
            and any(cue in latest_stripped for cue in _INTERROGATIVE_CUES)
        ) or (
            combined_compact_len >= self.question_min_chars
            and any(cue in combined_stripped for cue in _INTERROGATIVE_CUES)
        ):
            return "EOU_COMPLETE_QUESTION"

        return None

    async def _delayed_flush(
        self, bucket_key: str, delay_s: float, reason: FlushReason
    ) -> None:
        try:
            await asyncio.sleep(delay_s)
        except asyncio.CancelledError:
            return
        bucket = self._buckets.pop(bucket_key, None)
        if bucket is None or not bucket.events:
            return
        bucket.timer_task = None
        batch = self._build_batch(
            bucket_key=bucket_key,
            events=bucket.events,
            first_arrived_ts=bucket.first_arrived_ts,
            reason=reason,
        )
        await self._emit_batch(batch)

    async def _flush_bucket_now(
        self, bucket_key: str, *, reason: FlushReason
    ) -> AggregatedTurnBatch | None:
        bucket = self._buckets.pop(bucket_key, None)
        if bucket is None:
            return None
        self._cancel_bucket_timer(bucket)
        if not bucket.events:
            return None
        batch = self._build_batch(
            bucket_key=bucket_key,
            events=bucket.events,
            first_arrived_ts=bucket.first_arrived_ts,
            reason=reason,
        )
        await self._emit_batch(batch)
        return batch

    @staticmethod
    def _cancel_bucket_timer(bucket: _BucketBuffer) -> None:
        task = bucket.timer_task
        bucket.timer_task = None
        if task is not None and not task.done() and task is not asyncio.current_task():
            task.cancel()

    @staticmethod
    def _build_batch(
        *,
        bucket_key: str,
        events: list[RawInboundEvent],
        first_arrived_ts: float,
        reason: FlushReason,
    ) -> AggregatedTurnBatch:
        text_parts: list[str] = []
        attachments: list[RawInboundEvent] = []
        merged_meta: dict[str, Any] = {}

        for ev in events:
            if ev.metadata:
                merged_meta.update(ev.metadata)
            if ev.modality in ("IMAGE", "FILE", "QUOTE"):
                attachments.append(ev)
                tag = f"[{ev.modality}:{ev.content}]" if ev.content else f"[{ev.modality}]"
                text_parts.append(tag)
            elif ev.content.strip():
                text_parts.append(ev.content.strip())

        primary_modality: InboundModality = events[-1].modality
        return AggregatedTurnBatch(
            bucket_key=bucket_key,
            events=list(events),
            combined_text="\n".join(text_parts) if len(text_parts) > 1 else (text_parts[0] if text_parts else ""),
            primary_modality=primary_modality,
            attachments=attachments,
            flush_reason=reason,
            first_arrived_ts=first_arrived_ts,
            flushed_at_ts=time.time(),
            metadata=merged_meta,
        )

    async def _emit_batch(self, batch: AggregatedTurnBatch) -> None:
        await self.flushed_queue.put(batch)
        if self._on_flush is not None:
            maybe_coro = self._on_flush(batch)
            if asyncio.iscoroutine(maybe_coro) or isinstance(maybe_coro, asyncio.Future):
                await maybe_coro
