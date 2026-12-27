"""Session Turn Concurrency Governance, Monotonic Epoch CAS, Causal Barge-In & Shielded Critical Writes.

Guarantees:
1. Monotonic `active_epoch` increments BEFORE cancelling any prior in-flight task.
2. Strict causal history ordering on Barge-In:
   Step A: cancel in-flight task -> seal `delivered_stream_chunks` as
           `Assistant: "<seen_prefix> [interrupted_by_user]"` -> run `sanitize_dangling_tool_calls`.
   Step B: ONLY THEN append the new `User` interrupting message.
3. Guarded Critical Writes: rejects duplicate in-flight writes (`DUPLICATE_IN_FLIGHT_WRITE_REJECTED`),
   allows barge-in during precheck, and locks `critical_write_locked = True` + `asyncio.shield(...)`
   during critical commit so payment/refund receipts are never lost mid-flight.
"""

from __future__ import annotations

import asyncio
import contextlib
import inspect
import json
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Awaitable, Callable, TypeVar

from grounding_desk.contracts.envelope import SessionEnvelope

T = TypeVar("T")

ABORTED_TOOL_PAYLOAD = json.dumps(
    {"status": "ABORTED_BY_USER_BARGE_IN", "side_effect_committed": False},
    separators=(",", ":"),
)


class CollisionDecision(str, Enum):
    """Stage-aware collision governance outcome for a newly arriving turn."""

    ACCEPT = "ACCEPT"
    REJECT = "REJECT"
    INTERRUPT = "INTERRUPT"
    ENQUEUE = "ENQUEUE"


class TurnStage(str, Enum):
    """Execution phase of the currently active session turn."""

    IDLE = "IDLE"
    DU_COMPILING = "DU_COMPILING"
    READ_ONLY_TOOL = "READ_ONLY_TOOL"
    CRITICAL_WRITE = "CRITICAL_WRITE"
    STREAMING_RESPONSE = "STREAMING_RESPONSE"


class StaleEpochError(RuntimeError):
    """Raised when a superseded turn attempts to mutate state or stream output."""

    def __init__(self, attempted_epoch: int, active_epoch: int) -> None:
        super().__init__(
            f"STALE_TURN_EPOCH: attempted={attempted_epoch}, active={active_epoch}"
        )
        self.attempted_epoch = attempted_epoch
        self.active_epoch = active_epoch


class DuplicateInFlightWriteError(RuntimeError):
    """Raised when a duplicate write tool invocation collides with an already in-flight write."""

    code: str = "DUPLICATE_IN_FLIGHT_WRITE_REJECTED"

    def __init__(self, tool_key: str) -> None:
        super().__init__(f"{self.code}: {tool_key}")
        self.tool_key = tool_key


def sanitize_dangling_tool_calls(history: list[dict[str, Any]]) -> int:
    """Patch any unclosed assistant `tool_calls` in-place with deterministic abort receipts.

    Injects:
        `{"role": "tool", "tool_call_id": ..., "content": '{"status":"ABORTED_BY_USER_BARGE_IN","side_effect_committed":false}'}`
    immediately after the assistant tool-call block so downstream LLM APIs never fail
    on orphaned `tool_calls` and the model knows `side_effect_committed == false`.

    Returns:
        Number of dangling tool calls patched.
    """
    existing_closed_ids: set[str] = {
        str(msg["tool_call_id"])
        for msg in history
        if msg.get("role") == "tool" and msg.get("tool_call_id")
    }

    rebuilt: list[dict[str, Any]] = []
    patched_count = 0
    idx = 0
    total = len(history)

    while idx < total:
        msg = history[idx]
        rebuilt.append(msg)
        idx += 1

        if msg.get("role") == "assistant" and isinstance(msg.get("tool_calls"), list):
            expected_ids: list[str] = []
            for tc in msg["tool_calls"]:
                if isinstance(tc, dict):
                    call_id = tc.get("id") or tc.get("tool_call_id")
                    if call_id:
                        expected_ids.append(str(call_id))

            # Keep any contiguous tool responses that already completed for this assistant block.
            while idx < total and history[idx].get("role") == "tool":
                rebuilt.append(history[idx])
                idx += 1

            for call_id in expected_ids:
                if call_id not in existing_closed_ids:
                    rebuilt.append(
                        {
                            "role": "tool",
                            "tool_call_id": call_id,
                            "content": ABORTED_TOOL_PAYLOAD,
                        }
                    )
                    existing_closed_ids.add(call_id)
                    patched_count += 1

    if patched_count > 0:
        history[:] = rebuilt
    return patched_count


@dataclass
class TurnExecutionContext:
    """Epoch-scoped handle passed to a turn runner coroutine."""

    coordinator: SessionTurnCoordinator
    epoch: int
    user_message: str

    @property
    def is_current(self) -> bool:
        return self.coordinator.active_epoch == self.epoch

    def assert_current(self) -> None:
        if self.coordinator.active_epoch != self.epoch:
            raise StaleEpochError(self.epoch, self.coordinator.active_epoch)

    def set_stage(self, stage: TurnStage) -> None:
        self.assert_current()
        self.coordinator.current_stage = stage

    def emit_stream_chunk(self, chunk: str) -> None:
        self.coordinator.record_stream_chunk(self.epoch, chunk)

    async def execute_guarded_write(
        self,
        tool_key: str,
        precheck_coro_fn: Callable[[], Awaitable[Any]],
        critical_commit_coro_fn: Callable[..., Awaitable[T]],
    ) -> T:
        return await self.coordinator.execute_guarded_write(
            tool_key,
            precheck_coro_fn,
            critical_commit_coro_fn,
            epoch=self.epoch,
        )


@dataclass
class TurnSubmissionResult:
    """Result returned by `SessionTurnCoordinator.submit_turn`."""

    decision: CollisionDecision
    epoch: int
    reason: str
    patched_tool_calls: int = 0
    sealed_stream_prefix: str | None = None
    task: asyncio.Task[Any] | None = field(default=None, repr=False)

    async def wait(self) -> Any:
        """Await completion of the scheduled/enqueued turn task (if accepted/interrupted/enqueued)."""
        if self.task is None:
            return None
        return await self.task


@dataclass
class _QueuedTurnRequest:
    user_message: str
    turn_runner: Callable[[TurnExecutionContext], Awaitable[Any]]
    completion_future: asyncio.Future[Any]
    critical_immediate: bool = False


class SessionTurnCoordinator:
    """Per-session turn concurrency governor enforcing stage-aware collision rules,
    monotonic epoch fencing, strict causal barge-in history ordering, and shielded critical writes.
    """

    def __init__(
        self,
        session_id: str,
        *,
        envelope: SessionEnvelope | None = None,
        history: list[dict[str, Any]] | None = None,
        spam_dedup_window_s: float = 1.5,
        rate_limit_window_s: float = 2.0,
        max_turns_per_window: int = 8,
    ) -> None:
        self.session_id = session_id
        self.envelope = envelope
        self.history: list[dict[str, Any]] = history if history is not None else []
        self.active_epoch: int = envelope.active_turn_epoch if envelope is not None else 0
        self.current_stage: TurnStage = TurnStage.IDLE
        self.critical_write_locked: bool = False
        self.delivered_stream_chunks: list[str] = []

        self.spam_dedup_window_s = spam_dedup_window_s
        self.rate_limit_window_s = rate_limit_window_s
        self.max_turns_per_window = max_turns_per_window

        self._active_task: asyncio.Task[Any] | None = None
        self._active_user_norm: str | None = None
        self._last_accepted_norm: str | None = None
        self._last_accepted_mono: float = -1e9
        self._recent_accept_timestamps: deque[float] = deque()

        self._critical_lock_depth: int = 0
        self._critical_idle_event: asyncio.Event = asyncio.Event()
        self._critical_idle_event.set()
        self._in_flight_writes: set[str] = set()
        self.committed_write_receipts: dict[str, Any] = {}

        self._wait_queue: deque[_QueuedTurnRequest] = deque()
        self._queue_worker_task: asyncio.Task[None] | None = None

    @property
    def has_in_flight_turn(self) -> bool:
        return self._active_task is not None and not self._active_task.done()

    def record_stream_chunk(self, epoch: int, chunk: str) -> None:
        """Record a token/chunk actually delivered to the client stream under epoch CAS."""
        if epoch != self.active_epoch:
            raise StaleEpochError(epoch, self.active_epoch)
        if chunk:
            self.current_stage = TurnStage.STREAMING_RESPONSE
            self.delivered_stream_chunks.append(chunk)

    async def submit_turn(
        self,
        user_message: str,
        turn_runner: Callable[[TurnExecutionContext], Awaitable[Any]],
        *,
        critical_immediate: bool = False,
    ) -> TurnSubmissionResult:
        """Submit an inbound aggregated user turn under stage-aware collision governance."""
        now_mono = time.monotonic()
        norm_text = " ".join(user_message.strip().split())

        # Prune sliding rate-limit window
        while (
            self._recent_accept_timestamps
            and (now_mono - self._recent_accept_timestamps[0]) > self.rate_limit_window_s
        ):
            self._recent_accept_timestamps.popleft()

        # 1. Reject identical spam burst (same text submitted rapidly while identical turn is active or within dedup window)
        if (
            norm_text
            and norm_text == self._last_accepted_norm
            and (now_mono - self._last_accepted_mono) <= self.spam_dedup_window_s
        ):
            return TurnSubmissionResult(
                decision=CollisionDecision.REJECT,
                epoch=self.active_epoch,
                reason="DUPLICATE_SPAM_BURST",
            )

        # 2. Reject abusive flood exceeding rate limit
        if len(self._recent_accept_timestamps) >= self.max_turns_per_window:
            return TurnSubmissionResult(
                decision=CollisionDecision.REJECT,
                epoch=self.active_epoch,
                reason="RATE_LIMIT_EXCEEDED",
            )

        self._last_accepted_norm = norm_text
        self._last_accepted_mono = now_mono
        self._recent_accept_timestamps.append(now_mono)

        # 3. Enqueue / wait if a critical write commit is currently locked!
        if self.critical_write_locked:
            loop = asyncio.get_running_loop()
            fut: asyncio.Future[Any] = loop.create_future()
            self._wait_queue.append(
                _QueuedTurnRequest(
                    user_message=user_message,
                    turn_runner=turn_runner,
                    completion_future=fut,
                    critical_immediate=critical_immediate,
                )
            )
            if self._queue_worker_task is None or self._queue_worker_task.done():
                self._queue_worker_task = asyncio.create_task(self._drain_enqueued_turns())
            waiter_task = asyncio.ensure_future(fut)
            return TurnSubmissionResult(
                decision=CollisionDecision.ENQUEUE,
                epoch=self.active_epoch,
                reason="CRITICAL_WRITE_LOCKED_QUEUED",
                task=waiter_task,
            )

        # 4. Interrupt active read-only tool / DU / streaming turn on Barge-In
        if self.has_in_flight_turn:
            prior_task = self._active_task
            # Monotonic active_epoch MUST increment BEFORE cancelling prior in-flight task!
            new_epoch = self._bump_epoch()

            # Step A: Cancel prior task, seal delivered_stream_chunks, sanitize dangling tool_calls
            if prior_task is not None and not prior_task.done():
                prior_task.cancel()
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await prior_task

            patched_count = sanitize_dangling_tool_calls(self.history)
            sealed_prefix: str | None = None
            if self.delivered_stream_chunks:
                seen_prefix = "".join(self.delivered_stream_chunks)
                self.delivered_stream_chunks.clear()
                sealed_prefix = seen_prefix
                self.history.append(
                    {
                        "role": "assistant",
                        "content": f"{seen_prefix} [interrupted_by_user]",
                    }
                )
            else:
                self.delivered_stream_chunks.clear()

            # Re-verify zero dangling tool calls remain before Step B
            patched_count += sanitize_dangling_tool_calls(self.history)

            # Step B: ONLY AFTER Step A is sealed, append the new interrupting User message!
            self.history.append({"role": "user", "content": user_message})
            task = self._launch_turn_task(
                new_epoch,
                user_message,
                turn_runner,
                critical_immediate=critical_immediate,
            )
            return TurnSubmissionResult(
                decision=CollisionDecision.INTERRUPT,
                epoch=new_epoch,
                reason="BARGE_IN_INTERRUPTED_PRIOR_TURN",
                patched_tool_calls=patched_count,
                sealed_stream_prefix=sealed_prefix,
                task=task,
            )

        # 5. Idle immediate accept
        new_epoch = self._bump_epoch()
        self.delivered_stream_chunks.clear()
        sanitize_dangling_tool_calls(self.history)
        self.history.append({"role": "user", "content": user_message})
        task = self._launch_turn_task(
            new_epoch,
            user_message,
            turn_runner,
            critical_immediate=critical_immediate,
        )
        return TurnSubmissionResult(
            decision=CollisionDecision.ACCEPT,
            epoch=new_epoch,
            reason="ACCEPTED_IDLE",
            task=task,
        )

    async def execute_guarded_write(
        self,
        tool_key: str,
        precheck_coro_fn: Callable[[], Awaitable[Any]],
        critical_commit_coro_fn: Callable[..., Awaitable[T]],
        *,
        epoch: int | None = None,
    ) -> T:
        """Two-stage guarded write executor:
        - Rejects duplicate in-flight writes (`DUPLICATE_IN_FLIGHT_WRITE_REJECTED`).
        - Runs `precheck_coro_fn` with `critical_write_locked == False` so user barge-in CAN cancel safely.
        - Acquires `critical_write_locked = True` and wraps `critical_commit_coro_fn` in
          `asyncio.shield(...)` so committed payment/refund receipts are never lost mid-flight.
        """
        bound_epoch = self.active_epoch if epoch is None else epoch
        if bound_epoch != self.active_epoch:
            raise StaleEpochError(bound_epoch, self.active_epoch)

        if tool_key in self._in_flight_writes:
            raise DuplicateInFlightWriteError(tool_key)

        self._in_flight_writes.add(tool_key)
        entered_commit = False
        try:
            # Phase 1: Cancellable precheck (critical_write_locked remains False)
            self.current_stage = TurnStage.READ_ONLY_TOOL
            precheck_result = await precheck_coro_fn()

            # Fence check immediately before entering non-interruptible critical section
            if bound_epoch != self.active_epoch:
                raise asyncio.CancelledError("Turn superseded by newer epoch before critical commit")

            # Phase 2: Non-interruptible shielded critical commit
            entered_commit = True
            self._acquire_critical_lock()
            self.current_stage = TurnStage.CRITICAL_WRITE

            async def _invoke_commit() -> T:
                try:
                    sig = inspect.signature(critical_commit_coro_fn)
                    positional_params = [
                        p
                        for p in sig.parameters.values()
                        if p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        )
                        and p.default is inspect.Parameter.empty
                    ]
                    if len(positional_params) >= 1:
                        res = await critical_commit_coro_fn(precheck_result)
                    else:
                        res = await critical_commit_coro_fn()
                    self.committed_write_receipts[tool_key] = res
                    return res
                finally:
                    self._in_flight_writes.discard(tool_key)
                    self._release_critical_lock()

            commit_task: asyncio.Task[T] = asyncio.create_task(_invoke_commit())
            return await asyncio.shield(commit_task)
        finally:
            if not entered_commit:
                self._in_flight_writes.discard(tool_key)

    async def wait_idle(self) -> None:
        """Wait until any active turn, critical commit, and queued turns have completed."""
        while True:
            await self._critical_idle_event.wait()
            active = self._active_task
            if active is not None and not active.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await active
                continue
            worker = self._queue_worker_task
            if worker is not None and not worker.done():
                await worker
                continue
            if not self._wait_queue:
                break

    def _bump_epoch(self) -> int:
        self.active_epoch += 1
        if self.envelope is not None:
            self.envelope.active_turn_epoch = self.active_epoch
        return self.active_epoch

    def _acquire_critical_lock(self) -> None:
        self._critical_lock_depth += 1
        self.critical_write_locked = True
        self._critical_idle_event.clear()

    def _release_critical_lock(self) -> None:
        self._critical_lock_depth = max(0, self._critical_lock_depth - 1)
        if self._critical_lock_depth == 0:
            self.critical_write_locked = False
            self._critical_idle_event.set()

    def _launch_turn_task(
        self,
        epoch: int,
        user_message: str,
        turn_runner: Callable[[TurnExecutionContext], Awaitable[Any]],
        *,
        critical_immediate: bool = False,
    ) -> asyncio.Task[Any]:
        ctx = TurnExecutionContext(
            coordinator=self,
            epoch=epoch,
            user_message=user_message,
        )
        if critical_immediate:
            self._acquire_critical_lock()
            self.current_stage = TurnStage.CRITICAL_WRITE

        async def _wrapped() -> Any:
            if not critical_immediate:
                self.current_stage = TurnStage.DU_COMPILING
            self._active_user_norm = " ".join(user_message.strip().split())
            try:
                result = await turn_runner(ctx)
                if self.active_epoch == epoch and self.delivered_stream_chunks:
                    full_reply = "".join(self.delivered_stream_chunks)
                    self.delivered_stream_chunks.clear()
                    self.history.append({"role": "assistant", "content": full_reply})
                return result
            finally:
                if critical_immediate:
                    self._release_critical_lock()
                if self.active_epoch == epoch:
                    self.current_stage = TurnStage.IDLE
                    self._active_user_norm = None

        task = asyncio.create_task(_wrapped())
        self._active_task = task
        return task

    async def _drain_enqueued_turns(self) -> None:
        while self._wait_queue:
            await self._critical_idle_event.wait()
            active = self._active_task
            if active is not None and not active.done():
                with contextlib.suppress(asyncio.CancelledError, Exception):
                    await active
            if self.critical_write_locked:
                continue

            req = self._wait_queue.popleft()
            new_epoch = self._bump_epoch()
            self.delivered_stream_chunks.clear()
            sanitize_dangling_tool_calls(self.history)
            self.history.append({"role": "user", "content": req.user_message})
            task = self._launch_turn_task(
                new_epoch,
                req.user_message,
                req.turn_runner,
                critical_immediate=req.critical_immediate,
            )
            try:
                outcome = await task
                if not req.completion_future.done():
                    req.completion_future.set_result(outcome)
            except asyncio.CancelledError:
                if not req.completion_future.done():
                    req.completion_future.cancel()
            except Exception as exc:
                if not req.completion_future.done():
                    req.completion_future.set_exception(exc)
