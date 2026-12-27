"""Time-Travel Session Debugger: Event Replay, Historical Forking & Structural Diffs.

Operates over immutable `dialogue_session_events` records in any `AbstractSessionStore`
to enable deterministic incident forensics, counterfactual branching (`fork_at_version`),
and granular structural diffs (`diff_snapshots`) across frame stacks, constraint-aware
slots, seat ownership transitions, and 2PC confirmation locks.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, computed_field

from grounding_desk.contracts import (
    ConstraintAwareSlotEntry,
    DialogueFrame,
    PendingConfirmation,
    SessionEnvelope,
    SessionOwnership,
)
from grounding_desk.storage.base import AbstractSessionStore, SessionEventRecord


class FrameDiffEntry(BaseModel):
    """Structural lifecycle diff of a single `DialogueFrame` between two snapshots."""

    frame_id: str
    flow_id: str
    change_type: Literal["ADDED", "REMOVED", "MODIFIED"]
    status_before: str | None = None
    status_after: str | None = None
    step_before: str | None = None
    step_after: str | None = None
    tier_before: Literal["ACTIVE_STACK", "DORMANT"] | None = None
    tier_after: Literal["ACTIVE_STACK", "DORMANT"] | None = None


class SlotDiffEntry(BaseModel):
    """Granular constraint-aware slot mutation between two snapshots."""

    frame_id: str
    flow_id: str
    slot_key: str
    change_type: Literal["ADDED", "REMOVED", "MODIFIED"]
    value_before: Any | None = None
    value_after: Any | None = None
    excluded_before: list[str] = Field(default_factory=list)
    excluded_after: list[str] = Field(default_factory=list)
    failed_remedies_before: list[str] = Field(default_factory=list)
    failed_remedies_after: list[str] = Field(default_factory=list)
    confirmed_before: bool = False
    confirmed_after: bool = False


class ConfirmationLockDiff(BaseModel):
    """Two-Phase Confirmation (`PendingConfirmation`) lock state change."""

    frame_id: str
    flow_id: str
    change_type: Literal["LOCK_ACQUIRED", "LOCK_RELEASED", "LOCK_ROTATED"]
    confirm_id_before: str | None = None
    confirm_id_after: str | None = None
    action_name: str
    snapshot_hash_before: str | None = None
    snapshot_hash_after: str | None = None


class SnapshotDiff(BaseModel):
    """Comprehensive structural diff between two `SessionEnvelope` versions."""

    from_session_id: str
    to_session_id: str
    from_version: int
    to_version: int

    ownership_changed: bool
    ownership_before: SessionOwnership
    ownership_after: SessionOwnership

    active_frame_before: str | None = None
    active_frame_after: str | None = None
    active_flow_before: str | None = None
    active_flow_after: str | None = None

    frames_added: list[str] = Field(default_factory=list)
    frames_removed: list[str] = Field(default_factory=list)
    frame_diffs: list[FrameDiffEntry] = Field(default_factory=list)
    slot_diffs: list[SlotDiffEntry] = Field(default_factory=list)
    confirmation_lock_changes: list[ConfirmationLockDiff] = Field(default_factory=list)

    @computed_field
    @property
    def has_changes(self) -> bool:
        return bool(
            self.ownership_changed
            or self.frame_diffs
            or self.slot_diffs
            or self.confirmation_lock_changes
            or self.active_frame_before != self.active_frame_after
        )


def _unwrap_envelope(target: SessionEnvelope | SessionEventRecord) -> SessionEnvelope:
    if isinstance(target, SessionEventRecord):
        return target.envelope_snapshot
    return target


def _collect_all_frames(
    envelope: SessionEnvelope,
) -> dict[str, tuple[DialogueFrame, Literal["ACTIVE_STACK", "DORMANT"]]]:
    indexed: dict[str, tuple[DialogueFrame, Literal["ACTIVE_STACK", "DORMANT"]]] = {}
    for frm in envelope.frame_stack:
        indexed[frm.frame_id] = (frm, "ACTIVE_STACK")
    for frm in envelope.dormant_frames:
        indexed[frm.frame_id] = (frm, "DORMANT")
    return indexed


def _slot_changed(a: ConstraintAwareSlotEntry, b: ConstraintAwareSlotEntry) -> bool:
    return (
        a.value != b.value
        or a.excluded_values != b.excluded_values
        or a.failed_remedies != b.failed_remedies
        or a.confirmed != b.confirmed
    )


def _diff_confirmation_lock(
    frame_id: str,
    flow_id: str,
    before: PendingConfirmation | None,
    after: PendingConfirmation | None,
) -> ConfirmationLockDiff | None:
    if before is None and after is None:
        return None
    if before is None and after is not None:
        return ConfirmationLockDiff(
            frame_id=frame_id,
            flow_id=flow_id,
            change_type="LOCK_ACQUIRED",
            confirm_id_before=None,
            confirm_id_after=after.confirm_id,
            action_name=after.action_name,
            snapshot_hash_before=None,
            snapshot_hash_after=after.snapshot_hash,
        )
    if before is not None and after is None:
        return ConfirmationLockDiff(
            frame_id=frame_id,
            flow_id=flow_id,
            change_type="LOCK_RELEASED",
            confirm_id_before=before.confirm_id,
            confirm_id_after=None,
            action_name=before.action_name,
            snapshot_hash_before=before.snapshot_hash,
            snapshot_hash_after=None,
        )
    assert before is not None and after is not None
    if (
        before.confirm_id != after.confirm_id
        or before.snapshot_hash != after.snapshot_hash
        or before.action_name != after.action_name
    ):
        return ConfirmationLockDiff(
            frame_id=frame_id,
            flow_id=flow_id,
            change_type="LOCK_ROTATED",
            confirm_id_before=before.confirm_id,
            confirm_id_after=after.confirm_id,
            action_name=after.action_name,
            snapshot_hash_before=before.snapshot_hash,
            snapshot_hash_after=after.snapshot_hash,
        )
    return None


class TimeTravelDebugger:
    """Time-travel inspection, counterfactual branching, and structural snapshot differ."""

    def __init__(self, store: AbstractSessionStore) -> None:
        self._store = store

    async def list_events(self, session_id: str) -> list[SessionEventRecord]:
        """Return the ordered timeline of `SessionEventRecord`s for `session_id`."""
        return await self._store.list_session_events(session_id)

    async def get_snapshot_at_version(
        self,
        session_id: str,
        version: int,
    ) -> SessionEnvelope | None:
        """Retrieve an isolated deep copy of `SessionEnvelope` at exact `state_version`."""
        record = await self._store.get_session_event(session_id, version)
        if record is None:
            return None
        return record.envelope_snapshot.model_copy(deep=True)

    async def fork_at_version(
        self,
        session_id: str,
        version: int,
        new_session_id: str,
    ) -> SessionEnvelope:
        """Fork `session_id` at historical `version` into an independent live `new_session_id`.

        Preserves `state_version` so version-bound `PendingQuestion` and `PendingConfirmation`
        locks remain structurally valid, while resetting `active_turn_epoch` to `0` for fresh
        turn orchestration on the forked timeline.
        """
        if new_session_id == session_id:
            raise ValueError("new_session_id must differ from source session_id")

        snapshot = await self.get_snapshot_at_version(session_id, version)
        if snapshot is None:
            raise ValueError(
                f"Cannot fork session '{session_id}': state_version {version} does not exist"
            )

        forked = snapshot.model_copy(deep=True)
        forked.session_id = new_session_id
        forked.active_turn_epoch = 0
        return await self._store.create_forked_envelope(
            envelope=forked,
            source_session_id=session_id,
            source_version=version,
        )

    def diff_snapshots(
        self,
        v_from: SessionEnvelope | SessionEventRecord,
        v_to: SessionEnvelope | SessionEventRecord,
    ) -> SnapshotDiff:
        """Compute structural diff between two `SessionEnvelope` snapshots (or event records)."""
        env_from = _unwrap_envelope(v_from)
        env_to = _unwrap_envelope(v_to)

        frames_from = _collect_all_frames(env_from)
        frames_to = _collect_all_frames(env_to)

        ordered_ids: list[str] = list(frames_from.keys())
        for fid in frames_to:
            if fid not in frames_from:
                ordered_ids.append(fid)

        frames_added: list[str] = []
        frames_removed: list[str] = []
        frame_diffs: list[FrameDiffEntry] = []
        slot_diffs: list[SlotDiffEntry] = []
        lock_diffs: list[ConfirmationLockDiff] = []

        for fid in ordered_ids:
            in_from = frames_from.get(fid)
            in_to = frames_to.get(fid)

            if in_from is None and in_to is not None:
                frm_after, tier_after = in_to
                frames_added.append(fid)
                frame_diffs.append(
                    FrameDiffEntry(
                        frame_id=fid,
                        flow_id=frm_after.flow_id,
                        change_type="ADDED",
                        status_after=frm_after.status.value,
                        step_after=frm_after.step_id,
                        tier_after=tier_after,
                    )
                )
                for skey, sentry in frm_after.local_slots.items():
                    slot_diffs.append(
                        SlotDiffEntry(
                            frame_id=fid,
                            flow_id=frm_after.flow_id,
                            slot_key=skey,
                            change_type="ADDED",
                            value_after=sentry.value,
                            excluded_after=list(sentry.excluded_values),
                            failed_remedies_after=list(sentry.failed_remedies),
                            confirmed_after=sentry.confirmed,
                        )
                    )
                lock_change = _diff_confirmation_lock(
                    fid, frm_after.flow_id, None, frm_after.pending_confirmation
                )
                if lock_change is not None:
                    lock_diffs.append(lock_change)

            elif in_from is not None and in_to is None:
                frm_before, tier_before = in_from
                frames_removed.append(fid)
                frame_diffs.append(
                    FrameDiffEntry(
                        frame_id=fid,
                        flow_id=frm_before.flow_id,
                        change_type="REMOVED",
                        status_before=frm_before.status.value,
                        step_before=frm_before.step_id,
                        tier_before=tier_before,
                    )
                )
                for skey, sentry in frm_before.local_slots.items():
                    slot_diffs.append(
                        SlotDiffEntry(
                            frame_id=fid,
                            flow_id=frm_before.flow_id,
                            slot_key=skey,
                            change_type="REMOVED",
                            value_before=sentry.value,
                            excluded_before=list(sentry.excluded_values),
                            failed_remedies_before=list(sentry.failed_remedies),
                            confirmed_before=sentry.confirmed,
                        )
                    )
                lock_change = _diff_confirmation_lock(
                    fid, frm_before.flow_id, frm_before.pending_confirmation, None
                )
                if lock_change is not None:
                    lock_diffs.append(lock_change)

            else:
                assert in_from is not None and in_to is not None
                frm_before, tier_before = in_from
                frm_after, tier_after = in_to

                if (
                    frm_before.status != frm_after.status
                    or frm_before.step_id != frm_after.step_id
                    or tier_before != tier_after
                ):
                    frame_diffs.append(
                        FrameDiffEntry(
                            frame_id=fid,
                            flow_id=frm_after.flow_id,
                            change_type="MODIFIED",
                            status_before=frm_before.status.value,
                            status_after=frm_after.status.value,
                            step_before=frm_before.step_id,
                            step_after=frm_after.step_id,
                            tier_before=tier_before,
                            tier_after=tier_after,
                        )
                    )

                slot_keys = list(frm_before.local_slots.keys())
                for skey in frm_after.local_slots:
                    if skey not in frm_before.local_slots:
                        slot_keys.append(skey)

                for skey in slot_keys:
                    s_before = frm_before.local_slots.get(skey)
                    s_after = frm_after.local_slots.get(skey)
                    if s_before is None and s_after is not None:
                        slot_diffs.append(
                            SlotDiffEntry(
                                frame_id=fid,
                                flow_id=frm_after.flow_id,
                                slot_key=skey,
                                change_type="ADDED",
                                value_after=s_after.value,
                                excluded_after=list(s_after.excluded_values),
                                failed_remedies_after=list(s_after.failed_remedies),
                                confirmed_after=s_after.confirmed,
                            )
                        )
                    elif s_before is not None and s_after is None:
                        slot_diffs.append(
                            SlotDiffEntry(
                                frame_id=fid,
                                flow_id=frm_after.flow_id,
                                slot_key=skey,
                                change_type="REMOVED",
                                value_before=s_before.value,
                                excluded_before=list(s_before.excluded_values),
                                failed_remedies_before=list(s_before.failed_remedies),
                                confirmed_before=s_before.confirmed,
                            )
                        )
                    elif s_before is not None and s_after is not None and _slot_changed(
                        s_before, s_after
                    ):
                        slot_diffs.append(
                            SlotDiffEntry(
                                frame_id=fid,
                                flow_id=frm_after.flow_id,
                                slot_key=skey,
                                change_type="MODIFIED",
                                value_before=s_before.value,
                                value_after=s_after.value,
                                excluded_before=list(s_before.excluded_values),
                                excluded_after=list(s_after.excluded_values),
                                failed_remedies_before=list(s_before.failed_remedies),
                                failed_remedies_after=list(s_after.failed_remedies),
                                confirmed_before=s_before.confirmed,
                                confirmed_after=s_after.confirmed,
                            )
                        )

                lock_change = _diff_confirmation_lock(
                    fid,
                    frm_after.flow_id,
                    frm_before.pending_confirmation,
                    frm_after.pending_confirmation,
                )
                if lock_change is not None:
                    lock_diffs.append(lock_change)

        af_before = env_from.active_frame
        af_after = env_to.active_frame

        return SnapshotDiff(
            from_session_id=env_from.session_id,
            to_session_id=env_to.session_id,
            from_version=env_from.state_version,
            to_version=env_to.state_version,
            ownership_changed=env_from.ownership != env_to.ownership,
            ownership_before=env_from.ownership,
            ownership_after=env_to.ownership,
            active_frame_before=af_before.frame_id if af_before else None,
            active_frame_after=af_after.frame_id if af_after else None,
            active_flow_before=env_from.active_flow_id,
            active_flow_after=env_to.active_flow_id,
            frames_added=frames_added,
            frames_removed=frames_removed,
            frame_diffs=frame_diffs,
            slot_diffs=slot_diffs,
            confirmation_lock_changes=lock_diffs,
        )

    async def diff_versions(
        self,
        session_id: str,
        version_from: int,
        version_to: int,
    ) -> SnapshotDiff:
        """Convenience helper loading two historical versions of `session_id` and diffing them."""
        snap_from = await self.get_snapshot_at_version(session_id, version_from)
        if snap_from is None:
            raise ValueError(f"Version {version_from} not found for session '{session_id}'")
        snap_to = await self.get_snapshot_at_version(session_id, version_to)
        if snap_to is None:
            raise ValueError(f"Version {version_to} not found for session '{session_id}'")
        return self.diff_snapshots(snap_from, snap_to)
