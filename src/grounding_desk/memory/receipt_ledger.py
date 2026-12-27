"""Authoritative Tool Receipt Ledger & >2KB Large-Payload Artifact Offloader.

Prevents context window bloat from verbose ERP/WMS JSON responses by offloading payloads
exceeding `max_inline_bytes` (2048 B) to `artifact://{session_id}/{call_id}.json`, while
preserving a compact `<200 token` business projection and on-demand JSONPath slice inspection
(e.g. `$.warehouse_trace[-3:]` or `$.pricing_breakdown`).
"""

from __future__ import annotations

import json
import math
import re
import time
import uuid
from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts.memory import ReceiptProvenance, ToolReceipt

ENTITY_ID_RE = re.compile(r"\b(?:ORD|RF|EXC|SF|CPN)-[A-Za-z0-9_-]+\b", re.ASCII)
_CJK_RE = re.compile(r"[\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")

_PRIORITY_SCALAR_KEYS: tuple[str, ...] = (
    "order_id",
    "refund_id",
    "exchange_id",
    "waybill_id",
    "coupon_id",
    "status",
    "order_status",
    "refund_status",
    "logistics_status",
    "state",
    "pay_amount",
    "refund_amount",
    "amount",
    "amount_cny",
    "currency",
    "sku_id",
    "item_name",
    "carrier",
    "can_refund",
    "can_modify_address",
    "error_code",
    "message",
    "updated_at",
)

_PATH_TOKEN_RE = re.compile(
    r"""
    (?:\.([A-Za-z0-9_]+))                       # .field
    |(?:\['([^']+)'\])                          # ['field']
    |(?:\["([^"]+)"\])                          # ["field"]
    |(?:\[(\*|-?\d+|(?:-?\d*)?:(?:-?\d*)?(?::(?:-?\d*)?)?)\])  # [0], [-3:], [*]
    """,
    re.VERBOSE,
)


def _estimate_compact_tokens(text: str) -> int:
    if not text:
        return 0
    cjk_count = len(_CJK_RE.findall(text))
    non_cjk_chars = max(0, len(text) - cjk_count)
    return max(1, cjk_count + math.ceil(non_cjk_chars / 4))


def extract_entity_ids_from_obj(obj: Any) -> list[str]:
    """Deterministically extract canonical business entity IDs (`ORD-`, `RF-`, `EXC-`, `SF-`, `CPN-`)."""
    raw = obj if isinstance(obj, str) else json.dumps(obj, ensure_ascii=False, default=str)
    seen: dict[str, None] = {}
    for match in ENTITY_ID_RE.findall(raw):
        seen.setdefault(match, None)
    return list(seen.keys())


class OffloadedPayloadResult(BaseModel):
    """Projection + artifact reference returned by `PayloadOffloader`."""

    offloaded: bool
    artifact_uri: str | None = None
    raw_byte_size: int
    projection: dict[str, Any] = Field(default_factory=dict)
    projection_text: str = "{}"
    estimated_tokens: int = 0
    entity_refs: list[str] = Field(default_factory=list)


class PayloadOffloader:
    """Offloads >2KB JSON tool responses to an addressable in-memory artifact store
    with `<200 token` business projection and dotted/slice JSONPath inspection.
    """

    def __init__(
        self,
        max_inline_bytes: int = 2048,
        *,
        max_projection_tokens: int = 190,
    ) -> None:
        if max_inline_bytes <= 0:
            raise ValueError("max_inline_bytes must be positive")
        self.max_inline_bytes = max_inline_bytes
        self.max_projection_tokens = min(max_projection_tokens, 195)
        self._artifacts: dict[str, Any] = {}

    @property
    def artifact_uris(self) -> list[str]:
        return list(self._artifacts.keys())

    def offload(
        self,
        session_id: str,
        call_id: str,
        payload: Any,
    ) -> OffloadedPayloadResult:
        """Inspect a tool payload; if UTF-8 serialized JSON exceeds `max_inline_bytes`,
        persist full object at `artifact://{session_id}/{call_id}.json` and emit a `<200 token` projection.
        """
        parsed = json.loads(payload) if isinstance(payload, str) else payload
        serialized = json.dumps(parsed, ensure_ascii=False, separators=(",", ":"), default=str)
        raw_bytes = len(serialized.encode("utf-8"))
        entities = extract_entity_ids_from_obj(serialized)

        if raw_bytes <= self.max_inline_bytes:
            inline_proj = parsed if isinstance(parsed, dict) else {"value": parsed}
            proj_text = json.dumps(
                inline_proj, ensure_ascii=False, separators=(",", ":"), default=str
            )
            # Even inline projections are token-checked; if token count >= 200, compact it too.
            tok_est = _estimate_compact_tokens(proj_text)
            if tok_est < 200:
                return OffloadedPayloadResult(
                    offloaded=False,
                    artifact_uri=None,
                    raw_byte_size=raw_bytes,
                    projection=inline_proj,
                    projection_text=proj_text,
                    estimated_tokens=tok_est,
                    entity_refs=entities,
                )

        uri = f"artifact://{session_id}/{call_id}.json"
        self._artifacts[uri] = parsed
        projection = self._build_business_projection(parsed, uri, raw_bytes, entities)
        proj_text = json.dumps(
            projection, ensure_ascii=False, separators=(",", ":"), default=str
        )
        tok_est = _estimate_compact_tokens(proj_text)

        return OffloadedPayloadResult(
            offloaded=True,
            artifact_uri=uri,
            raw_byte_size=raw_bytes,
            projection=projection,
            projection_text=proj_text,
            estimated_tokens=tok_est,
            entity_refs=entities,
        )

    def inspect_artifact(self, uri: str, json_path: str = "$") -> Any:
        """Inspect a stored artifact via dotted & slice JSONPath expressions.

        Supported syntax examples:
        - `$`
        - `$.pricing_breakdown`
        - `$.pricing_breakdown.shipping_fee`
        - `$.warehouse_trace[-3:]`
        - `$.warehouse_trace[0]`
        - `$.items[*].sku_id`
        """
        if uri not in self._artifacts:
            raise KeyError(f"Artifact URI not found: {uri}")

        target = self._artifacts[uri]
        path = json_path.strip()
        if not path or path == "$":
            return target

        if path.startswith("$"):
            remainder = path[1:]
        else:
            remainder = f".{path}" if not path.startswith("[") else path

        pos = 0
        steps: list[tuple[str, Any]] = []
        while pos < len(remainder):
            match = _PATH_TOKEN_RE.match(remainder, pos)
            if not match:
                raise ValueError(
                    f"Unsupported JSONPath syntax at offset {pos} in '{json_path}'"
                )
            dot_key, sq_key, dq_key, bracket_expr = match.groups()
            key = dot_key or sq_key or dq_key
            if key is not None:
                steps.append(("key", key))
            elif bracket_expr is not None:
                if bracket_expr == "*":
                    steps.append(("wildcard", None))
                elif ":" in bracket_expr:
                    parts = bracket_expr.split(":")
                    if len(parts) > 3:
                        raise ValueError(f"Invalid slice '{bracket_expr}' in '{json_path}'")
                    slice_args = [int(p) if p != "" else None for p in parts]
                    while len(slice_args) < 3:
                        slice_args.append(None)
                    steps.append(("slice", slice(slice_args[0], slice_args[1], slice_args[2])))
                else:
                    steps.append(("index", int(bracket_expr)))
            pos = match.end()

        return self._apply_path_steps(target, steps)

    @classmethod
    def _apply_path_steps(cls, current: Any, steps: list[tuple[str, Any]]) -> Any:
        if not steps:
            return current

        op, arg = steps[0]
        rest = steps[1:]

        if op == "key":
            if isinstance(current, dict):
                if arg not in current:
                    raise KeyError(f"Key '{arg}' not present in artifact object")
                return cls._apply_path_steps(current[arg], rest)
            if isinstance(current, list):
                return [cls._apply_path_steps(item[arg], rest) for item in current if isinstance(item, dict) and arg in item]
            raise TypeError(f"Cannot access field '{arg}' on {type(current).__name__}")

        if op == "index":
            if not isinstance(current, (list, tuple)):
                raise TypeError(f"Cannot index into {type(current).__name__}")
            return cls._apply_path_steps(current[arg], rest)

        if op == "slice":
            if not isinstance(current, (list, tuple)):
                raise TypeError(f"Cannot slice {type(current).__name__}")
            sliced = list(current[arg])
            if not rest:
                return sliced
            return [cls._apply_path_steps(elem, rest) for elem in sliced]

        if op == "wildcard":
            if isinstance(current, list):
                return [cls._apply_path_steps(elem, rest) for elem in current]
            if isinstance(current, dict):
                return [cls._apply_path_steps(val, rest) for val in current.values()]
            raise TypeError(f"Cannot apply wildcard [*] on {type(current).__name__}")

        raise ValueError(f"Unknown path step: {op}")

    def _build_business_projection(
        self,
        parsed: Any,
        uri: str,
        raw_bytes: int,
        entities: list[str],
    ) -> dict[str, Any]:
        proj: dict[str, Any] = {
            "_artifact_uri": uri,
            "_offloaded_bytes": raw_bytes,
        }
        if entities:
            proj["entity_refs"] = entities[:6]

        if isinstance(parsed, dict):
            # 1. Extract prioritized scalar business facts first
            for key in _PRIORITY_SCALAR_KEYS:
                if key in parsed and isinstance(parsed[key], (str, int, float, bool)):
                    val = parsed[key]
                    if isinstance(val, str) and len(val) > 48:
                        val = val[:45] + "..."
                    proj[key] = val
                    if not self._fits_budget(proj):
                        proj.pop(key, None)
                        break

            # 2. Add compact inspectable pointers for nested dicts/lists or remaining scalars
            inspectable_paths: list[str] = []
            for key, val in parsed.items():
                if key in proj:
                    continue
                if isinstance(val, list):
                    hint = f"$.{key}[-3:] (len={len(val)})" if len(val) > 3 else f"$.{key} (len={len(val)})"
                    inspectable_paths.append(hint)
                elif isinstance(val, dict):
                    inspectable_paths.append(f"$.{key}")
                elif isinstance(val, (str, int, float, bool)) and len(proj) < 10:
                    candidate_val = val[:36] + "..." if isinstance(val, str) and len(val) > 36 else val
                    proj[key] = candidate_val
                    if not self._fits_budget(proj):
                        proj.pop(key, None)

            if inspectable_paths:
                for count in range(min(len(inspectable_paths), 6), 0, -1):
                    proj["inspect_paths"] = inspectable_paths[:count]
                    if self._fits_budget(proj):
                        break
                else:
                    proj.pop("inspect_paths", None)
        elif isinstance(parsed, list):
            proj["list_length"] = len(parsed)
            proj["inspect_paths"] = ["$[-3:]", "$[0]"]

        return proj

    def _fits_budget(self, candidate_proj: dict[str, Any]) -> bool:
        serialized = json.dumps(
            candidate_proj, ensure_ascii=False, separators=(",", ":"), default=str
        )
        return _estimate_compact_tokens(serialized) <= self.max_projection_tokens


class ReceiptLedgerManager:
    """Session/runtime ledger tracking authoritative `ToolReceipt`s, TTL freshness,
    verified business entity IDs, and offloaded payload artifacts.
    """

    def __init__(
        self,
        *,
        session_id: str | None = None,
        offloader: PayloadOffloader | None = None,
    ) -> None:
        self.default_session_id = session_id
        self.offloader = offloader if offloader is not None else PayloadOffloader()
        self._receipts: list[ToolReceipt] = []

    @property
    def receipts(self) -> list[ToolReceipt]:
        return list(self._receipts)

    def record_receipt(self, receipt: ToolReceipt) -> ToolReceipt:
        """Append an already-constructed `ToolReceipt` to the ledger."""
        if receipt.provenance != "TOOL_VERIFIED" and receipt.entity_refs:
            # Defensive invariant: non-verified receipts cannot confer verified entity authority.
            receipt = receipt.model_copy(update={"entity_refs": []})
        self._receipts.append(receipt)
        return receipt

    def record_tool_outcome(
        self,
        tool_name: str,
        provenance: ReceiptProvenance,
        *,
        session_id: str | None = None,
        turn_index: int = 0,
        call_id: str | None = None,
        payload: Any = None,
        entity_refs: list[str] | None = None,
        summary_facts: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
        error_code: str | None = None,
        ttl_seconds: int = 60,
        verified_at_ts: float | None = None,
    ) -> ToolReceipt:
        """Record a tool execution outcome, automatically offloading `>2KB` payloads
        and indexing verified entity IDs when `provenance == 'TOOL_VERIFIED'`.
        """
        sid = session_id or self.default_session_id or "default_session"
        cid = call_id or f"call_{uuid.uuid4().hex[:8]}"
        ts = verified_at_ts if verified_at_ts is not None else time.time()

        artifact_uri: str | None = None
        raw_byte_size = 0
        merged_facts: dict[str, Any] = dict(summary_facts or {})
        extracted_entities: list[str] = list(entity_refs or [])

        if payload is not None:
            offload_res = self.offloader.offload(sid, cid, payload)
            artifact_uri = offload_res.artifact_uri
            raw_byte_size = offload_res.raw_byte_size
            if not merged_facts:
                merged_facts = dict(offload_res.projection)
            for ent in offload_res.entity_refs:
                if ent not in extracted_entities:
                    extracted_entities.append(ent)
        elif merged_facts:
            raw_byte_size = len(
                json.dumps(merged_facts, ensure_ascii=False, default=str).encode("utf-8")
            )
            for ent in extract_entity_ids_from_obj(merged_facts):
                if ent not in extracted_entities:
                    extracted_entities.append(ent)

        verified_entities = extracted_entities if provenance == "TOOL_VERIFIED" else []

        receipt = ToolReceipt(
            session_id=sid,
            turn_index=turn_index,
            tool_name=tool_name,
            provenance=provenance,
            entity_refs=verified_entities,
            summary_facts=merged_facts,
            artifact_uri=artifact_uri,
            raw_byte_size=raw_byte_size,
            idempotency_key=idempotency_key,
            error_code=error_code,
            verified_at_ts=ts,
            ttl_seconds=ttl_seconds,
        )
        self._receipts.append(receipt)
        return receipt

    def get_receipts(
        self,
        *,
        session_id: str | None = None,
        provenance: ReceiptProvenance | None = None,
        require_fresh: bool = False,
        now_ts: float | None = None,
    ) -> list[ToolReceipt]:
        """Query recorded receipts filtered by session, provenance, and freshness TTL."""
        target_sid = session_id or self.default_session_id
        results: list[ToolReceipt] = []
        for rcp in self._receipts:
            if target_sid is not None and rcp.session_id != target_sid:
                continue
            if provenance is not None and rcp.provenance != provenance:
                continue
            if require_fresh and not rcp.is_fresh(now_ts):
                continue
            results.append(rcp)
        return results

    def get_verified_entities(
        self,
        require_fresh: bool = False,
        *,
        now_ts: float | None = None,
        session_id: str | None = None,
    ) -> set[str]:
        """Return the set of authoritative business entity IDs backed by `TOOL_VERIFIED` receipts."""
        verified_receipts = self.get_receipts(
            session_id=session_id,
            provenance="TOOL_VERIFIED",
            require_fresh=require_fresh,
            now_ts=now_ts,
        )
        entities: set[str] = set()
        for rcp in verified_receipts:
            for ent in rcp.entity_refs:
                entities.add(ent)
            for ent in extract_entity_ids_from_obj(rcp.summary_facts):
                entities.add(ent)
        return entities

    def inspect_artifact(self, uri: str, json_path: str = "$") -> Any:
        """Delegate JSONPath slice inspection to the underlying `PayloadOffloader`."""
        return self.offloader.inspect_artifact(uri, json_path)
