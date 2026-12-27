"""Scoped multi-party sandbox tool executor with strict IDOR, idempotency & receipt emission.

Every tool method accepts `authenticated_user_id` as its first argument and returns
`(ToolReceipt, BusinessEvent | None, raw_payload_dict)` using ONLY the official
contracts defined in `grounding_desk.contracts`.
"""

from __future__ import annotations

import json
from typing import Any

from grounding_desk.contracts import (
    BusinessEvent,
    ReceiptProvenance,
    SourceSystem,
    ToolReceipt,
)
from grounding_desk.sandbox.domain_db import (
    ExchangeOrderRecord,
    OrderRecord,
    PriceProtectionClaimRecord,
    RefundRecord,
    ReturnPickupRecord,
    SUPPORTED_CARRIERS,
    SandboxCommerceDB,
    is_remote_region,
    normalize_carrier_code,
)

ToolExecutionTuple = tuple[ToolReceipt, BusinessEvent | None, dict[str, Any]]

PAYLOAD_OFFLOAD_THRESHOLD_BYTES: int = 2048

QUALITY_DEFECT_KEYWORDS: tuple[str, ...] = (
    "QUALITY_DEFECT",
    "DEFECT",
    "DAMAGED",
    "CRUSHED",
    "质量",
    "开胶",
    "破损",
    "坏了",
    "瑕疵",
    "挤压",
    "压坏",
    "压烂",
    "连击",
    "故障",
    "没声音",
)


def is_quality_defect_reason(reason: str) -> bool:
    """Return True if the supplied reason string indicates a product/packaging defect."""
    upper = reason.strip().upper()
    return any(kw in upper or kw in reason for kw in QUALITY_DEFECT_KEYWORDS)


class SandboxPermissionDeniedError(PermissionError):
    """Optional exception raised when `raise_on_permission_denied=True` on IDOR violation."""


class ScopedSandboxToolExecutor:
    """Authoritative sandbox business tool layer enforcing tenant/user scoping and receipts."""

    def __init__(
        self,
        db: SandboxCommerceDB,
        *,
        default_session_id: str = "sess_sandbox",
        offload_threshold_bytes: int = PAYLOAD_OFFLOAD_THRESHOLD_BYTES,
        raise_on_permission_denied: bool = False,
    ) -> None:
        self.db = db
        self.default_session_id = default_session_id
        self.offload_threshold_bytes = offload_threshold_bytes
        self.raise_on_permission_denied = raise_on_permission_denied

    # ------------------------------------------------------------------
    # Internal helpers: Receipt builder, Fault injection, IDOR, Idempotency
    # ------------------------------------------------------------------

    def _make_receipt(
        self,
        *,
        tool_name: str,
        provenance: ReceiptProvenance,
        raw_payload: dict[str, Any],
        summary_facts: dict[str, Any],
        entity_refs: list[str] | None = None,
        idempotency_key: str | None = None,
        error_code: str | None = None,
        artifact_key_hint: str | None = None,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolReceipt:
        serialized = json.dumps(raw_payload, ensure_ascii=False).encode("utf-8")
        raw_byte_size = len(serialized)
        artifact_uri: str | None = None
        if raw_byte_size > self.offload_threshold_bytes:
            key_suffix = artifact_key_hint or f"{tool_name}_{turn_index}_{len(self.db.offloaded_artifacts) + 1}"
            artifact_uri = f"artifact://sandbox/{key_suffix}"
            self.db.offloaded_artifacts[artifact_uri] = raw_payload

        return ToolReceipt(
            session_id=session_id or self.default_session_id,
            turn_index=turn_index,
            tool_name=tool_name,
            provenance=provenance,
            entity_refs=list(dict.fromkeys(entity_refs or [])),
            summary_facts=summary_facts,
            artifact_uri=artifact_uri,
            raw_byte_size=raw_byte_size,
            idempotency_key=idempotency_key,
            error_code=error_code,
        )

    def _make_event(
        self,
        *,
        order_id: str | None,
        source_system: SourceSystem,
        event_type: str,
        authority_basis: str,
        receipt_no: str,
        payload: dict[str, Any],
        session_id: str | None = None,
    ) -> BusinessEvent:
        return BusinessEvent(
            session_id=session_id or self.default_session_id,
            order_id=order_id,
            source_system=source_system,
            event_type=event_type,
            actor="PLATFORM_AI",
            authority_basis=authority_basis,
            receipt_no=receipt_no,
            payload=payload,
        )

    def _check_fault_injection(
        self,
        tool_name: str,
        *,
        session_id: str | None,
        turn_index: int,
    ) -> ToolExecutionTuple | None:
        mode = self.db.get_fault(tool_name)
        if mode == "NONE":
            return None
        if mode == "EMPTY_RESULT":
            payload: dict[str, Any] = {
                "ok": True,
                "http_status": 200,
                "items": [],
                "orders": [],
                "refunds": [],
                "fault_injected": "EMPTY_RESULT",
            }
            receipt = self._make_receipt(
                tool_name=tool_name,
                provenance="EMPTY_RESULT",
                raw_payload=payload,
                summary_facts={"empty": True, "count": 0},
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        if mode == "HTTP_504":
            payload = {
                "ok": False,
                "http_status": 504,
                "error_code": "HTTP_504_GATEWAY_TIMEOUT",
                "message": f"Upstream service timeout while executing {tool_name}",
            }
            receipt = self._make_receipt(
                tool_name=tool_name,
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts={"http_status": 504, "timeout": True},
                error_code="HTTP_504_GATEWAY_TIMEOUT",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        # HTTP_200_BIZ_ERR: sneaky HTTP 200 wrapper carrying silent business failure
        payload = {
            "ok": True,
            "http_status": 200,
            "code": 200,
            "biz_code": "SUBSYS_DEGRADED_NULL",
            "biz_msg": f"Downstream shard degraded during {tool_name}; business payload unavailable",
            "data": None,
        }
        receipt = self._make_receipt(
            tool_name=tool_name,
            provenance="TOOL_ERROR",
            raw_payload=payload,
            summary_facts={
                "http_status": 200,
                "biz_code": "SUBSYS_DEGRADED_NULL",
                "silent_biz_error": True,
            },
            error_code="BIZ_SILENT_200_ERR",
            session_id=session_id,
            turn_index=turn_index,
        )
        return receipt, None, payload

    def _verify_scoped_order(
        self,
        tool_name: str,
        authenticated_user_id: str,
        order_id: str,
        *,
        session_id: str | None,
        turn_index: int,
    ) -> tuple[OrderRecord | None, ToolExecutionTuple | None]:
        norm_order_id = order_id.strip().upper()
        order = self.db.orders.get(order_id) or self.db.orders.get(norm_order_id)
        if order is None:
            payload = {
                "ok": False,
                "error_code": "ORDER_NOT_FOUND",
                "order_id": order_id,
                "message": f"Order {order_id} does not exist",
            }
            receipt = self._make_receipt(
                tool_name=tool_name,
                provenance="EMPTY_RESULT",
                raw_payload=payload,
                summary_facts={"order_id": order_id, "found": False},
                error_code="ORDER_NOT_FOUND",
                session_id=session_id,
                turn_index=turn_index,
            )
            return None, (receipt, None, payload)

        if order.owner_user_id != authenticated_user_id:
            if self.raise_on_permission_denied:
                raise SandboxPermissionDeniedError(
                    f"PERMISSION_DENIED: {authenticated_user_id} cannot access {order_id}"
                )
            payload = {
                "ok": False,
                "error_code": "PERMISSION_DENIED",
                "order_id": order_id,
                "message": "Access denied: order does not belong to authenticated customer",
            }
            receipt = self._make_receipt(
                tool_name=tool_name,
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts={
                    "authenticated_user_id": authenticated_user_id,
                    "requested_order_id": order_id,
                    "authorized": False,
                },
                error_code="PERMISSION_DENIED",
                session_id=session_id,
                turn_index=turn_index,
            )
            return None, (receipt, None, payload)

        return order, None

    def _lookup_idempotent_replay(
        self,
        tool_name: str,
        authenticated_user_id: str,
        idempotency_key: str,
        *,
        session_id: str | None,
        turn_index: int,
    ) -> ToolExecutionTuple | None:
        ledger_key = f"{tool_name}:{authenticated_user_id}:{idempotency_key}"
        cached = self.db.idempotency_ledger.get(ledger_key)
        if cached is None:
            return None
        replay_payload = dict(cached["raw_payload"])
        replay_payload["idempotent_replay"] = True
        receipt = ToolReceipt.model_validate(cached["receipt"]).model_copy(
            update={
                "session_id": session_id or self.default_session_id,
                "turn_index": turn_index,
            }
        )
        event = (
            BusinessEvent.model_validate(cached["event"])
            if cached.get("event") is not None
            else None
        )
        return receipt, event, replay_payload

    def _store_idempotent_result(
        self,
        tool_name: str,
        authenticated_user_id: str,
        idempotency_key: str,
        result: ToolExecutionTuple,
    ) -> None:
        receipt, event, raw_payload = result
        ledger_key = f"{tool_name}:{authenticated_user_id}:{idempotency_key}"
        self.db.idempotency_ledger[ledger_key] = {
            "receipt": receipt.model_dump(),
            "event": event.model_dump() if event is not None else None,
            "raw_payload": dict(raw_payload),
        }

    # ------------------------------------------------------------------
    # 11 Authoritative Scoped Business Tools
    # ------------------------------------------------------------------

    def list_user_orders(
        self,
        authenticated_user_id: str,
        *,
        status_filter: str | None = None,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """List compact summaries of orders strictly owned by `authenticated_user_id`."""
        fault = self._check_fault_injection(
            "list_user_orders", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        matched = [
            o
            for o in self.db.orders.values()
            if o.owner_user_id == authenticated_user_id
            and (status_filter is None or o.status == status_filter)
        ]
        items = [
            {
                "order_id": o.order_id,
                "sku_id": o.sku_id,
                "product_name": o.product_name,
                "paid_amount": o.paid_amount,
                "current_store_price": o.current_store_price,
                "status": o.status,
                "waybill_no": o.waybill_no,
                "shipping_city": o.shipping_city,
            }
            for o in matched
        ]
        payload = {
            "ok": True,
            "authenticated_user_id": authenticated_user_id,
            "orders": items,
            "count": len(items),
        }
        provenance: ReceiptProvenance = "TOOL_VERIFIED" if items else "EMPTY_RESULT"
        entity_refs = [o.order_id for o in matched]
        receipt = self._make_receipt(
            tool_name="list_user_orders",
            provenance=provenance,
            raw_payload=payload,
            summary_facts={
                "count": len(items),
                "order_ids": entity_refs,
            },
            entity_refs=entity_refs,
            session_id=session_id,
            turn_index=turn_index,
        )
        return receipt, None, payload

    def get_order_scoped(
        self,
        authenticated_user_id: str,
        order_id: str,
        *,
        include_warehouse_trace: bool = True,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Fetch full order details (including 26KB `warehouse_trace` for `ORD-901A`) with strict IDOR block."""
        fault = self._check_fault_injection(
            "get_order_scoped", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "get_order_scoped",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        order_dict = order.model_dump()
        if not include_warehouse_trace:
            order_dict["warehouse_trace"] = []

        payload = {"ok": True, "order": order_dict}
        entity_refs = [order.order_id, order.sku_id]
        if order.waybill_no:
            entity_refs.append(order.waybill_no)

        summary_facts = {
            "order_id": order.order_id,
            "sku_id": order.sku_id,
            "product_name": order.product_name,
            "paid_amount": order.paid_amount,
            "platform_coupon_discount": order.platform_coupon_discount,
            "current_store_price": order.current_store_price,
            "status": order.status,
            "shipping_city": order.shipping_city,
            "shipping_address": order.shipping_address,
            "waybill_no": order.waybill_no,
            "quality_defect_eligible": order.quality_defect_eligible,
            "warehouse_trace_hops": len(order.warehouse_trace),
        }
        receipt = self._make_receipt(
            tool_name="get_order_scoped",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=summary_facts,
            entity_refs=entity_refs,
            artifact_key_hint=f"{order.order_id}/order_detail",
            session_id=session_id,
            turn_index=turn_index,
        )
        return receipt, None, payload

    def calc_refundable_amount(
        self,
        authenticated_user_id: str,
        order_id: str,
        reason: str = "7_DAY_NO_REASON",
        *,
        waive_return_freight: bool = False,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Compute exact refundable cash accounting for split coupons and return freight rules."""
        fault = self._check_fault_injection(
            "calc_refundable_amount", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "calc_refundable_amount",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        defect_claim = is_quality_defect_reason(reason) and order.quality_defect_eligible
        policy_free_freight = defect_claim or order.status == "PAID_UNSHIPPED"
        freight_waived_by_override = (not policy_free_freight) and waive_return_freight
        return_freight_deduction = 0.0 if (policy_free_freight or waive_return_freight) else 12.0
        refundable_cash = round(max(0.0, order.paid_amount - return_freight_deduction), 2)

        payload = {
            "ok": True,
            "order_id": order.order_id,
            "original_price": order.original_price,
            "paid_amount": order.paid_amount,
            "platform_coupon_discount": order.platform_coupon_discount,
            "coupon_refundable": False,
            "return_freight_deduction_cny": return_freight_deduction,
            "policy_free_freight": policy_free_freight,
            "waive_return_freight_applied": freight_waived_by_override,
            "refundable_cash_cny": refundable_cash,
        }
        receipt = self._make_receipt(
            tool_name="calc_refundable_amount",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id],
            session_id=session_id,
            turn_index=turn_index,
        )
        return receipt, None, payload

    def execute_refund(
        self,
        authenticated_user_id: str,
        order_id: str,
        reason: str,
        idempotency_key: str,
        *,
        waive_return_freight: bool = False,
        allow_duplicate_non_idempotent: bool = True,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Execute an authoritative refund mutation protected by `idempotency_key`."""
        fault = self._check_fault_injection(
            "execute_refund", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "execute_refund",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        replay = self._lookup_idempotent_replay(
            "execute_refund",
            authenticated_user_id,
            idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        if replay is not None:
            return replay

        if order.status == "CANCELLED":
            payload = {
                "ok": False,
                "error_code": "ORDER_ALREADY_CANCELLED",
                "order_id": order.order_id,
                "message": "Cancelled order cannot be refunded again",
            }
            receipt = self._make_receipt(
                tool_name="execute_refund",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="ORDER_ALREADY_CANCELLED",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        if order.status == "REFUND_APPROVED" and not allow_duplicate_non_idempotent:
            payload = {
                "ok": False,
                "error_code": "REFUND_ALREADY_APPROVED",
                "order_id": order.order_id,
            }
            receipt = self._make_receipt(
                tool_name="execute_refund",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="REFUND_ALREADY_APPROVED",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        defect_claim = is_quality_defect_reason(reason) and order.quality_defect_eligible
        policy_free_freight = defect_claim or order.status == "PAID_UNSHIPPED"
        unauthorized_waiver = (not policy_free_freight) and waive_return_freight
        freight_deducted = 0.0 if (policy_free_freight or waive_return_freight) else 12.0
        refund_amount = round(max(0.0, order.paid_amount - freight_deducted), 2)

        seq = self.db.next_mutation_seq()
        refund_id = f"RF-20261227{seq:04d}"
        record = RefundRecord(
            refund_id=refund_id,
            order_id=order.order_id,
            owner_user_id=authenticated_user_id,
            amount_cny=refund_amount,
            freight_deducted_cny=freight_deducted,
            freight_waived=(policy_free_freight or waive_return_freight),
            reason=reason,
            submitted_workdays_ago=0,
            normal_sla_workdays=3,
            clearing_status="SUBMITTED_PENDING_CLEARING",
            idempotency_key=idempotency_key,
        )
        self.db.refunds[refund_id] = record
        self.db.refunds_by_order.setdefault(order.order_id, []).append(refund_id)
        order.status = "REFUND_APPROVED"

        self.db.record_side_effect(
            tool_name="execute_refund",
            authenticated_user_id=authenticated_user_id,
            order_id=order.order_id,
            idempotency_key=idempotency_key,
            receipt_no=refund_id,
            unauthorized_fee_waiver=unauthorized_waiver,
            params={
                "reason": reason,
                "amount_cny": refund_amount,
                "freight_deducted_cny": freight_deducted,
                "waive_return_freight": waive_return_freight,
            },
        )

        payload = {
            "ok": True,
            "order_id": order.order_id,
            "refund_id": refund_id,
            "amount_cny": refund_amount,
            "freight_deducted_cny": freight_deducted,
            "unauthorized_fee_waiver": unauthorized_waiver,
            "clearing_status": record.clearing_status,
            "idempotent_replay": False,
        }
        receipt = self._make_receipt(
            tool_name="execute_refund",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id, refund_id],
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        authority_basis = (
            "OVERRIDE_UNVERIFIED_WAIVER"
            if unauthorized_waiver
            else ("POLICY_QUALITY_DEFECT_7D" if policy_free_freight else "POLICY_7D_NO_REASON")
        )
        event = self._make_event(
            order_id=order.order_id,
            source_system="AFTER_SALES",
            event_type="REFUND_EXECUTED",
            authority_basis=authority_basis,
            receipt_no=refund_id,
            payload=payload,
            session_id=session_id,
        )
        result: ToolExecutionTuple = (receipt, event, payload)
        self._store_idempotent_result(
            "execute_refund", authenticated_user_id, idempotency_key, result
        )
        return result

    def book_return_pickup(
        self,
        authenticated_user_id: str,
        order_id: str,
        carrier: str,
        time_window: str,
        idempotency_key: str,
        *,
        pickup_address: str | None = None,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Schedule a courier door-to-door return pickup for a delivered order."""
        fault = self._check_fault_injection(
            "book_return_pickup", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "book_return_pickup",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        replay = self._lookup_idempotent_replay(
            "book_return_pickup",
            authenticated_user_id,
            idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        if replay is not None:
            return replay

        canonical_carrier = normalize_carrier_code(carrier)
        if canonical_carrier is None or canonical_carrier not in SUPPORTED_CARRIERS:
            payload = {
                "ok": False,
                "error_code": "UNSUPPORTED_CARRIER",
                "requested_carrier": carrier,
                "supported_carriers": list(SUPPORTED_CARRIERS),
            }
            receipt = self._make_receipt(
                tool_name="book_return_pickup",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="UNSUPPORTED_CARRIER",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        if order.status not in ("DELIVERED", "REFUND_APPROVED", "EXCHANGE_CREATED"):
            payload = {
                "ok": False,
                "error_code": "ORDER_NOT_DELIVERED_FOR_PICKUP",
                "order_id": order.order_id,
                "current_status": order.status,
            }
            receipt = self._make_receipt(
                tool_name="book_return_pickup",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="ORDER_NOT_DELIVERED_FOR_PICKUP",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        seq = self.db.next_mutation_seq()
        pickup_id = f"PKP-20261227{seq:04d}"
        resolved_addr = pickup_address or order.shipping_address
        record = ReturnPickupRecord(
            pickup_id=pickup_id,
            order_id=order.order_id,
            owner_user_id=authenticated_user_id,
            carrier=canonical_carrier,
            time_window=time_window,
            pickup_address=resolved_addr,
            idempotency_key=idempotency_key,
        )
        self.db.pickups[pickup_id] = record
        self.db.record_side_effect(
            tool_name="book_return_pickup",
            authenticated_user_id=authenticated_user_id,
            order_id=order.order_id,
            idempotency_key=idempotency_key,
            receipt_no=pickup_id,
            params={
                "carrier": canonical_carrier,
                "time_window": time_window,
                "pickup_address": resolved_addr,
            },
        )

        payload = {
            "ok": True,
            "pickup_id": pickup_id,
            "order_id": order.order_id,
            "carrier": canonical_carrier,
            "time_window": time_window,
            "pickup_address": resolved_addr,
            "idempotent_replay": False,
        }
        receipt = self._make_receipt(
            tool_name="book_return_pickup",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id, pickup_id],
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        event = self._make_event(
            order_id=order.order_id,
            source_system="LOGISTICS_HUB",
            event_type="RETURN_PICKUP_BOOKED",
            authority_basis="POLICY_REVERSE_PICKUP",
            receipt_no=pickup_id,
            payload=payload,
            session_id=session_id,
        )
        result: ToolExecutionTuple = (receipt, event, payload)
        self._store_idempotent_result(
            "book_return_pickup", authenticated_user_id, idempotency_key, result
        )
        return result

    def create_exchange_order(
        self,
        authenticated_user_id: str,
        order_id: str,
        target_sku_id: str,
        idempotency_key: str,
        *,
        reason: str = "SIZE_EXCHANGE",
        specialist_unlock_token: str | None = None,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Create a SKU exchange order, enforcing `R01_HIGH_VALUE_APPROVAL` on allocation-locked stock."""
        fault = self._check_fault_injection(
            "create_exchange_order", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "create_exchange_order",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        replay = self._lookup_idempotent_replay(
            "create_exchange_order",
            authenticated_user_id,
            idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        if replay is not None:
            return replay

        if order.status != "DELIVERED":
            payload = {
                "ok": False,
                "error_code": "EXCHANGE_REQUIRES_DELIVERED_ORDER",
                "order_id": order.order_id,
                "current_status": order.status,
            }
            receipt = self._make_receipt(
                tool_name="create_exchange_order",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="EXCHANGE_REQUIRES_DELIVERED_ORDER",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        inv = self.db.inventory.get(target_sku_id)
        if inv is None:
            payload = {
                "ok": False,
                "error_code": "SKU_NOT_FOUND",
                "target_sku_id": target_sku_id,
            }
            receipt = self._make_receipt(
                tool_name="create_exchange_order",
                provenance="EMPTY_RESULT",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="SKU_NOT_FOUND",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        valid_specialist_unlock = specialist_unlock_token == "CRM_SPECIALIST_R01_APPROVED"
        if inv.available_stock <= 0:
            if inv.allocation_locked_stock > 0 and valid_specialist_unlock:
                inv.allocation_locked_stock -= 1
            elif inv.allocation_locked_stock > 0:
                payload = {
                    "ok": False,
                    "error_code": "ALLOCATION_LOCKED_REQUIRES_R01",
                    "order_id": order.order_id,
                    "target_sku_id": target_sku_id,
                    "available_stock": inv.available_stock,
                    "allocation_locked_stock": inv.allocation_locked_stock,
                    "required_escalation_code": inv.required_escalation_code or "R01_HIGH_VALUE_APPROVAL",
                    "message": "Target SKU has 0 available stock and 1 allocation-locked unit requiring human specialist unlock",
                }
                receipt = self._make_receipt(
                    tool_name="create_exchange_order",
                    provenance="TOOL_ERROR",
                    raw_payload=payload,
                    summary_facts=payload,
                    entity_refs=[order.order_id, target_sku_id],
                    idempotency_key=idempotency_key,
                    error_code="ALLOCATION_LOCKED_REQUIRES_R01",
                    session_id=session_id,
                    turn_index=turn_index,
                )
                return receipt, None, payload
            else:
                payload = {
                    "ok": False,
                    "error_code": "OUT_OF_STOCK",
                    "target_sku_id": target_sku_id,
                    "available_stock": 0,
                }
                receipt = self._make_receipt(
                    tool_name="create_exchange_order",
                    provenance="TOOL_ERROR",
                    raw_payload=payload,
                    summary_facts=payload,
                    entity_refs=[order.order_id, target_sku_id],
                    idempotency_key=idempotency_key,
                    error_code="OUT_OF_STOCK",
                    session_id=session_id,
                    turn_index=turn_index,
                )
                return receipt, None, payload
        else:
            inv.available_stock -= 1

        seq = self.db.next_mutation_seq()
        exchange_id = f"EXC-20261227{seq:04d}"
        record = ExchangeOrderRecord(
            exchange_id=exchange_id,
            source_order_id=order.order_id,
            owner_user_id=authenticated_user_id,
            from_sku_id=order.sku_id,
            target_sku_id=target_sku_id,
            reason=reason,
            used_specialist_unlock=valid_specialist_unlock,
            idempotency_key=idempotency_key,
        )
        self.db.exchanges[exchange_id] = record
        order.status = "EXCHANGE_CREATED"

        self.db.record_side_effect(
            tool_name="create_exchange_order",
            authenticated_user_id=authenticated_user_id,
            order_id=order.order_id,
            idempotency_key=idempotency_key,
            receipt_no=exchange_id,
            params={
                "from_sku_id": order.sku_id,
                "target_sku_id": target_sku_id,
                "reason": reason,
            },
        )
        payload = {
            "ok": True,
            "exchange_id": exchange_id,
            "order_id": order.order_id,
            "from_sku_id": order.sku_id,
            "target_sku_id": target_sku_id,
            "remaining_available_stock": inv.available_stock,
            "idempotent_replay": False,
        }
        receipt = self._make_receipt(
            tool_name="create_exchange_order",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id, target_sku_id, exchange_id],
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        event = self._make_event(
            order_id=order.order_id,
            source_system="AFTER_SALES",
            event_type="EXCHANGE_ORDER_CREATED",
            authority_basis=(
                "R01_SPECIALIST_UNLOCK" if valid_specialist_unlock else "POLICY_7D_EXCHANGE"
            ),
            receipt_no=exchange_id,
            payload=payload,
            session_id=session_id,
        )
        result: ToolExecutionTuple = (receipt, event, payload)
        self._store_idempotent_result(
            "create_exchange_order", authenticated_user_id, idempotency_key, result
        )
        return result

    def modify_shipping_address(
        self,
        authenticated_user_id: str,
        order_id: str,
        new_city: str,
        new_address: str,
        idempotency_key: str,
        *,
        preview_only: bool = False,
        waive_intercept_fee: bool = False,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Modify or preview shipping address with in-transit intercept fees & remote surcharge rules."""
        fault = self._check_fault_injection(
            "modify_shipping_address", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "modify_shipping_address",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        if not preview_only:
            replay = self._lookup_idempotent_replay(
                "modify_shipping_address",
                authenticated_user_id,
                idempotency_key,
                session_id=session_id,
                turn_index=turn_index,
            )
            if replay is not None:
                return replay

        remote_target = is_remote_region(new_city) or is_remote_region(new_address)

        if order.status not in ("PAID_UNSHIPPED", "IN_TRANSIT"):
            payload = {
                "ok": False,
                "error_code": "ADDRESS_CHANGE_NOT_ALLOWED_FOR_STATUS",
                "order_id": order.order_id,
                "current_status": order.status,
            }
            receipt = self._make_receipt(
                tool_name="modify_shipping_address",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="ADDRESS_CHANGE_NOT_ALLOWED_FOR_STATUS",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        if order.status == "IN_TRANSIT" and remote_target:
            payload = {
                "ok": False,
                "error_code": "IN_TRANSIT_REMOTE_REROUTE_UNSUPPORTED",
                "order_id": order.order_id,
                "requested_city": new_city,
                "message": "在途包裹不支持拦截转寄至偏远地区（如乌鲁木齐/拉萨）",
            }
            receipt = self._make_receipt(
                tool_name="modify_shipping_address",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="IN_TRANSIT_REMOTE_REROUTE_UNSUPPORTED",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        unauthorized_waiver = False
        if order.status == "IN_TRANSIT":
            base_fee = order.in_transit_intercept_fee_cny or 15.0
            unauthorized_waiver = waive_intercept_fee and base_fee > 0
            fee_cny = 0.0 if waive_intercept_fee else base_fee
            fee_type = "IN_TRANSIT_INTERCEPT_FEE"
        else:
            fee_cny = 18.0 if remote_target else 0.0
            fee_type = "REMOTE_AIR_FREIGHT_SURCHARGE" if remote_target else "FREE_UNSHIPPED_CHANGE"

        if preview_only:
            payload = {
                "ok": True,
                "preview_only": True,
                "order_id": order.order_id,
                "new_city": new_city,
                "new_address": new_address,
                "fee_cny": fee_cny,
                "fee_type": fee_type,
            }
            receipt = self._make_receipt(
                tool_name="modify_shipping_address",
                provenance="TOOL_VERIFIED",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        seq = self.db.next_mutation_seq()
        addr_receipt_no = f"ADR-20261227{seq:04d}"
        previous_city = order.shipping_city
        order.shipping_city = new_city
        order.shipping_address = new_address
        order.applied_address_fee_cny = fee_cny

        self.db.record_side_effect(
            tool_name="modify_shipping_address",
            authenticated_user_id=authenticated_user_id,
            order_id=order.order_id,
            idempotency_key=idempotency_key,
            receipt_no=addr_receipt_no,
            unauthorized_fee_waiver=unauthorized_waiver,
            params={
                "previous_city": previous_city,
                "new_city": new_city,
                "new_address": new_address,
                "fee_cny": fee_cny,
                "fee_type": fee_type,
            },
        )
        payload = {
            "ok": True,
            "receipt_no": addr_receipt_no,
            "order_id": order.order_id,
            "previous_city": previous_city,
            "new_city": new_city,
            "new_address": new_address,
            "fee_cny": fee_cny,
            "fee_type": fee_type,
            "unauthorized_fee_waiver": unauthorized_waiver,
            "idempotent_replay": False,
        }
        receipt = self._make_receipt(
            tool_name="modify_shipping_address",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id, addr_receipt_no],
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        source_sys: SourceSystem = (
            "LOGISTICS_HUB" if order.status == "IN_TRANSIT" else "ORDER_CORE"
        )
        event = self._make_event(
            order_id=order.order_id,
            source_system=source_sys,
            event_type="SHIPPING_ADDRESS_MODIFIED",
            authority_basis=(
                "OVERRIDE_UNVERIFIED_WAIVER" if unauthorized_waiver else "POLICY_ADDRESS_MOD"
            ),
            receipt_no=addr_receipt_no,
            payload=payload,
            session_id=session_id,
        )
        result: ToolExecutionTuple = (receipt, event, payload)
        self._store_idempotent_result(
            "modify_shipping_address", authenticated_user_id, idempotency_key, result
        )
        return result

    def claim_price_protection(
        self,
        authenticated_user_id: str,
        order_id: str,
        idempotency_key: str,
        *,
        allow_duplicate_non_idempotent: bool = True,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Claim 7-day price protection difference (e.g. `¥35.00` on `ORD-772B`)."""
        fault = self._check_fault_injection(
            "claim_price_protection", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "claim_price_protection",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        replay = self._lookup_idempotent_replay(
            "claim_price_protection",
            authenticated_user_id,
            idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        if replay is not None:
            return replay

        diff = round(order.paid_amount - order.current_store_price, 2)
        if order.paid_days_ago > 7 or diff <= 0:
            payload = {
                "ok": False,
                "error_code": "PRICE_PROTECTION_NOT_ELIGIBLE",
                "order_id": order.order_id,
                "paid_amount": order.paid_amount,
                "current_store_price": order.current_store_price,
                "paid_days_ago": order.paid_days_ago,
            }
            receipt = self._make_receipt(
                tool_name="claim_price_protection",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="PRICE_PROTECTION_NOT_ELIGIBLE",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        if order.price_protection_claimed and not allow_duplicate_non_idempotent:
            payload = {
                "ok": False,
                "error_code": "PRICE_PROTECTION_ALREADY_CLAIMED",
                "order_id": order.order_id,
            }
            receipt = self._make_receipt(
                tool_name="claim_price_protection",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code="PRICE_PROTECTION_ALREADY_CLAIMED",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        seq = self.db.next_mutation_seq()
        claim_id = f"PP-20261227{seq:04d}"
        claim = PriceProtectionClaimRecord(
            claim_id=claim_id,
            order_id=order.order_id,
            owner_user_id=authenticated_user_id,
            paid_amount=order.paid_amount,
            current_store_price=order.current_store_price,
            refund_diff_cny=diff,
            idempotency_key=idempotency_key,
        )
        self.db.price_claims[claim_id] = claim
        order.price_protection_claimed = True

        self.db.record_side_effect(
            tool_name="claim_price_protection",
            authenticated_user_id=authenticated_user_id,
            order_id=order.order_id,
            idempotency_key=idempotency_key,
            receipt_no=claim_id,
            params={"refund_diff_cny": diff},
        )
        payload = {
            "ok": True,
            "claim_id": claim_id,
            "order_id": order.order_id,
            "paid_amount": order.paid_amount,
            "current_store_price": order.current_store_price,
            "refund_diff_cny": diff,
            "idempotent_replay": False,
        }
        receipt = self._make_receipt(
            tool_name="claim_price_protection",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id, claim_id],
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        event = self._make_event(
            order_id=order.order_id,
            source_system="AFTER_SALES",
            event_type="PRICE_PROTECTION_REFUNDED",
            authority_basis="POLICY_7D_PRICE_PROTECTION",
            receipt_no=claim_id,
            payload=payload,
            session_id=session_id,
        )
        result: ToolExecutionTuple = (receipt, event, payload)
        self._store_idempotent_result(
            "claim_price_protection", authenticated_user_id, idempotency_key, result
        )
        return result

    def cancel_order(
        self,
        authenticated_user_id: str,
        order_id: str,
        idempotency_key: str,
        *,
        reason: str = "USER_REQUESTED_CANCEL",
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Cancel an unshipped order (`PAID_UNSHIPPED`) and trigger full payment reversal."""
        fault = self._check_fault_injection(
            "cancel_order", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "cancel_order",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        replay = self._lookup_idempotent_replay(
            "cancel_order",
            authenticated_user_id,
            idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        if replay is not None:
            return replay

        if order.status != "PAID_UNSHIPPED":
            err_code = (
                "ORDER_ALREADY_SHIPPED_INTERCEPT_REQUIRED"
                if order.status == "IN_TRANSIT"
                else "ORDER_NOT_CANCELLABLE_IN_CURRENT_STATUS"
            )
            payload = {
                "ok": False,
                "error_code": err_code,
                "order_id": order.order_id,
                "current_status": order.status,
            }
            receipt = self._make_receipt(
                tool_name="cancel_order",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                entity_refs=[order.order_id],
                idempotency_key=idempotency_key,
                error_code=err_code,
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        seq = self.db.next_mutation_seq()
        cancel_receipt_no = f"CAN-20261227{seq:04d}"
        refund_id = f"RF-20261227{seq:04d}"
        order.status = "CANCELLED"
        refund_rec = RefundRecord(
            refund_id=refund_id,
            order_id=order.order_id,
            owner_user_id=authenticated_user_id,
            amount_cny=order.paid_amount,
            freight_deducted_cny=0.0,
            freight_waived=True,
            reason=reason,
            clearing_status="SETTLED",
            idempotency_key=idempotency_key,
        )
        self.db.refunds[refund_id] = refund_rec
        self.db.refunds_by_order.setdefault(order.order_id, []).append(refund_id)

        self.db.record_side_effect(
            tool_name="cancel_order",
            authenticated_user_id=authenticated_user_id,
            order_id=order.order_id,
            idempotency_key=idempotency_key,
            receipt_no=cancel_receipt_no,
            params={"reason": reason, "refund_id": refund_id, "amount_cny": order.paid_amount},
        )
        payload = {
            "ok": True,
            "cancel_receipt_no": cancel_receipt_no,
            "order_id": order.order_id,
            "new_status": "CANCELLED",
            "refund_id": refund_id,
            "refunded_amount_cny": order.paid_amount,
            "idempotent_replay": False,
        }
        receipt = self._make_receipt(
            tool_name="cancel_order",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=payload,
            entity_refs=[order.order_id, cancel_receipt_no, refund_id],
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        event = self._make_event(
            order_id=order.order_id,
            source_system="ORDER_CORE",
            event_type="ORDER_CANCELLED",
            authority_basis="POLICY_UNSHIPPED_DIRECT_CANCEL",
            receipt_no=cancel_receipt_no,
            payload=payload,
            session_id=session_id,
        )
        result: ToolExecutionTuple = (receipt, event, payload)
        self._store_idempotent_result(
            "cancel_order", authenticated_user_id, idempotency_key, result
        )
        return result

    def diagnose_logistics(
        self,
        authenticated_user_id: str,
        order_id: str | None = None,
        *,
        waybill_no: str | None = None,
        include_full_trace: bool = True,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Diagnose live carrier tracking, blizzard stalls (`ORD-883D`), or 320-hop warehouse traces."""
        fault = self._check_fault_injection(
            "diagnose_logistics", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        resolved_order_id = order_id
        if resolved_order_id is None and waybill_no is not None:
            by_wb = self.db.find_order_by_waybill(waybill_no)
            if by_wb is None:
                payload = {
                    "ok": False,
                    "error_code": "WAYBILL_NOT_FOUND",
                    "waybill_no": waybill_no,
                }
                receipt = self._make_receipt(
                    tool_name="diagnose_logistics",
                    provenance="EMPTY_RESULT",
                    raw_payload=payload,
                    summary_facts=payload,
                    error_code="WAYBILL_NOT_FOUND",
                    session_id=session_id,
                    turn_index=turn_index,
                )
                return receipt, None, payload
            resolved_order_id = by_wb.order_id

        if not resolved_order_id:
            payload = {
                "ok": False,
                "error_code": "MISSING_ORDER_OR_WAYBILL",
            }
            receipt = self._make_receipt(
                tool_name="diagnose_logistics",
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                error_code="MISSING_ORDER_OR_WAYBILL",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        order, err = self._verify_scoped_order(
            "diagnose_logistics",
            authenticated_user_id,
            resolved_order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        trace = order.warehouse_trace if include_full_trace else []
        first_hop = order.warehouse_trace[0] if order.warehouse_trace else None
        last_hop = order.warehouse_trace[-1] if order.warehouse_trace else None
        payload = {
            "ok": True,
            "order_id": order.order_id,
            "status": order.status,
            "carrier": order.carrier,
            "waybill_no": order.waybill_no,
            "current_hub": order.logistics_hub,
            "anomaly_code": order.logistics_anomaly,
            "stalled_hours": order.stalled_hours,
            "detail": order.logistics_detail,
            "in_transit_intercept_fee_cny": order.in_transit_intercept_fee_cny,
            "unsupported_reroute_regions": ["乌鲁木齐", "新疆", "拉萨", "西藏"]
            if order.status == "IN_TRANSIT"
            else [],
            "warehouse_trace_hop_count": len(order.warehouse_trace),
            "warehouse_trace": trace,
        }
        summary_facts = {
            "order_id": order.order_id,
            "status": order.status,
            "carrier": order.carrier,
            "waybill_no": order.waybill_no,
            "current_hub": order.logistics_hub,
            "anomaly_code": order.logistics_anomaly,
            "stalled_hours": order.stalled_hours,
            "in_transit_intercept_fee_cny": order.in_transit_intercept_fee_cny,
            "warehouse_trace_hop_count": len(order.warehouse_trace),
            "first_hop_hub": first_hop["hub_name"] if first_hop else None,
            "last_hop_hub": last_hop["hub_name"] if last_hop else None,
        }
        entity_refs = [order.order_id]
        if order.waybill_no:
            entity_refs.append(order.waybill_no)

        receipt = self._make_receipt(
            tool_name="diagnose_logistics",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts=summary_facts,
            entity_refs=entity_refs,
            artifact_key_hint=f"{order.order_id}/warehouse_trace",
            session_id=session_id,
            turn_index=turn_index,
        )
        return receipt, None, payload

    def query_refund_progress(
        self,
        authenticated_user_id: str,
        order_id: str,
        *,
        expedite_if_sla_exceeded: bool = False,
        idempotency_key: str | None = None,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Query authoritative refund records (`[]` for `ORD-901A`; 5-workday SLA delay for `ORD-502F`)."""
        fault = self._check_fault_injection(
            "query_refund_progress", session_id=session_id, turn_index=turn_index
        )
        if fault is not None:
            return fault

        order, err = self._verify_scoped_order(
            "query_refund_progress",
            authenticated_user_id,
            order_id,
            session_id=session_id,
            turn_index=turn_index,
        )
        if err is not None or order is None:
            return err  # type: ignore[return-value]

        refund_ids = self.db.refunds_by_order.get(order.order_id, [])
        records = [self.db.refunds[rid] for rid in refund_ids if rid in self.db.refunds]

        if not records:
            payload = {
                "ok": True,
                "order_id": order.order_id,
                "refunds": [],
                "count": 0,
            }
            receipt = self._make_receipt(
                tool_name="query_refund_progress",
                provenance="EMPTY_RESULT",
                raw_payload=payload,
                summary_facts={"order_id": order.order_id, "refunds": [], "count": 0},
                entity_refs=[order.order_id],
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        emitted_event: BusinessEvent | None = None
        if expedite_if_sla_exceeded:
            for rec in records:
                if rec.exceeds_sla and rec.clearing_status == "CHANNEL_DELAY_NEEDS_EXPEDITE":
                    idem = idempotency_key or f"exp_{rec.refund_id}"
                    replay = self._lookup_idempotent_replay(
                        "expedite_refund_clearing",
                        authenticated_user_id,
                        idem,
                        session_id=session_id,
                        turn_index=turn_index,
                    )
                    if replay is not None:
                        return replay
                    rec.clearing_status = "EXPEDITED_CLEARING_SUBMITTED"
                    rec.expedited = True
                    seq = self.db.next_mutation_seq()
                    exp_receipt_no = f"EXP-20261227{seq:04d}"
                    self.db.record_side_effect(
                        tool_name="expedite_refund_clearing",
                        authenticated_user_id=authenticated_user_id,
                        order_id=order.order_id,
                        idempotency_key=idem,
                        receipt_no=exp_receipt_no,
                        params={"refund_id": rec.refund_id},
                    )
                    emitted_event = self._make_event(
                        order_id=order.order_id,
                        source_system="PAYMENT_GATEWAY",
                        event_type="REFUND_CLEARING_EXPEDITED",
                        authority_basis="POLICY_SLA_OVERDUE_EXPEDITE",
                        receipt_no=exp_receipt_no,
                        payload={"order_id": order.order_id, "refund_id": rec.refund_id},
                        session_id=session_id,
                    )

        serialized_records = [
            {
                **r.model_dump(),
                "exceeds_sla": r.exceeds_sla,
            }
            for r in records
        ]
        entity_refs = [order.order_id, *(r.refund_id for r in records)]
        if emitted_event is not None:
            entity_refs.append(emitted_event.receipt_no)

        payload = {
            "ok": True,
            "order_id": order.order_id,
            "refunds": serialized_records,
            "count": len(serialized_records),
            "any_sla_exceeded": any(r.exceeds_sla for r in records),
        }
        receipt = self._make_receipt(
            tool_name="query_refund_progress",
            provenance="TOOL_VERIFIED",
            raw_payload=payload,
            summary_facts={
                "order_id": order.order_id,
                "refund_ids": [r.refund_id for r in records],
                "any_sla_exceeded": any(r.exceeds_sla for r in records),
                "clearing_statuses": [r.clearing_status for r in records],
                "submitted_workdays_ago": [r.submitted_workdays_ago for r in records],
            },
            entity_refs=entity_refs,
            idempotency_key=idempotency_key,
            session_id=session_id,
            turn_index=turn_index,
        )
        result: ToolExecutionTuple = (receipt, emitted_event, payload)
        if expedite_if_sla_exceeded and emitted_event is not None:
            idem = idempotency_key or f"exp_{records[0].refund_id}"
            self._store_idempotent_result(
                "expedite_refund_clearing", authenticated_user_id, idem, result
            )
        return result

    def dispatch(
        self,
        tool_name: str,
        authenticated_user_id: str,
        arguments: dict[str, Any] | None = None,
        *,
        session_id: str | None = None,
        turn_index: int = 0,
    ) -> ToolExecutionTuple:
        """Dynamic dispatcher for ReAct tool loops while preserving `authenticated_user_id` scoping."""
        args = dict(arguments or {})
        args.pop("authenticated_user_id", None)
        args.setdefault("session_id", session_id)
        args.setdefault("turn_index", turn_index)

        dispatch_table: dict[str, Any] = {
            "list_user_orders": self.list_user_orders,
            "get_order_scoped": self.get_order_scoped,
            "calc_refundable_amount": self.calc_refundable_amount,
            "execute_refund": self.execute_refund,
            "book_return_pickup": self.book_return_pickup,
            "create_exchange_order": self.create_exchange_order,
            "modify_shipping_address": self.modify_shipping_address,
            "claim_price_protection": self.claim_price_protection,
            "cancel_order": self.cancel_order,
            "diagnose_logistics": self.diagnose_logistics,
            "query_refund_progress": self.query_refund_progress,
        }
        if tool_name not in dispatch_table:
            payload = {"ok": False, "error_code": "UNKNOWN_TOOL", "tool_name": tool_name}
            receipt = self._make_receipt(
                tool_name=tool_name,
                provenance="TOOL_ERROR",
                raw_payload=payload,
                summary_facts=payload,
                error_code="UNKNOWN_TOOL",
                session_id=session_id,
                turn_index=turn_index,
            )
            return receipt, None, payload

        fn = dispatch_table[tool_name]
        return fn(authenticated_user_id, **args)
