"""Declarative Flow & Slot Registry with SlotAcl separation (`USER_COLLECTIBLE` vs `ENGINE_ONLY`).

Defines the seven core e-commerce / after-sales flows for Grounding-Desk and enforces
strict physical separation between user-writable slots and engine/tool-verified slots.
"""

from __future__ import annotations

import re
from typing import Any
from pydantic import BaseModel, Field

from grounding_desk.contracts import (
    DialogueFrame,
    SessionEnvelope,
    SlotAcl,
    SlotSource,
)


class SlotSpec(BaseModel):
    """Specification and access-control policy for a single flow slot."""

    name: str
    description: str
    acl: SlotAcl
    required: bool
    max_retry: int = Field(default=2, ge=1)
    enum_values: list[str] | None = None
    validator_regex: str | None = None

    def __init__(
        self,
        name: str,
        description: str,
        acl: SlotAcl,
        required: bool,
        max_retry: int = 2,
        enum_values: list[str] | None = None,
        validator_regex: str | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(
            name=name,
            description=description,
            acl=acl,
            required=required,
            max_retry=max_retry,
            enum_values=enum_values,
            validator_regex=validator_regex,
            **extra,
        )

    @property
    def is_user_collectible(self) -> bool:
        return self.acl == SlotAcl.USER_COLLECTIBLE

    @property
    def is_engine_only(self) -> bool:
        return self.acl == SlotAcl.ENGINE_ONLY

    def validate_value(self, value: Any) -> bool:
        """Validate a candidate value against optional enum and regex constraints."""
        if value is None:
            return not self.required
        text = str(value).strip()
        if self.enum_values is not None and text not in self.enum_values:
            return False
        if self.validator_regex is not None and re.fullmatch(self.validator_regex, text) is None:
            return False
        return True


class FlowSpec(BaseModel):
    """Declarative business workflow specification."""

    flow_id: str
    title: str
    description: str
    is_high_risk_write: bool
    action_tool_name: str | None = None
    preview_tool_name: str | None = None
    slots: dict[str, SlotSpec] = Field(default_factory=dict)
    trigger_keywords: list[str] = Field(default_factory=list)

    def __init__(
        self,
        flow_id: str,
        title: str,
        description: str,
        is_high_risk_write: bool,
        action_tool_name: str | None = None,
        preview_tool_name: str | None = None,
        slots: dict[str, SlotSpec] | None = None,
        trigger_keywords: list[str] | None = None,
        **extra: Any,
    ) -> None:
        super().__init__(
            flow_id=flow_id,
            title=title,
            description=description,
            is_high_risk_write=is_high_risk_write,
            action_tool_name=action_tool_name,
            preview_tool_name=preview_tool_name,
            slots=slots or {},
            trigger_keywords=trigger_keywords or [],
            **extra,
        )

    def user_collectible_slots(self) -> dict[str, SlotSpec]:
        """Return only slots permitted to be exposed to the DU compiler or UI cards."""
        return {
            name: spec
            for name, spec in self.slots.items()
            if spec.acl == SlotAcl.USER_COLLECTIBLE
        }

    def engine_only_slots(self) -> dict[str, SlotSpec]:
        """Return internal SoT/rule-derived slots physically hidden from the LLM."""
        return {
            name: spec
            for name, spec in self.slots.items()
            if spec.acl == SlotAcl.ENGINE_ONLY
        }

    def missing_required_user_slots(self, frame: DialogueFrame) -> list[str]:
        """Compute required USER_COLLECTIBLE slots that currently lack a positive value."""
        missing: list[str] = []
        for name, spec in self.user_collectible_slots().items():
            if not spec.required:
                continue
            entry = frame.local_slots.get(name)
            if entry is None or entry.value is None or entry.value == "__REJECT_ALL__":
                missing.append(name)
        return missing

    def unconfirmed_prefill_slots(self, frame: DialogueFrame) -> list[str]:
        """Return slots populated via HISTORICAL_PREFILL that still require confirmation."""
        pending: list[str] = []
        for name in self.user_collectible_slots():
            entry = frame.local_slots.get(name)
            if (
                entry is not None
                and entry.value is not None
                and entry.source == SlotSource.HISTORICAL_PREFILL
                and not entry.confirmed
            ):
                pending.append(name)
        return pending


class FlowRegistry:
    """Thread-safe registry and top-K lexical/stateful retriever for FlowSpecs."""

    def __init__(self, flows: list[FlowSpec] | None = None) -> None:
        self._flows: dict[str, FlowSpec] = {}
        for flow in flows or []:
            self.register(flow)

    def register(self, flow: FlowSpec) -> None:
        self._flows[flow.flow_id] = flow

    def get(self, flow_id: str) -> FlowSpec | None:
        return self._flows.get(flow_id)

    def require(self, flow_id: str) -> FlowSpec:
        spec = self._flows.get(flow_id)
        if spec is None:
            raise KeyError(f"Unknown flow_id: {flow_id!r}")
        return spec

    def list_flows(self) -> list[FlowSpec]:
        return list(self._flows.values())

    def all_flow_ids(self) -> list[str]:
        return list(self._flows.keys())

    def all_engine_only_slot_names(self) -> set[str]:
        """Return all slot keys marked ENGINE_ONLY across any registered flow."""
        names: set[str] = set()
        for flow in self._flows.values():
            for slot_name, spec in flow.slots.items():
                if spec.acl == SlotAcl.ENGINE_ONLY:
                    names.add(slot_name)
        return names

    def is_engine_only_slot(self, slot_key: str, flow_id: str | None = None) -> bool:
        """Check whether `slot_key` is protected as ENGINE_ONLY.

        If `flow_id` is provided and known, checks that flow's slot definition first;
        if the slot is unknown on `flow_id`, falls back to checking whether `slot_key`
        is globally an `ENGINE_ONLY` slot in any flow (blocking cross-flow Mass Assignment).
        """
        if flow_id and flow_id in self._flows:
            flow = self._flows[flow_id]
            if slot_key in flow.slots:
                return flow.slots[slot_key].acl == SlotAcl.ENGINE_ONLY
        return slot_key in self.all_engine_only_slot_names()

    def retrieve_candidates(
        self,
        utterance: str,
        env: SessionEnvelope | None = None,
        top_k: int = 4,
    ) -> list[FlowSpec]:
        """Retrieve top-K candidate flows combining active stack state and keyword hits."""
        if top_k <= 0:
            return []

        pinned_ids: list[str] = []
        if env is not None:
            if env.active_flow_id and env.active_flow_id in self._flows:
                pinned_ids.append(env.active_flow_id)
            for frame in reversed(env.frame_stack):
                if frame.flow_id in self._flows and frame.flow_id not in pinned_ids:
                    pinned_ids.append(frame.flow_id)
            for frame in reversed(env.dormant_frames):
                if frame.flow_id in self._flows and frame.flow_id not in pinned_ids:
                    pinned_ids.append(frame.flow_id)

        norm_text = utterance.lower()
        scored: list[tuple[int, int, str]] = []
        for idx, (flow_id, spec) in enumerate(self._flows.items()):
            hits = sum(1 for kw in spec.trigger_keywords if kw.lower() in norm_text)
            if flow_id.lower() in norm_text:
                hits += 3
            scored.append((hits, -idx, flow_id))

        scored.sort(reverse=True)
        selected_ids: list[str] = []

        # Include any keyword-matched flows first, plus pinned stack flows
        for hits, _, flow_id in scored:
            if hits > 0 and flow_id not in selected_ids:
                selected_ids.append(flow_id)
        for flow_id in pinned_ids:
            if flow_id not in selected_ids:
                selected_ids.append(flow_id)

        # Fill up to top_k with remaining flows in registration priority order
        for _, _, flow_id in scored:
            if len(selected_ids) >= max(top_k, len(pinned_ids)):
                break
            if flow_id not in selected_ids:
                selected_ids.append(flow_id)

        limit = max(top_k, len(pinned_ids))
        return [self._flows[fid] for fid in selected_ids[:limit]]


def _slots_dict(*specs: SlotSpec) -> dict[str, SlotSpec]:
    return {s.name: s for s in specs}


def build_default_flow_registry() -> FlowRegistry:
    """Build the canonical 7-flow e-commerce & after-sales registry."""
    flows = [
        FlowSpec(
            flow_id="return_refund",
            title="退货退款办理",
            description="处理已签收或已收货商品的退货退款申请，支持上门取件与自行寄回两种方式，并在提交前试算应退金额。",
            is_high_risk_write=True,
            preview_tool_name="calc_refundable_amount",
            action_tool_name="execute_refund",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "需办理退货退款的订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "reason",
                    "退货原因（如开胶、破损、尺码不合适、七天无理由等）",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                ),
                SlotSpec(
                    "return_method",
                    "退货寄回方式：上门取件(pickup)或自行寄回(self_ship)",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    enum_values=["pickup", "self_ship"],
                ),
                SlotSpec(
                    "carrier",
                    "退货承运快递公司偏好或已寄出快递品牌（如顺丰、京东、极兔、邮政等）",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "pickup_time_window",
                    "上门取件期望时间段（如上午、下午、明天14:00-16:00）",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "waybill_no",
                    "自行寄回时已寄出的退货物流运单号（如 SF1552908112）",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                    validator_regex=r"^[A-Za-z]{1,4}-?\d{6,18}$",
                ),
                SlotSpec(
                    "is_quality_defect_verified",
                    "内部质检或凭证核验确认的质量问题标记（严禁用户输入覆盖）",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
                SlotSpec(
                    "waive_return_freight",
                    "系统依据售后规则核定的退货运费减免资格（严禁用户输入覆盖）",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
                SlotSpec(
                    "refundable_amount_cny",
                    "由计费系统核定试算的最终可退人民币金额（严禁用户输入覆盖）",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "退货",
                "退了",
                "退掉",
                "退款",
                "开胶",
                "破损",
                "质量问题",
                "上门取件",
                "自行寄回",
                "寄回",
            ],
        ),
        FlowSpec(
            flow_id="exchange_item",
            title="商品换货办理",
            description="为已收货商品更换尺码或颜色规格，校验目标SKU实时库存后创建换货单。",
            is_high_risk_write=True,
            preview_tool_name=None,
            action_tool_name="create_exchange_order",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "需办理换货的原订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "target_size",
                    "期望更换的目标尺码（如 42、43、XL、M）",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                ),
                SlotSpec(
                    "target_color",
                    "期望更换的目标颜色（如黑色、白色、藏青）",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                ),
                SlotSpec(
                    "reason",
                    "换货原因说明（如偏小、发错色、鞋盒压烂等）",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "stock_status",
                    "库存中心返回的实时可锁定库存状态",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
                SlotSpec(
                    "requires_specialist_unlock",
                    "稀缺库存是否需要专员解锁审批",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "换货",
                "换一双",
                "换一件",
                "换个尺码",
                "换码",
                "换成",
                "换颜色",
                "偏大",
                "偏小",
            ],
        ),
        FlowSpec(
            flow_id="modify_shipping_address",
            title="修改收货地址或电话",
            description="在订单未出库或满足改址条件时修改收货地址或收货人手机号尾号。",
            is_high_risk_write=True,
            preview_tool_name=None,
            action_tool_name="modify_shipping_address",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "需要修改收货信息的订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "new_address",
                    "新的详细收货地址",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "new_phone_tail",
                    "新的收货联系电话或4位手机尾号",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                    validator_regex=r"^\d{4,11}$",
                ),
                SlotSpec(
                    "intercept_fee_cny",
                    "已发运包裹改址拦截所需费用（人民币）",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
                SlotSpec(
                    "can_modify_free",
                    "仓储履约中心核验是否支持0费用直改",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "改地址",
                "修改地址",
                "收货地址",
                "收货电话",
                "电话尾号",
                "手机号改成",
                "尾号改成",
                "还没出库",
            ],
        ),
        FlowSpec(
            flow_id="price_protect_check",
            title="价保核验与退差",
            description="校验7天价保资格并自动核算降价差额补偿。",
            is_high_risk_write=False,
            preview_tool_name=None,
            action_tool_name="claim_price_protection",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "申请价保核验的订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "item_keyword",
                    "商品名称关键词（便于定位多商品订单中的具体单品）",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "price_diff_cny",
                    "价格中心核定的实付价保退差金额",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
                SlotSpec(
                    "eligible_7d",
                    "是否处于7天价保有效期内",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "价保",
                "保价",
                "降价",
                "退差价",
                "补差价",
                "买贵了",
            ],
        ),
        FlowSpec(
            flow_id="cancel_existing_order",
            title="取消已下单订单",
            description="取消真实已支付或待发货订单（区别于放弃当前对话草稿）。",
            is_high_risk_write=True,
            preview_tool_name=None,
            action_tool_name="cancel_order",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "需要取消的真实订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "cancel_reason",
                    "取消订单原因（如拍错了、不想买了、重复下单）",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "can_direct_cancel",
                    "订单中心核验是否尚未拣货出库可直接取消",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "取消订单",
                "确认取消",
                "订单取消",
                "把订单取消",
                "刚下的单取消",
                "拍错了取消",
                "退单",
            ],
        ),
        FlowSpec(
            flow_id="logistics_diagnosis",
            title="物流异常停滞诊断",
            description="诊断包裹在中转站停滞、虚假签收或长时间未更新等物流异常。",
            is_high_risk_write=False,
            preview_tool_name=None,
            action_tool_name="diagnose_logistics",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "物流异常关联的订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "waybill_no",
                    "快递运单号",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                    validator_regex=r"^[A-Za-z]{1,4}-?\d{6,18}$",
                ),
                SlotSpec(
                    "symptom",
                    "物流异常现象（如停滞不动、显示签收未收到、破损异常等）",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                ),
                SlotSpec(
                    "hub_stall_reason",
                    "物流路由分拨中心返回的滞留根因代码",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "物流",
                "运单",
                "中转场",
                "查路由",
                "路由节点",
                "仓库路由",
                "快递不动",
                "卡在",
                "中转站",
                "没更新",
                "虚假签收",
                "丢件",
                "催件",
            ],
        ),
        FlowSpec(
            flow_id="refund_progress_inquiry",
            title="退款到账进度核查",
            description="查询已审批退款在支付网关与银行清算通道的实时入账进度。",
            is_high_risk_write=False,
            preview_tool_name=None,
            action_tool_name="query_refund_progress",
            slots=_slots_dict(
                SlotSpec(
                    "order_id",
                    "查询退款进度的订单号",
                    SlotAcl.USER_COLLECTIBLE,
                    True,
                    max_retry=2,
                    validator_regex=r"^ORD-[A-Za-z0-9_-]{3,24}$",
                ),
                SlotSpec(
                    "elapsed_workdays",
                    "距离退款发起已等待的工作日天数",
                    SlotAcl.USER_COLLECTIBLE,
                    False,
                    max_retry=2,
                ),
                SlotSpec(
                    "bank_channel_status",
                    "支付网关返回的银行银联清算状态",
                    SlotAcl.ENGINE_ONLY,
                    False,
                ),
            ),
            trigger_keywords=[
                "退款进度",
                "退款单",
                "查退款",
                "退款到哪",
                "退款多久",
                "退款要多久",
                "还没到账",
                "钱没退回来",
                "工作日",
                "什么时候到账",
                "退款到账",
            ],
        ),
    ]
    return FlowRegistry(flows)
