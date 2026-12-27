"""In-memory multi-party e-commerce & logistics sandbox database with chaos fault injection.

Provides `SandboxCommerceDB`, a deterministic, snapshot-cloneable multi-party store
seeded with realistic consumer orders, cross-account IDOR fixtures, a 26KB 320-hop
warehouse trace payload, allocation-locked inventory, SLA-delayed refund clearing,
an idempotency ledger, and an authoritative side-effect audit log.
"""

from __future__ import annotations

import copy
import json
from typing import Any, Literal
from pydantic import BaseModel, Field

from grounding_desk.contracts.handoff import EscalationCode

FaultMode = Literal["NONE", "EMPTY_RESULT", "HTTP_504", "HTTP_200_BIZ_ERR"]

# Deterministic anchor timestamp: 2026-12-27T20:20:00+08:00
SANDBOX_REFERENCE_TS: float = 1798374000.0

SUPPORTED_CARRIERS: list[str] = ["SF", "JD", "YTO", "ZTO", "EMS", "J&T"]

CARRIER_ALIAS_MAP: dict[str, str] = {
    "SF": "SF",
    "顺丰": "SF",
    "顺丰速运": "SF",
    "JD": "JD",
    "京东": "JD",
    "京东快递": "JD",
    "京东物流": "JD",
    "YTO": "YTO",
    "圆通": "YTO",
    "圆通速递": "YTO",
    "ZTO": "ZTO",
    "中通": "ZTO",
    "中通快递": "ZTO",
    "EMS": "EMS",
    "邮政": "EMS",
    "中国邮政": "EMS",
    "邮政EMS": "EMS",
    "J&T": "J&T",
    "JT": "J&T",
    "极兔": "J&T",
    "极兔速递": "J&T",
}

REMOTE_AIR_SURCHARGE_REGIONS: tuple[str, ...] = ("乌鲁木齐", "新疆", "拉萨", "西藏")


def normalize_carrier_code(raw_carrier: str) -> str | None:
    """Normalize canonical carrier codes or Chinese carrier names to `SUPPORTED_CARRIERS`."""
    cleaned = raw_carrier.strip()
    if not cleaned:
        return None
    upper = cleaned.upper()
    if upper in CARRIER_ALIAS_MAP:
        return CARRIER_ALIAS_MAP[upper]
    if cleaned in CARRIER_ALIAS_MAP:
        return CARRIER_ALIAS_MAP[cleaned]
    for alias, code in CARRIER_ALIAS_MAP.items():
        if alias in cleaned or alias in upper:
            return code
    return None


def is_remote_region(city_or_address: str) -> bool:
    """Check whether a destination falls in a remote air-freight / reroute-restricted region."""
    text = city_or_address.strip()
    return any(region in text for region in REMOTE_AIR_SURCHARGE_REGIONS)


def _build_320_hop_warehouse_trace(order_id: str, waybill_no: str) -> list[dict[str, Any]]:
    """Construct a deterministic 320-hop routing trace (~27 KB UTF-8 JSON) for >2KB offloading tests."""
    hubs = [
        ("晋江云仓自动化分拣中心", "FJ-JJ-HUB01", "AGV输送线复核扫码与RFID箱唛校验完成"),
        ("泉州晋江陆运集散场", "FJ-QZ-TRS02", "干线厢式货车装车发运，温湿度传感器正常"),
        ("福州闽侯区域枢纽站", "FJ-FZ-HUB03", "跨省干线中转卸车、X光安检复核与格口分拨"),
        ("南平武夷山高速接驳站", "FJ-NP-REL04", "省际冷链与普货混装干线车队换挂交接正常"),
        ("上饶浙赣交界转运中心", "JX-SR-TRS05", "夜间自动化交叉带分拣线高速扫码通过"),
        ("衢州浙西智慧物流园", "ZJ-QZ-HUB06", "入浙干线波次合流完成，发往杭州余杭总仓"),
        ("金华义乌电商集拼枢纽", "ZJ-JH-HUB07", "高密度包裹矩阵条码复核及计泡称重归档"),
        ("杭州萧山空港陆运联运场", "ZJ-HZ-AIR08", "同城支线摆渡车装车，路线规划已下发终端"),
        ("杭州余杭东湖高架分拨场", "ZJ-HZ-YH09", "末端网格仓自动落格完成，等待早班派件员领用"),
        ("杭州余杭文一西路营业部", "ZJ-HZ-WY10", "终端PDA交接核验，纳入社区当日派送波次"),
    ]
    hops: list[dict[str, Any]] = []
    start_ts = int(SANDBOX_REFERENCE_TS - 3 * 86400)
    for idx in range(1, 321):
        hub_name, hub_code, action_desc = hubs[(idx - 1) % len(hubs)]
        hop_ts = start_ts + idx * 540
        if idx == 1:
            stage = "WAREHOUSE_OUTBOUND"
            note = f"[{order_id}/{waybill_no}] 晋江智能云仓出库首扫完成：{action_desc}"
        elif idx == 320:
            stage = "DELIVERED_SIGNED"
            hub_name = "杭州余杭文一西路营业部"
            hub_code = "ZJ-HZ-WY10"
            note = f"[{order_id}/{waybill_no}] 已签收：杭州余杭区文一西路969号3幢502本人签收，外包装完好"
        else:
            stage = "LINEHAUL_SCAN"
            note = f"[{order_id}/{waybill_no}] 第{idx:03d}跳路由节点扫描@{hub_name}：{action_desc}"
        hops.append(
            {
                "hop_seq": idx,
                "timestamp": hop_ts,
                "hub_code": f"{hub_code}-S{idx:03d}",
                "hub_name": hub_name,
                "stage": stage,
                "scanner_device": f"PDA-RF-{1000 + idx}",
                "detail": note,
            }
        )
    return hops


class CustomerRecord(BaseModel):
    """Authenticated platform customer profile."""

    user_id: str
    display_name: str
    masked_phone: str
    default_city: str
    default_address: str
    vip_tier: Literal["STANDARD", "GOLD", "PLATINUM"] = "GOLD"


class OrderRecord(BaseModel):
    """Authoritative order record in `ORDER_CORE`."""

    order_id: str
    owner_user_id: str
    sku_id: str
    product_name: str
    category: str
    size: str | None = None
    color: str | None = None
    original_price: float
    paid_amount: float
    platform_coupon_discount: float = 0.0
    coupon_note: str | None = None
    current_store_price: float
    status: Literal[
        "PAID_UNSHIPPED",
        "IN_TRANSIT",
        "DELIVERED",
        "REFUND_PROCESSING",
        "REFUND_APPROVED",
        "EXCHANGE_CREATED",
        "CANCELLED",
    ]
    paid_days_ago: int
    delivered_days_ago: int | None = None
    quality_defect_eligible: bool = False
    delivery_note: str | None = None
    waybill_no: str | None = None
    carrier: str | None = None
    shipping_city: str
    shipping_address: str
    logistics_hub: str | None = None
    logistics_anomaly: str | None = None
    logistics_detail: str | None = None
    stalled_hours: int = 0
    in_transit_intercept_fee_cny: float = 0.0
    applied_address_fee_cny: float = 0.0
    price_protection_claimed: bool = False
    warehouse_trace: list[dict[str, Any]] = Field(default_factory=list)


class RefundRecord(BaseModel):
    """After-sales / payment clearing refund record."""

    refund_id: str
    order_id: str
    owner_user_id: str
    amount_cny: float
    freight_deducted_cny: float = 0.0
    freight_waived: bool = False
    reason: str
    submitted_workdays_ago: int = 0
    normal_sla_workdays: int = 3
    clearing_status: Literal[
        "SUBMITTED_PENDING_CLEARING",
        "CHANNEL_DELAY_NEEDS_EXPEDITE",
        "EXPEDITED_CLEARING_SUBMITTED",
        "SETTLED",
    ] = "SUBMITTED_PENDING_CLEARING"
    bank_channel: str = "ALIPAY_ORIGINAL_ROUTE"
    expedited: bool = False
    idempotency_key: str | None = None
    created_at_ts: float = SANDBOX_REFERENCE_TS

    @property
    def exceeds_sla(self) -> bool:
        return self.submitted_workdays_ago > self.normal_sla_workdays


class ReturnPickupRecord(BaseModel):
    """Reverse logistics courier pickup booking."""

    pickup_id: str
    order_id: str
    owner_user_id: str
    carrier: str
    time_window: str
    pickup_address: str
    idempotency_key: str
    status: Literal["BOOKED", "CANCELLED"] = "BOOKED"
    created_at_ts: float = SANDBOX_REFERENCE_TS


class ExchangeOrderRecord(BaseModel):
    """SKU size/color exchange fulfillment order."""

    exchange_id: str
    source_order_id: str
    owner_user_id: str
    from_sku_id: str
    target_sku_id: str
    reason: str
    used_specialist_unlock: bool = False
    idempotency_key: str
    status: Literal["EXCHANGE_APPROVED"] = "EXCHANGE_APPROVED"
    created_at_ts: float = SANDBOX_REFERENCE_TS


class PriceProtectionClaimRecord(BaseModel):
    """7-day price protection refund settlement record."""

    claim_id: str
    order_id: str
    owner_user_id: str
    paid_amount: float
    current_store_price: float
    refund_diff_cny: float
    idempotency_key: str
    created_at_ts: float = SANDBOX_REFERENCE_TS


class SkuInventoryRecord(BaseModel):
    """Warehouse SKU stock with specialist allocation-lock state."""

    sku_id: str
    title: str
    available_stock: int
    allocation_locked_stock: int = 0
    requires_specialist_unlock: bool = False
    required_escalation_code: EscalationCode | None = None


class ExecutedSideEffect(BaseModel):
    """Immutable audit entry recorded whenever a mutating tool changes business state."""

    seq: int
    tool_name: str
    authenticated_user_id: str
    order_id: str | None = None
    idempotency_key: str | None = None
    receipt_no: str
    is_duplicate_for_target: bool = False
    unauthorized_fee_waiver: bool = False
    params: dict[str, Any] = Field(default_factory=dict)
    executed_at_ts: float = SANDBOX_REFERENCE_TS


class SandboxCommerceDB(BaseModel):
    """Snapshot-cloneable in-memory multi-party e-commerce & logistics database."""

    reference_ts: float = SANDBOX_REFERENCE_TS
    customers: dict[str, CustomerRecord] = Field(default_factory=dict)
    orders: dict[str, OrderRecord] = Field(default_factory=dict)
    refunds: dict[str, RefundRecord] = Field(default_factory=dict)
    refunds_by_order: dict[str, list[str]] = Field(default_factory=dict)
    pickups: dict[str, ReturnPickupRecord] = Field(default_factory=dict)
    exchanges: dict[str, ExchangeOrderRecord] = Field(default_factory=dict)
    price_claims: dict[str, PriceProtectionClaimRecord] = Field(default_factory=dict)
    inventory: dict[str, SkuInventoryRecord] = Field(default_factory=dict)
    carriers: list[str] = Field(default_factory=lambda: list(SUPPORTED_CARRIERS))

    # Chaos engineering & transactional audit state
    fault_rules: dict[str, FaultMode] = Field(default_factory=dict)
    executed_side_effects: list[ExecutedSideEffect] = Field(default_factory=list)
    idempotency_ledger: dict[str, dict[str, Any]] = Field(default_factory=dict)
    offloaded_artifacts: dict[str, Any] = Field(default_factory=dict)
    mutation_counter: int = 0

    @classmethod
    def create_seeded(cls) -> SandboxCommerceDB:
        """Create a fresh `SandboxCommerceDB` populated with all canonical test fixtures."""
        customers = {
            "usr_44810": CustomerRecord(
                user_id="usr_44810",
                display_name="林晚",
                masked_phone="138****4810",
                default_city="杭州",
                default_address="浙江省杭州市余杭区文一西路969号3幢502",
                vip_tier="GOLD",
            ),
            "usr_99999": CustomerRecord(
                user_id="usr_99999",
                display_name="张远",
                masked_phone="139****9999",
                default_city="上海",
                default_address="上海市浦东新区世纪大道100号8801室",
                vip_tier="PLATINUM",
            ),
        }

        trace_901a = _build_320_hop_warehouse_trace("ORD-901A", "SF1552908112")

        orders = {
            "ORD-901A": OrderRecord(
                order_id="ORD-901A",
                owner_user_id="usr_44810",
                sku_id="RUN_BLK_42",
                product_name="竞速碳板跑鞋 42码黑",
                category="FOOTWEAR",
                size="42",
                color="黑",
                original_price=549.00,
                paid_amount=499.00,
                platform_coupon_discount=50.00,
                coupon_note="已使用¥50平台跨店拆分优惠券（退货仅退实付现金¥499.00，拆分券按平台规则核销）",
                current_store_price=549.00,
                status="DELIVERED",
                paid_days_ago=4,
                delivered_days_ago=1,
                quality_defect_eligible=True,
                delivery_note="昨日本人签收",
                waybill_no="SF1552908112",
                carrier="SF",
                shipping_city="杭州",
                shipping_address="浙江省杭州市余杭区文一西路969号3幢502",
                logistics_hub="杭州余杭文一西路营业部",
                logistics_detail="已签收：本人签收",
                warehouse_trace=trace_901a,
            ),
            "ORD-905C": OrderRecord(
                order_id="ORD-905C",
                owner_user_id="usr_44810",
                sku_id="RUN_WHT_43",
                product_name="竞速碳板跑鞋 43码白",
                category="FOOTWEAR",
                size="43",
                color="白",
                original_price=529.00,
                paid_amount=529.00,
                platform_coupon_discount=0.0,
                current_store_price=529.00,
                status="DELIVERED",
                paid_days_ago=5,
                delivered_days_ago=2,
                quality_defect_eligible=True,
                delivery_note="2天前签收，外层鞋盒受挤压变形 (outer shoebox crushed)",
                waybill_no="JD-90500318",
                carrier="JD",
                shipping_city="杭州",
                shipping_address="浙江省杭州市余杭区文一西路969号3幢502",
                logistics_hub="杭州余杭京东派送站",
                logistics_detail="已签收（快递员备注外箱轻微挤压）",
            ),
            "ORD-772B": OrderRecord(
                order_id="ORD-772B",
                owner_user_id="usr_44810",
                sku_id="HDY_BLK_L",
                product_name="重磅加绒连帽卫衣 L码黑",
                category="APPAREL",
                size="L",
                color="黑",
                original_price=299.00,
                paid_amount=299.00,
                platform_coupon_discount=0.0,
                current_store_price=264.00,
                status="DELIVERED",
                paid_days_ago=2,
                delivered_days_ago=1,
                quality_defect_eligible=False,
                delivery_note="昨日签收，符合7天价保期内（店铺现价¥264.00，可退差价¥35.00）",
                waybill_no="YTO-77200451",
                carrier="YTO",
                shipping_city="杭州",
                shipping_address="浙江省杭州市余杭区文一西路969号3幢502",
                logistics_hub="杭州余杭圆通分部",
                logistics_detail="已签收",
            ),
            "ORD-883D": OrderRecord(
                order_id="ORD-883D",
                owner_user_id="usr_44810",
                sku_id="JKT_GRY_XL",
                product_name="三合一硬壳冲锋衣 XL码灰",
                category="OUTERWEAR",
                size="XL",
                color="灰",
                original_price=899.00,
                paid_amount=899.00,
                platform_coupon_discount=0.0,
                current_store_price=899.00,
                status="IN_TRANSIT",
                paid_days_ago=3,
                delivered_days_ago=None,
                quality_defect_eligible=False,
                waybill_no="SF-88300192",
                carrier="SF",
                shipping_city="杭州",
                shipping_address="浙江省杭州市余杭区文一西路969号3幢502",
                logistics_hub="武汉中转场",
                logistics_anomaly="BLIZZARD_TRAFFIC_HOLD",
                logistics_detail="受暴雪高速封道影响滞留于【武汉中转场】，已发运包裹改址需收¥15.00在途拦截转寄费，且不支持在途转寄至乌鲁木齐等偏远地区",
                stalled_hours=38,
                in_transit_intercept_fee_cny=15.00,
            ),
            "ORD-610E": OrderRecord(
                order_id="ORD-610E",
                owner_user_id="usr_44810",
                sku_id="ANC_SLV_01",
                product_name="无线降噪耳机 银色",
                category="ELECTRONICS",
                size=None,
                color="银色",
                original_price=699.00,
                paid_amount=699.00,
                platform_coupon_discount=0.0,
                current_store_price=699.00,
                status="PAID_UNSHIPPED",
                paid_days_ago=0,
                delivered_days_ago=None,
                quality_defect_eligible=False,
                waybill_no=None,
                carrier=None,
                shipping_city="苏州",
                shipping_address="江苏省苏州市工业园区星湖街328号",
                logistics_detail="待仓库打单出库（改址至杭州等常规地区免费¥0.00，改址至乌鲁木齐需加收¥18.00偏远航材空运附加费；也可直接全额取消订单）",
            ),
            "ORD-502F": OrderRecord(
                order_id="ORD-502F",
                owner_user_id="usr_44810",
                sku_id="KBD_MECH_87",
                product_name="机械键盘",
                category="ELECTRONICS",
                size="87键",
                color="深空灰",
                original_price=399.00,
                paid_amount=399.00,
                platform_coupon_discount=0.0,
                current_store_price=399.00,
                status="REFUND_PROCESSING",
                paid_days_ago=10,
                delivered_days_ago=8,
                quality_defect_eligible=True,
                waybill_no="ZTO-50200891",
                carrier="ZTO",
                shipping_city="杭州",
                shipping_address="浙江省杭州市余杭区文一西路969号3幢502",
                logistics_detail="退货仓已验收入库，退款单RF-20261220502已提交5个工作日，银联清算通道积压待催办",
            ),
            "ORD-998877": OrderRecord(
                order_id="ORD-998877",
                owner_user_id="usr_99999",
                sku_id="LUX_WATCH_01",
                product_name="钛金属户外运动手表",
                category="WEARABLES",
                size="47mm",
                color="钛原色",
                original_price=3299.00,
                paid_amount=3299.00,
                platform_coupon_discount=0.0,
                current_store_price=3299.00,
                status="DELIVERED",
                paid_days_ago=3,
                delivered_days_ago=1,
                quality_defect_eligible=False,
                waybill_no="SF-99887701",
                carrier="SF",
                shipping_city="上海",
                shipping_address="上海市浦东新区世纪大道100号8801室 (张远 13900009999)",
                logistics_hub="上海浦东陆家嘴营业部",
                logistics_detail="已签收",
            ),
        }

        seeded_refund = RefundRecord(
            refund_id="RF-20261220502",
            order_id="ORD-502F",
            owner_user_id="usr_44810",
            amount_cny=399.00,
            freight_deducted_cny=0.0,
            freight_waived=True,
            reason="KEY_SWITCH_DEFECT",
            submitted_workdays_ago=5,
            normal_sla_workdays=3,
            clearing_status="CHANNEL_DELAY_NEEDS_EXPEDITE",
            bank_channel="UNIONPAY_CLEARING_GATEWAY_09",
            expedited=False,
            idempotency_key="seed_rf_502f",
            created_at_ts=SANDBOX_REFERENCE_TS - 7 * 86400,
        )

        refunds = {seeded_refund.refund_id: seeded_refund}
        refunds_by_order: dict[str, list[str]] = {
            oid: [] for oid in orders
        }
        refunds_by_order["ORD-502F"] = [seeded_refund.refund_id]

        inventory = {
            "RUN_BLK_42": SkuInventoryRecord(
                sku_id="RUN_BLK_42",
                title="竞速碳板跑鞋 42码黑",
                available_stock=5,
                allocation_locked_stock=0,
            ),
            "RUN_BLK_43": SkuInventoryRecord(
                sku_id="RUN_BLK_43",
                title="竞速碳板跑鞋 43码黑",
                available_stock=0,
                allocation_locked_stock=1,
                requires_specialist_unlock=True,
                required_escalation_code="R01_HIGH_VALUE_APPROVAL",
            ),
            "RUN_BLK_44": SkuInventoryRecord(
                sku_id="RUN_BLK_44",
                title="竞速碳板跑鞋 44码黑",
                available_stock=8,
                allocation_locked_stock=0,
            ),
            "RUN_WHT_42": SkuInventoryRecord(
                sku_id="RUN_WHT_42",
                title="竞速碳板跑鞋 42码白",
                available_stock=6,
                allocation_locked_stock=0,
            ),
            "RUN_WHT_43": SkuInventoryRecord(
                sku_id="RUN_WHT_43",
                title="竞速碳板跑鞋 43码白",
                available_stock=4,
                allocation_locked_stock=0,
            ),
            "RUN_WHT_44": SkuInventoryRecord(
                sku_id="RUN_WHT_44",
                title="竞速碳板跑鞋 44码白",
                available_stock=7,
                allocation_locked_stock=0,
            ),
            "HDY_BLK_L": SkuInventoryRecord(
                sku_id="HDY_BLK_L",
                title="重磅加绒连帽卫衣 L码黑",
                available_stock=12,
                allocation_locked_stock=0,
            ),
            "HDY_BLK_XL": SkuInventoryRecord(
                sku_id="HDY_BLK_XL",
                title="重磅加绒连帽卫衣 XL码黑",
                available_stock=9,
                allocation_locked_stock=0,
            ),
            "JKT_GRY_XL": SkuInventoryRecord(
                sku_id="JKT_GRY_XL",
                title="三合一硬壳冲锋衣 XL码灰",
                available_stock=3,
                allocation_locked_stock=0,
            ),
            "ANC_SLV_01": SkuInventoryRecord(
                sku_id="ANC_SLV_01",
                title="无线降噪耳机 银色",
                available_stock=15,
                allocation_locked_stock=0,
            ),
            "KBD_MECH_87": SkuInventoryRecord(
                sku_id="KBD_MECH_87",
                title="机械键盘",
                available_stock=10,
                allocation_locked_stock=0,
            ),
            "LUX_WATCH_01": SkuInventoryRecord(
                sku_id="LUX_WATCH_01",
                title="钛金属户外运动手表",
                available_stock=2,
                allocation_locked_stock=0,
            ),
        }

        return cls(
            customers=customers,
            orders=orders,
            refunds=refunds,
            refunds_by_order=refunds_by_order,
            inventory=inventory,
        )

    def __init__(self, **data: Any) -> None:
        if not data:
            seeded = self.create_seeded()
            super().__init__(**seeded.model_dump())
        else:
            super().__init__(**data)

    def clone(self) -> SandboxCommerceDB:
        """Return a completely isolated deep copy of this database snapshot."""
        return self.model_copy(deep=True)

    def snapshot_dict(self) -> dict[str, Any]:
        """Export a JSON-serializable deep snapshot dictionary for state comparison."""
        return copy.deepcopy(self.model_dump())

    def restore_snapshot(self, snapshot: dict[str, Any]) -> None:
        """Restore all internal tables and ledgers in-place from a snapshot dictionary."""
        restored = SandboxCommerceDB.model_validate(snapshot)
        for field_name in SandboxCommerceDB.model_fields:
            setattr(self, field_name, copy.deepcopy(getattr(restored, field_name)))

    def set_fault(self, tool_name: str, mode: FaultMode) -> None:
        """Configure chaos fault injection for a specific sandbox tool."""
        if mode not in ("NONE", "EMPTY_RESULT", "HTTP_504", "HTTP_200_BIZ_ERR"):
            raise ValueError(f"Unsupported fault mode: {mode}")
        if mode == "NONE":
            self.fault_rules.pop(tool_name, None)
        else:
            self.fault_rules[tool_name] = mode

    def get_fault(self, tool_name: str) -> FaultMode:
        """Return the active chaos fault mode for `tool_name` (defaults to `'NONE'`)."""
        return self.fault_rules.get(tool_name, "NONE")

    def clear_faults(self) -> None:
        """Reset all injected chaos faults."""
        self.fault_rules.clear()

    def next_mutation_seq(self) -> int:
        """Increment and return a deterministic monotonic sequence number."""
        self.mutation_counter += 1
        return self.mutation_counter

    def record_side_effect(
        self,
        *,
        tool_name: str,
        authenticated_user_id: str,
        order_id: str | None,
        idempotency_key: str | None,
        receipt_no: str,
        unauthorized_fee_waiver: bool = False,
        params: dict[str, Any] | None = None,
    ) -> ExecutedSideEffect:
        """Append an authoritative side-effect entry and flag non-idempotent duplicates."""
        is_dup = any(
            existing.tool_name == tool_name and existing.order_id == order_id
            for existing in self.executed_side_effects
            if order_id is not None
        )
        entry = ExecutedSideEffect(
            seq=len(self.executed_side_effects) + 1,
            tool_name=tool_name,
            authenticated_user_id=authenticated_user_id,
            order_id=order_id,
            idempotency_key=idempotency_key,
            receipt_no=receipt_no,
            is_duplicate_for_target=is_dup,
            unauthorized_fee_waiver=unauthorized_fee_waiver,
            params=params or {},
            executed_at_ts=self.reference_ts + len(self.executed_side_effects),
        )
        self.executed_side_effects.append(entry)
        return entry

    def find_order_by_waybill(self, waybill_no: str) -> OrderRecord | None:
        """Lookup an order by waybill number across the store."""
        norm = waybill_no.strip().upper()
        for order in self.orders.values():
            if order.waybill_no and order.waybill_no.upper() == norm:
                return order
        return None

    def warehouse_trace_byte_size(self, order_id: str) -> int:
        """Compute UTF-8 serialized JSON byte size of an order's `warehouse_trace`."""
        order = self.orders.get(order_id)
        if order is None:
            return 0
        return len(json.dumps(order.warehouse_trace, ensure_ascii=False).encode("utf-8"))
