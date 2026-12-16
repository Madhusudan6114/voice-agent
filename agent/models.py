from __future__ import annotations

from datetime import datetime, timezone
from typing import Any, Literal
from pydantic import BaseModel, Field


class MenuItem(BaseModel):
    item_id: str
    name: str
    category: str
    aliases: list[str] = Field(default_factory=list)
    unit: str
    allowed_units: list[str] = Field(default_factory=list)
    price_per_unit: float
    pieces_per_kg: int | None = None
    plate_kg: float | None = None
    min_qty: float = 0.25
    max_qty: float = 100.0
    available: bool = True


class OrderLineItem(BaseModel):
    item_id: str
    name: str
    quantity: float
    unit: str
    base_quantity: float
    base_unit: str
    unit_price_inr: float
    line_total_inr: float


class OrderDraft(BaseModel):
    order_draft_id: str
    call_id: str
    tenant_id: str = "gupta_sweets"
    items: list[OrderLineItem] = Field(default_factory=list)
    subtotal_inr: float = 0.0
    delivery_fee_inr: float = 0.0
    total_inr: float = 0.0
    fulfillment_type: Literal["pickup", "delivery"] = "pickup"
    updated_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class SubmittedOrder(BaseModel):
    order_id: str
    order_draft_id: str
    idempotency_key: str
    call_id: str
    tenant_id: str
    caller_name: str
    phone: str
    fulfillment_type: Literal["pickup", "delivery"]
    scheduled_time: str
    address: str | None = None
    items: list[OrderLineItem]
    subtotal_inr: float
    delivery_fee_inr: float
    total_inr: float
    sheet_synced: bool = False
    owner_notified: bool = False
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class EscalationRecord(BaseModel):
    escalation_id: str
    call_id: str
    tenant_id: str
    reason: str
    caller_phone: str | None = None
    notes: str | None = None
    created_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))


class ToolResponse(BaseModel):
    status: Literal["success", "error"]
    data: dict[str, Any] = Field(default_factory=dict)
    error: str | None = None
