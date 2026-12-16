from __future__ import annotations

import logging
import re
import uuid
from typing import Any

from agent.models import EscalationRecord, MenuItem, OrderLineItem, SubmittedOrder, ToolResponse
from agent.notifier import OwnerNotifier
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.unit_normalizer import convert_to_menu_base, parse_hinglish_quantity
from config.settings import Settings, TenantConfig, load_menu, load_tenant_config

logger = logging.getLogger(__name__)

# Strict JSON schemas for Anthropic Claude tool use
TOOL_SCHEMAS: list[dict[str, Any]] = [
    {
        "name": "lookup_menu",
        "description": "Search the shop menu by item name, Hindi/Hinglish alias, or category. Always call this before quoting prices or adding items.",
        "input_schema": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Search query such as 'kaju katli', 'samosa', 'mithai', or 'all'."
                }
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "add_or_update_item",
        "description": "Add, update, or remove (quantity=0) an item in the current order draft. Server validates menu item, unit, and bounds.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_draft_id": {"type": "string"},
                "item_id": {"type": "string", "description": "Exact item_id from lookup_menu."},
                "quantity": {"type": "number", "description": "Quantity in the specified unit. Use 0 to remove the item."},
                "unit": {"type": "string", "enum": ["kg", "gram", "piece", "plate"]},
            },
            "required": ["order_draft_id", "item_id", "quantity", "unit"],
            "additionalProperties": False,
        },
    },
    {
        "name": "compute_total",
        "description": "Compute authoritative subtotal, delivery fee (if delivery), and total in INR for the order draft.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_draft_id": {"type": "string"},
                "is_delivery": {"type": "boolean", "description": "True if delivery, False if pickup."},
            },
            "required": ["order_draft_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "submit_order",
        "description": "Save the confirmed order idempotently to the database and Google Sheet. Call ONLY after caller gives explicit yes to read-back.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_draft_id": {"type": "string"},
                "caller_name": {"type": "string"},
                "phone": {"type": "string"},
                "time": {"type": "string", "description": "Requested pickup or delivery time."},
                "address": {"type": "string", "description": "Delivery address; omit or leave empty for pickup."},
            },
            "required": ["order_draft_id", "caller_name", "phone", "time"],
            "additionalProperties": False,
        },
    },
    {
        "name": "notify_owner",
        "description": "Send WhatsApp/SMS summary of a saved order to the shop owner.",
        "input_schema": {
            "type": "object",
            "properties": {
                "order_id": {"type": "string"},
            },
            "required": ["order_id"],
            "additionalProperties": False,
        },
    },
    {
        "name": "escalate_to_human",
        "description": "Log an escalation so the shop owner calls the customer back.",
        "input_schema": {
            "type": "object",
            "properties": {
                "reason": {"type": "string"},
            },
            "required": ["reason"],
            "additionalProperties": False,
        },
    },
]


def _clean_text(value: str | None, max_len: int = 200) -> str:
    if not value:
        return ""
    cleaned = re.sub(r"[\x00-\x1f\x7f]", " ", str(value)).strip()
    return cleaned[:max_len]


def _validate_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone)
    if len(digits) < 7 or len(digits) > 15:
        raise ValueError("Phone number must contain between 7 and 15 digits")
    if len(digits) == 10:
        return "+91" + digits
    return "+" + digits if phone.strip().startswith("+") or len(digits) > 10 else digits


class OrderToolbox:
    """Server-side validated tool executor bound to a call/session context."""

    def __init__(
        self,
        *,
        settings: Settings,
        store: OrderStore,
        sheets: SheetsWriter,
        notifier: OwnerNotifier,
        tenant: TenantConfig | None = None,
        call_id: str = "local-call",
        caller_phone: str | None = None,
    ) -> None:
        self.settings = settings
        self.store = store
        self.sheets = sheets
        self.notifier = notifier
        self.tenant = tenant or load_tenant_config(settings.default_tenant_id)
        self.call_id = call_id
        self.caller_phone = caller_phone
        raw_menu = load_menu(self.tenant.menu_path)
        self.menu_items: dict[str, MenuItem] = {
            item["item_id"]: MenuItem(**item) for item in raw_menu["items"]
        }

    def execute(self, tool_name: str, args: dict[str, Any]) -> ToolResponse:
        dispatch = {
            "lookup_menu": self.lookup_menu,
            "add_or_update_item": self.add_or_update_item,
            "compute_total": self.compute_total,
            "submit_order": self.submit_order,
            "notify_owner": self.notify_owner,
            "escalate_to_human": self.escalate_to_human,
        }
        handler = dispatch.get(tool_name)
        if not handler:
            return ToolResponse(status="error", error=f"Unknown tool: {tool_name}")
        try:
            return handler(**args)
        except TypeError as exc:
            return ToolResponse(status="error", error=f"Invalid arguments for {tool_name}: {exc}")
        except Exception as exc:
            logger.exception("Tool %s failed", tool_name)
            return ToolResponse(status="error", error=str(exc))

    def lookup_menu(self, query: str) -> ToolResponse:
        q = _clean_text(query, 80).lower()
        if not q:
            return ToolResponse(status="error", error="Empty search query")

        matches: list[dict[str, Any]] = []
        for item in self.menu_items.values():
            haystack = " ".join([item.item_id, item.name, item.category, *item.aliases]).lower()
            if q in {"all", "menu", "popular"} or q in haystack or any(tok in haystack for tok in q.split() if len(tok) > 2):
                matches.append(
                    {
                        "item_id": item.item_id,
                        "name": item.name,
                        "category": item.category,
                        "unit": item.unit,
                        "allowed_units": item.allowed_units,
                        "price_per_unit": item.price_per_unit,
                        "available": item.available,
                    }
                )

        return ToolResponse(
            status="success",
            data={
                "query": q,
                "count": len(matches),
                "items": matches[:8],
            },
        )

    def add_or_update_item(
        self,
        order_draft_id: str,
        item_id: str,
        quantity: float | int | str,
        unit: str,
    ) -> ToolResponse:
        draft_id = _clean_text(order_draft_id, 64)
        if not draft_id:
            return ToolResponse(status="error", error="order_draft_id is required")

        item = self.menu_items.get(item_id)
        if not item:
            return ToolResponse(status="error", error=f"Unknown menu item_id: {item_id}")
        if not item.available:
            alternatives = [
                m.name for m in self.menu_items.values()
                if m.available and m.category == item.category and m.item_id != item.item_id
            ][:3]
            return ToolResponse(
                status="error",
                error=f"{item.name} is currently out of stock.",
                data={"alternatives": alternatives},
            )

        parsed_qty = parse_hinglish_quantity(quantity)
        norm = convert_to_menu_base(item, parsed_qty, unit)

        draft = self.store.get_or_create_draft(
            draft_id, call_id=self.call_id, tenant_id=self.tenant.tenant_id
        )

        # Remove existing entry for item_id
        draft.items = [it for it in draft.items if it.item_id != item.item_id]

        if norm.quantity > 0:
            line_total = round(norm.base_quantity * item.price_per_unit, 2)
            draft.items.append(
                OrderLineItem(
                    item_id=item.item_id,
                    name=item.name,
                    quantity=norm.quantity,
                    unit=norm.unit,
                    base_quantity=norm.base_quantity,
                    base_unit=norm.base_unit,
                    unit_price_inr=item.price_per_unit,
                    line_total_inr=line_total,
                )
            )

        self._recompute_draft_totals(draft)
        self.store.save_draft(draft)

        return ToolResponse(
            status="success",
            data={
                "order_draft_id": draft.order_draft_id,
                "items": [it.model_dump() for it in draft.items],
                "subtotal_inr": draft.subtotal_inr,
                "total_inr": draft.total_inr,
            },
        )

    def compute_total(self, order_draft_id: str, is_delivery: bool = False) -> ToolResponse:
        draft = self.store.get_or_create_draft(
            _clean_text(order_draft_id, 64), call_id=self.call_id, tenant_id=self.tenant.tenant_id
        )
        draft.fulfillment_type = "delivery" if is_delivery else "pickup"
        self._recompute_draft_totals(draft)
        self.store.save_draft(draft)

        return ToolResponse(
            status="success",
            data={
                "order_draft_id": draft.order_draft_id,
                "fulfillment_type": draft.fulfillment_type,
                "items": [it.model_dump() for it in draft.items],
                "subtotal_inr": draft.subtotal_inr,
                "delivery_fee_inr": draft.delivery_fee_inr,
                "total_inr": draft.total_inr,
                "currency": "INR",
            },
        )

    def submit_order(
        self,
        order_draft_id: str,
        caller_name: str,
        phone: str,
        time: str,
        address: str | None = None,
    ) -> ToolResponse:
        draft_id = _clean_text(order_draft_id, 64)
        clean_name = _clean_text(caller_name, 80)
        clean_time = _clean_text(time, 60)
        clean_address = _clean_text(address, 200) or None

        if len(clean_name) < 2:
            return ToolResponse(status="error", error="Valid caller_name is required")
        if not clean_time:
            return ToolResponse(status="error", error="Pickup or delivery time is required")

        norm_phone = _validate_phone(phone)

        idempotency_key = f"{self.tenant.tenant_id}:{draft_id}"
        existing = self.store.get_order_by_idempotency_key(idempotency_key)
        if existing:
            if not existing.sheet_synced:
                self.sheets.append_order(existing)
                self.store.mark_sheet_synced(existing.order_id, True)
                existing.sheet_synced = True
            return ToolResponse(
                status="success",
                data={
                    "order_id": existing.order_id,
                    "idempotent_replay": True,
                    "total_inr": existing.total_inr,
                    "fulfillment_type": existing.fulfillment_type,
                    "sheet_synced": existing.sheet_synced,
                },
            )

        draft = self.store.get_or_create_draft(
            draft_id, call_id=self.call_id, tenant_id=self.tenant.tenant_id
        )
        if not draft.items:
            return ToolResponse(status="error", error="Cannot submit an empty order")

        # Re-verify every item price against authoritative menu.json
        verified_items: list[OrderLineItem] = []
        for it in draft.items:
            menu_item = self.menu_items.get(it.item_id)
            if not menu_item or not menu_item.available:
                return ToolResponse(status="error", error=f"Item {it.item_id} is unavailable")
            norm = convert_to_menu_base(menu_item, it.quantity, it.unit)
            verified_total = round(norm.base_quantity * menu_item.price_per_unit, 2)
            verified_items.append(
                OrderLineItem(
                    item_id=menu_item.item_id,
                    name=menu_item.name,
                    quantity=norm.quantity,
                    unit=norm.unit,
                    base_quantity=norm.base_quantity,
                    base_unit=norm.base_unit,
                    unit_price_inr=menu_item.price_per_unit,
                    line_total_inr=verified_total,
                )
            )

        fulfillment = "delivery" if clean_address else "pickup"
        subtotal = round(sum(i.line_total_inr for i in verified_items), 2)
        delivery_fee = self.tenant.delivery_fee_inr if fulfillment == "delivery" else 0.0
        total = round(subtotal + delivery_fee, 2)

        order_id = f"ORD-{self.store.next_order_sequence()}"
        order = SubmittedOrder(
            order_id=order_id,
            order_draft_id=draft_id,
            idempotency_key=idempotency_key,
            call_id=self.call_id,
            tenant_id=self.tenant.tenant_id,
            caller_name=clean_name,
            phone=norm_phone,
            fulfillment_type=fulfillment,
            scheduled_time=clean_time,
            address=clean_address,
            items=verified_items,
            subtotal_inr=subtotal,
            delivery_fee_inr=delivery_fee,
            total_inr=total,
        )

        # Write to Google Sheets / CSV sink BEFORE confirming success to caller
        sheet_res = self.sheets.append_order(order)
        order.sheet_synced = True
        saved, created = self.store.save_submitted_order(order)

        return ToolResponse(
            status="success",
            data={
                "order_id": saved.order_id,
                "idempotent_replay": not created,
                "total_inr": saved.total_inr,
                "fulfillment_type": saved.fulfillment_type,
                "sheet_synced": saved.sheet_synced,
                "sheet_destination": sheet_res.get("destination"),
            },
        )

    def notify_owner(self, order_id: str) -> ToolResponse:
        order = self.store.get_order(_clean_text(order_id, 64))
        if not order:
            return ToolResponse(status="error", error=f"Order not found: {order_id}")

        res = self.notifier.notify(
            order, owner_phone=self.tenant.owner_phone, shop_name=self.tenant.shop_name
        )
        self.store.mark_owner_notified(order.order_id, True)
        return ToolResponse(
            status="success",
            data={"order_id": order.order_id, "notified": True, **res},
        )

    def escalate_to_human(self, reason: str) -> ToolResponse:
        esc = EscalationRecord(
            escalation_id=f"ESC-{uuid.uuid4().hex[:8].upper()}",
            call_id=self.call_id,
            tenant_id=self.tenant.tenant_id,
            reason=_clean_text(reason, 200) or "unspecified",
            caller_phone=self.caller_phone,
        )
        self.store.save_escalation(esc)
        return ToolResponse(
            status="success",
            data={
                "escalation_id": esc.escalation_id,
                "callback_promised": True,
                "owner_name": self.tenant.owner_name,
            },
        )

    def _recompute_draft_totals(self, draft) -> None:
        draft.subtotal_inr = round(sum(it.line_total_inr for it in draft.items), 2)
        draft.delivery_fee_inr = (
            self.tenant.delivery_fee_inr if draft.fulfillment_type == "delivery" and draft.items else 0.0
        )
        draft.total_inr = round(draft.subtotal_inr + draft.delivery_fee_inr, 2)
