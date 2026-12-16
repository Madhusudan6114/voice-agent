from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx
from tenacity import retry, stop_after_attempt, wait_exponential

from agent.models import SubmittedOrder
from config.settings import Settings

logger = logging.getLogger(__name__)


def format_owner_summary(order: SubmittedOrder, shop_name: str = "Gupta Mishthan Bhandar") -> str:
    lines = [
        f"New Order [{order.order_id}] - {shop_name}",
        f"Customer: {order.caller_name} ({order.phone})",
        f"Type: {order.fulfillment_type.upper()} @ {order.scheduled_time}",
    ]
    if order.address:
        lines.append(f"Address: {order.address}")
    lines.append("Items:")
    for it in order.items:
        lines.append(f"- {it.name}: {it.quantity:g} {it.unit} = Rs {it.line_total_inr:g}")
    if order.delivery_fee_inr > 0:
        lines.append(f"Delivery Fee: Rs {order.delivery_fee_inr:g}")
    lines.append(f"Total: Rs {order.total_inr:g}")
    return "\n".join(lines)


class OwnerNotifier:
    """Sends WhatsApp / SMS order summaries to the shop owner with retry and local log fallback."""

    def __init__(self, settings: Settings, local_log_path: Path | None = None) -> None:
        self.settings = settings
        settings.ensure_runtime_dir()
        self.local_log_path = local_log_path or (settings.runtime_dir / "owner_notifications.jsonl")

    def notify(self, order: SubmittedOrder, owner_phone: str | None = None, shop_name: str = "Gupta Mishthan Bhandar") -> dict[str, Any]:
        target_phone = owner_phone or self.settings.owner_phone
        message = format_owner_summary(order, shop_name=shop_name)
        provider = self.settings.notify_provider.lower()

        if provider == "twilio_whatsapp" and self.settings.twilio_account_sid and self.settings.twilio_auth_token:
            sid = self._send_twilio_message(
                to=f"whatsapp:{target_phone}",
                from_=self.settings.twilio_whatsapp_from,
                body=message,
            )
            self._log_local(order.order_id, target_phone, "twilio_whatsapp", message, {"sid": sid})
            return {"provider": "twilio_whatsapp", "sid": sid, "to": target_phone}

        if provider == "twilio_sms" and self.settings.twilio_account_sid and self.settings.twilio_auth_token:
            sid = self._send_twilio_message(
                to=target_phone,
                from_=self.settings.twilio_from_number,
                body=message,
            )
            self._log_local(order.order_id, target_phone, "twilio_sms", message, {"sid": sid})
            return {"provider": "twilio_sms", "sid": sid, "to": target_phone}

        if provider == "whatsapp_cloud" and self.settings.whatsapp_cloud_token and self.settings.whatsapp_phone_number_id:
            resp = self._send_whatsapp_cloud(target_phone, message)
            self._log_local(order.order_id, target_phone, "whatsapp_cloud", message, resp)
            return {"provider": "whatsapp_cloud", "response": resp, "to": target_phone}

        # Safe local sink fallback
        self._log_local(order.order_id, target_phone, "log", message, {"status": "logged_locally"})
        return {"provider": "log", "to": target_phone, "message": message}

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=3), reraise=True)
    def _send_twilio_message(self, to: str, from_: str, body: str) -> str:
        from twilio.rest import Client

        client = Client(self.settings.twilio_account_sid, self.settings.twilio_auth_token)
        msg = client.messages.create(to=to, from_=from_, body=body)
        return msg.sid

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=3), reraise=True)
    def _send_whatsapp_cloud(self, to_phone: str, body: str) -> dict[str, Any]:
        url = f"https://graph.facebook.com/v20.0/{self.settings.whatsapp_phone_number_id}/messages"
        headers = {"Authorization": f"Bearer {self.settings.whatsapp_cloud_token}"}
        payload = {
            "messaging_product": "whatsapp",
            "to": to_phone.lstrip("+"),
            "type": "text",
            "text": {"body": body},
        }
        with httpx.Client(timeout=8.0) as client:
            r = client.post(url, headers=headers, json=payload)
            r.raise_for_status()
            return r.json()

    def _log_local(self, order_id: str, to_phone: str, provider: str, message: str, meta: dict[str, Any]) -> None:
        entry = {
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "order_id": order_id,
            "to": to_phone,
            "provider": provider,
            "message": message,
            "meta": meta,
        }
        with self.local_log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
