from __future__ import annotations

import csv
import json
import logging
from pathlib import Path
from typing import Any

from tenacity import retry, stop_after_attempt, wait_exponential

from agent.models import SubmittedOrder
from config.settings import Settings

logger = logging.getLogger(__name__)

FORMULA_PREFIXES = ("=", "+", "-", "@", "\t", "\r")


def sanitize_sheet_cell(value: Any) -> str:
    """Prevent CSV / Google Sheets formula injection by neutralizing dangerous leading chars."""
    text = "" if value is None else str(value)
    text = text.replace("\n", " ").replace("\r", " ").strip()
    if text and text[0] in FORMULA_PREFIXES:
        return "'" + text
    return text


class SheetsWriter:
    """Writes confirmed orders to Google Sheets (with local CSV sink fallback for dev/offline)."""

    HEADERS = [
        "Order ID",
        "Created At",
        "Tenant",
        "Caller Name",
        "Phone",
        "Fulfillment",
        "Scheduled Time",
        "Address",
        "Items",
        "Subtotal (INR)",
        "Delivery Fee (INR)",
        "Total (INR)",
        "Idempotency Key",
    ]

    def __init__(self, settings: Settings, local_csv_path: Path | None = None) -> None:
        self.settings = settings
        settings.ensure_runtime_dir()
        self.local_csv_path = local_csv_path or (settings.runtime_dir / "orders_sheet.csv")

    def order_to_row(self, order: SubmittedOrder) -> list[str]:
        items_summary = "; ".join(
            f"{it.name} x {it.quantity:g} {it.unit} (Rs {it.line_total_inr:g})"
            for it in order.items
        )
        raw_cells = [
            order.order_id,
            order.created_at.isoformat(),
            order.tenant_id,
            order.caller_name,
            order.phone,
            order.fulfillment_type,
            order.scheduled_time,
            order.address or "PICKUP",
            items_summary,
            f"{order.subtotal_inr:.2f}",
            f"{order.delivery_fee_inr:.2f}",
            f"{order.total_inr:.2f}",
            order.idempotency_key,
        ]
        return [sanitize_sheet_cell(cell) for cell in raw_cells]

    def append_order(self, order: SubmittedOrder) -> dict[str, Any]:
        row = self.order_to_row(order)
        self._append_local_csv(row)

        if self.settings.google_sheets_spreadsheet_id and self.settings.google_service_account_json:
            self._append_google_sheet_with_retry(row)
            return {"destination": "google_sheets+local_csv", "row": row}

        return {"destination": "local_csv", "path": str(self.local_csv_path), "row": row}

    def _append_local_csv(self, row: list[str]) -> None:
        write_header = not self.local_csv_path.exists()
        with self.local_csv_path.open("a", newline="", encoding="utf-8") as fh:
            writer = csv.writer(fh)
            if write_header:
                writer.writerow(self.HEADERS)
            writer.writerow(row)

    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=0.5, min=0.5, max=3), reraise=True)
    def _append_google_sheet_with_retry(self, row: list[str]) -> None:
        from google.oauth2 import service_account
        from googleapiclient.discovery import build

        sa_raw = self.settings.google_service_account_json.strip()
        if sa_raw.startswith("{"):
            info = json.loads(sa_raw)
            creds = service_account.Credentials.from_service_account_info(
                info, scopes=["https://www.googleapis.com/auth/spreadsheets"]
            )
        else:
            creds = service_account.Credentials.from_service_account_file(
                sa_raw, scopes=["https://www.googleapis.com/auth/spreadsheets"]
            )

        service = build("sheets", "v4", credentials=creds, cache_discovery=False)
        range_name = f"{self.settings.google_sheets_worksheet_name}!A1"
        service.spreadsheets().values().append(
            spreadsheetId=self.settings.google_sheets_spreadsheet_id,
            range=range_name,
            valueInputOption="USER_ENTERED",
            insertDataOption="INSERT_ROWS",
            body={"values": [row]},
        ).execute()
        logger.info("Appended order row to Google Sheet %s", self.settings.google_sheets_spreadsheet_id)
