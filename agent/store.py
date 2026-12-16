from __future__ import annotations

import json
import sqlite3
import threading
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Iterator

from agent.models import EscalationRecord, OrderDraft, OrderLineItem, SubmittedOrder


class OrderStore:
    """Thread-safe SQLite store for order drafts, idempotent orders, escalations, and call logs."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_schema()

    @contextmanager
    def _connect(self) -> Iterator[sqlite3.Connection]:
        conn = sqlite3.connect(str(self.db_path), check_same_thread=False)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL;")
        try:
            yield conn
            conn.commit()
        except Exception:
            conn.rollback()
            raise
        finally:
            conn.close()

    def _init_schema(self) -> None:
        with self._lock, self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS order_drafts (
                    order_draft_id TEXT PRIMARY KEY,
                    call_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    fulfillment_type TEXT NOT NULL DEFAULT 'pickup',
                    items_json TEXT NOT NULL DEFAULT '[]',
                    subtotal_inr REAL NOT NULL DEFAULT 0,
                    delivery_fee_inr REAL NOT NULL DEFAULT 0,
                    total_inr REAL NOT NULL DEFAULT 0,
                    updated_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS submitted_orders (
                    order_id TEXT PRIMARY KEY,
                    order_draft_id TEXT NOT NULL,
                    idempotency_key TEXT NOT NULL UNIQUE,
                    call_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    caller_name TEXT NOT NULL,
                    phone TEXT NOT NULL,
                    fulfillment_type TEXT NOT NULL,
                    scheduled_time TEXT NOT NULL,
                    address TEXT,
                    items_json TEXT NOT NULL,
                    subtotal_inr REAL NOT NULL,
                    delivery_fee_inr REAL NOT NULL,
                    total_inr REAL NOT NULL,
                    sheet_synced INTEGER NOT NULL DEFAULT 0,
                    owner_notified INTEGER NOT NULL DEFAULT 0,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS escalations (
                    escalation_id TEXT PRIMARY KEY,
                    call_id TEXT NOT NULL,
                    tenant_id TEXT NOT NULL,
                    reason TEXT NOT NULL,
                    caller_phone TEXT,
                    notes TEXT,
                    created_at TEXT NOT NULL
                );

                CREATE TABLE IF NOT EXISTS call_logs (
                    call_id TEXT PRIMARY KEY,
                    tenant_id TEXT NOT NULL,
                    channel TEXT NOT NULL,
                    caller_phone_masked TEXT,
                    started_at TEXT NOT NULL,
                    ended_at TEXT,
                    outcome TEXT,
                    order_id TEXT,
                    avg_latency_ms REAL,
                    p95_latency_ms REAL,
                    estimated_cost_usd REAL DEFAULT 0,
                    transcript_json TEXT NOT NULL DEFAULT '[]',
                    tool_calls_json TEXT NOT NULL DEFAULT '[]',
                    turn_latencies_json TEXT NOT NULL DEFAULT '[]',
                    transcript_deleted INTEGER NOT NULL DEFAULT 0
                );
                """
            )

    def get_or_create_draft(
        self, order_draft_id: str, call_id: str = "default", tenant_id: str = "gupta_sweets"
    ) -> OrderDraft:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM order_drafts WHERE order_draft_id = ?", (order_draft_id,)
            ).fetchone()
            if row:
                return OrderDraft(
                    order_draft_id=row["order_draft_id"],
                    call_id=row["call_id"],
                    tenant_id=row["tenant_id"],
                    fulfillment_type=row["fulfillment_type"],
                    items=[OrderLineItem(**x) for x in json.loads(row["items_json"])],
                    subtotal_inr=row["subtotal_inr"],
                    delivery_fee_inr=row["delivery_fee_inr"],
                    total_inr=row["total_inr"],
                    updated_at=datetime.fromisoformat(row["updated_at"]),
                )

            draft = OrderDraft(order_draft_id=order_draft_id, call_id=call_id, tenant_id=tenant_id)
            conn.execute(
                """
                INSERT INTO order_drafts
                (order_draft_id, call_id, tenant_id, fulfillment_type, items_json, subtotal_inr, delivery_fee_inr, total_inr, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    draft.order_draft_id,
                    draft.call_id,
                    draft.tenant_id,
                    draft.fulfillment_type,
                    "[]",
                    0.0,
                    0.0,
                    0.0,
                    draft.updated_at.isoformat(),
                ),
            )
            return draft

    def save_draft(self, draft: OrderDraft) -> None:
        draft.updated_at = datetime.now(timezone.utc)
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO order_drafts
                (order_draft_id, call_id, tenant_id, fulfillment_type, items_json, subtotal_inr, delivery_fee_inr, total_inr, updated_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(order_draft_id) DO UPDATE SET
                    fulfillment_type = excluded.fulfillment_type,
                    items_json = excluded.items_json,
                    subtotal_inr = excluded.subtotal_inr,
                    delivery_fee_inr = excluded.delivery_fee_inr,
                    total_inr = excluded.total_inr,
                    updated_at = excluded.updated_at
                """,
                (
                    draft.order_draft_id,
                    draft.call_id,
                    draft.tenant_id,
                    draft.fulfillment_type,
                    json.dumps([item.model_dump() for item in draft.items]),
                    draft.subtotal_inr,
                    draft.delivery_fee_inr,
                    draft.total_inr,
                    draft.updated_at.isoformat(),
                ),
            )

    def get_order_by_idempotency_key(self, idempotency_key: str) -> SubmittedOrder | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM submitted_orders WHERE idempotency_key = ?", (idempotency_key,)
            ).fetchone()
            return self._row_to_order(row) if row else None

    def get_order(self, order_id: str) -> SubmittedOrder | None:
        with self._lock, self._connect() as conn:
            row = conn.execute(
                "SELECT * FROM submitted_orders WHERE order_id = ?", (order_id,)
            ).fetchone()
            return self._row_to_order(row) if row else None

    def save_submitted_order(self, order: SubmittedOrder) -> tuple[SubmittedOrder, bool]:
        """Insert order idempotently. Returns (order, created_new)."""
        with self._lock, self._connect() as conn:
            existing = conn.execute(
                "SELECT * FROM submitted_orders WHERE idempotency_key = ?", (order.idempotency_key,)
            ).fetchone()
            if existing:
                return self._row_to_order(existing), False

            conn.execute(
                """
                INSERT INTO submitted_orders
                (order_id, order_draft_id, idempotency_key, call_id, tenant_id, caller_name, phone,
                 fulfillment_type, scheduled_time, address, items_json, subtotal_inr, delivery_fee_inr,
                 total_inr, sheet_synced, owner_notified, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    order.order_id,
                    order.order_draft_id,
                    order.idempotency_key,
                    order.call_id,
                    order.tenant_id,
                    order.caller_name,
                    order.phone,
                    order.fulfillment_type,
                    order.scheduled_time,
                    order.address,
                    json.dumps([item.model_dump() for item in order.items]),
                    order.subtotal_inr,
                    order.delivery_fee_inr,
                    order.total_inr,
                    1 if order.sheet_synced else 0,
                    1 if order.owner_notified else 0,
                    order.created_at.isoformat(),
                ),
            )
            return order, True

    def mark_sheet_synced(self, order_id: str, synced: bool = True) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE submitted_orders SET sheet_synced = ? WHERE order_id = ?",
                (1 if synced else 0, order_id),
            )

    def mark_owner_notified(self, order_id: str, notified: bool = True) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                "UPDATE submitted_orders SET owner_notified = ? WHERE order_id = ?",
                (1 if notified else 0, order_id),
            )

    def next_order_sequence(self) -> int:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT COUNT(*) AS cnt FROM submitted_orders").fetchone()
            return int(row["cnt"]) + 1001

    def save_escalation(self, record: EscalationRecord) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO escalations (escalation_id, call_id, tenant_id, reason, caller_phone, notes, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    record.escalation_id,
                    record.call_id,
                    record.tenant_id,
                    record.reason,
                    record.caller_phone,
                    record.notes,
                    record.created_at.isoformat(),
                ),
            )

    def upsert_call_log(
        self,
        *,
        call_id: str,
        tenant_id: str,
        channel: str,
        caller_phone_masked: str | None,
        started_at: str,
        ended_at: str | None = None,
        outcome: str | None = None,
        order_id: str | None = None,
        avg_latency_ms: float | None = None,
        p95_latency_ms: float | None = None,
        estimated_cost_usd: float = 0.0,
        transcript: list[dict] | None = None,
        tool_calls: list[dict] | None = None,
        turn_latencies: list[dict] | None = None,
    ) -> None:
        with self._lock, self._connect() as conn:
            conn.execute(
                """
                INSERT INTO call_logs
                (call_id, tenant_id, channel, caller_phone_masked, started_at, ended_at, outcome,
                 order_id, avg_latency_ms, p95_latency_ms, estimated_cost_usd, transcript_json,
                 tool_calls_json, turn_latencies_json, transcript_deleted)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                ON CONFLICT(call_id) DO UPDATE SET
                    ended_at = COALESCE(excluded.ended_at, call_logs.ended_at),
                    outcome = COALESCE(excluded.outcome, call_logs.outcome),
                    order_id = COALESCE(excluded.order_id, call_logs.order_id),
                    avg_latency_ms = COALESCE(excluded.avg_latency_ms, call_logs.avg_latency_ms),
                    p95_latency_ms = COALESCE(excluded.p95_latency_ms, call_logs.p95_latency_ms),
                    estimated_cost_usd = excluded.estimated_cost_usd,
                    transcript_json = CASE WHEN call_logs.transcript_deleted = 1 THEN '[]' ELSE excluded.transcript_json END,
                    tool_calls_json = excluded.tool_calls_json,
                    turn_latencies_json = excluded.turn_latencies_json
                """,
                (
                    call_id,
                    tenant_id,
                    channel,
                    caller_phone_masked,
                    started_at,
                    ended_at,
                    outcome,
                    order_id,
                    avg_latency_ms,
                    p95_latency_ms,
                    estimated_cost_usd,
                    json.dumps(transcript or []),
                    json.dumps(tool_calls or []),
                    json.dumps(turn_latencies or []),
                ),
            )

    def delete_transcript(self, call_id: str) -> bool:
        with self._lock, self._connect() as conn:
            cur = conn.execute(
                "UPDATE call_logs SET transcript_json = '[]', caller_phone_masked = NULL, transcript_deleted = 1 WHERE call_id = ?",
                (call_id,),
            )
            return cur.rowcount > 0

    def purge_expired_data(self, retention_days: int) -> int:
        cutoff = (datetime.now(timezone.utc) - timedelta(days=retention_days)).isoformat()
        with self._lock, self._connect() as conn:
            cur1 = conn.execute(
                "UPDATE call_logs SET transcript_json = '[]', caller_phone_masked = NULL, transcript_deleted = 1 WHERE started_at < ? AND transcript_deleted = 0",
                (cutoff,),
            )
            cur2 = conn.execute(
                "DELETE FROM order_drafts WHERE updated_at < ?",
                (cutoff,),
            )
            return cur1.rowcount + cur2.rowcount

    def get_call_log(self, call_id: str) -> dict | None:
        with self._lock, self._connect() as conn:
            row = conn.execute("SELECT * FROM call_logs WHERE call_id = ?", (call_id,)).fetchone()
            return dict(row) if row else None

    def get_daily_metrics(self, date_prefix: str | None = None, tenant_id: str | None = None) -> dict:
        target = date_prefix or datetime.now(timezone.utc).strftime("%Y-%m-%d")
        with self._lock, self._connect() as conn:
            if tenant_id:
                rows = conn.execute(
                    "SELECT * FROM call_logs WHERE started_at LIKE ? AND tenant_id = ?",
                    (f"{target}%", tenant_id),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM call_logs WHERE started_at LIKE ?", (f"{target}%",)
                ).fetchall()

        total = len(rows)
        completed = sum(1 for r in rows if r["outcome"] == "order_saved")
        escalated = sum(1 for r in rows if r["outcome"] == "escalated")
        latencies = [r["avg_latency_ms"] for r in rows if r["avg_latency_ms"] is not None]
        p95s = [r["p95_latency_ms"] for r in rows if r["p95_latency_ms"] is not None]
        total_cost = sum(float(r["estimated_cost_usd"] or 0.0) for r in rows)

        return {
            "date": target,
            "tenant_id": tenant_id or "all",
            "total_calls": total,
            "completed_orders": completed,
            "escalated_calls": escalated,
            "completion_rate": round(completed / total, 4) if total else 0.0,
            "avg_latency_ms": round(sum(latencies) / len(latencies), 1) if latencies else 0.0,
            "p95_latency_ms": round(max(p95s), 1) if p95s else 0.0,
            "total_estimated_cost_usd": round(total_cost, 4),
        }

    def list_recent_orders(self, limit: int = 20, tenant_id: str | None = None) -> list[SubmittedOrder]:
        with self._lock, self._connect() as conn:
            if tenant_id:
                rows = conn.execute(
                    "SELECT * FROM submitted_orders WHERE tenant_id = ? ORDER BY created_at DESC LIMIT ?",
                    (tenant_id, limit),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM submitted_orders ORDER BY created_at DESC LIMIT ?",
                    (limit,),
                ).fetchall()
        return [self._row_to_order(r) for r in rows]

    @staticmethod
    def _row_to_order(row: sqlite3.Row) -> SubmittedOrder:
        return SubmittedOrder(
            order_id=row["order_id"],
            order_draft_id=row["order_draft_id"],
            idempotency_key=row["idempotency_key"],
            call_id=row["call_id"],
            tenant_id=row["tenant_id"],
            caller_name=row["caller_name"],
            phone=row["phone"],
            fulfillment_type=row["fulfillment_type"],
            scheduled_time=row["scheduled_time"],
            address=row["address"],
            items=[OrderLineItem(**x) for x in json.loads(row["items_json"])],
            subtotal_inr=row["subtotal_inr"],
            delivery_fee_inr=row["delivery_fee_inr"],
            total_inr=row["total_inr"],
            sheet_synced=bool(row["sheet_synced"]),
            owner_notified=bool(row["owner_notified"]),
            created_at=datetime.fromisoformat(row["created_at"]),
        )
