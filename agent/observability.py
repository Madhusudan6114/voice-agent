from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from agent.store import OrderStore
from agent.voice_pipeline import VoiceSession
from config.settings import Settings

logger = logging.getLogger(__name__)


def estimate_call_cost_usd(
    *,
    input_tokens: int,
    output_tokens: int,
    turn_count: int,
) -> float:
    """Estimate USD cost for Claude Sonnet tokens + Sarvam STT/TTS turns."""
    in_cost = (input_tokens / 1_000_000) * 3.0
    out_cost = (output_tokens / 1_000_000) * 15.0
    speech_cost = turn_count * 0.004
    return round(in_cost + out_cost + speech_cost, 6)


def mask_phone(phone: str | None) -> str | None:
    if not phone:
        return None
    s = phone.strip()
    if len(s) <= 4:
        return "****"
    return "*" * (len(s) - 4) + s[-4:]


class CallObservability:
    """Writes structured JSONL per-call logs and manages transcript redaction & retention."""

    def __init__(self, settings: Settings, store: OrderStore, log_path: Path | None = None) -> None:
        self.settings = settings
        self.store = store
        settings.ensure_runtime_dir()
        self.log_path = log_path or (settings.runtime_dir / "calls.jsonl")

    def record_call(
        self,
        *,
        session: VoiceSession,
        tenant_id: str,
        channel: str,
        caller_phone: str | None,
        started_at: str,
    ) -> dict[str, Any]:
        totals = sorted(m.total_ms for m in session.turn_metrics)
        avg_ms = round(sum(totals) / len(totals), 1) if totals else None
        p95_ms = totals[min(len(totals) - 1, int(0.95 * len(totals)))] if totals else None
        outcome = (
            "order_saved"
            if session.agent.last_order_id
            else ("escalated" if session.agent.escalated else "incomplete")
        )
        est_cost = estimate_call_cost_usd(
            input_tokens=session.agent.total_input_tokens,
            output_tokens=session.agent.total_output_tokens,
            turn_count=len(session.turn_metrics),
        )
        masked = mask_phone(caller_phone)
        ended_at = datetime.now(timezone.utc).isoformat()
        turn_latencies = [m.__dict__ for m in session.turn_metrics]

        self.store.upsert_call_log(
            call_id=session.call_id,
            tenant_id=tenant_id,
            channel=channel,
            caller_phone_masked=masked,
            started_at=started_at,
            ended_at=ended_at,
            outcome=outcome,
            order_id=session.agent.last_order_id,
            avg_latency_ms=avg_ms,
            p95_latency_ms=p95_ms,
            estimated_cost_usd=est_cost,
            transcript=session.transcript,
            tool_calls=session.tool_calls,
            turn_latencies=turn_latencies,
        )

        record = {
            "call_id": session.call_id,
            "tenant_id": tenant_id,
            "channel": channel,
            "caller_phone_masked": masked,
            "started_at": started_at,
            "ended_at": ended_at,
            "outcome": outcome,
            "order_id": session.agent.last_order_id,
            "avg_latency_ms": avg_ms,
            "p95_latency_ms": p95_ms,
            "estimated_cost_usd": est_cost,
            "turn_latencies": turn_latencies,
            "tool_calls": session.tool_calls,
            "transcript": session.transcript,
        }
        with self.log_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        return record

    def delete_transcript(self, call_id: str) -> bool:
        deleted_db = self.store.delete_transcript(call_id)
        if self.log_path.exists():
            lines = self.log_path.read_text(encoding="utf-8").splitlines()
            new_lines: list[str] = []
            found_in_file = False
            for line in lines:
                if not line.strip():
                    continue
                obj = json.loads(line)
                if obj.get("call_id") == call_id:
                    obj["transcript"] = []
                    obj["caller_phone_masked"] = None
                    obj["transcript_deleted"] = True
                    found_in_file = True
                new_lines.append(json.dumps(obj, ensure_ascii=False))
            if found_in_file:
                self.log_path.write_text("\n".join(new_lines) + ("\n" if new_lines else ""), encoding="utf-8")
        return deleted_db

    def purge_expired(self, retention_days: int | None = None) -> int:
        days = retention_days if retention_days is not None else self.settings.data_retention_days
        return self.store.purge_expired_data(days)
