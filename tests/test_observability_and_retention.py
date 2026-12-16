import json
from datetime import datetime, timedelta, timezone
from pathlib import Path

from fastapi.testclient import TestClient

from agent.server import create_app
from config.settings import Settings, list_tenants


def test_observability_cost_dashboard_and_transcript_deletion(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'obs.db'}",
        voice_pipeline_mode="mock",
        runtime_dir=tmp_path,
    )
    app = create_app(settings=settings)
    client = TestClient(app)

    # Complete one browser call for default tenant
    with client.websocket_connect("/ws/voice") as ws:
        ready = json.loads(ws.receive_text())
        call_id = ready["call_id"]
        ws.send_text(json.dumps({"type": "text", "text": "ek kilo kaju katli"}))
        for _ in range(20):
            if json.loads(ws.receive_text())["type"] == "reply":
                break
        ws.send_text(json.dumps({"type": "text", "text": "Haan confirm kar do"}))
        for _ in range(20):
            if json.loads(ws.receive_text())["type"] == "reply":
                break

    # Structured JSONL log exists with cost & turn latencies
    jsonl_path = tmp_path / "calls.jsonl"
    assert jsonl_path.exists()
    entries = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(entries) == 1
    assert entries[0]["call_id"] == call_id
    assert entries[0]["estimated_cost_usd"] > 0
    assert len(entries[0]["turn_latencies"]) == 2
    assert len(entries[0]["transcript"]) == 4

    # Daily metrics & HTML dashboard
    metrics = client.get("/metrics/daily").json()
    assert metrics["total_calls"] == 1
    assert metrics["completed_orders"] == 1
    assert metrics["completion_rate"] == 1.0
    assert metrics["total_estimated_cost_usd"] > 0

    dash = client.get("/dashboard")
    assert dash.status_code == 200
    assert "ORD-1001" in dash.text

    # Transcript deletion redacts both SQLite and JSONL
    del_resp = client.delete(f"/calls/{call_id}/transcript")
    assert del_resp.status_code == 200
    assert del_resp.json()["transcript_deleted"] is True

    db_row = app.state.store.get_call_log(call_id)
    assert db_row["transcript_deleted"] == 1
    assert json.loads(db_row["transcript_json"]) == []

    redacted_entries = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert redacted_entries[0]["transcript"] == []
    assert redacted_entries[0]["transcript_deleted"] is True


def test_retention_purge_and_multi_tenancy(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ret.db'}",
        voice_pipeline_mode="mock",
        runtime_dir=tmp_path,
    )
    app = create_app(settings=settings)
    client = TestClient(app)

    assert "gupta_sweets" in list_tenants()
    assert "sharma_kirana" in list_tenants()

    # Insert an old call log (45 days old)
    old_ts = (datetime.now(timezone.utc) - timedelta(days=45)).isoformat()
    app.state.store.upsert_call_log(
        call_id="old-call-1",
        tenant_id="sharma_kirana",
        channel="twilio",
        caller_phone_masked="******1234",
        started_at=old_ts,
        outcome="incomplete",
        transcript=[{"role": "caller", "text": "hello"}],
    )

    purge_res = client.post("/admin/purge?retention_days=30").json()
    assert purge_res["purged_records"] >= 1
    old_row = app.state.store.get_call_log("old-call-1")
    assert old_row["transcript_deleted"] == 1
    assert old_row["caller_phone_masked"] is None

    # Multi-tenant WS session uses sharma_kirana menu
    with client.websocket_connect("/ws/voice?tenant_id=sharma_kirana") as ws:
        ready = json.loads(ws.receive_text())
        assert "Sharma Kirana" in ready["shop_name"]
        ws.send_text(json.dumps({"type": "text", "text": "ek kilo toor dal"}))
        reply = None
        for _ in range(20):
            m = json.loads(ws.receive_text())
            if m["type"] == "reply":
                reply = m
                break
        assert reply is not None
        assert "160" in reply["reply_text"]
