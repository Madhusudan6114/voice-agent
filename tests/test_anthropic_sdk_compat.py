from __future__ import annotations

import csv
import json
import logging
from pathlib import Path

import httpx2
from fastapi.testclient import TestClient

from agent.llm_agent import AnthropicBackend
from agent.server import create_app
from config.settings import Settings


def _anthropic_message_response(
    *,
    msg_id: str,
    stop_reason: str,
    content: list[dict],
    model: str = "claude-sonnet-4-20250514",
) -> httpx2.Response:
    body = {
        "id": msg_id,
        "type": "message",
        "role": "assistant",
        "model": model,
        "stop_reason": stop_reason,
        "stop_sequence": None,
        "content": content,
        "usage": {"input_tokens": 120, "output_tokens": 45},
    }
    return httpx2.Response(200, json=body)


def test_anthropic_backend_sdk_compat_and_error_logging(caplog):
    seen_payloads: list[dict] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_payloads.append(payload)
        if len(seen_payloads) == 1:
            return _anthropic_message_response(
                msg_id="msg_1",
                stop_reason="end_turn",
                content=[{"type": "text", "text": "Ji bilkul, 1 kg Mathura Peda add kar doon?"}],
            )
        return httpx2.Response(
            401,
            json={"type": "error", "error": {"type": "authentication_error", "message": "invalid x-api-key"}},
        )

    client = httpx2.Client(transport=httpx2.MockTransport(handler))
    backend = AnthropicBackend(
        api_key="sk-ant-test-key",
        model="claude-sonnet-4-20250514",
        timeout=5.0,
        http_client=client,
    )

    res = backend.complete(
        system_prompt="You are helpful.",
        messages=[{"role": "user", "content": "ek kilo peda chahiye"}],
        tools=[],
        temperature=0.2,
    )
    assert res["stop_reason"] == "end_turn"
    assert "Mathura Peda" in res["content"][0]["text"]
    assert "temperature" not in seen_payloads[0]

    # Verify API errors log actual status & message instead of failing silently
    caplog.set_level(logging.ERROR)
    try:
        backend.complete(
            system_prompt="You are helpful.",
            messages=[{"role": "user", "content": "hello"}],
            tools=[],
            temperature=0.2,
        )
        assert False, "Expected APIStatusError"
    except Exception as exc:
        assert "401" in str(exc) or "authentication_error" in str(exc)
    assert any("Anthropic APIStatusError" in rec.message and "401" in rec.message for rec in caplog.records)


def test_ws_voice_peda_order_flow_with_real_anthropic_backend(tmp_path: Path):
    seen_requests: list[dict] = []

    def claude_transport(request: httpx2.Request) -> httpx2.Response:
        payload = json.loads(request.content.decode("utf-8"))
        seen_requests.append(payload)
        assert "temperature" not in payload

        last_msg = payload["messages"][-1]
        content = last_msg["content"]

        # Turn 1 tool chain: lookup_menu -> add_or_update_item -> compute_total -> ask missing details/confirm
        if isinstance(content, str) and "ek kilo peda chahiye" in content:
            return _anthropic_message_response(
                msg_id="msg_t1_1",
                stop_reason="tool_use",
                content=[
                    {"type": "tool_use", "id": "tu_lu", "name": "lookup_menu", "input": {"query": "peda"}}
                ],
            )
        if isinstance(content, list) and content[0].get("tool_use_id") == "tu_lu":
            sys_txt = payload["system"]
            draft_id = next(
                line.split(": ", 1)[1].strip()
                for line in sys_txt.splitlines()
                if line.startswith("- order_draft_id:")
            )
            return _anthropic_message_response(
                msg_id="msg_t1_2",
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "tu_add",
                        "name": "add_or_update_item",
                        "input": {
                            "order_draft_id": draft_id,
                            "item_id": "mathura_peda",
                            "quantity": 1,
                            "unit": "kg",
                        },
                    }
                ],
            )
        if isinstance(content, list) and content[0].get("tool_use_id") == "tu_add":
            draft_id = next(
                line.split(": ", 1)[1].strip()
                for line in payload["system"].splitlines()
                if line.startswith("- order_draft_id:")
            )
            return _anthropic_message_response(
                msg_id="msg_t1_3",
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "tu_tot",
                        "name": "compute_total",
                        "input": {"order_draft_id": draft_id, "is_delivery": False},
                    }
                ],
            )
        if isinstance(content, list) and content[0].get("tool_use_id") == "tu_tot":
            return _anthropic_message_response(
                msg_id="msg_t1_4",
                stop_reason="end_turn",
                content=[
                    {
                        "type": "text",
                        "text": "Ji, 1 kg Mathura Peda 560 rupees ka add kar diya hai. Pickup time, aapka naam aur phone number confirm kar dein?",
                    }
                ],
            )

        # Turn 2: "Haan confirm kar do" -> submit_order -> notify_owner -> confirmed reply
        if isinstance(content, str) and "Haan confirm kar do" in content:
            draft_id = next(
                line.split(": ", 1)[1].strip()
                for line in payload["system"].splitlines()
                if line.startswith("- order_draft_id:")
            )
            return _anthropic_message_response(
                msg_id="msg_t2_1",
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "tu_sub",
                        "name": "submit_order",
                        "input": {
                            "order_draft_id": draft_id,
                            "caller_name": "Web Caller",
                            "phone": "9876543210",
                            "time": "shaam 6 baje",
                        },
                    }
                ],
            )
        if isinstance(content, list) and content[0].get("tool_use_id") == "tu_sub":
            sub_res = json.loads(content[0]["content"])
            order_id = sub_res["data"]["order_id"]
            return _anthropic_message_response(
                msg_id="msg_t2_2",
                stop_reason="tool_use",
                content=[
                    {
                        "type": "tool_use",
                        "id": "tu_not",
                        "name": "notify_owner",
                        "input": {"order_id": order_id},
                    }
                ],
            )
        return _anthropic_message_response(
            msg_id="msg_t2_3",
            stop_reason="end_turn",
            content=[
                {
                    "type": "text",
                    "text": "Shukriya! Aapka 1 kg Mathura Peda ka order ORD-1001 confirm ho gaya hai aur Ramesh ji ko bhej diya hai.",
                }
            ],
        )

    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'live_compat.db'}",
        voice_pipeline_mode="mock",
        runtime_dir=tmp_path,
    )
    http_client = httpx2.Client(transport=httpx2.MockTransport(claude_transport))
    app = create_app(
        settings=settings,
        backend_factory=lambda _tb, _did: AnthropicBackend(
            api_key="sk-ant-test-key",
            model="claude-sonnet-4-20250514",
            timeout=5.0,
            http_client=http_client,
        ),
    )
    client = TestClient(app)

    with client.websocket_connect("/ws/voice") as ws:
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "session_ready"
        call_id = ready["call_id"]

        # Customer: ek kilo peda chahiye
        ws.send_text(json.dumps({"type": "text", "text": "ek kilo peda chahiye"}))
        reply1 = None
        for _ in range(20):
            msg = json.loads(ws.receive_text())
            if msg["type"] == "reply":
                reply1 = msg
                break
        assert reply1 is not None
        assert "560" in reply1["reply_text"]
        assert "confirm" in reply1["reply_text"].lower()

        # Customer: Haan confirm kar do
        ws.send_text(json.dumps({"type": "text", "text": "Haan confirm kar do"}))
        reply2 = None
        for _ in range(20):
            msg = json.loads(ws.receive_text())
            if msg["type"] == "reply":
                reply2 = msg
                break
        assert reply2 is not None
        assert reply2["order_id"] == "ORD-1001"
        assert "ORD-1001" in reply2["reply_text"]

    # Verify saved in CSV, owner_notifications.jsonl, calls.jsonl, and SQLite
    csv_path = tmp_path / "orders_sheet.csv"
    assert csv_path.exists()
    with csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 2
    assert rows[1][0] == "ORD-1001"
    assert "Mathura Peda" in rows[1][8]
    assert rows[1][11] == "560.00"

    notif_path = tmp_path / "owner_notifications.jsonl"
    assert notif_path.exists()
    notif_entry = json.loads(notif_path.read_text(encoding="utf-8").strip())
    assert notif_entry["order_id"] == "ORD-1001"
    assert "Mathura Peda" in notif_entry["message"]

    calls_path = tmp_path / "calls.jsonl"
    assert calls_path.exists()
    call_entry = json.loads(calls_path.read_text(encoding="utf-8").strip())
    assert call_entry["call_id"] == call_id
    assert call_entry["outcome"] == "order_saved"
    assert call_entry["order_id"] == "ORD-1001"
