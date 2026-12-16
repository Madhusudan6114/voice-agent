from __future__ import annotations

import asyncio
import base64
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urlparse
from xml.sax.saxutils import escape

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import HTMLResponse, Response

from agent.llm_agent import LLMBackend, VoiceOrderAgent
from agent.notifier import OwnerNotifier
from agent.observability import CallObservability
from agent.security import ConcurrencyGate, SlidingWindowRateLimiter, verify_twilio_signature
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.stt_tts import build_stt_tts
from agent.tools import OrderToolbox
from agent.voice_pipeline import VoiceSession, pcm16_rms, pcm16_to_ulaw, ulaw_to_pcm16
from config.settings import BASE_DIR, Settings, load_tenant_config

logger = logging.getLogger(__name__)
if not logging.getLogger().handlers:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s [%(name)s] %(message)s",
    )


def create_app(
    settings: Settings | None = None,
    backend_factory: Callable[[OrderToolbox, str], LLMBackend] | None = None,
) -> FastAPI:
    cfg = settings or Settings()
    cfg.ensure_runtime_dir()

    store = OrderStore(cfg.sqlite_path())
    sheets = SheetsWriter(cfg)
    notifier = OwnerNotifier(cfg)
    observability = CallObservability(cfg, store)
    rate_limiter = SlidingWindowRateLimiter(max_requests=cfg.rate_limit_max_calls_per_minute, window_seconds=60)
    concurrency_gate = ConcurrencyGate(max_global=cfg.max_concurrent_calls)

    app = FastAPI(title="Gupta Mishthan Bhandar Voice Agent", version="1.0.0")
    app.state.settings = cfg
    app.state.store = store
    app.state.sheets = sheets
    app.state.notifier = notifier
    app.state.observability = observability
    app.state.rate_limiter = rate_limiter
    app.state.concurrency_gate = concurrency_gate

    def _build_session(
        *,
        call_id: str,
        tenant_id: str,
        caller_phone: str | None,
        send_audio_cb,
        clear_audio_cb=None,
    ) -> VoiceSession:
        tenant = load_tenant_config(tenant_id)
        toolbox = OrderToolbox(
            settings=cfg,
            store=store,
            sheets=sheets,
            notifier=notifier,
            tenant=tenant,
            call_id=call_id,
            caller_phone=caller_phone,
        )
        draft_id = f"draft-{call_id}"
        backend = backend_factory(toolbox, draft_id) if backend_factory else None
        agent = VoiceOrderAgent(
            settings=cfg,
            toolbox=toolbox,
            tenant=tenant,
            backend=backend,
            order_draft_id=draft_id,
        )
        stt, tts = build_stt_tts(cfg)
        return VoiceSession(
            call_id=call_id,
            agent=agent,
            stt=stt,
            tts=tts,
            send_audio_cb=send_audio_cb,
            clear_audio_cb=clear_audio_cb,
        )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "mode": cfg.voice_pipeline_mode,
            "active_calls": concurrency_gate.active_count,
        }

    @app.get("/", response_class=HTMLResponse)
    async def index() -> HTMLResponse:
        html_path = BASE_DIR / "web" / "index.html"
        if not html_path.exists():
            raise HTTPException(status_code=404, detail="Web UI not found")
        return HTMLResponse(html_path.read_text(encoding="utf-8"))

    @app.post("/twilio/voice")
    async def twilio_voice_webhook(request: Request) -> Response:
        form = dict(await request.form())
        params = {k: str(v) for k, v in form.items()}
        caller = params.get("From", "unknown")
        tenant_id = request.query_params.get("tenant_id", cfg.default_tenant_id)

        if cfg.verify_twilio_signature and cfg.twilio_auth_token:
            sig = request.headers.get("X-Twilio-Signature")
            expected_url = f"{cfg.public_base_url.rstrip('/')}{request.url.path}"
            if request.url.query:
                expected_url += f"?{request.url.query}"
            if not verify_twilio_signature(
                auth_token=cfg.twilio_auth_token,
                url=expected_url,
                params=params,
                signature=sig,
            ) and not verify_twilio_signature(
                auth_token=cfg.twilio_auth_token,
                url=str(request.url),
                params=params,
                signature=sig,
            ):
                raise HTTPException(status_code=403, detail="Invalid Twilio signature")

        if not rate_limiter.allow(caller):
            twiml = (
                '<?xml version="1.0" encoding="UTF-8"?>'
                "<Response><Say>Abhi bahut calls aa rahi hain, kripya ek minute baad call kijiye.</Say><Hangup/></Response>"
            )
            return Response(content=twiml, media_type="application/xml", status_code=429)

        tenant = load_tenant_config(tenant_id)
        parsed = urlparse(cfg.public_base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        host = parsed.netloc or request.headers.get("host", "localhost:8000")
        stream_url = f"{ws_scheme}://{host}/twilio/stream?tenant_id={escape(tenant_id)}"

        disclosure = escape(tenant.greeting_disclosure)
        twiml = (
            '<?xml version="1.0" encoding="UTF-8"?>'
            "<Response>"
            f'<Say language="hi-IN">{disclosure}</Say>'
            "<Connect>"
            f'<Stream url="{stream_url}">'
            f'<Parameter name="callerPhone" value="{escape(caller)}" />'
            "</Stream>"
            "</Connect>"
            "</Response>"
        )
        return Response(content=twiml, media_type="application/xml")

    @app.websocket("/twilio/stream")
    async def twilio_media_stream(websocket: WebSocket) -> None:
        await websocket.accept()
        tenant_id = websocket.query_params.get("tenant_id", cfg.default_tenant_id)
        tenant = load_tenant_config(tenant_id)
        if not await concurrency_gate.acquire(tenant_id, max_tenant=tenant.max_concurrent_calls):
            await websocket.close(code=1013, reason="Server busy")
            return

        call_id = f"tw-{uuid.uuid4().hex[:10]}"
        stream_sid: str | None = None
        caller_phone: str | None = None
        started_at = datetime.now(timezone.utc).isoformat()
        pcm_buffer = bytearray()
        silence_frames = 0

        async def send_mulaw(audio_bytes: bytes) -> None:
            if not stream_sid:
                return
            # Send raw/PCM->mulaw chunk in Twilio Media Stream format
            payload_bytes = pcm16_to_ulaw(audio_bytes[44:]) if audio_bytes[:4] == b"RIFF" else pcm16_to_ulaw(audio_bytes)
            msg = {
                "event": "media",
                "streamSid": stream_sid,
                "media": {"payload": base64.b64encode(payload_bytes).decode("ascii")},
            }
            await websocket.send_text(json.dumps(msg))

        async def clear_twilio() -> None:
            if stream_sid:
                await websocket.send_text(json.dumps({"event": "clear", "streamSid": stream_sid}))

        session = _build_session(
            call_id=call_id,
            tenant_id=tenant_id,
            caller_phone=caller_phone,
            send_audio_cb=send_mulaw,
            clear_audio_cb=clear_twilio,
        )

        try:
            while True:
                raw = await websocket.receive_text()
                event = json.loads(raw)
                ev_type = event.get("event")

                if ev_type == "start":
                    start = event.get("start", {})
                    stream_sid = start.get("streamSid")
                    custom = start.get("customParameters") or {}
                    caller_phone = custom.get("callerPhone")
                    session.agent.toolbox.caller_phone = caller_phone
                    greeting_res = await session._emit_reply(
                        "Namaste! Aaj aapko kya mithai ya snacks order karne hain?",
                        stt_ms=0.0,
                        llm_ms=0.0,
                        stt_prov="greeting",
                        t0=0.0,
                    )
                    _ = greeting_res

                elif ev_type == "media":
                    b64 = event.get("media", {}).get("payload", "")
                    if not b64:
                        continue
                    pcm = ulaw_to_pcm16(base64.b64decode(b64))
                    if session.should_barge_in(pcm):
                        await session.handle_barge_in()
                    rms = pcm16_rms(pcm)
                    if rms >= 350.0:
                        pcm_buffer.extend(pcm)
                        silence_frames = 0
                    elif pcm_buffer:
                        silence_frames += 1
                        pcm_buffer.extend(pcm)
                        if silence_frames >= 25:  # ~500ms trailing silence
                            utterance = bytes(pcm_buffer)
                            pcm_buffer.clear()
                            silence_frames = 0
                            await session.process_audio_turn(utterance, sample_rate=8000)

                elif ev_type == "stop":
                    if pcm_buffer:
                        await session.process_audio_turn(bytes(pcm_buffer), sample_rate=8000)
                        pcm_buffer.clear()
                    break

        except WebSocketDisconnect:
            logger.info("Twilio stream disconnected: %s", call_id)
        finally:
            await concurrency_gate.release(tenant_id)
            observability.record_call(
                session=session,
                tenant_id=tenant_id,
                channel="twilio",
                caller_phone=caller_phone,
                started_at=started_at,
            )

    @app.websocket("/ws/voice")
    async def browser_voice_ws(websocket: WebSocket) -> None:
        client_ip = websocket.client.host if websocket.client else "unknown"
        if not rate_limiter.allow(f"web:{client_ip}"):
            await websocket.close(code=1008, reason="Rate limit exceeded")
            return

        tenant_id = websocket.query_params.get("tenant_id", cfg.default_tenant_id)
        tenant = load_tenant_config(tenant_id)
        if not await concurrency_gate.acquire(tenant_id, max_tenant=tenant.max_concurrent_calls):
            await websocket.close(code=1013, reason="Server busy")
            return

        await websocket.accept()
        call_id = f"web-{uuid.uuid4().hex[:10]}"
        started_at = datetime.now(timezone.utc).isoformat()

        async def send_browser_audio(chunk: bytes) -> None:
            await websocket.send_text(
                json.dumps({"type": "audio_chunk", "audio_b64": base64.b64encode(chunk).decode("ascii")})
            )

        async def clear_browser_audio() -> None:
            await websocket.send_text(json.dumps({"type": "clear_audio"}))

        session = _build_session(
            call_id=call_id,
            tenant_id=tenant_id,
            caller_phone=None,
            send_audio_cb=send_browser_audio,
            clear_audio_cb=clear_browser_audio,
        )

        # Send consent disclosure + greeting immediately
        await websocket.send_text(
            json.dumps(
                {
                    "type": "session_ready",
                    "call_id": call_id,
                    "shop_name": tenant.shop_name,
                    "disclosure": tenant.greeting_disclosure,
                    "has_cloud_stt": bool(cfg.sarvam_api_key or cfg.deepgram_api_key),
                    "has_cloud_tts": bool(cfg.sarvam_api_key or cfg.elevenlabs_api_key),
                }
            )
        )

        try:
            while True:
                msg = await websocket.receive()
                if msg.get("type") == "websocket.disconnect":
                    break

                if msg.get("bytes"):
                    res = await session.process_audio_turn(msg["bytes"], sample_rate=16000)
                    await websocket.send_text(
                        json.dumps(
                            {
                                "type": "reply",
                                "call_id": call_id,
                                "reply_text": res["reply_text"],
                                "order_id": res["order_id"],
                                "escalated": res["escalated"],
                                "metrics": res["metrics"],
                            }
                        )
                    )
                elif msg.get("text"):
                    payload = json.loads(msg["text"])
                    ptype = payload.get("type")
                    if ptype == "barge_in":
                        interrupted = await session.handle_barge_in()
                        await websocket.send_text(json.dumps({"type": "barge_in_ack", "interrupted": interrupted}))
                    elif ptype == "text":
                        res = await session.process_text_turn(str(payload.get("text", "")))
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "type": "reply",
                                    "call_id": call_id,
                                    "reply_text": res["reply_text"],
                                    "order_id": res["order_id"],
                                    "escalated": res["escalated"],
                                    "metrics": res["metrics"],
                                }
                            )
                        )
                    elif ptype == "audio":
                        raw_audio = base64.b64decode(payload.get("audio_b64", ""))
                        sr = int(payload.get("sample_rate", 16000))
                        res = await session.process_audio_turn(raw_audio, sample_rate=sr)
                        await websocket.send_text(
                            json.dumps(
                                {
                                    "type": "reply",
                                    "call_id": call_id,
                                    "reply_text": res["reply_text"],
                                    "order_id": res["order_id"],
                                    "escalated": res["escalated"],
                                    "metrics": res["metrics"],
                                }
                            )
                        )
        except WebSocketDisconnect:
            logger.info("Browser WS disconnected: %s", call_id)
        finally:
            await concurrency_gate.release(tenant_id)
            observability.record_call(
                session=session,
                tenant_id=tenant_id,
                channel="web",
                caller_phone=None,
                started_at=started_at,
            )

    @app.get("/metrics/daily")
    async def daily_metrics(date: str | None = None, tenant_id: str | None = None) -> dict[str, Any]:
        return store.get_daily_metrics(date_prefix=date, tenant_id=tenant_id)

    @app.get("/dashboard", response_class=HTMLResponse)
    async def owner_dashboard(tenant_id: str | None = None) -> HTMLResponse:
        m = store.get_daily_metrics(tenant_id=tenant_id)
        orders = store.list_recent_orders(limit=15, tenant_id=tenant_id)
        rows_html = "".join(
            f"<tr><td>{escape(o.order_id)}</td><td>{escape(o.tenant_id)}</td>"
            f"<td>{escape(o.caller_name)}</td><td>{escape(o.fulfillment_type)} @ {escape(o.scheduled_time)}</td>"
            f"<td>Rs {o.total_inr:.2f}</td></tr>"
            for o in orders
        ) or "<tr><td colspan='5'>No orders yet today.</td></tr>"
        html = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"><title>Owner Daily Summary</title>
<style>body{{font-family:system-ui,sans-serif;background:#0f172a;color:#f8fafc;padding:24px;}}
.kpis{{display:flex;gap:14px;flex-wrap:wrap;margin-bottom:20px;}}
.kpi{{background:#1e293b;padding:14px 18px;border-radius:10px;min-width:140px;}}
table{{width:100%;border-collapse:collapse;background:#1e293b;border-radius:10px;overflow:hidden;}}
th,td{{padding:10px 12px;border-bottom:1px solid #334155;text-align:left;font-size:0.9rem;}}
</style></head><body>
<h2>Owner Daily Summary ({escape(str(m['date']))})</h2>
<div class="kpis">
  <div class="kpi"><div>Calls</div><strong>{m['total_calls']}</strong></div>
  <div class="kpi"><div>Orders Saved</div><strong>{m['completed_orders']}</strong></div>
  <div class="kpi"><div>Completion Rate</div><strong>{m['completion_rate']*100:.1f}%</strong></div>
  <div class="kpi"><div>Avg / P95 Latency</div><strong>{m['avg_latency_ms']} / {m['p95_latency_ms']} ms</strong></div>
  <div class="kpi"><div>Est. Cost</div><strong>${m['total_estimated_cost_usd']}</strong></div>
</div>
<table><thead><tr><th>Order ID</th><th>Tenant</th><th>Customer</th><th>Fulfillment</th><th>Total</th></tr></thead>
<tbody>{rows_html}</tbody></table></body></html>"""
        return HTMLResponse(html)

    @app.delete("/calls/{call_id}/transcript")
    async def delete_call_transcript(call_id: str) -> dict[str, Any]:
        deleted = observability.delete_transcript(call_id)
        if not deleted:
            raise HTTPException(status_code=404, detail="Call not found")
        return {"call_id": call_id, "transcript_deleted": True}

    @app.post("/admin/purge")
    async def purge_old_records(retention_days: int | None = None) -> dict[str, Any]:
        count = observability.purge_expired(retention_days=retention_days)
        return {"purged_records": count}

    return app


app = create_app()
