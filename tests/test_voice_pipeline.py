import asyncio
import base64
import json
import struct
from pathlib import Path

import pytest
from fastapi.testclient import TestClient
from twilio.request_validator import RequestValidator

from agent.llm_agent import VoiceOrderAgent
from agent.notifier import OwnerNotifier
from agent.security import ConcurrencyGate, SlidingWindowRateLimiter
from agent.server import create_app
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.stt_tts import MockSTT, MockTTS, ResilientSTT, ResilientTTS, synthesize_tone_wav
from agent.tools import OrderToolbox
from agent.voice_pipeline import VoiceSession, pcm16_rms, pcm16_to_ulaw, ulaw_to_pcm16
from config.settings import Settings


def test_ulaw_pcm16_roundtrip_and_rms():
    pcm = b"".join(struct.pack("<h", int(8000 * ((i % 20) / 20.0 - 0.5))) for i in range(160))
    ulaw = pcm16_to_ulaw(pcm)
    assert len(ulaw) == 160
    decoded = ulaw_to_pcm16(ulaw)
    assert len(decoded) == 320
    assert pcm16_rms(decoded) > 500.0
    assert pcm16_rms(b"\x00" * 320) == 0.0


@pytest.mark.asyncio
async def test_stt_tts_fallback_on_primary_failure():
    class FailingSTT:
        name = "failing_stt"

        async def transcribe(self, audio_bytes: bytes, sample_rate: int = 16000) -> str:
            raise ConnectionError("Primary STT down")

    class FailingTTS:
        name = "failing_tts"

        async def synthesize(self, text: str) -> bytes:
            raise TimeoutError("Primary TTS timeout")

    stt = ResilientSTT(FailingSTT(), MockSTT("aadha kilo jalebi"), timeout=1.0)
    text, prov = await stt.transcribe(b"1234")
    assert text == "aadha kilo jalebi"
    assert prov == "mock_stt"

    tts = ResilientTTS(FailingTTS(), MockTTS(), timeout=1.0)
    audio, tprov = await tts.synthesize("Ji bilkul")
    assert audio[:4] == b"RIFF"
    assert tprov == "mock_tts"


@pytest.mark.asyncio
async def test_voice_session_barge_in_and_silence_escalation(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'vp.db'}",
        voice_pipeline_mode="mock",
        runtime_dir=tmp_path,
    )
    store = OrderStore(tmp_path / "vp.db")
    toolbox = OrderToolbox(
        settings=settings,
        store=store,
        sheets=SheetsWriter(settings, local_csv_path=tmp_path / "orders.csv"),
        notifier=OwnerNotifier(settings, local_log_path=tmp_path / "notify.jsonl"),
        call_id="vp-1",
    )
    agent = VoiceOrderAgent(settings=settings, toolbox=toolbox)

    cleared = False
    sent_chunks: list[bytes] = []

    async def slow_send(chunk: bytes) -> None:
        sent_chunks.append(chunk)
        await asyncio.sleep(0.05)

    async def clear_cb() -> None:
        nonlocal cleared
        cleared = True

    session = VoiceSession(
        call_id="vp-1",
        agent=agent,
        stt=ResilientSTT(MockSTT("")),
        tts=ResilientTTS(MockTTS()),
        send_audio_cb=slow_send,
        clear_audio_cb=clear_cb,
    )

    # Start streaming long audio in background and trigger barge-in
    long_audio = b"\x01" * 16000
    task = asyncio.create_task(session._stream_audio(long_audio, chunk_size=1600))
    await asyncio.sleep(0.02)
    assert session.is_speaking is True
    did_interrupt = await session.handle_barge_in()
    assert did_interrupt is True
    assert cleared is True
    await task

    # Test 2 consecutive empty STT turns -> escalates to human
    r1 = await session.process_audio_turn(b"\x00\x00" * 100)
    assert "clear nahi" in r1["reply_text"]
    r2 = await session.process_audio_turn(b"\x00\x00" * 100)
    assert "call back" in r2["reply_text"]


def test_twilio_signature_verification_and_rate_limit(tmp_path: Path):
    auth_token = "test_twilio_secret_token"
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'srv.db'}",
        voice_pipeline_mode="mock",
        twilio_auth_token=auth_token,
        verify_twilio_signature=True,
        public_base_url="https://example.ngrok.io",
        rate_limit_max_calls_per_minute=2,
        runtime_dir=tmp_path,
    )
    app = create_app(settings=settings)
    client = TestClient(app)

    assert client.get("/health").json()["status"] == "ok"
    assert "Gupta Mishthan Bhandar" in client.get("/").text

    # Invalid signature -> 403
    bad = client.post("/twilio/voice", data={"From": "+919999999999"}, headers={"X-Twilio-Signature": "invalid"})
    assert bad.status_code == 403

    # Valid signature -> 200 TwiML with consent & stream
    validator = RequestValidator(auth_token)
    params = {"From": "+919999999999"}
    sig = validator.compute_signature("https://example.ngrok.io/twilio/voice", params)

    ok1 = client.post("/twilio/voice", data=params, headers={"X-Twilio-Signature": sig})
    assert ok1.status_code == 200
    assert "<Stream url=\"wss://example.ngrok.io/twilio/stream" in ok1.text
    assert "record ki ja rahi hai" in ok1.text

    ok2 = client.post("/twilio/voice", data=params, headers={"X-Twilio-Signature": sig})
    assert ok2.status_code == 200

    # 3rd call within 1 minute -> 429 rate limited
    limited = client.post("/twilio/voice", data=params, headers={"X-Twilio-Signature": sig})
    assert limited.status_code == 429


def test_browser_ws_voice_end_to_end(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'ws.db'}",
        voice_pipeline_mode="mock",
        runtime_dir=tmp_path,
    )
    app = create_app(settings=settings)
    client = TestClient(app)

    wav = synthesize_tone_wav(0.1)
    with client.websocket_connect("/ws/voice") as ws:
        ready = json.loads(ws.receive_text())
        assert ready["type"] == "session_ready"
        call_id = ready["call_id"]

        # Send binary audio (MockSTT turns this into 'ek kilo kaju katli')
        ws.send_bytes(wav)
        # Receive audio chunks + reply
        reply_msg = None
        for _ in range(20):
            msg = json.loads(ws.receive_text())
            if msg["type"] == "reply":
                reply_msg = msg
                break
        assert reply_msg is not None
        assert "960" in reply_msg["reply_text"]

        # Confirm order via text turn
        ws.send_text(json.dumps({"type": "text", "text": "Haan confirm kar do"}))
        confirm_msg = None
        for _ in range(20):
            msg = json.loads(ws.receive_text())
            if msg["type"] == "reply":
                confirm_msg = msg
                break
        assert confirm_msg is not None
        assert confirm_msg["order_id"] == "ORD-1001"

    # After disconnect, call_logs entry must exist in SQLite
    saved_log = app.state.store.get_call_log(call_id)
    assert saved_log is not None
    assert saved_log["outcome"] == "order_saved"
    assert saved_log["order_id"] == "ORD-1001"


@pytest.mark.asyncio
async def test_concurrency_gate_limits():
    gate = ConcurrencyGate(max_global=2)
    assert await gate.acquire("t1", max_tenant=1) is True
    assert await gate.acquire("t1", max_tenant=1) is False
    assert await gate.acquire("t2", max_tenant=1) is True
    assert await gate.acquire("t3", max_tenant=1) is False
    await gate.release("t1")
    assert await gate.acquire("t3", max_tenant=1) is True


def test_rate_limiter_sliding_window():
    rl = SlidingWindowRateLimiter(max_requests=2, window_seconds=60)
    assert rl.allow("u1", now=100.0) is True
    assert rl.allow("u1", now=110.0) is True
    assert rl.allow("u1", now=120.0) is False
    assert rl.allow("u1", now=161.0) is True
