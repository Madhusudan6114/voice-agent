from __future__ import annotations

import json
import logging
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest

from agent.llm_agent import (
    AnthropicBackend,
    GeminiBackend,
    GroqBackend,
    OllamaBackend,
    VoiceOrderAgent,
    select_llm_backend,
)
from agent.notifier import OwnerNotifier
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.stt_tts import MockSTT, MockTTS, ResilientSTT, ResilientTTS
from agent.tools import TOOL_SCHEMAS, OrderToolbox
from agent.voice_pipeline import VoiceSession
from config.settings import Settings


def _make_toolbox(tmp_path: Path, settings: Settings) -> OrderToolbox:
    store = OrderStore(tmp_path / "free.db")
    return OrderToolbox(
        settings=settings,
        store=store,
        sheets=SheetsWriter(settings, local_csv_path=tmp_path / "orders.csv"),
        notifier=OwnerNotifier(settings, local_log_path=tmp_path / "notify.jsonl"),
        call_id="free-call-1",
    )


def test_select_llm_backend_auto_and_explicit(tmp_path: Path):
    s_gem = Settings(
        llm_provider="auto",
        anthropic_api_key="sk-ant-...",
        gemini_api_key="AIzaDummyKeyForSelection",
        voice_pipeline_mode="live",
        database_url=f"sqlite:///{tmp_path / 'free.db'}",
        runtime_dir=tmp_path,
    )
    tb = _make_toolbox(tmp_path, s_gem)
    assert isinstance(select_llm_backend(s_gem, tb, "d1"), GeminiBackend)

    s_groq = Settings(
        llm_provider="auto",
        anthropic_api_key="sk-ant-...",
        gemini_api_key="",
        groq_api_key="gsk_DummyKeyForSelection",
        voice_pipeline_mode="live",
        database_url=f"sqlite:///{tmp_path / 'free.db'}",
        runtime_dir=tmp_path,
    )
    assert isinstance(select_llm_backend(s_groq, tb, "d1"), GroqBackend)

    s_ollama = Settings(
        llm_provider="ollama",
        voice_pipeline_mode="live",
        database_url=f"sqlite:///{tmp_path / 'free.db'}",
        runtime_dir=tmp_path,
    )
    assert isinstance(select_llm_backend(s_ollama, tb, "d1"), OllamaBackend)

    s_ant = Settings(
        llm_provider="auto",
        anthropic_api_key="sk-ant-real-looking-key-12345",
        gemini_api_key="AIzaDummyKeyForSelection",
        voice_pipeline_mode="live",
        database_url=f"sqlite:///{tmp_path / 'free.db'}",
        runtime_dir=tmp_path,
    )
    assert isinstance(select_llm_backend(s_ant, tb, "d1"), AnthropicBackend)


def test_gemini_backend_tool_use_and_reply(tmp_path: Path):
    calls: list[dict] = []

    class FakeModels:
        def generate_content(self, *, model, contents, config):
            calls.append({"model": model, "contents": contents, "config": config})
            if len(calls) == 1:
                return SimpleNamespace(
                    candidates=[
                        SimpleNamespace(
                            content=SimpleNamespace(
                                parts=[
                                    SimpleNamespace(
                                        text=None,
                                        function_call=SimpleNamespace(
                                            id="fc_1",
                                            name="lookup_menu",
                                            args={"query": "peda"},
                                        ),
                                    )
                                ]
                            )
                        )
                    ],
                    usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=20),
                )
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text="Ji, Mathura Peda 560 rupees per kg hai. Kitna pack kar doon?",
                                    function_call=None,
                                )
                            ]
                        )
                    )
                ],
                usage_metadata=SimpleNamespace(prompt_token_count=110, candidates_token_count=25),
            )

    fake_client = SimpleNamespace(models=FakeModels())
    backend = GeminiBackend(api_key="AIzaTest", model="gemini-2.5-flash", client=fake_client)
    settings = Settings(database_url=f"sqlite:///{tmp_path / 'g.db'}", runtime_dir=tmp_path)
    tb = _make_toolbox(tmp_path, settings)
    agent = VoiceOrderAgent(settings=settings, toolbox=tb, backend=backend, order_draft_id="d-gem")

    turn = agent.handle_caller_text("ek kilo peda chahiye")
    assert "560" in turn.reply_text
    assert turn.tool_calls[0]["name"] == "lookup_menu"
    assert turn.tool_calls[0]["status"] == "success"
    assert len(calls) == 2


def test_groq_and_ollama_backends_via_mock_transport():
    seen_groq: list[dict] = []

    def groq_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        seen_groq.append(body)
        if len(seen_groq) == 1:
            return httpx.Response(
                200,
                json={
                    "id": "chatcmpl-1",
                    "object": "chat.completion",
                    "created": 1700000000,
                    "model": "llama-3.3-70b-versatile",
                    "choices": [
                        {
                            "index": 0,
                            "finish_reason": "tool_calls",
                            "message": {
                                "role": "assistant",
                                "content": None,
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": "lookup_menu",
                                            "arguments": json.dumps({"query": "peda"}),
                                        },
                                    }
                                ],
                            },
                        }
                    ],
                    "usage": {"prompt_tokens": 80, "completion_tokens": 18, "total_tokens": 98},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-2",
                "object": "chat.completion",
                "created": 1700000001,
                "model": "llama-3.3-70b-versatile",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "stop",
                        "message": {"role": "assistant", "content": "Ji, 1 kg Mathura Peda add kar doon?"},
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 15, "total_tokens": 115},
            },
        )

    groq_backend = GroqBackend(
        api_key="gsk_test",
        model="llama-3.3-70b-versatile",
        http_client=httpx.Client(transport=httpx.MockTransport(groq_handler)),
    )
    r1 = groq_backend.complete(
        system_prompt="System",
        messages=[{"role": "user", "content": "ek kilo peda chahiye"}],
        tools=TOOL_SCHEMAS,
        temperature=0.2,
    )
    assert r1["stop_reason"] == "tool_use"
    assert r1["content"][0]["name"] == "lookup_menu"

    r2 = groq_backend.complete(
        system_prompt="System",
        messages=[
            {"role": "user", "content": "ek kilo peda chahiye"},
            {"role": "assistant", "content": r1["content"]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "call_1", "content": '{"status":"success"}'}]},
        ],
        tools=TOOL_SCHEMAS,
        temperature=0.2,
    )
    assert r2["stop_reason"] == "end_turn"
    assert "Mathura Peda" in r2["content"][0]["text"]

    # Ollama local HTTP check (fresh handler so call #1 returns tool_calls)
    seen_ollama: list[dict] = []

    def ollama_handler(request: httpx.Request) -> httpx.Response:
        seen_ollama.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "id": "chatcmpl-ol-1",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls",
                        "message": {
                            "role": "assistant",
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "call_ol_1",
                                    "type": "function",
                                    "function": {
                                        "name": "lookup_menu",
                                        "arguments": json.dumps({"query": "peda"}),
                                    },
                                }
                            ],
                        },
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 12},
            },
        )

    ollama_backend = OllamaBackend(
        base_url="http://localhost:11434/v1",
        model="qwen2.5:7b",
        http_client=httpx.Client(transport=httpx.MockTransport(ollama_handler)),
    )
    r_ol = ollama_backend.complete(
        system_prompt="System",
        messages=[{"role": "user", "content": "ek kilo peda chahiye"}],
        tools=TOOL_SCHEMAS,
        temperature=0.2,
    )
    assert r_ol["stop_reason"] == "tool_use"
    assert r_ol["content"][0]["input"] == {"query": "peda"}


class _FakeTemporaryError(Exception):
    def __init__(self, code: int, message: str) -> None:
        super().__init__(message)
        self.code = code


def test_gemini_503_and_429_retry_and_fallback_preserves_tools(tmp_path: Path, caplog):
    attempts: list[dict] = []

    class FallbackFakeModels:
        def generate_content(self, *, model, contents, config):
            attempts.append({"model": model, "contents": contents, "config": config})
            if model == "gemini-3.5-flash-lite":
                raise _FakeTemporaryError(503, "503 UNAVAILABLE - high demand")
            if model == "gemini-3.1-flash-lite-preview":
                raise _FakeTemporaryError(429, "429 RESOURCE_EXHAUSTED")
            # Second fallback succeeds with identical tool-calling behavior
            return SimpleNamespace(
                candidates=[
                    SimpleNamespace(
                        content=SimpleNamespace(
                            parts=[
                                SimpleNamespace(
                                    text=None,
                                    thought=False,
                                    thought_signature=b"sig-123",
                                    function_call=SimpleNamespace(
                                        id="fc_fb_1",
                                        name="lookup_menu",
                                        args={"query": "peda"},
                                    ),
                                )
                            ]
                        )
                    )
                ],
                usage_metadata=SimpleNamespace(prompt_token_count=70, candidates_token_count=15),
            )

    caplog.set_level(logging.INFO)
    backend = GeminiBackend(
        api_key="AIzaSecretShouldNeverAppearInLogs",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.1-flash-lite-preview", "gemini-flash-lite-latest"],
        max_attempts_per_model=2,
        retry_base_seconds=0.0,
        client=SimpleNamespace(models=FallbackFakeModels()),
    )
    res = backend.complete(
        system_prompt="Shop system prompt",
        messages=[{"role": "user", "content": "ek kilo peda chahiye"}],
        tools=TOOL_SCHEMAS,
        temperature=0.2,
    )

    # 2 attempts on primary + 2 attempts on 1st fallback + 1 attempt on 2nd fallback
    assert [a["model"] for a in attempts] == [
        "gemini-3.5-flash-lite",
        "gemini-3.5-flash-lite",
        "gemini-3.1-flash-lite-preview",
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-lite-latest",
    ]
    # Exact same prompt, history, and tool schema forwarded to fallback
    assert attempts[0]["config"].system_instruction == attempts[-1]["config"].system_instruction
    assert len(attempts[0]["config"].tools[0].function_declarations) == len(
        attempts[-1]["config"].tools[0].function_declarations
    )
    assert res["stop_reason"] == "tool_use"
    assert res["content"][0]["name"] == "lookup_menu"
    assert "AIzaSecretShouldNeverAppearInLogs" not in caplog.text


def test_gemini_env_model_config_and_non_retryable_error(monkeypatch, tmp_path: Path):
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "AIzaTestEnvKey")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-3.1-flash-lite-preview")
    monkeypatch.setenv("GEMINI_FALLBACK_MODELS", "gemini-flash-lite-latest,gemini-3-flash-preview")
    monkeypatch.setenv("GEMINI_MAX_RETRIES_PER_MODEL", "3")
    monkeypatch.setenv("VOICE_PIPELINE_MODE", "live")

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'env.db'}", runtime_dir=tmp_path)
    tb = _make_toolbox(tmp_path, settings)
    backend = select_llm_backend(settings, tb, "draft-env")
    assert isinstance(backend, GeminiBackend)
    assert backend.models_to_try == [
        "gemini-3.1-flash-lite-preview",
        "gemini-flash-lite-latest",
        "gemini-3-flash-preview",
    ]
    assert backend.max_attempts_per_model == 3

    # Non-retryable 400 fails immediately without hitting fallbacks
    called_models: list[str] = []

    class BadArgModels:
        def generate_content(self, *, model, contents, config):
            called_models.append(model)
            raise _FakeTemporaryError(400, "400 INVALID_ARGUMENT")

    backend.client = SimpleNamespace(models=BadArgModels())
    with pytest.raises(_FakeTemporaryError):
        backend.complete(
            system_prompt="sys",
            messages=[{"role": "user", "content": "hi"}],
            tools=[],
        )
    assert called_models == ["gemini-3.1-flash-lite-preview"]


@pytest.mark.asyncio
async def test_voice_session_graceful_fallback_when_all_gemini_models_503(tmp_path: Path, caplog):
    class AllDownModels:
        def generate_content(self, *, model, contents, config):
            raise _FakeTemporaryError(503, "503 UNAVAILABLE - high demand")

    settings = Settings(database_url=f"sqlite:///{tmp_path / 'down.db'}", runtime_dir=tmp_path)
    tb = _make_toolbox(tmp_path, settings)
    backend = GeminiBackend(
        api_key="AIzaSecretNeverLogged",
        model="gemini-3.5-flash-lite",
        fallback_models=["gemini-3.1-flash-lite-preview"],
        max_attempts_per_model=2,
        retry_base_seconds=0.0,
        client=SimpleNamespace(models=AllDownModels()),
    )
    agent = VoiceOrderAgent(settings=settings, toolbox=tb, backend=backend, order_draft_id="d-down")

    async def _noop_send(_b: bytes) -> None:
        return None

    session = VoiceSession(
        call_id="call-down",
        agent=agent,
        stt=ResilientSTT(MockSTT()),
        tts=ResilientTTS(MockTTS()),
        send_audio_cb=_noop_send,
    )

    caplog.set_level(logging.WARNING)
    res = await session.process_text_turn("ek kilo peda chahiye")
    assert res["escalated"] is True
    assert "Ramesh ji" in res["reply_text"]
    assert "gemini-3.5-flash-lite" in caplog.text
    assert "503 UNAVAILABLE" in caplog.text
    assert "AIzaSecretNeverLogged" not in caplog.text
