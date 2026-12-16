from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import httpx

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
from agent.tools import TOOL_SCHEMAS, OrderToolbox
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
