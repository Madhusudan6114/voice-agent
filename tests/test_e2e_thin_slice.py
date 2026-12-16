import csv
from pathlib import Path

from agent.llm_agent import VoiceOrderAgent
from agent.notifier import OwnerNotifier
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.tools import OrderToolbox
from config.settings import Settings, load_tenant_config


class ScriptedLLMBackend:
    """Deterministic multi-turn mock Claude backend to verify the thin end-to-end slice."""

    def __init__(self, script: list[dict]) -> None:
        self.script = list(script)

    def complete(self, **kwargs):
        if not self.script:
            raise AssertionError("ScriptedLLMBackend ran out of scripted responses")
        return self.script.pop(0)


def test_thin_e2e_single_item_order_to_sheet_and_notification(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'e2e.db'}",
        notify_provider="log",
        runtime_dir=tmp_path,
    )
    store = OrderStore(tmp_path / "e2e.db")
    sheets = SheetsWriter(settings, local_csv_path=tmp_path / "orders.csv")
    notifier = OwnerNotifier(settings, local_log_path=tmp_path / "notify.jsonl")
    tenant = load_tenant_config("gupta_sweets")
    toolbox = OrderToolbox(
        settings=settings,
        store=store,
        sheets=sheets,
        notifier=notifier,
        tenant=tenant,
        call_id="call-e2e-1",
    )
    draft_id = "draft-call-e2e-1"

    backend = ScriptedLLMBackend(
        [
            # Turn 1: caller asks for 1 kg kaju katli -> lookup_menu + add_or_update_item + compute_total
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "tool_use", "id": "tu1", "name": "lookup_menu", "input": {"query": "kaju katli"}}
                ],
                "usage": {"input_tokens": 120, "output_tokens": 30},
            },
            {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu2",
                        "name": "add_or_update_item",
                        "input": {"order_draft_id": draft_id, "item_id": "kaju_katli", "quantity": 1, "unit": "kg"},
                    }
                ],
                "usage": {"input_tokens": 150, "output_tokens": 40},
            },
            {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu3",
                        "name": "compute_total",
                        "input": {"order_draft_id": draft_id, "is_delivery": False},
                    }
                ],
                "usage": {"input_tokens": 160, "output_tokens": 25},
            },
            {
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "text",
                        "text": "Ji, 1 kg Kaju Katli 960 rupees ki add kar di hai. Pickup time, aapka naam aur phone number bata dijiye?",
                    }
                ],
                "usage": {"input_tokens": 180, "output_tokens": 28},
            },
            # Turn 2: caller gives slot details -> read-back
            {
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "text",
                        "text": "Order read-back: 1 kg Kaju Katli, total 960 rupees, pickup shaam 6 baje, naam Rahul, phone 9876543210. Confirm kar doon?",
                    }
                ],
                "usage": {"input_tokens": 210, "output_tokens": 32},
            },
            # Turn 3: caller says yes -> submit_order + notify_owner
            {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu4",
                        "name": "submit_order",
                        "input": {
                            "order_draft_id": draft_id,
                            "caller_name": "Rahul",
                            "phone": "9876543210",
                            "time": "shaam 6 baje",
                        },
                    }
                ],
                "usage": {"input_tokens": 230, "output_tokens": 45},
            },
            {
                "stop_reason": "tool_use",
                "content": [
                    {"type": "tool_use", "id": "tu5", "name": "notify_owner", "input": {"order_id": "ORD-1001"}}
                ],
                "usage": {"input_tokens": 250, "output_tokens": 25},
            },
            {
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "text",
                        "text": "Shukriya Rahul ji! Aapka order ORD-1001 confirm ho gaya hai aur Ramesh ji ko bhej diya gaya hai.",
                    }
                ],
                "usage": {"input_tokens": 270, "output_tokens": 25},
            },
        ]
    )

    agent = VoiceOrderAgent(settings=settings, toolbox=toolbox, backend=backend, order_draft_id=draft_id)

    t1 = agent.handle_caller_text("Bhaiya ek kilo kaju katli chahiye")
    assert "960" in t1.reply_text

    t2 = agent.handle_caller_text("Pickup shaam 6 baje, naam Rahul, number 9876543210")
    assert "Confirm" in t2.reply_text

    t3 = agent.handle_caller_text("Haan confirm kar do")
    assert t3.order_id == "ORD-1001"
    assert "ORD-1001" in t3.reply_text

    # Verify Sheet CSV row and owner notification exist
    with sheets.local_csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 2
    assert rows[1][0] == "ORD-1001"
    assert rows[1][3] == "Rahul"
    assert "Kaju Katli" in rows[1][8]

    assert (tmp_path / "notify.jsonl").exists()
    assert "ORD-1001" in (tmp_path / "notify.jsonl").read_text(encoding="utf-8")


def test_submit_order_failure_retries_once_then_honest_fallback(tmp_path: Path):
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'fail.db'}",
        notify_provider="log",
        runtime_dir=tmp_path,
    )
    store = OrderStore(tmp_path / "fail.db")

    class FailingSheets(SheetsWriter):
        def __init__(self):
            super().__init__(settings, local_csv_path=tmp_path / "orders.csv")
            self.attempts = 0

        def append_order(self, order):
            self.attempts += 1
            raise RuntimeError("Google Sheets 503 unavailable")

    sheets = FailingSheets()
    notifier = OwnerNotifier(settings, local_log_path=tmp_path / "notify.jsonl")
    toolbox = OrderToolbox(settings=settings, store=store, sheets=sheets, notifier=notifier, call_id="call-fail")
    draft_id = "draft-fail"
    toolbox.add_or_update_item(draft_id, "samosa", 4, "piece")

    backend = ScriptedLLMBackend(
        [
            {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-submit",
                        "name": "submit_order",
                        "input": {
                            "order_draft_id": draft_id,
                            "caller_name": "Aman",
                            "phone": "9811112222",
                            "time": "5 pm",
                        },
                    }
                ],
                "usage": {"input_tokens": 100, "output_tokens": 30},
            },
            {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "tu-esc",
                        "name": "escalate_to_human",
                        "input": {"reason": "submit_order_failed"},
                    }
                ],
                "usage": {"input_tokens": 110, "output_tokens": 20},
            },
            {
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "text",
                        "text": "Maaf kijiye, system mein abhi issue aa raha hai toh order save nahi ho paaya. Ramesh ji aapko turant call back karenge.",
                    }
                ],
                "usage": {"input_tokens": 120, "output_tokens": 25},
            },
        ]
    )

    agent = VoiceOrderAgent(settings=settings, toolbox=toolbox, backend=backend, order_draft_id=draft_id)
    res = agent.handle_caller_text("Haan confirm kar do")
    assert sheets.attempts == 2  # Original attempt + 1 automatic retry
    assert res.order_id is None
    assert res.escalated is True
    assert "save nahi" in res.reply_text
