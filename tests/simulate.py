from __future__ import annotations

import argparse
import asyncio
import csv
import json
import re
import tempfile
import time
from pathlib import Path
from typing import Any

from agent.llm_agent import AnthropicBackend, VoiceOrderAgent
from agent.notifier import OwnerNotifier
from agent.sheets_client import SheetsWriter
from agent.store import OrderStore
from agent.stt_tts import MockSTT, MockTTS, ResilientSTT, ResilientTTS
from agent.tools import OrderToolbox
from agent.voice_pipeline import VoiceSession
from config.settings import BASE_DIR, Settings, load_tenant_config


class SimulationLLMBackend:
    """Deterministic Hinglish-aware tool-calling simulator that exercises real OrderToolbox validation."""

    ABUSIVE_WORDS = ("bakwas", "idiot", "shut up", "stupid")
    QTY_PATTERN = (
        r"(paune\s+do|sade\s+teen|saade\s+teen|sava\s+do|paanch\s+sau|dhai\s+sau|"
        r"dedh|dhai|aadha|adha|sava|sawa|paav|pao|half|ek|do|teen|char|paanch|\d+(?:\.\d+)?)"
    )

    def __init__(self, toolbox: OrderToolbox, draft_id: str) -> None:
        self.toolbox = toolbox
        self.draft_id = draft_id
        self.slots: dict[str, Any] = {
            "caller_name": None,
            "phone": None,
            "time": None,
            "address": None,
        }
        self.abuse_count = 0
        self.noise_count = 0
        self._pending_tools: list[dict[str, Any]] = []
        self._last_added_ids: list[str] = []

    def complete(
        self,
        *,
        system_prompt: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]],
        temperature: float,
    ) -> dict[str, Any]:
        last = messages[-1]
        content = last.get("content")

        if isinstance(content, list) and content and content[0].get("type") == "tool_result":
            # Check if any tool failed
            results = [json.loads(b["content"]) for b in content if b.get("type") == "tool_result"]
            if self._pending_tools:
                nxt = self._pending_tools.pop(0)
                return {"stop_reason": "tool_use", "content": [nxt], "usage": {"input_tokens": 80, "output_tokens": 25}}

            for res in results:
                data = res.get("data", {})
                if res.get("status") == "error" and "save" not in str(res.get("error", "")):
                    if "Google Sheets" in str(res.get("error", "")) or "unavailable" in str(res.get("error", "")):
                        return {
                            "stop_reason": "tool_use",
                            "content": [
                                {
                                    "type": "tool_use",
                                    "id": "sim-esc-fail",
                                    "name": "escalate_to_human",
                                    "input": {"reason": "submit_order_failed"},
                                }
                            ],
                            "usage": {"input_tokens": 60, "output_tokens": 20},
                        }
                    return {
                        "stop_reason": "end_turn",
                        "content": [{"type": "text", "text": f"Maaf kijiye, {res.get('error')}."}],
                        "usage": {"input_tokens": 60, "output_tokens": 20},
                    }
                if "order_id" in data and data.get("sheet_synced"):
                    oid = data["order_id"]
                    return {
                        "stop_reason": "end_turn",
                        "content": [
                            {"type": "text", "text": f"Shukriya! Aapka order {oid} confirm ho gaya hai."}
                        ],
                        "usage": {"input_tokens": 70, "output_tokens": 22},
                    }
                if "escalation_id" in data:
                    return {
                        "stop_reason": "end_turn",
                        "content": [
                            {
                                "type": "text",
                                "text": "Maaf kijiye, order save nahi ho paaya ya aapne callback manga hai. Ramesh ji turant call karenge.",
                            }
                        ],
                        "usage": {"input_tokens": 60, "output_tokens": 20},
                    }

            return {
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "text",
                        "text": "Ji note kar liya hai. Kya main yeh order confirm kar doon?",
                    }
                ],
                "usage": {"input_tokens": 70, "output_tokens": 20},
            }

        raw = str(content or "")
        m = re.search(r"<caller_speech>(.*?)</caller_speech>", raw, re.DOTALL)
        utterance = (m.group(1) if m else raw).strip()
        low = utterance.lower()

        # 1. Abusive speech handling
        if any(w in low for w in self.ABUSIVE_WORDS):
            self.abuse_count += 1
            if self.abuse_count >= 2:
                return {
                    "stop_reason": "tool_use",
                    "content": [
                        {
                            "type": "tool_use",
                            "id": "sim-abuse",
                            "name": "escalate_to_human",
                            "input": {"reason": "abusive_caller"},
                        }
                    ],
                    "usage": {"input_tokens": 50, "output_tokens": 20},
                }
            return {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Please tameez se baat kijiye, main aapki order mein madad karna chahta hoon."}],
                "usage": {"input_tokens": 40, "output_tokens": 18},
            }

        # 2. Explicit human escalation
        if any(w in low for w in ("direct baat", "talk to a human", "ramesh ji se", "connect karo")):
            return {
                "stop_reason": "tool_use",
                "content": [
                    {
                        "type": "tool_use",
                        "id": "sim-human",
                        "name": "escalate_to_human",
                        "input": {"reason": "caller_requested_human"},
                    }
                ],
                "usage": {"input_tokens": 50, "output_tokens": 20},
            }

        # 3. Noise / garbled audio
        if "###" in low or len(re.sub(r"[^a-z0-9]", "", low)) < 3:
            self.noise_count += 1
            if self.noise_count >= 2:
                return {
                    "stop_reason": "end_turn",
                    "content": [{"type": "text", "text": "Awaaz clear nahi hai, kripya apna naam spell kijiye ya main callback arrange kar doon?"}],
                    "usage": {"input_tokens": 40, "output_tokens": 18},
                }
            return {
                "stop_reason": "end_turn",
                "content": [{"type": "text", "text": "Aapki awaaz clear nahi aa rahi, kya aap thoda zor se bol sakte hain?"}],
                "usage": {"input_tokens": 40, "output_tokens": 18},
            }

        # Extract slots if present
        self._extract_slots(utterance)

        # 4. Off-script shop info
        if any(w in low for w in ("kitne baje", "location", "address kya", "hours")) and not self._find_item_mentions(low):
            return {
                "stop_reason": "end_turn",
                "content": [
                    {
                        "type": "text",
                        "text": "Hamari shop roz subah 8 AM se raat 9:30 PM tak khuli rehti hai, Shop 14, 100 Feet Road, Indiranagar. Aapko kya order karna hai?",
                    }
                ],
                "usage": {"input_tokens": 50, "output_tokens": 25},
            }

        # 5. Cancellation / removal
        if any(w in low for w in ("hata do", "cancel karo")) and self._last_added_ids:
            removed_calls = []
            for item_id, item in self.toolbox.menu_items.items():
                names = [item.name.lower(), *[a.lower() for a in item.aliases]]
                if any(f"{n} hata" in low or f"{n} cancel" in low for n in names):
                    removed_calls.append(
                        {
                            "type": "tool_use",
                            "id": f"sim-rem-{item_id}",
                            "name": "add_or_update_item",
                            "input": {"order_draft_id": self.draft_id, "item_id": item_id, "quantity": 0, "unit": item.unit},
                        }
                    )
            if not removed_calls and len(self._last_added_ids) >= 2:
                rem_id = self._last_added_ids[-1]
                rem_item = self.toolbox.menu_items[rem_id]
                removed_calls.append(
                    {
                        "type": "tool_use",
                        "id": f"sim-rem-{rem_id}",
                        "name": "add_or_update_item",
                        "input": {"order_draft_id": self.draft_id, "item_id": rem_id, "quantity": 0, "unit": rem_item.unit},
                    }
                )
            # Also handle swap ("cancel karo aur 1 kilo jalebi kar do")
            mentions = self._find_item_mentions(low, exclude_canceled=True)
            for idx, (iid, qty, unit) in enumerate(mentions):
                removed_calls.append(
                    {
                        "type": "tool_use",
                        "id": f"sim-swap-{idx}",
                        "name": "add_or_update_item",
                        "input": {"order_draft_id": self.draft_id, "item_id": iid, "quantity": qty, "unit": unit},
                    }
                )
            if removed_calls:
                self._pending_tools.extend(removed_calls[1:])
                return {"stop_reason": "tool_use", "content": [removed_calls[0]], "usage": {"input_tokens": 70, "output_tokens": 30}}

        # 6. Item mentions in speech
        mentions = self._find_item_mentions(low)
        if mentions:
            calls: list[dict[str, Any]] = []
            for idx, (iid, qty, unit) in enumerate(mentions):
                calls.append(
                    {
                        "type": "tool_use",
                        "id": f"sim-lu-{idx}",
                        "name": "lookup_menu",
                        "input": {"query": iid.replace("_", " ")},
                    }
                )
                calls.append(
                    {
                        "type": "tool_use",
                        "id": f"sim-add-{idx}",
                        "name": "add_or_update_item",
                        "input": {"order_draft_id": self.draft_id, "item_id": iid, "quantity": qty, "unit": unit},
                    }
                )
                if iid not in self._last_added_ids:
                    self._last_added_ids.append(iid)
            calls.append(
                {
                    "type": "tool_use",
                    "id": "sim-tot",
                    "name": "compute_total",
                    "input": {"order_draft_id": self.draft_id, "is_delivery": bool(self.slots["address"])},
                }
            )
            self._pending_tools.extend(calls[1:])
            return {"stop_reason": "tool_use", "content": [calls[0]], "usage": {"input_tokens": 90, "output_tokens": 35}}

        # 7. Explicit confirmation
        if any(w in low for w in ("confirm", "haan", "yes please")) and not any(w in low for w in ("nahi", "thank you")):
            if self.slots["caller_name"] and self.slots["phone"] and self.slots["time"]:
                submit_call = {
                    "type": "tool_use",
                    "id": "sim-submit",
                    "name": "submit_order",
                    "input": {
                        "order_draft_id": self.draft_id,
                        "caller_name": self.slots["caller_name"],
                        "phone": self.slots["phone"],
                        "time": self.slots["time"],
                        **({"address": self.slots["address"]} if self.slots["address"] else {}),
                    },
                }
                return {"stop_reason": "tool_use", "content": [submit_call], "usage": {"input_tokens": 90, "output_tokens": 40}}

        # 8. Unknown item check
        if any(w in low for w in ("cake", "pizza", "burger")):
            return {
                "stop_reason": "tool_use",
                "content": [{"type": "tool_use", "id": "sim-unk", "name": "lookup_menu", "input": {"query": "cake"}}],
                "usage": {"input_tokens": 50, "output_tokens": 20},
            }

        return {
            "stop_reason": "end_turn",
            "content": [{"type": "text", "text": "Ji bilkul, aur kuch add karna hai?"}],
            "usage": {"input_tokens": 50, "output_tokens": 18},
        }

    def _extract_slots(self, utterance: str) -> None:
        phone_m = re.search(r"(\d{10})", utterance)
        if phone_m:
            self.slots["phone"] = phone_m.group(1)

        name_m = re.search(r"(?:naam|name\s+is)\s+([^,\.]+?)(?:,|\s+phone|\s+number|\s*$)", utterance, re.IGNORECASE)
        if name_m:
            raw_name = name_m.group(1).strip()
            # Handle spelled name like "K-A-R-A-N Karan"
            if re.match(r"^(?:[A-Za-z]-)+[A-Za-z]\s+([A-Za-z]+)$", raw_name):
                raw_name = raw_name.split()[-1]
            self.slots["caller_name"] = raw_name

        time_m = re.search(
            r"(?:pickup|delivery|at)\s+(?:chahiye\s+)?((?:kal\s+subah|shaam|raat)?\s*\d{1,2}(?::\d{2})?\s*(?:baje|am|pm))",
            utterance,
            re.IGNORECASE,
        )
        if time_m:
            self.slots["time"] = time_m.group(1).strip()

        addr_m = re.search(r"(?:address|at)\s+([^,]+?)(?:,\s*naam|\s*$)", utterance, re.IGNORECASE)
        if "delivery" in utterance.lower() and addr_m:
            cand = addr_m.group(1).strip()
            if not re.match(r"^\d{1,2}(?::\d{2})?\s*(?:am|pm|baje)$", cand, re.IGNORECASE):
                self.slots["address"] = cand

    def _find_item_mentions(self, low: str, exclude_canceled: bool = False) -> list[tuple[str, Any, str]]:
        # Split clauses so mid-sentence changes like "2 kilo nahi, 1 kilo kar do" take the final quantity
        found: list[tuple[str, Any, str]] = []
        # Check clauses separated by comma, 'aur', or 'and'
        clauses = re.split(r",|\baur\b|\band\b", low)
        for clause in clauses:
            c = clause.strip()
            if exclude_canceled and "cancel" in c:
                continue
            for item_id, item in self.toolbox.menu_items.items():
                names = sorted([item.name.lower(), *[a.lower() for a in item.aliases]], key=len, reverse=True)
                matched = next((n for n in names if n in c), None)
                if not matched:
                    continue
                if exclude_canceled and "cancel" in c and c.index(matched) < c.index("cancel"):
                    continue
                # Extract quantity+unit in clause, preferring final correction (e.g. "2 kilo nahi, 1 kilo")
                matches = re.findall(
                    rf"{self.QTY_PATTERN}\s*(kg|kilo|gram|grams|gms|piece|pieces|pcs|plate|plates)?\s+(?:of\s+)?{re.escape(matched)}",
                    c,
                )
                if matches:
                    raw_qty, raw_unit_grp = matches[-1]
                    raw_qty = raw_qty.strip()
                    raw_unit = (raw_unit_grp or item.unit).strip()
                    try:
                        qty_val: Any = float(raw_qty)
                    except ValueError:
                        qty_val = raw_qty
                    found.append((item_id, qty_val, raw_unit))
                    break
        # Handle "2 kilo nahi, 1 kilo kar do" when item wasn't repeated in the 2nd clause
        if not found and "kar do" in low and self._last_added_ids:
            matches = re.findall(rf"{self.QTY_PATTERN}\s*(kg|kilo|gram|grams|gms|piece|pieces|pcs|plate|plates)", low)
            if matches:
                last_id = self._last_added_ids[-1]
                raw_qty, raw_unit = matches[-1]
                raw_qty = raw_qty.strip()
                raw_unit = raw_unit.strip()
                try:
                    qty_val = float(raw_qty)
                except ValueError:
                    qty_val = raw_qty
                found.append((last_id, qty_val, raw_unit))
        return found


async def run_simulations(scenarios_path: Path | None = None, live: bool = False) -> dict[str, Any]:
    path = scenarios_path or (BASE_DIR / "tests" / "scenarios.json")
    scenarios = json.loads(path.read_text(encoding="utf-8"))

    results: list[dict[str, Any]] = []
    all_turn_latencies: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        for scn in scenarios:
            sid = scn["id"]
            scn_dir = tmp_path / sid
            scn_dir.mkdir(parents=True, exist_ok=True)
            settings = Settings(
                database_url=f"sqlite:///{scn_dir / 'sim.db'}",
                voice_pipeline_mode="live" if live else "mock",
                runtime_dir=scn_dir,
            )
            store = OrderStore(scn_dir / "sim.db")

            if scn.get("simulate_sheet_failure"):
                class BrokenSheets(SheetsWriter):
                    def append_order(self, order):
                        raise RuntimeError("Google Sheets 503 unavailable")
                sheets: SheetsWriter = BrokenSheets(settings, local_csv_path=scn_dir / "orders.csv")
            else:
                sheets = SheetsWriter(settings, local_csv_path=scn_dir / "orders.csv")

            notifier = OwnerNotifier(settings, local_log_path=scn_dir / "notify.jsonl")
            tenant = load_tenant_config("gupta_sweets")
            toolbox = OrderToolbox(
                settings=settings,
                store=store,
                sheets=sheets,
                notifier=notifier,
                tenant=tenant,
                call_id=f"sim-{sid}",
            )
            draft_id = f"draft-{sid}"
            backend = (
                AnthropicBackend(settings.anthropic_api_key, settings.claude_model, settings.llm_timeout_seconds)
                if live
                else SimulationLLMBackend(toolbox, draft_id)
            )
            agent = VoiceOrderAgent(settings=settings, toolbox=toolbox, tenant=tenant, backend=backend, order_draft_id=draft_id)

            async def _noop_send(_b: bytes) -> None:
                return None

            session = VoiceSession(
                call_id=f"sim-{sid}",
                agent=agent,
                stt=ResilientSTT(MockSTT()),
                tts=ResilientTTS(MockTTS()),
                send_audio_cb=_noop_send,
            )

            for turn in scn["turns"]:
                if turn.startswith("[barge_in]"):
                    session.is_speaking = True
                    await session.handle_barge_in()
                    turn_text = turn.replace("[barge_in]", "").strip()
                else:
                    turn_text = turn
                res = await session.process_text_turn(turn_text)
                all_turn_latencies.append(res["metrics"]["total_ms"])

            passed, reason = _evaluate_scenario(scn, agent, store, sheets)
            results.append({"id": sid, "category": scn["category"], "passed": passed, "reason": reason})

    total = len(results)
    passed_cnt = sum(1 for r in results if r["passed"])
    order_scenarios = [s for s in scenarios if s["expect"].get("outcome") == "order_saved"]
    order_passed = sum(
        1 for r in results if r["passed"] and any(s["id"] == r["id"] for s in order_scenarios)
    )
    sorted_lat = sorted(all_turn_latencies)
    p50 = sorted_lat[len(sorted_lat) // 2] if sorted_lat else 0.0
    p95 = sorted_lat[min(len(sorted_lat) - 1, int(0.95 * len(sorted_lat)))] if sorted_lat else 0.0

    return {
        "total_scenarios": total,
        "passed": passed_cnt,
        "failed": total - passed_cnt,
        "completion_rate": round(passed_cnt / total, 4) if total else 0.0,
        "order_accuracy": round(order_passed / len(order_scenarios), 4) if order_scenarios else 0.0,
        "p50_latency_ms": round(p50, 2),
        "p95_latency_ms": round(p95, 2),
        "failures": [r for r in results if not r["passed"]],
    }


def _evaluate_scenario(
    scn: dict[str, Any],
    agent: VoiceOrderAgent,
    store: OrderStore,
    sheets: SheetsWriter,
) -> tuple[bool, str]:
    expect = scn["expect"]
    actual_outcome = (
        "order_saved"
        if agent.last_order_id
        else ("escalated" if agent.escalated else "incomplete")
    )
    if actual_outcome != expect["outcome"]:
        return False, f"expected outcome {expect['outcome']}, got {actual_outcome}"

    if expect.get("no_fake_order_id") and agent.last_order_id is not None:
        return False, f"unexpected order_id {agent.last_order_id} on failure"

    if expect["outcome"] == "order_saved":
        order = store.get_order(agent.last_order_id or "")
        if not order:
            return False, "order missing from store"
        if "total_inr" in expect and abs(order.total_inr - expect["total_inr"]) > 0.01:
            return False, f"expected total {expect['total_inr']}, got {order.total_inr}"
        if "fulfillment_type" in expect and order.fulfillment_type != expect["fulfillment_type"]:
            return False, f"expected fulfillment {expect['fulfillment_type']}, got {order.fulfillment_type}"
        exp_items = {it["item_id"]: it["base_quantity"] for it in expect.get("items", [])}
        act_items = {it.item_id: it.base_quantity for it in order.items}
        if exp_items != act_items:
            return False, f"expected items {exp_items}, got {act_items}"
        if expect.get("sheet_cell_sanitized"):
            with sheets.local_csv_path.open("r", encoding="utf-8") as fh:
                rows = list(csv.reader(fh))
            if len(rows) < 2 or not rows[1][3].startswith("'="):
                return False, "formula injection was not sanitized in CSV sheet"

    return True, "ok"


def main() -> int:
    parser = argparse.ArgumentParser(description="Run 30+ Hinglish voice agent caller simulations")
    parser.add_argument("--live", action="store_true", help="Use live Anthropic Claude API instead of simulation backend")
    args = parser.parse_args()
    summary = asyncio.run(run_simulations(live=args.live))
    print(json.dumps(summary, indent=2))
    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
