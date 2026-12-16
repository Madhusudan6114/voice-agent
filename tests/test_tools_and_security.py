import csv
import json
from pathlib import Path

from agent.notifier import OwnerNotifier
from agent.sheets_client import SheetsWriter, sanitize_sheet_cell
from agent.store import OrderStore
from agent.tools import OrderToolbox
from config.settings import Settings, load_tenant_config


def _make_toolbox(tmp_path: Path) -> tuple[OrderToolbox, OrderStore, SheetsWriter, OwnerNotifier]:
    settings = Settings(
        database_url=f"sqlite:///{tmp_path / 'test.db'}",
        notify_provider="log",
        runtime_dir=tmp_path,
    )
    store = OrderStore(tmp_path / "test.db")
    sheets = SheetsWriter(settings, local_csv_path=tmp_path / "orders.csv")
    notifier = OwnerNotifier(settings, local_log_path=tmp_path / "notifications.jsonl")
    tenant = load_tenant_config("gupta_sweets")
    tb = OrderToolbox(
        settings=settings,
        store=store,
        sheets=sheets,
        notifier=notifier,
        tenant=tenant,
        call_id="call-test-1",
        caller_phone="+919876543210",
    )
    return tb, store, sheets, notifier


def test_lookup_menu_aliases_and_oos(tmp_path: Path):
    tb, *_ = _make_toolbox(tmp_path)
    res = tb.lookup_menu("kaju barfi")
    assert res.status == "success"
    assert res.data["items"][0]["item_id"] == "kaju_katli"
    assert res.data["items"][0]["price_per_unit"] == 960

    oos = tb.lookup_menu("gajar halwa")
    assert oos.status == "success"
    assert oos.data["items"][0]["available"] is False


def test_add_update_remove_and_compute_total(tmp_path: Path):
    tb, *_ = _make_toolbox(tmp_path)
    r1 = tb.add_or_update_item("draft-1", "kaju_katli", "dedh", "kilo")
    assert r1.status == "success"
    assert r1.data["subtotal_inr"] == 1440.0

    # Mid-call change: reduce to 500 gram
    r2 = tb.add_or_update_item("draft-1", "kaju_katli", 500, "gram")
    assert r2.status == "success"
    assert r2.data["subtotal_inr"] == 480.0

    # Add samosa and then remove it with qty=0
    tb.add_or_update_item("draft-1", "samosa", 4, "piece")
    tot = tb.compute_total("draft-1", is_delivery=True)
    assert tot.data["subtotal_inr"] == 560.0
    assert tot.data["delivery_fee_inr"] == 30.0
    assert tot.data["total_inr"] == 590.0

    tb.add_or_update_item("draft-1", "samosa", 0, "piece")
    tot2 = tb.compute_total("draft-1", is_delivery=False)
    assert tot2.data["total_inr"] == 480.0


def test_oos_rejected_with_alternatives(tmp_path: Path):
    tb, *_ = _make_toolbox(tmp_path)
    res = tb.add_or_update_item("draft-1", "gajar_halwa", 1, "kg")
    assert res.status == "error"
    assert "out of stock" in (res.error or "").lower()
    assert len(res.data["alternatives"]) >= 1


def test_submit_order_idempotency_and_formula_sanitization(tmp_path: Path):
    tb, store, sheets, _ = _make_toolbox(tmp_path)
    tb.add_or_update_item("draft-idem", "kaju_katli", 1, "kg")

    first = tb.submit_order(
        order_draft_id="draft-idem",
        caller_name="=CMD('calc')",
        phone="9876543210",
        time="shaam 6 baje",
        address="+123 Indiranagar",
    )
    assert first.status == "success"
    assert first.data["idempotent_replay"] is False
    order_id = first.data["order_id"]

    # Replay submit_order for same draft -> must return same order_id and NOT duplicate sheet row
    second = tb.submit_order(
        order_draft_id="draft-idem",
        caller_name="=CMD('calc')",
        phone="9876543210",
        time="shaam 6 baje",
        address="+123 Indiranagar",
    )
    assert second.status == "success"
    assert second.data["idempotent_replay"] is True
    assert second.data["order_id"] == order_id

    with sheets.local_csv_path.open("r", encoding="utf-8") as fh:
        rows = list(csv.reader(fh))
    assert len(rows) == 2  # Header + 1 row only
    data_row = rows[1]
    assert data_row[3].startswith("'=CMD")
    assert data_row[7].startswith("'+123")

    notif = tb.notify_owner(order_id)
    assert notif.status == "success"
    saved = store.get_order(order_id)
    assert saved is not None and saved.owner_notified is True

    lines = (tmp_path / "notifications.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1
    assert order_id in json.loads(lines[0])["message"]


def test_sanitize_sheet_cell():
    assert sanitize_sheet_cell("=1+1") == "'=1+1"
    assert sanitize_sheet_cell("+919999999999") == "'+919999999999"
    assert sanitize_sheet_cell("-foo") == "'-foo"
    assert sanitize_sheet_cell("@SUM") == "'@SUM"
    assert sanitize_sheet_cell("Priya Sharma") == "Priya Sharma"
