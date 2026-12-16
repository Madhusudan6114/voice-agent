import pytest

from agent.models import MenuItem
from agent.unit_normalizer import convert_to_menu_base, normalize_unit, parse_hinglish_quantity


def _kaju_katli() -> MenuItem:
    return MenuItem(
        item_id="kaju_katli",
        name="Kaju Katli",
        category="mithai",
        unit="kg",
        allowed_units=["kg", "gram"],
        price_per_unit=960,
        min_qty=0.25,
        max_qty=20,
        available=True,
    )


def _gulab_jamun() -> MenuItem:
    return MenuItem(
        item_id="gulab_jamun",
        name="Gulab Jamun",
        category="mithai",
        unit="piece",
        allowed_units=["piece", "kg", "gram"],
        price_per_unit=25,
        pieces_per_kg=20,
        min_qty=2,
        max_qty=200,
        available=True,
    )


def test_parse_hinglish_quantities():
    assert parse_hinglish_quantity("aadha") == 0.5
    assert parse_hinglish_quantity("dedh") == 1.5
    assert parse_hinglish_quantity("dhai") == 2.5
    assert parse_hinglish_quantity("sava") == 1.25
    assert parse_hinglish_quantity("paav") == 0.25
    assert parse_hinglish_quantity("sava do") == 2.25
    assert parse_hinglish_quantity("sade teen") == 3.5
    assert parse_hinglish_quantity("paune do") == 1.75
    assert parse_hinglish_quantity("paanch sau") == 500.0
    assert parse_hinglish_quantity("dhai sau") == 250.0


def test_normalize_units():
    assert normalize_unit("kilo") == "kg"
    assert normalize_unit("gms") == "gram"
    assert normalize_unit("pcs") == "piece"
    assert normalize_unit("nag") == "piece"
    with pytest.raises(ValueError):
        normalize_unit("liters")


def test_convert_grams_and_kg_to_base():
    item = _kaju_katli()
    res = convert_to_menu_base(item, 500, "gram")
    assert res.base_quantity == 0.5
    assert res.base_unit == "kg"

    res2 = convert_to_menu_base(item, 1.5, "kilo")
    assert res2.base_quantity == 1.5
    assert res2.unit == "kg"


def test_convert_piece_item_from_kg():
    gj = _gulab_jamun()
    res = convert_to_menu_base(gj, 0.5, "kg")
    assert res.base_quantity == 10.0
    assert res.base_unit == "piece"


def test_reject_impossible_quantities():
    item = _kaju_katli()
    with pytest.raises(ValueError, match="negative"):
        convert_to_menu_base(item, -1, "kg")
    with pytest.raises(ValueError, match="Minimum order"):
        convert_to_menu_base(item, 50, "gram")
    with pytest.raises(ValueError, match="Maximum"):
        convert_to_menu_base(item, 100, "kg")
    with pytest.raises(ValueError, match="not valid"):
        convert_to_menu_base(item, 2, "piece")
