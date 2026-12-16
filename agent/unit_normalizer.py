from __future__ import annotations

import re
from dataclasses import dataclass

from agent.models import MenuItem

HINDI_NUMBER_WORDS: dict[str, float] = {
    "ek": 1.0,
    "one": 1.0,
    "do": 2.0,
    "two": 2.0,
    "teen": 3.0,
    "three": 3.0,
    "char": 4.0,
    "chaar": 4.0,
    "four": 4.0,
    "paanch": 5.0,
    "panch": 5.0,
    "five": 5.0,
    "chhe": 6.0,
    "che": 6.0,
    "six": 6.0,
    "saat": 7.0,
    "seven": 7.0,
    "aath": 8.0,
    "eight": 8.0,
    "nau": 9.0,
    "nine": 9.0,
    "das": 10.0,
    "ten": 10.0,
    "gyarah": 11.0,
    "barah": 12.0,
    "baara": 12.0,
    "twelve": 12.0,
    "pandrah": 15.0,
    "bees": 20.0,
    "twenty": 20.0,
    "pachees": 25.0,
    "pachis": 25.0,
    "sau": 100.0,
    "hundred": 100.0,
    "dhai sau": 250.0,
    "paanch sau": 500.0,
    "panch sau": 500.0,
    "saat sau": 700.0,
    "saade saat sau": 750.0,
}

HINDI_FRACTIONS: dict[str, float] = {
    "aadha": 0.5,
    "adha": 0.5,
    "half": 0.5,
    "paav": 0.25,
    "pao": 0.25,
    "quarter": 0.25,
    "chauthai": 0.25,
    "sava": 1.25,
    "sawa": 1.25,
    "dedh": 1.5,
    "ded": 1.5,
    "dhai": 2.5,
    "adhaayi": 2.5,
}

UNIT_ALIASES: dict[str, str] = {
    "kg": "kg",
    "kilo": "kg",
    "kilogram": "kg",
    "kilograms": "kg",
    "kgs": "kg",
    "g": "gram",
    "gm": "gram",
    "gms": "gram",
    "gram": "gram",
    "grams": "gram",
    "piece": "piece",
    "pieces": "piece",
    "pc": "piece",
    "pcs": "piece",
    "nag": "piece",
    "plate": "plate",
    "plates": "plate",
}


@dataclass(frozen=True)
class NormalizedQuantity:
    quantity: float
    unit: str
    base_quantity: float
    base_unit: str


def parse_hinglish_quantity(raw: str | float | int) -> float:
    """Parse numeric or Hinglish spoken quantities like 'dedh', 'aadha', 'sava do', 'paanch sau'."""
    if isinstance(raw, (int, float)):
        return float(raw)

    text = re.sub(r"\s+", " ", str(raw).strip().lower())
    if not text:
        raise ValueError("Empty quantity")

    # Direct float string
    try:
        return float(text)
    except ValueError:
        pass

    # Multi-word exact patterns first (e.g., 'paanch sau', 'dhai sau')
    for phrase, val in sorted(HINDI_NUMBER_WORDS.items(), key=lambda kv: -len(kv[0])):
        if text == phrase:
            return val

    if text in HINDI_FRACTIONS:
        return HINDI_FRACTIONS[text]

    tokens = text.split()
    # Patterns: 'sava <num>' -> num + 0.25, 'sade/saade <num>' -> num + 0.5, 'paune <num>' -> num - 0.25
    if len(tokens) == 2:
        prefix, rest = tokens
        base = _parse_single_number(rest)
        if base is not None:
            if prefix in {"sava", "sawa"}:
                return base + 0.25
            if prefix in {"sade", "saade", "sadhe"}:
                return base + 0.5
            if prefix in {"paune", "pone"}:
                if base <= 0.25:
                    raise ValueError(f"Invalid paune quantity: {raw}")
                return base - 0.25
            # e.g. 'do sau' = 200, 'paanch sau' = 500
            if rest in {"sau", "hundred"}:
                first = _parse_single_number(prefix)
                if first is not None:
                    return first * 100.0

    # Compound like 'ek aur aadha'
    if "aur" in tokens:
        parts = [p.strip() for p in text.split("aur") if p.strip()]
        if len(parts) == 2:
            return parse_hinglish_quantity(parts[0]) + parse_hinglish_quantity(parts[1])

    raise ValueError(f"Could not parse Hinglish quantity: {raw!r}")


def _parse_single_number(token: str) -> float | None:
    try:
        return float(token)
    except ValueError:
        pass
    if token in HINDI_NUMBER_WORDS:
        return HINDI_NUMBER_WORDS[token]
    if token in HINDI_FRACTIONS:
        return HINDI_FRACTIONS[token]
    return None


def normalize_unit(raw_unit: str) -> str:
    key = re.sub(r"[^a-z]", "", raw_unit.strip().lower())
    if key not in UNIT_ALIASES:
        raise ValueError(f"Unsupported unit: {raw_unit!r}")
    return UNIT_ALIASES[key]


def convert_to_menu_base(
    item: MenuItem,
    quantity: float,
    unit: str,
) -> NormalizedQuantity:
    """Validate and convert caller-supplied (quantity, unit) to the menu item's canonical base unit."""
    norm_unit = normalize_unit(unit)
    if norm_unit not in item.allowed_units:
        raise ValueError(
            f"Unit '{norm_unit}' is not valid for {item.name}. Allowed units: {', '.join(item.allowed_units)}"
        )

    if quantity < 0:
        raise ValueError("Quantity cannot be negative")

    if quantity == 0:
        return NormalizedQuantity(quantity=0.0, unit=norm_unit, base_quantity=0.0, base_unit=item.unit)

    # Convert to item.unit
    if norm_unit == item.unit:
        base_qty = float(quantity)
    elif item.unit == "kg" and norm_unit == "gram":
        base_qty = round(quantity / 1000.0, 4)
    elif item.unit == "kg" and norm_unit == "plate":
        plate_kg = item.plate_kg or 0.25
        base_qty = round(quantity * plate_kg, 4)
    elif item.unit == "piece" and norm_unit == "kg":
        if not item.pieces_per_kg:
            raise ValueError(f"{item.name} is sold by piece only")
        base_qty = round(quantity * item.pieces_per_kg, 2)
    elif item.unit == "piece" and norm_unit == "gram":
        if not item.pieces_per_kg:
            raise ValueError(f"{item.name} is sold by piece only")
        base_qty = round((quantity / 1000.0) * item.pieces_per_kg, 2)
    else:
        raise ValueError(f"Cannot convert {norm_unit} to {item.unit} for {item.name}")

    if base_qty < item.min_qty:
        raise ValueError(
            f"Minimum order for {item.name} is {item.min_qty} {item.unit}"
        )
    if base_qty > item.max_qty:
        raise ValueError(
            f"Maximum single-order quantity for {item.name} is {item.max_qty} {item.unit}; please ask Ramesh ji for bulk catering"
        )

    return NormalizedQuantity(
        quantity=round(float(quantity), 4),
        unit=norm_unit,
        base_quantity=base_qty,
        base_unit=item.unit,
    )
