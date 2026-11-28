from pathlib import Path

import pytest

from cad.budget import evaluate_budget, load_bom, recommend_scale
from interface.spec import load_robot_spec

ROOT = Path(__file__).resolve().parent.parent

REQUIRED_CATEGORIES = {
    "motor",
    "battery",
    "driver",
    "mcu",
    "camera",
    "tof",
    "display",
    "audio",
    "servo",
    "power",
}


def test_bom_covers_all_required_hardware_subsystems() -> None:
    items = load_bom(ROOT / "cad" / "bom.yaml")
    categories = {item.category for item in items}
    assert REQUIRED_CATEGORIES.issubset(categories)
    for item in items:
        assert item.qty >= 1
        assert all(d > 0 for d in item.dims_mm)
        assert item.mass_g > 0


def test_volume_and_mass_budget_consistency() -> None:
    spec = load_robot_spec(ROOT / "robot_spec.yaml")
    items = load_bom(ROOT / "cad" / "bom.yaml")
    r10 = evaluate_budget(spec, items, scale=1.0)
    r13 = evaluate_budget(spec, items, scale=1.3)

    assert r13.internal_volume_cm3 > r10.internal_volume_cm3 * 2.0
    assert r13.packing_ratio < r10.packing_ratio
    assert r13.passes_volume_limit is True
    rec = recommend_scale(spec, items)
    assert rec in (1.0, 1.3)
    if not r10.passes_volume_limit:
        assert rec == pytest.approx(1.3)

    # I4: Robot spec mass must match BOM + shell estimate at active spec.scale within 10%
    active_report = evaluate_budget(spec, items, scale=spec.scale)
    bom_mass_kg = active_report.total_mass_g / 1000.0
    assert abs(spec.body.mass_kg - bom_mass_kg) / bom_mass_kg <= 0.10

    # I5: Power budget must track per-rail currents & total watts, and BomItem rejects dims <= 0
    assert active_report.peak_power_w > 0.0
    assert "5.0V" in active_report.rail_current_ma
    assert "3.3V" in active_report.rail_current_ma
    from cad.budget import BomItem

    with pytest.raises(ValueError):
        BomItem(
            id="bad",
            name="bad",
            category="power",
            qty=1,
            dims_mm=(10.0, 0.0, 5.0),
            mass_g=1.0,
            voltage_v=5.0,
            max_current_ma=10,
            unit_price_usd=1.0,
        )
