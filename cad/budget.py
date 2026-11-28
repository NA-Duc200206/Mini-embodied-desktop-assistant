"""Volume, mass, power, and cost budget calculator for hardware scale selection (0.3)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

from interface.spec import RobotSpec, load_robot_spec

# Practical packing factors for a two-section (body + pan/tilt head) 3D-printed mini robot:
# - usable_cavity_factor: fraction of (L-2t)*(W-2t)*(H-2t) actually usable after wheel wells,
#   neck hinge gap, and mounting ribs.
# - wiring_overhead_factor: allowance for wires, JST connectors, headers, and fasteners.
USABLE_CAVITY_FACTOR = 0.60
WIRING_OVERHEAD_FACTOR = 1.25
PLA_DENSITY_G_CM3 = 1.24


class BomItem(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1)
    name: str = Field(min_length=1)
    category: str = Field(min_length=1)
    qty: int = Field(ge=1)
    dims_mm: tuple[float, float, float]
    mass_g: float = Field(gt=0.0)
    voltage_v: float = Field(ge=0.0)
    max_current_ma: int = Field(ge=0)
    unit_price_usd: float = Field(ge=0.0)
    internal: bool = True

    @model_validator(mode="after")
    def _validate_positive_dims(self) -> BomItem:
        if any(d <= 0.0 for d in self.dims_mm):
            raise ValueError(f"BOM item '{self.id}' dims_mm must be > 0, got {self.dims_mm}")
        return self

    def total_volume_cm3(self) -> float:
        l_mm, w_mm, h_mm = self.dims_mm
        return (l_mm * w_mm * h_mm / 1000.0) * self.qty

    def total_mass_g(self) -> float:
        return self.mass_g * self.qty

    def total_price_usd(self) -> float:
        return self.unit_price_usd * self.qty


@dataclass(frozen=True)
class BudgetReport:
    scale: float
    internal_volume_cm3: float
    components_volume_cm3: float
    packing_ratio: float
    passes_volume_limit: bool
    components_mass_g: float
    estimated_shell_mass_g: float
    total_mass_g: float
    total_price_usd: float
    rail_current_ma: dict[str, int]
    peak_power_w: float


def load_bom(path: Path | str = "cad/bom.yaml") -> list[BomItem]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict) or "items" not in raw:
        raise ValueError(f"Expected top-level 'items' list in {path}")
    return [BomItem.model_validate(entry) for entry in raw["items"]]


def evaluate_budget(
    spec: RobotSpec,
    items: list[BomItem],
    scale: float,
    max_packing_ratio: float = 0.75,
) -> BudgetReport:
    scaled = spec.model_copy(update={"scale": scale})
    body = scaled.scaled_body()
    t = body.wall_thickness_m

    inner_l_cm = max(0.0, (body.length_m - 2.0 * t) * 100.0)
    inner_w_cm = max(0.0, (body.width_m - 2.0 * t) * 100.0)
    inner_h_cm = max(0.0, (body.height_m - 2.0 * t) * 100.0)
    usable_vol_cm3 = inner_l_cm * inner_w_cm * inner_h_cm * USABLE_CAVITY_FACTOR

    raw_internal_vol_cm3 = sum(item.total_volume_cm3() for item in items if item.internal)
    components_vol_cm3 = raw_internal_vol_cm3 * WIRING_OVERHEAD_FACTOR
    packing_ratio = components_vol_cm3 / usable_vol_cm3 if usable_vol_cm3 > 0 else float("inf")

    # Estimate 3D-printed PLA shell + internal brackets (~1.35x outer box surface * wall * density)
    outer_l_cm = body.length_m * 100.0
    outer_w_cm = body.width_m * 100.0
    outer_h_cm = body.height_m * 100.0
    surface_area_cm2 = 2.0 * (
        outer_l_cm * outer_w_cm + outer_l_cm * outer_h_cm + outer_w_cm * outer_h_cm
    )
    shell_vol_cm3 = surface_area_cm2 * (t * 100.0) * 1.35
    shell_mass_g = shell_vol_cm3 * PLA_DENSITY_G_CM3

    components_mass_g = sum(item.total_mass_g() for item in items)
    total_mass_g = components_mass_g + shell_mass_g
    total_price_usd = sum(item.total_price_usd() for item in items)

    rail_current_ma: dict[str, int] = {}
    peak_power_w = 0.0
    for item in items:
        if item.max_current_ma > 0 and item.voltage_v > 0.0:
            rail_key = f"{item.voltage_v:.1f}V"
            draw_ma = item.max_current_ma * item.qty
            rail_current_ma[rail_key] = rail_current_ma.get(rail_key, 0) + draw_ma
            peak_power_w += item.voltage_v * (draw_ma / 1000.0)

    return BudgetReport(
        scale=scale,
        internal_volume_cm3=usable_vol_cm3,
        components_volume_cm3=components_vol_cm3,
        packing_ratio=packing_ratio,
        passes_volume_limit=packing_ratio <= max_packing_ratio,
        components_mass_g=components_mass_g,
        estimated_shell_mass_g=shell_mass_g,
        total_mass_g=total_mass_g,
        total_price_usd=total_price_usd,
        rail_current_ma=rail_current_ma,
        peak_power_w=peak_power_w,
    )


def recommend_scale(spec: RobotSpec, items: list[BomItem]) -> float:
    r10 = evaluate_budget(spec, items, scale=1.0)
    return 1.0 if r10.passes_volume_limit else 1.3


def format_markdown_summary(spec: RobotSpec, items: list[BomItem]) -> str:
    r10 = evaluate_budget(spec, items, scale=1.0)
    r13 = evaluate_budget(spec, items, scale=1.3)
    rec = recommend_scale(spec, items)
    lines = [
        "| Scale | Kích thước ngoài (mm) | Thể tích khả dụng (cm³) | Linh kiện + dây (cm³) "
        "| Tỉ lệ lấp đầy | Đạt ≤ 75%? | Tổng khối lượng (g) | Chi phí BOM (USD) |",
        "|-------|-----------------------|-------------------------|-----------------------"
        "|---------------|------------|---------------------|-------------------|",
    ]
    for rep in (r10, r13):
        sb = spec.model_copy(update={"scale": rep.scale}).scaled_body()
        dims = f"{sb.length_m * 1000:.1f} × {sb.width_m * 1000:.1f} × {sb.height_m * 1000:.1f}"
        status = "ĐẠT" if rep.passes_volume_limit else "VƯỢT NGƯỠNG"
        lines.append(
            f"| {rep.scale:.1f}x | {dims} | {rep.internal_volume_cm3:.1f} | "
            f"{rep.components_volume_cm3:.1f} | {rep.packing_ratio * 100:.1f}% | {status} | "
            f"{rep.total_mass_g:.1f} | ${rep.total_price_usd:.2f} |"
        )
    lines.append("")
    lines.append(f"**Khuyến nghị reference build scale:** `{rec:.1f}x`")
    rails_str = ", ".join(f"{k}: {v} mA" for k, v in sorted(r10.rail_current_ma.items()))
    lines.append(f"**Dòng đỉnh theo từng rail điện áp:** `{rails_str}`")
    lines.append(f"**Tổng công suất đỉnh lý thuyết:** `{r10.peak_power_w:.2f} W`")
    return "\n".join(lines)


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    spec = load_robot_spec(root / "robot_spec.yaml")
    bom = load_bom(root / "cad/bom.yaml")
    print(format_markdown_summary(spec, bom))
