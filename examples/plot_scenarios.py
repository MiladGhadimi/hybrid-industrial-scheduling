"""Regenerate the README figure from the six-job price scenario report."""

import json
from pathlib import Path
from xml.etree import ElementTree as ET

RESULTS = Path(__file__).resolve().parents[1] / "results"
INK, MUTED, GREEN, RUST = "#122e45", "#435b70", "#006e61", "#a74016"
PAPER, MINT, CLOUD = "#ffffff", "#a8f4dc", "#e7eef4"


def render(report: dict) -> ET.Element:
    nominal, planned = report["nominal_job_order"], report["planned_job_order"]
    rows = report["scenarios"]
    base, cost = report["nominal_expected_cost"], report["planned_expected_cost"]
    if len(nominal) != 6 or base <= 0:
        raise ValueError("This figure uses the six-job example with positive nominal cost.")

    height = 416 + 44 * len(rows)
    svg = ET.Element(
        "svg",
        xmlns="http://www.w3.org/2000/svg",
        width="800",
        height=str(height),
        viewBox=f"0 0 800 {height}",
        role="img",
    )
    svg.set("font-family", "Arial, Helvetica, sans-serif")
    ET.SubElement(svg, "title").text = "Scheduling under uncertain energy prices"
    ET.SubElement(svg, "desc").text = (
        f"Nominal order {', '.join(nominal)}. Planned order {', '.join(planned)}. "
        f"Expected costs {base:.4f} and {cost:.4f}. "
        + " ".join(f"{r['name']} changes cost by {r['planned_cost'] - r['nominal_cost']:+.4f}." for r in rows)
    )

    def rect(x, y, w, h, color, radius=0):
        ET.SubElement(
            svg, "rect", x=str(x), y=str(y), width=str(w), height=str(h), fill=color, rx=str(radius)
        )

    def text(x, y, value, size=20, color=INK, anchor="start", weight=400):
        label = ET.SubElement(svg, "text", x=str(x), y=str(y), fill=color)
        label.set("font-size", str(size))
        label.set("font-weight", str(weight))
        label.set("text-anchor", anchor)
        label.text = str(value)

    rect(0, 0, 800, height, PAPER)
    rect(0, 0, 800, 100, INK)
    text(28, 44, "Energy prices and job order", 31, PAPER, weight=700)
    text(28, 76, "One fixed schedule across synthetic price scenarios", 19, CLOUD)
    text(772, 44, f"{abs(base - cost) / base:.3%}", 33, MINT, "end", 700)
    direction = "lower" if cost <= base else "higher"
    text(772, 76, f"{direction} expected cost", 19, PAPER, "end")

    # The model uses zero-based slots. Trace each job to its position in the new plan.
    text(28, 133, "Time slot", 18, MUTED)
    text(28, 174, "Nominal", weight=700)
    text(28, 252, "Planned", color=GREEN, weight=700)
    for i, job in enumerate(nominal):
        j = planned.index(job)
        x, dest = 192 + i * 106, 192 + j * 106
        moved = i != j
        text(x, 133, i, 18, MUTED, "middle")
        path = ET.SubElement(
            svg,
            "path",
            d=f"M{x} 187 C{x} 206 {dest} 206 {dest} 225",
            stroke="#53ae9e" if moved else "#cddbe6",
            fill="none",
        )
        path.set("stroke-width", "4" if moved else "2")
        rect(x - 44, 146, 88, 42, INK if moved else CLOUD, 5)
        rect(dest - 44, 224, 88, 42, GREEN if moved else CLOUD, 5)
        for cx, y in ((x, 174), (dest, 252)):
            text(cx, y, job, 21, PAPER if moved else MUTED, "middle", 700 if moved else 400)

    # Signed changes share a zero line and a common linear scale.
    text(28, 313, "Scenario", 18, MUTED, weight=700)
    for x, name in [(247, "Weight"), (369, "Nominal"), (487, "Planned"), (772, "Cost change")]:
        text(x, 313, name, 18, MUTED, "end", 700)
    rect(28, 326, 744, 1, "#cddbe6")
    changes = [r["planned_cost"] - r["nominal_cost"] for r in rows] + [cost - base]
    lo, hi = min(0, *changes), max(0, *changes)
    scale = 152 / (hi - lo or 1)
    zero = 515 - lo * scale
    rect(18, height - 87, 764, 47, "#e4f6f1", 5)
    rect(zero - 1, 331, 2, height - 376, "#8496a7")
    for i, row in enumerate([*rows, {"name": "Expected", "nominal_cost": base, "planned_cost": cost}]):
        y, bold = 356 + 44 * i, 700 if i == len(rows) else 400
        text(28, y, row["name"], weight=bold)
        if "probability" in row:
            text(247, y, f"{row['probability']:.0%}", 20, MUTED, "end")
        text(369, y, f"{row['nominal_cost']:.4f}", 20, INK, "end", bold)
        text(487, y, f"{row['planned_cost']:.4f}", 20, INK, "end", bold)
        delta = changes[i]
        color = GREEN if delta <= 0 else RUST
        rect(zero + min(0, delta) * scale, y - 14, abs(delta) * scale, 14, color)
        text(772, y, f"{delta:+.4f}", 20, color, "end", 700)
    text(
        28,
        height - 14,
        "Negative changes indicate savings. Costs and changes are rounded separately.",
        18,
        MUTED,
    )
    ET.indent(svg)
    return svg


if __name__ == "__main__":
    data = json.loads((RESULTS / "price_scenarios.json").read_text(encoding="utf-8"))
    target = RESULTS / "figures" / "price_scenarios.svg"
    target.parent.mkdir(exist_ok=True)
    target.write_text(ET.tostring(render(data), encoding="unicode") + "\n", encoding="utf-8")
