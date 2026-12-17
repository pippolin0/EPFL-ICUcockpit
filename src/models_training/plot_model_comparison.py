"""Generate side-by-side Panel A (AUROC) and Panel B (Brier Score) comparison
across Coxnet (baseline), Random Survival Forest (RSF), and Gradient-Boosted
Survival Trees (GBST).

Outputs publication-ready SVG (and PNG/PDF if `rsvg-convert` is available)
using only the Python standard library, directly reading the exact 5-fold CV
CSVs for RSF and GBST and the verified 5-fold Coxnet results from run.ipynb.
"""

from __future__ import annotations

import csv
from pathlib import Path
import shutil
import statistics as st
import subprocess


REPO_ROOT = Path(__file__).resolve().parents[2]
OUT_DIR = Path(__file__).resolve().parent

HORIZONS = [30, 60, 120, 300]

# Exact 5-fold Coxnet values from src/models_training/baseline_models/run.ipynb
COXNET_FOLDS = {
    "AUROC 30 s": [0.7011, 0.6751, 0.6870, 0.7517, 0.7505],
    "AUROC 60 s": [0.7061, 0.6875, 0.6953, 0.7586, 0.7629],
    "AUROC 120 s": [0.7048, 0.6911, 0.6798, 0.7471, 0.7589],
    "AUROC 300 s": [0.7028, 0.6242, 0.6515, 0.7255, 0.7134],
    "Brier 30 s": [0.0837, 0.0898, 0.0906, 0.0856, 0.0772],
    "Brier 60 s": [0.1404, 0.1507, 0.1538, 0.1462, 0.1333],
    "Brier 120 s": [0.1998, 0.2087, 0.2207, 0.2108, 0.1974],
    "Brier 300 s": [0.2073, 0.2168, 0.2034, 0.1950, 0.2202],
}


def load_metrics() -> dict[str, dict[str, tuple[list[float], list[float]]]]:
    """Return {model_name: {'auroc': (means, stds), 'brier': (means, stds)}}."""
    # 1. Coxnet
    cox_auroc_m = [st.mean(COXNET_FOLDS[f"AUROC {h} s"]) for h in HORIZONS]
    cox_auroc_s = [st.stdev(COXNET_FOLDS[f"AUROC {h} s"]) for h in HORIZONS]
    cox_brier_m = [st.mean(COXNET_FOLDS[f"Brier {h} s"]) for h in HORIZONS]
    cox_brier_s = [st.stdev(COXNET_FOLDS[f"Brier {h} s"]) for h in HORIZONS]

    # 2. Best RSF from rsf_grid_per_fold.csv
    rsf_path = REPO_ROOT / "src/models_training/results_RSF/rsf_grid_per_fold.csv"
    with rsf_path.open() as f:
        rsf_rows = [
            r
            for r in csv.DictReader(f)
            if "max_features=0.2" in r["config"]
            and "max_samples=0.175" in r["config"]
            and "min_samples_leaf=45" in r["config"]
        ]
    assert len(rsf_rows) == 5, f"Expected 5 RSF folds, found {len(rsf_rows)}"
    rsf_auroc_m = [st.mean(float(r[f"AUROC {h} s"]) for r in rsf_rows) for h in HORIZONS]
    rsf_auroc_s = [st.stdev(float(r[f"AUROC {h} s"]) for r in rsf_rows) for h in HORIZONS]
    rsf_brier_m = [st.mean(float(r[f"Brier {h} s"]) for r in rsf_rows) for h in HORIZONS]
    rsf_brier_s = [st.stdev(float(r[f"Brier {h} s"]) for r in rsf_rows) for h in HORIZONS]

    # 3. Tuned GBST (10s, all features) from res_10s.csv
    gbst_path = REPO_ROOT / "src/parameters_testing/results/res_10s.csv"
    with gbst_path.open() as f:
        gbst_rows = list(csv.DictReader(f))
    assert len(gbst_rows) == 5, f"Expected 5 GBST folds, found {len(gbst_rows)}"
    gbst_auroc_m = [st.mean(float(r[f"AUROC {h} s"]) for r in gbst_rows) for h in HORIZONS]
    gbst_auroc_s = [st.stdev(float(r[f"AUROC {h} s"]) for r in gbst_rows) for h in HORIZONS]
    gbst_brier_m = [st.mean(float(r[f"Brier {h} s"]) for r in gbst_rows) for h in HORIZONS]
    gbst_brier_s = [st.stdev(float(r[f"Brier {h} s"]) for r in gbst_rows) for h in HORIZONS]

    return {
        "Coxnet (baseline)": {
            "auroc": (cox_auroc_m, cox_auroc_s),
            "brier": (cox_brier_m, cox_brier_s),
        },
        "RSF (tuned)": {
            "auroc": (rsf_auroc_m, rsf_auroc_s),
            "brier": (rsf_brier_m, rsf_brier_s),
        },
        "GBST (tuned)": {
            "auroc": (gbst_auroc_m, gbst_auroc_s),
            "brier": (gbst_brier_m, gbst_brier_s),
        },
    }


def draw_marker(cx: float, cy: float, shape: str, color: str, size: float = 4.6) -> str:
    if shape == "circle":
        return (
            f'<circle cx="{cx:.2f}" cy="{cy:.2f}" r="{size:.2f}" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1.0"/>'
        )
    if shape == "square":
        s = size * 1.75
        return (
            f'<rect x="{cx - s/2:.2f}" y="{cy - s/2:.2f}" width="{s:.2f}" height="{s:.2f}" '
            f'fill="{color}" stroke="#ffffff" stroke-width="1.0"/>'
        )
    if shape == "diamond":
        r = size * 1.25
        pts = f"{cx:.2f},{cy - r:.2f} {cx + r:.2f},{cy:.2f} {cx:.2f},{cy + r:.2f} {cx - r:.2f},{cy:.2f}"
        return f'<polygon points="{pts}" fill="{color}" stroke="#ffffff" stroke-width="1.0"/>'
    raise ValueError(shape)


def build_svg(metrics: dict[str, dict[str, tuple[list[float], list[float]]]]) -> str:
    W, H = 980, 400
    # Shared legend on top; two panels side by side
    margin_top = 82
    margin_bottom = 58
    panel_h = H - margin_top - margin_bottom
    panel_w = 395
    panels = [
        {
            "key": "auroc",
            "x0": 72,
            "title": "A. Time-Dependent AUROC (higher is better)",
            "ylabel": "AUROC",
            "ymin": 0.62,
            "ymax": 0.78,
            "yticks": [0.64, 0.66, 0.68, 0.70, 0.72, 0.74, 0.76],
        },
        {
            "key": "brier",
            "x0": 555,
            "title": "B. Time-Dependent Brier Score (lower is better)",
            "ylabel": "Brier score",
            "ymin": 0.065,
            "ymax": 0.235,
            "yticks": [0.08, 0.10, 0.12, 0.14, 0.16, 0.18, 0.20, 0.22],
        },
    ]

    xmin, xmax = 12.0, 318.0
    styles = {
        "Coxnet (baseline)": {
            "color": "#2ca02c",
            "dash": "6,3.5",
            "shape": "diamond",
            "dx": -4.2,
            "lw": 2.1,
        },
        "RSF (tuned)": {
            "color": "#d95f02",
            "dash": "",
            "shape": "square",
            "dx": 0.0,
            "lw": 2.3,
        },
        "GBST (tuned)": {
            "color": "#1f77b4",
            "dash": "",
            "shape": "circle",
            "dx": 4.2,
            "lw": 2.3,
        },
    }

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" viewBox="0 0 {W} {H}">',
        "  <style>",
        '    text { font-family: "DejaVu Sans", "Liberation Sans", Arial, sans-serif; fill: #1f2937; }',
        "    .panel-title { font-size: 14.5px; font-weight: 700; }",
        "    .axis-label { font-size: 13px; font-weight: 500; }",
        "    .tick-label { font-size: 11.5px; fill: #374151; }",
        "    .legend-text { font-size: 13px; font-weight: 500; }",
        "  </style>",
        f'  <rect width="{W}" height="{H}" fill="#ffffff"/>',
    ]

    # Top centered legend box
    leg_y = 26
    leg_items = list(styles.items())
    item_widths = [182, 134, 136]
    pad_left, pad_right = 18, 12
    total_leg_w = pad_left + sum(item_widths) + pad_right
    leg_x0 = (W - total_leg_w) / 2
    lines.append(
        f'  <rect x="{leg_x0:.1f}" y="{leg_y - 16:.1f}" width="{total_leg_w:.1f}" height="32" '
        f'rx="5" fill="#f9fafb" stroke="#d1d5db" stroke-width="1"/>'
    )
    cur_x = leg_x0 + pad_left
    for (name, st_cfg), iw in zip(leg_items, item_widths):
        dash_attr = f' stroke-dasharray="{st_cfg["dash"]}"' if st_cfg["dash"] else ""
        lines.append(
            f'  <line x1="{cur_x:.1f}" y1="{leg_y:.1f}" x2="{cur_x + 28:.1f}" y2="{leg_y:.1f}" '
            f'stroke="{st_cfg["color"]}" stroke-width="{st_cfg["lw"]}"{dash_attr}/>'
        )
        lines.append("  " + draw_marker(cur_x + 14, leg_y, st_cfg["shape"], st_cfg["color"], size=4.6))
        lines.append(
            f'  <text x="{cur_x + 36:.1f}" y="{leg_y + 4.5:.1f}" class="legend-text">{name}</text>'
        )
        cur_x += iw

    # Draw each panel
    for p in panels:
        x0 = p["x0"]
        y0 = margin_top
        ymin, ymax = p["ymin"], p["ymax"]

        def map_x(val: float) -> float:
            return x0 + (val - xmin) / (xmax - xmin) * panel_w

        def map_y(val: float) -> float:
            return y0 + (ymax - val) / (ymax - ymin) * panel_h

        # Panel frame
        lines.append(
            f'  <rect x="{x0}" y="{y0}" width="{panel_w}" height="{panel_h}" '
            f'fill="#ffffff" stroke="#9ca3af" stroke-width="1.1"/>'
        )

        # Panel title
        lines.append(
            f'  <text x="{x0 + panel_w / 2:.1f}" y="{y0 - 12}" text-anchor="middle" '
            f'class="panel-title">{p["title"]}</text>'
        )

        # Horizontal gridlines + Y ticks
        for yt in p["yticks"]:
            py = map_y(yt)
            lines.append(
                f'  <line x1="{x0}" y1="{py:.2f}" x2="{x0 + panel_w}" y2="{py:.2f}" '
                f'stroke="#d1d5db" stroke-width="0.9" stroke-dasharray="4,3"/>'
            )
            lines.append(
                f'  <line x1="{x0 - 5}" y1="{py:.2f}" x2="{x0}" y2="{py:.2f}" '
                f'stroke="#4b5563" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{x0 - 9}" y="{py + 4:.2f}" text-anchor="end" '
                f'class="tick-label">{yt:.2f}</text>'
            )

        # Vertical gridlines + X ticks
        for h in HORIZONS:
            px = map_x(h)
            lines.append(
                f'  <line x1="{px:.2f}" y1="{y0}" x2="{px:.2f}" y2="{y0 + panel_h}" '
                f'stroke="#e5e7eb" stroke-width="0.8" stroke-dasharray="4,3"/>'
            )
            lines.append(
                f'  <line x1="{px:.2f}" y1="{y0 + panel_h}" x2="{px:.2f}" y2="{y0 + panel_h + 5}" '
                f'stroke="#4b5563" stroke-width="1"/>'
            )
            lines.append(
                f'  <text x="{px:.2f}" y="{y0 + panel_h + 20}" text-anchor="middle" '
                f'class="tick-label">{h}</text>'
            )

        # Axis labels
        lines.append(
            f'  <text x="{x0 + panel_w / 2:.1f}" y="{y0 + panel_h + 43}" text-anchor="middle" '
            f'class="axis-label">Prediction horizon (s)</text>'
        )
        lines.append(
            f'  <text x="{x0 - 50}" y="{y0 + panel_h / 2:.1f}" text-anchor="middle" '
            f'class="axis-label" transform="rotate(-90 {x0 - 50} {y0 + panel_h / 2:.1f})">{p["ylabel"]}</text>'
        )

        # Plot error bars first (so curves & markers sit cleanly on top)
        for name, st_cfg in styles.items():
            means, stds = metrics[name][p["key"]]
            color = st_cfg["color"]
            dx = st_cfg["dx"]
            for h, m, s in zip(HORIZONS, means, stds):
                px = map_x(h + dx)
                py_hi = map_y(min(m + s, ymax))
                py_lo = map_y(max(m - s, ymin))
                cap = 3.5
                lines.append(
                    f'  <line x1="{px:.2f}" y1="{py_hi:.2f}" x2="{px:.2f}" y2="{py_lo:.2f}" '
                    f'stroke="{color}" stroke-width="1.35" stroke-opacity="0.72"/>'
                )
                lines.append(
                    f'  <line x1="{px - cap:.2f}" y1="{py_hi:.2f}" x2="{px + cap:.2f}" y2="{py_hi:.2f}" '
                    f'stroke="{color}" stroke-width="1.35" stroke-opacity="0.72"/>'
                )
                lines.append(
                    f'  <line x1="{px - cap:.2f}" y1="{py_lo:.2f}" x2="{px + cap:.2f}" y2="{py_lo:.2f}" '
                    f'stroke="{color}" stroke-width="1.35" stroke-opacity="0.72"/>'
                )

        # Plot polylines + markers
        for name, st_cfg in styles.items():
            means, _ = metrics[name][p["key"]]
            color = st_cfg["color"]
            dx = st_cfg["dx"]
            dash_attr = f' stroke-dasharray="{st_cfg["dash"]}"' if st_cfg["dash"] else ""
            pts = " ".join(f"{map_x(h + dx):.2f},{map_y(m):.2f}" for h, m in zip(HORIZONS, means))
            lines.append(
                f'  <polyline points="{pts}" fill="none" stroke="{color}" '
                f'stroke-width="{st_cfg["lw"]}" stroke-linejoin="round"{dash_attr}/>'
            )
            for h, m in zip(HORIZONS, means):
                lines.append("  " + draw_marker(map_x(h + dx), map_y(m), st_cfg["shape"], color))

    lines.append("</svg>")
    return "\n".join(lines) + "\n"


def main() -> None:
    metrics = load_metrics()
    svg_text = build_svg(metrics)

    svg_path = OUT_DIR / "model_comparison_auroc_brier.svg"
    png_path = OUT_DIR / "model_comparison_auroc_brier.png"
    pdf_path = OUT_DIR / "model_comparison_auroc_brier.pdf"

    svg_path.write_text(svg_text, encoding="utf-8")
    print(f"Wrote {svg_path}")

    if shutil.which("rsvg-convert"):
        subprocess.run(
            ["rsvg-convert", "--dpi-x=300", "--dpi-y=300", "-w", "2400", "-o", str(png_path), str(svg_path)],
            check=True,
        )
        print(f"Wrote {png_path}")
        subprocess.run(
            ["rsvg-convert", "-f", "pdf", "-o", str(pdf_path), str(svg_path)],
            check=True,
        )
        print(f"Wrote {pdf_path}")


if __name__ == "__main__":
    main()
