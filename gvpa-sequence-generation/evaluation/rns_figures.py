"""Portable, dependency-free static SVG figures for the RNS experiment."""
from __future__ import annotations

from collections import defaultdict
from html import escape
from pathlib import Path
from typing import Any

import numpy as np


COLORS = {"lstm": "#2374ab", "vae": "#e58c21", "gan": "#c94c4c", "real": "#23313e", "baseline": "#7c8590", "control": "#8254a5"}
METRIC_COLORS = {"rns": "#2374ab", "nearest_train_cosine": "#e58c21", "aa_composition_l1": "#8254a5", "profile_failure": "#c94c4c"}


class SVG:
    def __init__(self, width: int, height: int, title: str, subtitle: str = ""):
        self.width, self.height = width, height
        self.items = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
                      '<style>text{font-family:Arial,"Microsoft YaHei",sans-serif;fill:#23313e} .small{font-size:12px}</style>',
                      f'<rect width="{width}" height="{height}" fill="white"/>']
        self.text(28, 32, title, size=22, weight="bold")
        if subtitle:
            self.text(28, 54, subtitle, size=12, fill="#627382")

    def text(self, x, y, value, size=13, weight="normal", fill="#23313e", anchor="start"):
        self.items.append(f'<text x="{x:.2f}" y="{y:.2f}" font-size="{size}" font-weight="{weight}" fill="{fill}" text-anchor="{anchor}">{escape(str(value))}</text>')

    def rect(self, x, y, w, h, fill, stroke="none", opacity=1):
        self.items.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{max(0,w):.2f}" height="{max(0,h):.2f}" fill="{fill}" stroke="{stroke}" opacity="{opacity}"/>')

    def line(self, x1, y1, x2, y2, stroke="#d9e2e8", dash=""):
        self.items.append(f'<line x1="{x1:.2f}" y1="{y1:.2f}" x2="{x2:.2f}" y2="{y2:.2f}" stroke="{stroke}" stroke-dasharray="{dash}"/>')

    def circle(self, x, y, radius, fill, opacity=.65):
        self.items.append(f'<circle cx="{x:.2f}" cy="{y:.2f}" r="{radius}" fill="{fill}" opacity="{opacity}"/>')

    def save(self, path):
        path.write_text("\n".join(self.items + ['</svg>']), encoding="utf-8")


def short(label: str) -> str:
    return label.replace(" / sample seed ", " / s").replace("control_", "").replace("AA-frequency baseline", "AA baseline").replace("3-mer baseline", "3-mer")


def build_figures(output: Path, rows: list[dict[str, Any]], groups: list[dict[str, Any]], stress: list[dict[str, Any]], sensitivity: list[dict[str, Any]], metadata: dict[str, Any]):
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    svg = SVG(1100, 820, "Paired perturbation stress test: held-out test parents",
              "Higher AUROC = stronger separation of artificial perturbations; bars are source-parent bootstrap 95% intervals.")
    controls = list(dict.fromkeys(r["control"] for r in stress))
    metrics = list(METRIC_COLORS)
    for panel, control in enumerate(controls):
        x0 = 35 + (panel % 2) * 540
        y0 = 105 + (panel // 2) * 325
        svg.text(x0, y0, control, size=16, weight="bold")
        left, width = x0 + 205, 275
        for tick in [0, .25, .5, .75, 1]:
            svg.line(left + tick * width, y0 + 15, left + tick * width, y0 + 218, dash="4,3" if tick == .5 else "")
            svg.text(left + tick * width, y0 + 240, tick, anchor="middle", size=11)
        for j, metric in enumerate(metrics):
            row = next(r for r in stress if r["split"] == "test" and r["control"] == control and r["metric"] == metric)
            y = y0 + 40 + j * 47
            svg.text(x0, y + 5, metric, size=12)
            svg.line(left + width * row["parent_bootstrap_q025"], y, left + width * row["parent_bootstrap_q975"], y, stroke=METRIC_COLORS[metric])
            svg.circle(left + width * row["auroc"], y, 5, METRIC_COLORS[metric], 1)
            svg.text(left + width + 7, y + 4, f"{row['auroc']:.3f}", size=11)
    svg.text(30, 785, "13 test parents; three perturbation replicas per parent. Controls are not experimentally established non-functional proteins.", size=12)
    svg.save(directory / "01_test_stress_auc.svg")

    generated = [r for r in rows if r["split"] == "generated" and r["kind"] != "baseline"]
    svg = SVG(1100, 710, "Two-axis audit: family distance versus random-neighbour fraction",
              "Distance-only candidates remain unresolved; RNS is not a function probability. Primary k=10, background 1:1, seed=17.")
    left, top, width, height = 95, 105, 760, 500
    max_x = max(.05, max(r["nearest_train_cosine"] for r in generated) * 1.05)
    def scaled_x(value):
        return left + np.log1p(value / .005) / np.log1p(max_x / .005) * width
    cal = metadata["calibration"]
    for tick in [v for v in [0, .005, .01, .02, .05, .1, .2, .5] if v <= max_x]:
        x = scaled_x(tick)
        svg.line(x, top, x, top + height)
        svg.text(x, top + height + 25, f"{tick:.3f}", anchor="middle", size=12)
    for tick in np.linspace(0, 1, 6):
        y = top + height * (1 - tick)
        svg.line(left, y, left + width, y)
        svg.text(left - 15, y + 4, f"{tick:.1f}", anchor="end", size=12)
    svg.line(scaled_x(cal["distance_cosine_threshold"]), top, scaled_x(cal["distance_cosine_threshold"]), top + height, "#111111", "6,4")
    y_threshold = top + height * (1 - cal["rns_threshold"])
    svg.line(left, y_threshold, left + width, y_threshold, "#111111", "6,4")
    for r in generated:
        svg.circle(scaled_x(r["nearest_train_cosine"]), top + height * (1 - r["rns"]), 3, COLORS[r["kind"]], .48)
    for j, kind in enumerate(["lstm", "vae", "gan"]):
        svg.circle(900, 135 + j * 32, 5, COLORS[kind], 1)
        svg.text(915, 140 + j * 32, kind.upper())
    for r in rows:
        if r["kind"] == "real" and r["split"] in {"valid", "test"}:
            x, y = scaled_x(r["nearest_train_cosine"]), top + height * (1 - r["rns"])
            svg.line(x - 4, y, x + 4, y, "#111111")
            svg.line(x, y - 4, x, y + 4, "#111111")
    svg.line(895, 231, 905, 231, "#111111")
    svg.line(900, 226, 900, 236, "#111111")
    svg.text(915, 236, "Real valid/test")
    svg.text(95, 675, "Nearest train cosine distance; log1p(distance / 0.005) display, all points shown", size=13)
    svg.text(95, 82, "RNS (larger = more random-background neighbours)", size=13)
    svg.save(directory / "02_distance_rns_joint.svg")

    svg = SVG(1150, 103 + len(groups) * 31, "Profile agreement does not replace an embedding audit",
              "Rates use empirical valid-only 95th-percentile thresholds. Actual real-test rates are shown, not forced to zero.")
    x0, chart_width = 460, 590
    for tick in [0, .25, .5, .75, 1]:
        x = x0 + tick * chart_width
        svg.line(x, 78, x, 85 + len(groups) * 31)
        svg.text(x, 75, f"{tick:.0%}", anchor="middle", size=11)
    for j, row in enumerate(groups):
        y = 102 + j * 31
        svg.text(20, y + 4, short(row["group"]), size=12)
        svg.rect(x0, y - 9, row["distance_alert_rate"] * chart_width, 8, "#e58c21", opacity=.8)
        svg.rect(x0, y + 1, row["rns_alert_rate"] * chart_width, 8, "#2374ab", opacity=.8)
        svg.text(1065, y + 4, f"{row['profile_hit_rate']:.0%}", size=12)
    svg.text(20, 78, "Orange: distance alert   Blue: RNS alert", size=12)
    svg.text(1065, 75, "Profile", size=12)
    svg.save(directory / "03_group_alert_rates.svg")

    gen_groups = [g["group"] for g in groups if " / sample seed " in g["group"]]
    configurations = sorted({(r["random_to_natural_ratio"], r["background_seed"], r["k"]) for r in sensitivity})
    svg = SVG(1260, 180 + 43 * len(gen_groups), "RNS sensitivity to k, background seed and random-bank proportion",
              "Cell values are group mean RNS. Absolute values across bank ratios are not directly comparable probabilities.")
    x0, cell = 235, 54
    lookup = {(r["group"], r["random_to_natural_ratio"], r["background_seed"], r["k"]): r for r in sensitivity}
    for col, (ratio, seed, k) in enumerate(configurations):
        x = x0 + col * cell
        svg.text(x + cell / 2, 92, f"r{ratio}", anchor="middle", size=11)
        svg.text(x + cell / 2, 108, f"s{seed}", anchor="middle", size=11)
        svg.text(x + cell / 2, 124, f"k{k}", anchor="middle", size=11)
    for i, group in enumerate(gen_groups):
        y = 140 + i * 43
        svg.text(20, y + 25, short(group), size=13)
        for col, (ratio, seed, k) in enumerate(configurations):
            value = lookup[(group, ratio, seed, k)]["rns_mean"]
            color = f"rgb({int(240-130*value)},{int(246-100*value)},{int(250-55*value)})"
            svg.rect(x0 + col * cell, y, cell - 2, 39, color)
            svg.text(x0 + col * cell + cell / 2, y + 24, f"{value:.2f}", anchor="middle", size=12)
    svg.save(directory / "04_rns_sensitivity.svg")
