#!/usr/bin/env python3
"""Summarize and plot ProteInfer gas-vesicle-shell predictions by source group."""
from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
import statistics

import matplotlib.pyplot as plt


def read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--results", type=Path, required=True)
    args = parser.parse_args()
    mapping = read_csv(args.bundle / "sequence_mapping.csv")
    predictions = read_csv(args.results / "go_predictions.csv")
    if len(mapping) != len(predictions):
        raise ValueError("Mapping and predictions have different lengths")
    grouped = defaultdict(list)
    grouped_exact_novel = defaultdict(list)
    grouped_mf = defaultdict(list)
    grouped_mf_exact_novel = defaultdict(list)
    grouped_both = defaultdict(list)
    grouped_both_exact_novel = defaultdict(list)
    mf_runs = defaultdict(list)
    joint_runs = defaultdict(list)
    real_sequences = {row["sequence"] for row in mapping if row["kind"] == "real"}
    for source, pred in zip(mapping, predictions):
        if source["sequence_id"] != pred["sequence_id"] or source["sequence_sha256"] != pred["sequence_sha256"]:
            raise ValueError("Mapping/prediction mismatch")
        score = float(pred["gas_vesicle_shell"])
        mf_score = float(pred["structural_molecule_activity"])
        grouped[source["group"]].append(score)
        grouped_mf[source["group"]].append(mf_score)
        grouped_both[source["group"]].append(score >= .5 and mf_score >= .5)
        mf_runs[(source["group"], source["training_seed"], source["sampling_seed"])].append(mf_score)
        joint_runs[(source["group"], source["training_seed"], source["sampling_seed"])].append((score, mf_score))
        if source["kind"] != "real" and source["sequence"] not in real_sequences:
            grouped_exact_novel[source["group"]].append(score)
            grouped_mf_exact_novel[source["group"]].append(mf_score)
            grouped_both_exact_novel[source["group"]].append(score >= .5 and mf_score >= .5)
    order = ["real_train", "real_valid", "real_test", "AA-frequency baseline", "3-mer baseline", "LSTM", "VAE", "GAN",
             "conditional_scale2_Nostocales", "conditional_scale2_Oscillatoriales"]
    runs = read_csv(args.results / "per_run_summary.csv")
    summary = []
    for group in order:
        values = grouped[group]
        summary.append({"group": group, "n": len(values), "mean_score": statistics.fmean(values),
                        "median_score": statistics.median(values),
                        "fraction_ge_0_5": statistics.fmean(v >= .5 for v in values),
                        "fraction_ge_0_9": statistics.fmean(v >= .9 for v in values),
                        "n_exact_novel_vs_real": len(grouped_exact_novel[group]),
                        "exact_novel_fraction_ge_0_5": (statistics.fmean(v >= .5 for v in grouped_exact_novel[group])
                                                       if grouped_exact_novel[group] else ""),
                        "structural_activity_fraction_ge_0_5": statistics.fmean(v >= .5 for v in grouped_mf[group]),
                        "structural_activity_exact_novel_fraction_ge_0_5": (statistics.fmean(v >= .5 for v in grouped_mf_exact_novel[group])
                                                                         if grouped_mf_exact_novel[group] else ""),
                        "both_terms_fraction_ge_0_5": statistics.fmean(grouped_both[group]),
                        "both_terms_exact_novel_fraction_ge_0_5": (statistics.fmean(grouped_both_exact_novel[group])
                                                                 if grouped_both_exact_novel[group] else ""),
                        "independent_training_seeds": len({r["training_seed"] for r in runs if r["group"] == group and r["training_seed"]}),
                        "run_count": sum(r["group"] == group for r in runs)})
    with (args.results / "group_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(summary[0]))
        writer.writeheader()
        writer.writerows(summary)
    joint_rows = []
    for (group, train_seed, sample_seed), pairs in sorted(joint_runs.items()):
        joint_rows.append({"group": group, "training_seed": train_seed, "sampling_seed": sample_seed, "n": len(pairs),
                           "shell_fraction_ge_0_5": statistics.fmean(a >= .5 for a, _ in pairs),
                           "structural_activity_fraction_ge_0_5": statistics.fmean(b >= .5 for _, b in pairs),
                           "both_terms_fraction_ge_0_5": statistics.fmean(a >= .5 and b >= .5 for a, b in pairs)})
    with (args.results / "per_run_joint_summary.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(joint_rows[0]))
        writer.writeheader()
        writer.writerows(joint_rows)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    palette = ["#12456b"] * 3 + ["#9aaebd"] * 2 + ["#00a7a0"] * 3 + ["#9c69b2"] * 2
    xs = list(range(len(order)))
    ys = [100 * row["fraction_ge_0_5"] for row in summary]
    ax.bar(xs, ys, color=palette, width=.7, alpha=.88)
    for x, group in enumerate(order):
        selected = [r for r in runs if r["group"] == group]
        if len(selected) > 1:
            for j, run in enumerate(selected):
                offset = (j - (len(selected) - 1) / 2) * min(.12, .65 / max(1, len(selected) - 1))
                ax.plot(x + offset, 100 * float(run["shell_fraction_ge_0_5"]), "o", color="#172c3b", markersize=3.5, zorder=3)
    labels = ["Real train", "Real valid", "Real test", "AA freq.", "3-mer", "LSTM", "VAE", "GAN", "Cond. Nosto.", "Cond. Oscill."]
    ax.set_xticks(xs, labels, rotation=22, ha="right")
    ax.set_ylabel("Sequences with GO:0033172 score ≥ 0.5 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("ProteInfer prediction of gas-vesicle-shell annotation")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    for x, (y, row) in enumerate(zip(ys, summary)):
        ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.text(x, -9, f"n={row['n']}", ha="center", fontsize=7, clip_on=False)
    fig.text(.01, .01, "Dots: individual runs (not independent biological replicates). Predictions are not functional assays.", fontsize=8, color="#526272")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(args.results / "gas_vesicle_shell_prediction.png", dpi=200)
    fig.savefig(args.results / "gas_vesicle_shell_prediction.pdf")
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(12, 5.6))
    ys = [100 * row["structural_activity_fraction_ge_0_5"] for row in summary]
    ax.bar(xs, ys, color=palette, width=.7, alpha=.88)
    for x, group in enumerate(order):
        selected = [v for (g, _, _), v in mf_runs.items() if g == group]
        if len(selected) > 1:
            for j, values in enumerate(selected):
                offset = (j - (len(selected) - 1) / 2) * min(.12, .65 / max(1, len(selected) - 1))
                ax.plot(x + offset, 100 * statistics.fmean(v >= .5 for v in values), "o", color="#172c3b", markersize=3.5, zorder=3)
    ax.set_xticks(xs, labels, rotation=22, ha="right")
    ax.set_ylabel("Sequences with GO:0005198 score ≥ 0.5 (%)")
    ax.set_ylim(0, 108)
    ax.set_title("ProteInfer prediction of structural molecule activity")
    ax.grid(axis="y", alpha=.2)
    ax.set_axisbelow(True)
    for x, (y, row) in enumerate(zip(ys, summary)):
        ax.text(x, y + 1.5, f"{y:.0f}%", ha="center", va="bottom", fontsize=8)
        ax.text(x, -9, f"n={row['n']}", ha="center", fontsize=7, clip_on=False)
    fig.text(.01, .01, "Dots: individual runs (not independent biological replicates). Predictions are not functional assays.", fontsize=8, color="#526272")
    fig.tight_layout(rect=(0, .04, 1, 1))
    fig.savefig(args.results / "structural_activity_prediction.png", dpi=200)
    fig.savefig(args.results / "structural_activity_prediction.pdf")
    plt.close(fig)
    print("Wrote group_summary.csv and two prediction figures")


if __name__ == "__main__":
    main()
