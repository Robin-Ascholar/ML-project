#!/usr/bin/env python3
"""Plot optional-6 measurements without substituting illustrative numbers."""
from __future__ import annotations

import argparse
import csv
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import ARMS, CONDITIONS, assignments

COLORS = ("#008D9A", "#72A7C4", "#B8C6CF")
LABELS = ("真实条件", "打乱条件", "无条件")


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def save(fig, output, name):
    fig.savefig(output / f"{name}.png", dpi=220, bbox_inches="tight", facecolor="white")
    fig.savefig(output / f"{name}.svg", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "runs/conditional_generation_20261201")
    args = parser.parse_args()
    analysis = args.suite / "analysis"
    output = args.suite / "figures"
    output.mkdir(parents=True, exist_ok=True)
    font = Path("/home/robin/.local/share/fonts/ke-ppt-cjk/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "font.size": 11, "svg.fonttype": "none"})
    summary = {r["arm"]: r for r in read_csv(analysis / "summary.csv")}
    seeds = read_csv(analysis / "training_seed_results.csv")
    metrics = ("target_agreement", "profile_rate", "family_target_novel_rate")
    titles = ("请求条件与序列判别器一致率", "GvpA 家族 Profile 通过率", "家族 ∩ 条件一致 ∩ 严格新颖")
    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.5))
    for ax, metric, title in zip(axes, metrics, titles):
        means = [float(summary[a][metric + "_mean"]) * 100 for a in ARMS]
        stds = [float(summary[a][metric + "_sample_std"]) * 100 for a in ARMS]
        ax.bar(range(3), means, yerr=stds, capsize=4, color=COLORS, width=.62, alpha=.85)
        for i, arm in enumerate(ARMS):
            values = [float(r[metric]) * 100 for r in seeds if r["arm"] == arm]
            ax.scatter(i + np.array([-.08, 0, .08]), values, s=24, color="#123C54", zorder=5)
            ax.text(i, max(values + [means[i] + stds[i]]) + 3, f"{means[i]:.1f}%", ha="center", fontsize=10)
        if metric == "target_agreement":
            ax.axhline(50, color="#72838A", linestyle="--", linewidth=1)
        ax.set(xticks=range(3), xticklabels=LABELS, ylim=(0, 112 if metric == "profile_rate" else 100), title=title, ylabel="比例 (%)")
        ax.yaxis.grid(True, alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("选做6：分类群条件带来有限、可复现的控制效应", fontsize=16, color="#083C59")
    fig.text(.5, .01, "3个训练 seed；每 seed 每条件100条；点=单个 seed，误差线=样本标准差；统一强制72 aa", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save(fig, output, "01_condition_controls_and_quality")

    fig, axes = plt.subplots(1, 3, figsize=(13.3, 4.6))
    for ax, metric, title, factor, ylabel in [
        (axes[0], "paired_prob_change", "切换条件后的序列判别概率变化", 100, "P(颤藻目) 变化 (百分点)"),
        (axes[1], "paired_hamming", "同一随机流下的残基改变比例", 100, "配对序列 Hamming 距离 (%)"),
        (axes[2], "test_nll_margin_macro", "真实留出序列的条件似然差", 1, "NLL(交换条件) − NLL(真实条件)")]:
        for i, arm in enumerate(ARMS):
            values = [float(r[metric]) * factor for r in seeds if r["arm"] == arm]
            mean = float(summary[arm][metric + "_mean"]) * factor
            std = float(summary[arm][metric + "_sample_std"]) * factor
            ax.errorbar(i, mean, yerr=std, fmt="o", color=COLORS[i], capsize=5, markersize=8)
            ax.scatter(i + np.array([-.09, 0, .09]), values, color="#123C54", s=24, zorder=5)
        ax.axhline(0, color="#72838A", linestyle="--", linewidth=1)
        ax.set(xticks=range(3), xticklabels=LABELS, title=title, ylabel=ylabel)
        ax.yaxis.grid(True, alpha=.15)
    fig.suptitle("条件作用核验：固定随机流 + 真实序列的条件交换", fontsize=16, color="#083C59")
    fig.text(.5, .01, "生成长度固定72 aa；NLL按两分类群等权宏平均；test仅13条（3/10），结果属探索性证据", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .93))
    save(fig, output, "02_paired_switch_and_heldout_likelihood")

    # Choose features from real TRAIN coefficients, never from generated outcome.
    feature_rows = read_csv(analysis / "train_only_discriminative_kmers.csv")
    feature_sets = [[r["kmer"] for r in feature_rows if r["condition"] == c][:4] for c in CONDITIONS]
    real = [r for r in assignments() if r["split"] == "train" and r["condition_id"] >= 0]
    generated = [r for r in read_csv(analysis / "per_sequence_metrics.csv") if r["arm"] == "conditional"]
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.7))
    for ax, features, condition in zip(axes, feature_sets, CONDITIONS):
        x = np.arange(len(features))
        for group, (records, label, color, hatch) in enumerate([
            ([r for r in real if r["condition"] == CONDITIONS[0]], "真实 train / 念珠藻目", "#008D9A", None),
            ([r for r in real if r["condition"] == CONDITIONS[1]], "真实 train / 颤藻目", "#247DB1", None),
            ([r for r in generated if r["condition"] == CONDITIONS[0]], "真实条件生成 / 念珠藻目", "#8FD4D5", "//"),
            ([r for r in generated if r["condition"] == CONDITIONS[1]], "真实条件生成 / 颤藻目", "#AFC9E8", "//")]):
            values = [100 * np.mean([feature in r["sequence"] for r in records]) for feature in features]
            ax.bar(x + (group - 1.5) * .19, values, width=.18, label=label, color=color, hatch=hatch)
        ax.set(xticks=x, xticklabels=features, ylim=(0, 110), ylabel="含该 k-mer 的序列比例 (%)", title=f"真实 train 判别特征：{condition}")
        ax.yaxis.grid(True, alpha=.15)
        ax.set_axisbelow(True)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=9, loc="upper center", bbox_to_anchor=(.5, .88), ncol=2)
    fig.suptitle("描述性解释：条件影响部分分类群相关局部模式", fontsize=16, color="#083C59")
    fig.text(.5, .01, "特征按真实 train 的逻辑回归系数预选；生成数据合并3个 seed；与判别器相关，非独立生物学验证", ha="center", fontsize=10)
    fig.tight_layout(rect=(0, .05, 1, .77))
    save(fig, output, "03_train_selected_kmer_patterns")
    print(f"Saved three figures (PNG + SVG) to {output}")


if __name__ == "__main__":
    main()
