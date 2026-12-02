#!/usr/bin/env python3
"""Create final scientific charts from the saved closure-analysis CSV files."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fasta import read_fasta

COLORS = {"LSTM": "#1677B8", "VAE": "#17B6A5", "GAN": "#8E6EB5"}
NAVY = "#153D63"


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def style(axis):
    axis.spines[["top", "right"]].set_visible(False)
    axis.grid(axis="y", alpha=0.2)
    axis.set_axisbelow(True)


def save(fig, path):
    fig.savefig(path, dpi=240, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis", default="runs/closure_20261125/final_analysis")
    args = parser.parse_args()
    analysis = Path(args.analysis)
    output = analysis / "figures"
    output.mkdir(parents=True, exist_ok=True)
    font = Path("/home/robin/.local/share/fonts/ke-ppt-cjk/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "DejaVu Sans"], "axes.unicode_minus": False, "text.color": NAVY, "axes.labelcolor": NAVY, "font.size": 10})
    rows = read_csv(analysis / "training_seed_results.csv")
    summaries = {r["model"]: r for r in read_csv(analysis / "training_seed_summary.csv")}
    models = ["LSTM", "VAE", "GAN"]
    seeds = [42, 7, 123]
    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (metric, title, percent) in zip(axes.flat, [
        ("profile_hit_rate", "PF00741 家族通过率 ↑", True),
        ("strict_novelty", "严格新颖率 ↑", True),
        ("embedding_outlier_rate", "ESM-2 离群率 ↓", True),
        ("joint_rate", "预先固定规则的联合通过率 ↑", True),
    ]):
        scale = 100 if percent else 1
        means = [float(summaries[m][f"{metric}_mean"]) * scale for m in models]
        errors = [float(summaries[m][f"{metric}_sample_std"]) * scale for m in models]
        ax.bar(models, means, yerr=errors, capsize=5, color=[COLORS[m] for m in models], alpha=0.8, width=0.55)
        for i, model in enumerate(models):
            values = [float(r[metric]) * scale for r in rows if r["model"] == model]
            ax.scatter(i + np.array([-0.09, 0, 0.09]), values, color=NAVY, s=20, zorder=5)
        ax.set_ylim(0, 112)
        ax.set_ylabel("比例（%）")
        ax.set_title(title)
        style(ax)
    fig.suptitle("独立训练稳定性：三个训练 seed，固定生成 seed=42", fontsize=16, fontweight="bold")
    fig.text(0.5, 0.01, "柱为均值，误差线为样本标准差，圆点为每次训练；每个 run 原始生成 100 条。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, output / "01_training_seed_stability.png")

    fig, axes = plt.subplots(2, 2, figsize=(11, 7))
    for ax, (metric, title, scale) in zip(axes.flat, [
        ("profile_hit_rate", "家族通过率 ↑", 100),
        ("strict_novelty", "严格新颖率 ↑", 100),
        ("embedding_outlier_rate", "嵌入离群率 ↓", 100),
        ("joint_rate", "联合通过率 ↑", 100),
    ]):
        for seed, color in zip(seeds, ["#1677B8", "#17B6A5", "#8E6EB5"]):
            values = [float(next(r for r in rows if r["model"] == model and int(r["training_seed"]) == seed)[metric]) * scale for model in ["LSTM_blue_budget", "LSTM_aux_budget"]]
            ax.plot([0, 1], values, "o-", color=color, label=f"train seed {seed}", alpha=0.85)
        ax.set_xticks([0, 1], ["仅蓝藻\n预算匹配", "辅助+蓝藻\n预算匹配"])
        ax.set_xlim(-0.2, 1.2)
        ax.set_ylim(0, 105)
        ax.set_title(title)
        ax.set_ylabel("比例（%）")
        style(ax)
    axes[0, 0].legend(frameon=False, fontsize=8)
    fig.suptitle("LSTM 辅助数据对照：相同前阶段与微调更新预算", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "每组前阶段 560 次更新 + 微调 150 次更新；三组连线对应配对训练 seed。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.04, 1, 0.94))
    save(fig, output / "02_matched_budget_pretraining_ablation.png")

    fig, ax = plt.subplots(figsize=(11, 5.5))
    fields = ["n_generated", "valid_count", "valid_profile_count", "valid_profile_novel_count", "joint_count", "joint_plus_hydrophobic_count", "coverage_reviewed_count"]
    labels = ["原始生成", "合法/长度", "+Profile", "+严格新颖", "+嵌入兼容", "+疏水筛选", "+域覆盖复核*"]
    for model in models:
        values = np.array([[float(r[f]) for f in fields] for r in rows if r["model"] == model])
        ax.plot(labels, values.mean(axis=0), "o-", color=COLORS[model], label=model, linewidth=2)
        ax.fill_between(np.arange(len(fields)), values.min(axis=0), values.max(axis=0), color=COLORS[model], alpha=0.12)
    ax.set_ylim(0, 106)
    ax.set_ylabel("每 100 条原始输出中的保留数")
    ax.set_title("联合筛选逐步保留率", fontsize=15, fontweight="bold")
    ax.legend(frameon=False)
    style(ax)
    fig.text(0.5, 0.01, "线为三个训练 seed 的均值，阴影为范围；*最后一步为发现片段重排后的探索性复核。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 1))
    save(fig, output / "03_joint_screen_retention.png")

    per_rows = read_csv(analysis / "per_sequence_joint_screen.csv")
    fig, ax = plt.subplots(figsize=(10, 6))
    for model in models:
        for profile, marker in [("True", "o"), ("False", "x")]:
            group = [r for r in per_rows if r["model"] == model and r["profile_hit"] == profile]
            if group:
                ax.scatter([float(r["nearest_real_identity"]) for r in group], [float(r["embedding_distance"]) for r in group], s=20, alpha=0.55, color=COLORS[model], marker=marker, label=f"{model} / {'profile pass' if profile == 'True' else 'profile fail'}")
    ax.axhline(0.14885225892066956, color="#64748B", linestyle="--", label="固定嵌入阈值")
    ax.axvline(0.95, color="#64748B", linestyle=":")
    ax.set_xlabel("满足双边 coverage≥0.8 的最近真实 identity（无满足者回退为未约束近邻）")
    ax.set_ylabel("到真实训练集的最近 ESM-2 距离 ↓")
    ax.set_title("候选审查：高 profile 与低嵌入距离并不等价", fontsize=14, fontweight="bold")
    ax.legend(frameon=False, fontsize=8, ncol=2)
    style(ax)
    fig.tight_layout()
    save(fig, output / "04_profile_and_embedding_cases.png")
    plot_alignments(analysis, output)
    print(f"Wrote five charts to {output}")


def strict_alignment(query, target):
    n, m = len(query), len(target)
    scores = np.zeros((n + 1, m + 1), dtype=int)
    moves = np.zeros((n + 1, m + 1), dtype=np.uint8)
    scores[:, 0] = np.arange(n + 1) * -2
    scores[0, :] = np.arange(m + 1) * -2
    moves[1:, 0], moves[0, 1:] = 1, 2
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            options = [scores[i - 1, j - 1] + (2 if query[i - 1] == target[j - 1] else -1), scores[i - 1, j] - 2, scores[i, j - 1] - 2]
            moves[i, j] = int(np.argmax(options))
            scores[i, j] = max(options)
    a, b = [], []
    i, j = n, m
    while i or j:
        move = moves[i, j]
        if move == 0:
            a.append(query[i - 1]); b.append(target[j - 1]); i -= 1; j -= 1
        elif move == 1:
            a.append(query[i - 1]); b.append("-"); i -= 1
        else:
            a.append("-"); b.append(target[j - 1]); j -= 1
    return "".join(reversed(a)), "".join(reversed(b))


def plot_alignments(analysis, output):
    rows = read_csv(analysis / "coverage_reviewed_representatives.csv")
    selected = []
    for model in COLORS:
        group = [r for r in rows if r["model"] == model]
        if group:
            selected.append(group[0])
    if not selected:
        fig, axis = plt.subplots(figsize=(10, 3))
        axis.axis("off")
        axis.text(0.5, 0.5, "本轮没有通过额外 core 覆盖复核的代表候选。", ha="center", va="center", fontsize=16)
        save(fig, output / "05_representative_alignments.png")
        return
    real = {r.record_id: r.sequence for r in read_fasta(ROOT / "data/processed/dataset_v1/all.fasta")}
    fig, axes = plt.subplots(len(selected), 1, figsize=(16, 2 * len(selected)), squeeze=False)
    for axis, row in zip(axes.flat, selected):
        generated, reference = strict_alignment(row["sequence"], real[row["nearest_real_id"]])
        axis.set_xlim(-7, len(generated) + 1)
        axis.set_ylim(-0.4, 2.3)
        axis.axis("off")
        axis.set_title(f"{row['model']} | {row['uid']} | nearest identity={float(row['nearest_real_identity']):.3f} | embedding distance={float(row['embedding_distance']):.3f}", loc="left", fontsize=10)
        axis.text(-6.8, 1.2, "Real", fontsize=9, va="center")
        axis.text(-6.8, 0.4, "Gen.", fontsize=9, va="center")
        for i, (a, b) in enumerate(zip(reference, generated)):
            color = "#153D63" if a == b else "#C96A24"
            for char, y in [(a, 1.2), (b, 0.4)]:
                axis.text(i, y, char, family="DejaVu Sans Mono", fontsize=9, ha="center", va="center", color=color, bbox=dict(facecolor="#E6F5F5" if a == b else "#FFF0E3", edgecolor="none", boxstyle="square,pad=0.12"))
    fig.suptitle("通过额外域覆盖复核的代表候选与真实近邻比对", fontsize=15, fontweight="bold")
    fig.text(0.5, 0.01, "蓝色：一致位点；橙色：替换或插入/缺失。代表样本仅用于展示，不构成功能验证。", ha="center", fontsize=9)
    fig.tight_layout(rect=(0, 0.05, 1, 0.92))
    save(fig, output / "05_representative_alignments.png")


if __name__ == "__main__":
    main()
