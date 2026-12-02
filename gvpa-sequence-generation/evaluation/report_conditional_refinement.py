#!/usr/bin/env python3
"""Create optional-6 refinement report and static plots from saved CSV results."""
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import ARMS


def rows(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "runs/conditional_refinement_20261202")
    args = parser.parse_args()
    output = args.suite / "figures"
    output.mkdir(parents=True, exist_ok=True)
    analysis = args.suite / "analysis"
    summary = rows(analysis / "summary.csv")
    seeds = rows(analysis / "training_seed_results.csv")
    lookup = {(r["arm"], float(r["guidance"])): r for r in summary}
    meta = json.loads((analysis / "metadata.json").read_text())
    auditor = json.loads((analysis / "plm_auditor_validation.json").read_text())
    font = Path("/home/robin/.local/share/fonts/ke-ppt-cjk/NotoSansCJK-Regular.ttc")
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams["font.family"] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({"font.size": 10, "axes.unicode_minus": False, "axes.spines.top": False,
                         "axes.spines.right": False, "svg.fonttype": "none"})
    names = ["真实条件", "打乱条件", "无条件"]
    colors = ["#70B6C5", "#008D98"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.7))
    for ax, metric, title in zip(axes, ["kmer_target", "plm_target", "joint_pass"],
        ["k-mer 序列判别器", "ESM-2 序列判别器", "两判别器且家族且完整 core 且新颖"]):
        for j, scale in enumerate([1., 2.]):
            mean = [float(lookup[(arm, scale)][metric+"_mean"])*100 for arm in ARMS]
            std = [float(lookup[(arm, scale)][metric+"_sample_std"])*100 for arm in ARMS]
            centers = np.arange(3)+(j-.5)*.34
            ax.bar(centers, mean, width=.32, yerr=std, capsize=3, color=colors[j], label=f"scale={scale:.0f}"+(" 原解码" if scale == 1 else " 增强解码"))
            for center, arm in zip(centers, ARMS):
                values = [float(r[metric])*100 for r in seeds if r["arm"] == arm and float(r["guidance"]) == scale]
                ax.scatter(center+np.array([-.04,0,.04]), values, color="#153B50", s=15, zorder=5)
        if metric != "joint_pass":
            ax.axhline(50, linestyle="--", color="#72838A", linewidth=1)
        ax.set(xticks=range(3), xticklabels=names, ylim=(0,105 if metric != "joint_pass" else 23), title=title, ylabel="比例 (%)")
        ax.yaxis.grid(True, alpha=.15)
        ax.set_axisbelow(True)
    axes[0].legend(fontsize=8, loc="upper right")
    fig.suptitle("条件增强解码的收益与交叉核验", fontsize=16, color="#093A53")
    fig.text(.5,.01,"相同 checkpoint；固定72 aa；3个训练 seed × 3个采样 seed；先平均采样，再按训练 seed 报告标准差",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.93))
    for suffix in ["png","svg"]:
        fig.savefig(output/f"01_cross_auditor_controls.{suffix}",dpi=200,bbox_inches="tight",facecolor="white")
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(12.7,4.6))
    for ax, metric, title in zip(axes,["profile_pass","core_coverage_pass","strict_novel"],
        ["PF00741 家族通过率","训练集 core 双边覆盖通过率","相对全部165条真实序列的严格新颖率"]):
        for scale,color in zip([1.,2.],colors):
            values=[float(r[metric])*100 for r in seeds if r["arm"]=="conditional" and float(r["guidance"])==scale]
            mean=float(lookup[("conditional",scale)][metric+"_mean"])*100
            std=float(lookup[("conditional",scale)][metric+"_sample_std"])*100
            ax.bar(scale,mean,width=.55,color=color,yerr=std,capsize=4)
            ax.scatter(scale+np.array([-.06,0,.06]),values,color="#153B50",s=20,zorder=5)
            ax.text(scale,max(values+[mean+std])+2,f"{mean:.1f}%",ha="center")
        ax.set(xticks=[1,2],xticklabels=["原解码 scale=1","增强 scale=2"],ylim=(0,111 if metric!="strict_novel" else 45),title=title,ylabel="比例 (%)")
        ax.yaxis.grid(True,alpha=.15)
        ax.set_axisbelow(True)
    fig.suptitle("真实条件组的生成质量检查",fontsize=16,color="#093A53")
    fig.text(.5,.01,"Profile 通过不等于真实功能；完整 core 为训练集构建 HMM 的单 domain iE≤1e-3、序列和模型覆盖均≥80%",ha="center",fontsize=9)
    fig.tight_layout(rect=(0,.05,1,.93))
    for suffix in ["png","svg"]:
        fig.savefig(output/f"02_quality_and_novelty.{suffix}",dpi=200,bbox_inches="tight",facecolor="white")
    plt.close(fig)
    lines=["# 分类群条件生成改进结果","","日期：2026-12-02。本次只改变解码，不重训模型，不覆盖12月1日结果。来源条件仍为目级分类群。","",
        "## 结论","","固定增强强度 scale=2 后，k-mer 与 ESM-2 两种判别器均观察到条件一致率提高，负对照维持约50%。建议保留为探索性增强解码；不宣称物种或功能控制成功，也不宣称强度2为全局最优。","",
        "## 统一比较口径","","沿用真实/打乱/无条件三组各3个 checkpoint，比较 scale=1 与2。每个模型、解码强度、条件分别使用采样 seed 42、17、29，各100条，共10,800条。先在每个训练 seed 内对条件和采样 seed 等权平均，再对3个训练 seed 报告均值±样本标准差。不能把9个训练与采样组合当作9次独立重训。",
        "","增强 logits = 对立条件 logits + scale × (目标条件 logits − 对立条件 logits)。两个分支始终接收同一条已生成前缀，温度1.0、固定72 aa。scale=1/采样42逐条复现旧输出；无条件组切换强度和条件均不改变序列。","",
        "## 结果","","| 组别 | 强度 | k-mer一致率 | ESM-2一致率 | 家族Profile | 完整core覆盖 | 严格新颖 | 联合通过 |","|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in summary:
        cells=[r["arm"],r["guidance"]]
        for metric in ["kmer_target","plm_target","profile_pass","core_coverage_pass","strict_novel","joint_pass"]:
            cells.append(f"{float(r[metric+'_mean']):.1%} ± {float(r[metric+'_sample_std']):.1%}")
        lines.append("| "+" | ".join(cells)+" |")
    lines += ["","联合通过是“两种条件判别器一致 + PF00741 + 完整训练core覆盖 + 严格新颖”的交集，比12月1日的三项交集更严格，两个交集率不能直接比较。主图中两判别器各自一致率使用全部输出，不以另一个判别器筛样。",
        "","相较原解码，真实条件组的Profile与完整core通过率略降，严格新颖性提高。没有任何一个计算指标能证明气囊形成或表达功能。","",
        "## 判别器与独立性限制","",
        f"新增 ESM-2 判别器仅用63条真实 train 的残基均值表示，L2归一化后经 StandardScaler 和固定C=1的逻辑回归拟合。冻结历史test平衡准确率为{auditor['test']['balanced_accuracy']:.1%}，混淆矩阵为{auditor['test']['confusion_matrix']}（顺序念珠藻目/颤藻目）。valid只有颤藻目4条，其中仅1条预测正确，不据此调参。",
        "","63条条件 train 全在同一个 cluster95_component 内，因此同源组四折验证不可行，未用随机四折替代。相似性连通簇具有传递性，同簇不意味着任意两条都达到95% identity。原随机四折检查不能作为独立泛化证明。两个判别器共享标签数据，特征不同不等于统计独立。test只有13条且已在历史分析查看，不能称全新盲测。",
        "","这次只有采样分布变化，checkpoint 和 teacher-forced NLL 没变。不能将解码改进表述成模型重新学到了更好的条件似然。ESM-2不是功能预测器。","",
        "## 候选与图表","",
        f"scale=2真实条件组1,800条输出中，共{meta['n_candidates_condition_deduplicated']}条按条件精确去重的候选通过新的联合门槛；全局序列去重也是{meta['n_candidates_global_unique']}条。它们是计算筛选候选，不是验证后的蛋白。",
        "","- [交叉判别与负对照图](../figures/01_cross_auditor_controls.png)","- [质量与新颖性图](../figures/02_quality_and_novelty.png)",
        "- [候选FASTA](refined_candidates.fasta)","- [逐条指标](per_sequence_metrics.csv)","- [固定协议](../protocol.json)",""]
    (analysis/"refinement_report.md").write_text("\n".join(lines),encoding="utf-8")
    print("Saved report and two PNG/SVG figures.")


if __name__ == "__main__":
    main()
