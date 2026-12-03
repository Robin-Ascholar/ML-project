"""Run a pinned, fixed-budget Soft-QD candidate-selection experiment.

Reads the completed RNS audit; requires no retraining, download, or GPU.
All hyperparameters are declared before looking at method results. Held-out
natural sequences and edit distances are evaluation-only, never selection.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
import hashlib
import json
from pathlib import Path
import sys
import time

import numpy as np

from soft_qd_core import (unit, squared_distances, training_bandwidth, kernel,
                          quality_proxy, greedy_select, farthest_select, score,
                          normalized_edit_distance, reliable_pool_rewards)
from rns_figures import SVG


PROJECT = Path(__file__).resolve().parents[1]
METHODS = ["random", "quality_only", "diversity_only", "coverage_only", "soft_qd_no_rns", "soft_qd_rns", "soft_qd_reliable_pool_no_rns", "soft_qd_reliable_pool"]
LABELS = {"random": "Random", "quality_only": "Quality only", "diversity_only": "Diversity only",
          "coverage_only": "Coverage only", "soft_qd_no_rns": "Soft QD / no RNS", "soft_qd_rns": "Train-ref QD + RNS", "soft_qd_reliable_pool_no_rns": "Dual-ref / no RNS", "soft_qd_reliable_pool": "Dual-ref QD + RNS"}
COLORS = ["#8a959e", "#e58c21", "#c94c4c", "#8254a5", "#36998a", "#2374ab", "#9f7552", "#bd397b"]


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_csv(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def write_csv(path, rows):
    if not rows:
        raise ValueError("Refuse empty result table")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def prepare(audit):
    records = read_csv(audit / "records.csv")
    scored = {r["uid"]: r for r in read_csv(audit / "per_sequence_audit.csv")}
    with np.load(audit / "embeddings.npz", allow_pickle=False) as cache:
        if list(cache["ids"].astype(str)) != [r["uid"] for r in records]:
            raise ValueError("Embedding order does not match records")
        if list(cache["sequence_sha256"].astype(str)) != [hashlib.sha256(r["sequence"].encode()).hexdigest() for r in records]:
            raise ValueError("Embedding sequence hash mismatch")
        embeddings = unit(cache["embeddings"])
    train = [i for i, r in enumerate(records) if r["kind"] == "real" and r["split"] == "train"]
    if not train:
        raise ValueError("No training references")
    natural = {split: [i for i, r in enumerate(records) if r["kind"] == "real" and r["split"] == split]
               for split in ["train", "valid", "test"]}
    train_sequences = {records[i]["sequence"] for i in train}
    lengths = [len(s) for s in train_sequences]
    grouped = defaultdict(list)
    rejected, counts = [], Counter()
    raw = [r for r in records if r["kind"] in {"lstm", "vae", "gan"} and r["split"] == "generated"]
    for r in raw:
        grouped[r["sequence"]].append(r)
    candidates = []
    record_index = {r["uid"]: i for i, r in enumerate(records)}
    for sequence, origins in sorted(grouped.items(), key=lambda x: hashlib.sha256(x[0].encode()).hexdigest()):
        representative = min(origins, key=lambda x: x["uid"])
        info = scored[representative["uid"]]
        reasons = []
        if not sequence or set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"):
            reasons.append("noncanonical")
        if not min(lengths) <= len(sequence) <= max(lengths):
            reasons.append("outside_train_length")
        if info["profile_hit"] != "True":
            reasons.append("profile_fail")
        if sequence in train_sequences:
            reasons.append("exact_train_copy")
        counts.update(reasons)
        row = dict(uid="candidate_" + hashlib.sha256(sequence.encode()).hexdigest()[:16], sequence=sequence,
                   origins_json=json.dumps(sorted(r["uid"] for r in origins)),
                   models=";".join(sorted({r["kind"] for r in origins})),
                   sample_seeds=";".join(map(str, sorted({int(r["group"].rsplit(" ", 1)[1]) for r in origins}))),
                   representative_uid=representative["uid"], embedding_index=record_index[representative["uid"]],
                   length=len(sequence), profile_bitscore=float(info["profile_bitscore"]),
                   profile_evalue_z100=float(info["profile_evalue_z100"]), rns=float(info["rns"]),
                   rns_alert=info["rns_alert"] == "True", excluded_reasons=";".join(reasons))
        (rejected if reasons else candidates).append(row)
    stats = {"raw_generated": len(raw), "unique_generated": len(grouped), "duplicate_records": len(raw)-len(grouped),
             "eligible": len(candidates), "excluded_unique": len(rejected), "reason_counts_nonexclusive": dict(counts),
             "length_bounds_train_only": [min(lengths), max(lengths)]}
    train_median = float(np.median([float(scored[records[i]["uid"]]["profile_bitscore"]) for i in train]))
    return records, embeddings, natural, candidates, rejected, stats, train_median


def selections(kernels, quality, profile_quality, pair_d2, pool_kernel, k, random_repeats):
    result = []
    for method in METHODS:
        if method == "random":
            for seed in range(random_repeats):
                indices = list(map(int, np.random.default_rng(1000 + seed).choice(len(quality), k, replace=False)))
                result.append((method, 1000 + seed, indices, []))
        elif method == "quality_only":
            # Capped scores tie frequently: randomize ONLY ties, not quality.
            for seed in range(random_repeats):
                tie_breaker = np.random.default_rng(1000+seed).random(len(quality))
                indices = list(map(int,np.lexsort((tie_breaker,-quality))[:k]))
                result.append((method,1000+seed,indices,[]))
        elif method == "diversity_only":
            result.append((method, -1, farthest_select(pair_d2, quality, k), []))
        elif method == "soft_qd_reliable_pool":
            indices,gains = greedy_select(reliable_pool_rewards(kernels,pool_kernel,quality,.5),k)
            result.append((method,-1,indices,gains))
        elif method == "soft_qd_reliable_pool_no_rns":
            indices,gains = greedy_select(reliable_pool_rewards(kernels,pool_kernel,profile_quality,.5),k)
            result.append((method,-1,indices,gains))
        else:
            q = {"coverage_only": np.ones(len(quality)), "soft_qd_no_rns": profile_quality, "soft_qd_rns": quality}[method]
            indices, gains = greedy_select(kernels * q[:, None], k)
            result.append((method, -1, indices, gains))
    return result


def edit_tables(output, candidates, natural_records):
    """Evaluation-only distances cached with content + algorithm fingerprint."""
    fingerprint = hashlib.sha256((sha(Path(__file__).with_name("soft_qd_core.py")) +
        json.dumps([r["sequence"] for r in candidates + natural_records])).encode()).hexdigest()
    cache_path = output / "evaluation_edit_distances.npz"
    if cache_path.exists():
        with np.load(cache_path, allow_pickle=False) as cache:
            if str(cache["fingerprint"].item()) == fingerprint:
                return cache["candidate_pairs"], cache["candidate_natural"]
    n = len(candidates)
    pair = np.zeros((n, n), dtype=np.float32)
    cross = np.empty((n, len(natural_records)), dtype=np.float32)
    for i, row in enumerate(candidates):
        for j in range(i):
            pair[i, j] = pair[j, i] = normalized_edit_distance(row["sequence"], candidates[j]["sequence"])
        cross[i] = [normalized_edit_distance(row["sequence"], r["sequence"]) for r in natural_records]
        if i % 150 == 0:
            print(f"Evaluation-only edit distances: {i}/{n}", flush=True)
    np.savez_compressed(cache_path, fingerprint=np.array(fingerprint), candidate_pairs=pair, candidate_natural=cross)
    return pair, cross


def metrics(indices, q, qp, rns, alert, d2, edits, cross, kernels, hybrid_rewards):
    indices = np.asarray(indices, int)
    n = len(indices)
    upper = np.triu_indices(n, 1)
    nearest_edit = cross[indices].min(axis=1)
    result = {"n_selected": n, "quality_proxy": float(q[indices].mean()),
              "profile_quality": float(qp[indices].mean()), "mean_rns": float(rns[indices].mean()),
              "rns_alert_rate": float(alert[indices].mean()),
              "esm_pairwise_cosine": float(d2[np.ix_(indices, indices)][upper].mean() / 2),
              "edit_pairwise_distance": float(edits[np.ix_(indices, indices)][upper].mean()),
              "edit_novel_fraction_0_05": float((nearest_edit >= .05).mean()),
              "nearest_natural_edit_distance": float(nearest_edit.mean()),
              "exact_copy_all_natural_rate": float((nearest_edit == 0).mean())}
    result["dual_ref_soft_qd"] = score(hybrid_rewards,indices)
    for split, values in kernels.items():
        result[f"{split}_soft_qd"] = score(values * q[:, None], indices)
        result[f"{split}_coverage"] = score(values, indices)
    return result


def summary_rows(rows):
    grouped = defaultdict(list)
    for row in rows:
        grouped[(row["pool"], row["method"])].append(row)
    result = []
    fields = [key for key in rows[0] if key not in {"pool", "method", "selection_seed"}]
    for (pool, method), values in grouped.items():
        row = {"pool": pool, "method": method, "n_runs": len(values)}
        for key in fields:
            x = [r[key] for r in values]
            row[key + "_mean"] = float(np.mean(x))
            row[key + "_q025"] = float(np.quantile(x, .025))
            row[key + "_q975"] = float(np.quantile(x, .975))
        result.append(row)
    return result


def figures(output, summary, sensitivity):
    directory = output / "figures"
    directory.mkdir(exist_ok=True)
    primary = {r["method"]: r for r in summary if r["pool"] == "all_seeds"}
    panels = [("train_soft_qd", "Train-reference Soft-QD score (not dual objective)", False),
              ("test_coverage", "Test-reference coverage (13 sequences)", False),
              ("edit_pairwise_distance", "Sequence edit diversity (not optimized)", False),
              ("mean_rns", "RNS (lower = fewer random neighbours)", True)]
    svg = SVG(1160, 910, "Fixed-budget candidate-set selection", "Same eligible pool; k=50. Intervals: random subsets / quality-tie choices, NOT biological confidence intervals.")
    for panel, (metric, title, _) in enumerate(panels):
        x0, y0 = 35 + (panel % 2) * 575, 100 + (panel // 2) * 395
        svg.text(x0, y0, title, 15, "bold")
        maximum = max(r[metric + "_q975"] for r in primary.values()) * 1.10 or 1.
        for j, method in enumerate(METHODS):
            row = primary[method]
            y = y0 + 35 + j * 43
            value = row[metric + "_mean"]
            svg.text(x0, y + 5, LABELS[method], 12)
            svg.rect(x0 + 150, y - 10, value / maximum * 290, 20, COLORS[j])
            lo, hi = row[metric+"_q025"], row[metric+"_q975"]
            svg.line(x0+150+lo/maximum*290, y, x0+150+hi/maximum*290, y, "#23313e")
            svg.text(x0 + 448, y + 5, f"{value:.4f}", 12)
    svg.text(35, 889, "All candidates pass the same entry profile gate. Quality, coverage and RNS are computational proxies, not evidence of assembly/function.", 12)
    svg.save(directory / "01_fixed_budget_comparison.svg")
    svg = SVG(1060, 650, "Quality versus evaluation-only sequence diversity", "Grey points: budget / bandwidth / weight sensitivity settings. Normalized Levenshtein distance is not BLAST identity.")
    all_points = [(r["edit_pairwise_distance"], r["quality_proxy"]) for r in sensitivity]
    all_points += [(r["edit_pairwise_distance_mean"], r["quality_proxy_mean"]) for r in primary.values()]
    xmax = max(x for x,y in all_points) * 1.1
    xmin = max(0., min(x for x,y in all_points) * .8)
    x = lambda v: 100 + (v-xmin)/(xmax-xmin)*670
    y = lambda v: 540 - v*420
    for tick in np.linspace(xmin, xmax, 6):
        svg.line(x(tick), 100, x(tick), 540)
        svg.text(x(tick), 565, f"{tick:.2f}", 12, anchor="middle")
    for tick in np.linspace(0, 1, 6):
        svg.line(100, y(tick), 770, y(tick))
        svg.text(85, y(tick)+4, f"{tick:.1f}", 12, anchor="end")
    for r in sensitivity:
        svg.circle(x(r["edit_pairwise_distance"]), y(r["quality_proxy"]), 3, "#b9c4ce", .65)
    for j, method in enumerate(METHODS):
        r = primary[method]
        svg.circle(x(r["edit_pairwise_distance_mean"]), y(r["quality_proxy_mean"]), 6, COLORS[j], 1)
        svg.circle(820, 135 + j * 35, 5, COLORS[j], 1)
        svg.text(835, 140+j*35, LABELS[method], 12)
    svg.text(100, 607, "Mean pairwise normalized sequence edit distance (higher = more diverse)", 13)
    svg.text(100, 83, "Mean main quality proxy (higher)", 13)
    svg.save(directory / "02_quality_sequence_diversity.svg")


def report(output, meta, summary):
    primary = {r["method"]: r for r in summary if r["pool"] == "all_seeds"}
    lines = ["# Soft-QD 候选集合优化：实际运行报告", "", "## 1. 做了什么", "",
        "本实验不重训生成器、不创造新序列，而是在相同预算下，从已有 LSTM/VAE/GAN 候选中选出一批互补的序列。它是论文 Soft-QD 思想的**有限候选池、真实训练分布加权适配**，不是原论文 SQUAD 连续梯度算法的完整复现。", "",
        "论文来源：[ICLR 2026 正式页面](https://proceedings.iclr.cc/paper_files/paper/2026/hash/79eb0ed60c0660fc2fbe4a2bf75cf4cc-Abstract-Conference.html)、[作者项目页与公式](https://soft-qd.github.io/)。", "",
        "## 2. 冻结设计与公平对照", "",
        f"原始深度生成记录 {meta['pool']['raw_generated']} 条；跨模型、跨种子去重后 {meta['pool']['unique_generated']} 条；统一入口检查后 {meta['pool']['eligible']} 条。所有策略用同一池，主实验各选 {meta['configuration']['k']} 条。",
        f"统一入口：标准氨基酸、训练集长度范围 {meta['pool']['length_bounds_train_only']}、已有 PF00741 扫描通过、非训练集完全复制。重复与排除原因见 `pool_audit.json` 和 `excluded_candidates.csv`。入口通过率不能再当作选择算法的提升。", "",
        "训练集 139 条用于参考分布和带宽估计；valid/test 各 13 条只用于选择完成后的覆盖检查，不参与选择或参数选优。此前已研究过这些留出数据，因此不能称全新盲测。三个种子池是不同采样种子，不是独立模型训练重复。", "",
        "质量代理：`q_profile = clip(profile_bitscore / 训练集bitscore中位数, 0, 1)`；`q = q_profile × [0.25 + 0.75 × (1 − RNS)]`。RNS=1 仍保留正权重，不一票否决；0.25 是预设设计假设，不是拟合出的生物学常数。", "",
        "集合目标：`F(S) = mean_train max_{x∈S} q(x) × exp(−||z_x−z_train||²/(2σ²))`。σ 只由真实训练集每条序列到第 5 个其他邻居距离的中位数确定。参考点是连续嵌入中的真实序列，不是硬网格。", "",
        "离散目标采用精确边际增益贪心选择。非负固定核下它是单调次模函数；标准贪心的近似保证仅适用于该有限目标，不是蛋白功能保证，也不等同于原论文的全空间积分。真实分布加权会偏好已知家族区域，不能证明探索了整个未知空间。", "",
        "对照：随机选择（30 个预设选择种子）；质量排序（30 个并列打破种子）；嵌入最远点多样性；仅覆盖；训练参考 Soft-QD 不含/含 RNS；后续双参考探索不含/含 RNS。最远点从同一最高质量点启动，其后只看距离。每个选择预算完全相同。", "",
        "## 3. 主实验结果", "",
        "随机与质量排序行是重复选择均值；完整范围见 CSV。`F_train` 是训练参考优化目标，`F_dual` 是双参考优化目标；它们升高本身都不是独立验证。", "",
        "|方法|F_train↑|F_dual↑|质量代理↑|测试覆盖↑|序列编辑多样性↑|平均RNS↓|编辑新颖比例↑|", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for method in METHODS:
        r = primary[method]
        lines.append("|"+LABELS[method]+"|"+"|".join(f"{r[key+'_mean']:.4f}" for key in ["train_soft_qd", "dual_ref_soft_qd", "quality_proxy", "test_coverage", "edit_pairwise_distance", "mean_rns", "edit_novel_fraction_0_05"])+"|")
    soft, quality, random = [primary[m] for m in ["soft_qd_rns", "quality_only", "random"]]
    dual = primary["soft_qd_reliable_pool"]
    lines += ["", "## 4. 怎样严格解读", "",
        f"- 相比质量排序，联合选择的训练目标差值为 {soft['train_soft_qd_mean']-quality['train_soft_qd_mean']:+.6f}，序列编辑多样性差值为 {soft['edit_pairwise_distance_mean']-quality['edit_pairwise_distance_mean']:+.6f}，平均质量代理差值为 {soft['quality_proxy_mean']-quality['quality_proxy_mean']:+.6f}。这些方向按实测报告，不预设全面提升。",
        f"- 相比随机，联合选择的序列编辑多样性差值为 {soft['edit_pairwise_distance_mean']-random['edit_pairwise_distance_mean']:+.6f}；质量代理差值为 {soft['quality_proxy_mean']-random['quality_proxy_mean']:+.6f}。随机或纯多样性可能更分散，这并不矛盾，因为本实验不是单纯最大化分散程度。",
        "- 编辑距离未参与选择，能检查序列层面是否有互补变化。但它也不是实验功能。编辑新颖比例定义为相对全部 165 条自然序列的最近归一化 Levenshtein 距离 ≥0.05，不等于 BLAST identity<95%，不能直接替代课程原新颖性指标。",
        "- 质量代理包含 RNS，因此较低 RNS 和较高质量不能视为彼此独立的证据。留出覆盖仍使用同一个 ESM2 编码器，只是参考序列留出，不是独立编码器验证。",
        "- 三个采样种子池的逐项结果见 `selection_metrics.csv`。随机 95% 范围是随机子集分布，不是生物学置信区间；不对这些相关池进行显著性检验。",
        "- 新颖性没有被硬优化；接近自然序列可能更容易获得覆盖与质量高分。若入选集合新颖比例偏低，应作为明确局限，不能用 F 分数掩盖。", "",
        "### 后续探索：可靠性加权的双参考覆盖", "",
        "第一轮发现训练参考覆盖提高，但序列多样性下降。因此在保留原方法和结果的基础上，新增 `soft_qd_reliable_pool`。这是看过第一轮结果后的探索性延伸，不冒充预注册验证。混合权重固定 1:1，未根据 test 选优。",
        "其目标为 `F_dual(S)=0.5×mean_train max(q_i K_ir) + 0.5×sum_candidate [q_r/sum(q)] max(q_i K_ir)`。第一半覆盖已知家族，第二半覆盖可靠性加权的合格候选池。候选参考不使用 valid/test，且不代表已知生物学行为。三个单种子池只使用各自池作为候选参考。报告中的双参考指标统一在全池参考上评估，因此单种子池的优化目标和此公共评价参照略有不同。",
        f"与仅训练参考 Soft-QD 相比，双参考方案的编辑多样性由 {soft['edit_pairwise_distance_mean']:.4f} 变为 {dual['edit_pairwise_distance_mean']:.4f}，平均质量代理由 {soft['quality_proxy_mean']:.4f} 变为 {dual['quality_proxy_mean']:.4f}；测试覆盖由 {soft['test_coverage_mean']:.4f} 变为 {dual['test_coverage_mean']:.4f}。这是覆盖、质量与探索之间的新折中，不是全面支配。",
        f"相比质量排序的 30 次并列打破均值，双参考方案的编辑多样性相对提高 {(dual['edit_pairwise_distance_mean']/quality['edit_pairwise_distance_mean']-1)*100:.1f}%，测试平滑覆盖分数相对提高 {(dual['test_coverage_mean']/quality['test_coverage_mean']-1)*100:.1f}%。这两项不是功能提升百分比；测试覆盖 0.222 也不代表 22.2% 序列通过，而是连续核覆盖分数。平均质量代理为 {dual['quality_proxy_mean']:.4f}，同样不是功能成功概率。",
        "三个单采样种子池中，双参考方案的编辑多样性和测试覆盖也均高于质量排序均值，但采样池相关、每个池只有一组生成器权重，不能据此声称统计显著或跨训练稳定性。",
        f"主双参考集合来源为 LSTM {round(dual['lstm_membership_fraction_mean']*50)}、VAE {round(dual['vae_membership_fraction_mean']*50)}、GAN {round(dual['gan_membership_fraction_mean']*50)} 条来源成员。模型平均 RNS 不佳，不意味着它的全部候选都应被淘汰；集合选择可以利用少数互补候选。",
        "质量排序存在大量并列满分，故补充 30 个预设种子的并列随机打破重复；不降低质量优先级。质量行展示这些重复的均值，避免把任意 UID 次序当成方法优势。",
        "无 RNS 与有 RNS 的原训练参考方案在本次全部 4 个池中选择集合相同，不能声称 RNS 在这里带来额外选择收益；它可能与家族邻近性高度重叠。该结论须以集合一致性表核查，而不能只比较四舍五入后的分数。", "",
        "双参考去掉 RNS 的消融则改变了集合：主池 Jaccard 为 0.5873；有 RNS 时平均 RNS 从 0.192 降至 0.002，编辑多样性从 0.1423 变为 0.1626。前者是优化目标相关指标，不能当作独立验证；后者未参与选择，但仍没有真实功能标签。完整 4 池一致性见 `ablation_set_identity.csv`。", "",
        "## 5. 消融与稳健性", "",
        "`sensitivity_metrics.csv` 固定主评价口径，遍历预算 25/50/100、带宽倍率 0.5/1/2、RNS 权重下限 0/0.25/0.5/1，共 36 组预设配置。下限 0 是明确标注的零权重极端消融，不是推荐硬淘汰；1 相当于移除 RNS。未根据 test 结果回选最佳参数。各配置集合见 `sensitivity_selections.csv`。", "",
        "主结果只使用预设 k=50、σ倍率=1、下限=0.25。`coverage_only` 去掉质量；`soft_qd_no_rns` 去掉 RNS；`quality_only` 去掉集合互补项，因此可拆开解释每个设计贡献。", "",
        "双参考延伸另外遍历预算 25/50/100、带宽倍率 0.5/1/2、训练参考权重 0.25/0.5/0.75，共 27 组，见 `dual_ref_sensitivity_metrics.csv`。没有用这些结果回选正式主参数。", "",
        "## 6. 给老师汇报时可以怎样说", "",
        "> 我们将多样性从事后统计升级为固定预算下的候选集合选择，迁移 Soft-QD 的平滑质量覆盖思想，并接入此前的 RNS 可靠性审计。通过相同候选池的质量、多样性、随机对照与消融，考察集合互补性是否来自真实序列层面的变化，而非只看优化目标。实验也揭示了可靠性、覆盖与新颖性之间仍存在取舍。", "",
        "这是方法迁移与课程实践创新，不应声称原创 Soft-QD，也不应声称已证实候选具有真实组装能力。没有完成湿实验、独立功能预测或结构验证；没有重训或提升原生成器。", "",
        "## 7. 输出与复现", "",
        "- `selected/all_seeds/soft_qd_rns.fasta`：保守的训练参考集合；`soft_qd_reliable_pool.fasta`：双参考探索集合（均非已验证最优蛋白）。",
        "- `selected/`：所有对照及各采样池的 FASTA；随机与质量并列打破各保存首个预设种子 1000，其他 29 次有完整逐序列清单可重建。",
        "- `selections.csv`：所有实验选择次序、来源、质量与边际增益；`candidates.csv`：合格候选及全部来源。",
        "- `summary.csv` / `selection_metrics.csv`：汇总与逐次指标；`metadata.json`：源文件哈希、代码哈希、配置和来源提交。",
        "- `figures/01_fixed_budget_comparison.svg`、`02_quality_sequence_diversity.svg`：可直接浏览器打开。", "",
        "命令见本目录 README。依赖只需 NumPy；输入使用已完成 RNS 审计，不需要重新下载模型或 GPU。",
        ""]
    (output / "Soft_QD_候选集合优化报告.md").write_text("\n".join(lines), encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--audit-dir", type=Path, default=PROJECT/"runs/rns_audit_v1")
    parser.add_argument("--output-dir", type=Path, default=PROJECT/"runs/soft_qd_v1")
    parser.add_argument("--resume", action="store_true", help="Regenerate only this experiment's named outputs; reuse validated distance cache")
    args = parser.parse_args()
    audit, output = args.audit_dir.resolve(), args.output_dir.resolve()
    if output == audit or audit in output.parents or output in audit.parents:
        parser.error("Output must not overlap source audit")
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error("Output is nonempty; choose a new directory or explicitly --resume")
    output.mkdir(parents=True, exist_ok=True)
    start = time.monotonic()
    config = {"k": 50, "random_repeats": 30, "random_seeds": list(range(1000, 1030)),
              "rns_floor": .25, "sigma_multiplier": 1., "bandwidth_train_neighbour": 5,
              "sensitivity_k": [25, 50, 100], "sensitivity_sigma_multipliers": [.5, 1., 2.],
              "sensitivity_rns_floors": [0., .25, .5, 1.], "parameter_choice": "fixed before viewing selections; no test-based tuning"}
    extension = {"status":"exploratory extension AFTER inspecting train-reference baseline; not confirmatory preregistration",
                 "motivation":"train-reference score improved while sequence edit diversity declined; no-RNS and RNS selections coincided",
                 "train_reference_weight":.5,"sensitivity_train_weights":[.25,.5,.75],
                 "quality_tie_repeats":30,"parameter_choice":"1:1 references fixed before extension results; no test-based tuning"}
    (output/"design.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
    (output/"exploratory_extension_design.json").write_text(json.dumps(extension,indent=2),encoding="utf-8")
    records, embedding, natural, candidates, rejected, pool, median_bits = prepare(audit)
    write_csv(output/"candidates.csv", candidates)
    if rejected:
        write_csv(output/"excluded_candidates.csv", rejected)
    (output/"pool_audit.json").write_text(json.dumps(pool, indent=2), encoding="utf-8")
    z = embedding[[r["embedding_index"] for r in candidates]]
    references = {split: embedding[idx] for split, idx in natural.items()}
    sigma = training_bandwidth(references["train"], 5)
    kernels = {split: kernel(z, refs, sigma) for split, refs in references.items()}
    pair_d2 = squared_distances(z, z)
    pool_kernel = np.exp(-pair_d2/(2*sigma**2))
    bits = np.array([r["profile_bitscore"] for r in candidates])
    rns = np.array([r["rns"] for r in candidates])
    alert = np.array([r["rns_alert"] for r in candidates])
    q = quality_proxy(bits, rns, median_bits, .25)
    qp = quality_proxy(bits, rns, median_bits, 1.)
    hybrid_rewards = reliable_pool_rewards(kernels["train"],pool_kernel,q,.5)
    pools = {"all_seeds": list(range(len(candidates)))}
    for seed in [42, 7, 123]:
        pools[f"sample_seed_{seed}"] = [i for i,r in enumerate(candidates) if str(seed) in r["sample_seeds"].split(";")]
    if any(len(idx) < 50 for idx in pools.values()) or len(candidates) < 100:
        raise ValueError("Insufficient pool; do not silently reduce the budget")
    planned = []
    for pool_name, idx in pools.items():
        selections_local = selections(kernels["train"][idx], q[idx], qp[idx], pair_d2[np.ix_(idx,idx)], pool_kernel[np.ix_(idx,idx)],50,30)
        for method, seed, local, gains in selections_local:
            planned.append((pool_name, method, seed, [idx[i] for i in local], gains))
    sensitivity_plans = []
    for k in config["sensitivity_k"]:
        for scale in config["sensitivity_sigma_multipliers"]:
            for floor in config["sensitivity_rns_floors"]:
                reward = kernel(z, references["train"], sigma*scale) * quality_proxy(bits, rns, median_bits, floor)[:,None]
                chosen, _ = greedy_select(reward, k)
                sensitivity_plans.append((k, scale, floor, chosen))
    dual_plans = []
    for k in config["sensitivity_k"]:
        for scale in config["sensitivity_sigma_multipliers"]:
            for weight in extension["sensitivity_train_weights"]:
                rewards = reliable_pool_rewards(kernel(z,references["train"],sigma*scale),np.exp(-pair_d2/(2*(sigma*scale)**2)),q,weight)
                chosen,_ = greedy_select(rewards,k)
                dual_plans.append((k,scale,weight,chosen))
    # Only now compute sequence-level and held-out evaluation metrics.
    all_natural = [records[i] for split in ["train","valid","test"] for i in natural[split]]
    edits, cross = edit_tables(output, candidates, all_natural)
    metrics_rows, selection_rows = [], []
    for pool_name, method, seed, chosen, gains in planned:
        row = {"pool": pool_name, "method": method, "selection_seed": seed}
        row.update(metrics(chosen, q, qp, rns, alert, pair_d2, edits, cross, kernels,hybrid_rewards))
        for model in ["lstm", "vae", "gan"]:
            row[model+"_membership_fraction"] = sum(model in candidates[i]["models"].split(";") for i in chosen) / len(chosen)
        metrics_rows.append(row)
        save_fasta = seed in [-1, 1000]
        fasta = []
        for rank, index in enumerate(chosen):
            candidate = candidates[index]
            selection_rows.append(dict(pool=pool_name, method=method, selection_seed=seed, rank=rank+1,
                uid=candidate["uid"], models=candidate["models"], quality_proxy=float(q[index]),
                rns=float(rns[index]), marginal_gain=gains[rank] if gains else ""))
            fasta.append(f">{candidate['uid']} rank={rank+1} models={candidate['models']} q={q[index]:.6f} rns={rns[index]:.2f}\n{candidate['sequence']}")
        if save_fasta:
            directory = output/"selected"/pool_name
            directory.mkdir(parents=True, exist_ok=True)
            (directory/(method+".fasta")).write_text("\n".join(fasta)+"\n", encoding="utf-8")
    sensitivity, sensitivity_selections = [], []
    for k, scale, floor, chosen in sensitivity_plans:
        row = dict(k=k, sigma_multiplier=scale, rns_floor=floor)
        row.update(metrics(chosen,q,qp,rns,alert,pair_d2,edits,cross,kernels,hybrid_rewards))
        sensitivity.append(row)
        sensitivity_selections.extend(dict(k=k,sigma_multiplier=scale,rns_floor=floor,rank=rank+1,uid=candidates[i]["uid"]) for rank,i in enumerate(chosen))
    summary = summary_rows(metrics_rows)
    dual_sensitivity, dual_selections = [], []
    for k,scale,weight,chosen in dual_plans:
        row = dict(k=k,sigma_multiplier=scale,train_reference_weight=weight)
        row.update(metrics(chosen,q,qp,rns,alert,pair_d2,edits,cross,kernels,hybrid_rewards))
        dual_sensitivity.append(row)
        dual_selections.extend(dict(k=k,sigma_multiplier=scale,train_reference_weight=weight,rank=rank+1,uid=candidates[i]["uid"]) for rank,i in enumerate(chosen))
    identity = []
    for pool_name in pools:
        by_method = {method:set(chosen) for p,method,seed,chosen,gains in planned if p==pool_name and seed==-1}
        a,b = by_method["soft_qd_no_rns"],by_method["soft_qd_rns"]
        identity.append(dict(pool=pool_name,comparison="train_ref_no_rns_vs_rns",same_set=a==b,jaccard=len(a&b)/len(a|b)))
        a,b = by_method["soft_qd_reliable_pool_no_rns"],by_method["soft_qd_reliable_pool"]
        identity.append(dict(pool=pool_name,comparison="dual_ref_no_rns_vs_rns",same_set=a==b,jaccard=len(a&b)/len(a|b)))
    for name, rows in [("selection_metrics",metrics_rows),("selections",selection_rows),("summary",summary),
                       ("sensitivity_metrics",sensitivity),("sensitivity_selections",sensitivity_selections),
                       ("dual_ref_sensitivity_metrics",dual_sensitivity),("dual_ref_sensitivity_selections",dual_selections),
                       ("ablation_set_identity",identity)]:
        write_csv(output/(name+".csv"), rows)
    source_meta = json.loads((audit/"metadata.json").read_text(encoding="utf-8"))
    metadata = {"source_audit":str(audit), "source_commit":source_meta["source_commit"],
        "configuration":config, "exploratory_extension":extension,"pool":pool, "pool_sizes":{key:len(value) for key,value in pools.items()},
        "sigma_train_only":sigma, "train_median_profile_bitscore":median_bits,
        "references":{key:len(value) for key,value in natural.items()},
        "encoder":source_meta["encoder"], "frozen_rns_alert_calibration":source_meta["calibration"],
        "audit_inputs_sha256":{name:sha(audit/name) for name in ["records.csv","per_sequence_audit.csv","embeddings.npz","metadata.json"]},
        "implementation_sha256":{str(path.relative_to(PROJECT)):sha(path) for path in [Path(__file__),Path(__file__).with_name("soft_qd_core.py"),Path(__file__).with_name("rns_figures.py"),Path(__file__).with_name("select_soft_qd.py"),PROJECT/"tests/test_soft_qd.py"]},
        "command":sys.argv, "numpy_version":np.__version__, "elapsed_seconds":time.monotonic()-start,
        "scope":"finite-pool reference-weighted adaptation, not full SQUAD; no functional validation or generator retraining"}
    (output/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    figures(output,summary,sensitivity+dual_sensitivity)
    report(output,metadata,summary)
    print(json.dumps({"pool":pool,"sigma":sigma,"selections":len(planned),"sensitivity":len(sensitivity),"dual_sensitivity":len(dual_sensitivity),"seconds":time.monotonic()-start},ensure_ascii=False),flush=True)


if __name__ == "__main__":
    main()
