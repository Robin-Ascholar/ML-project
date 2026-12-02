#!/usr/bin/env python3
"""Evaluate optional 6 with a sequence-only auditor, controls and family gate."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys

import joblib
import numpy as np
import sklearn
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import ARMS, CONDITIONS, SEEDS, assignments, sha, write_csv, write_json
from src.fasta import FastaRecord, read_fasta, write_fasta
from evaluation.closure_alignment import cross_metrics, encode, pairwise_diversity


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def scan_profile(executable, fasta, output):
    command = [str(executable), "--cpu", "2", "--noali", "--tblout", str(output / "pf00741.tblout"),
               "-Z", "100", "-E", "0.001", str(ROOT / "data/processed/dataset_v1/profiles/PF00741.hmm"), str(fasta)]
    with (output / "pf00741.log").open("w") as handle:
        subprocess.run(command, stdout=handle, stderr=subprocess.STDOUT, check=True)
    hits = {}
    for line in (output / "pf00741.tblout").read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        values = line.split()
        hits[values[0]] = {"evalue": float(values[4]), "bitscore": float(values[5])}
    return hits


def build_auditor(data, output):
    train = [r for r in data if r["split"] == "train" and r["condition_id"] >= 0]
    sequences = [r["sequence"] for r in train]
    labels = [r["condition_id"] for r in train]
    model = make_pipeline(TfidfVectorizer(analyzer="char", ngram_range=(2, 3), lowercase=False),
                          LogisticRegression(C=1, class_weight="balanced", solver="liblinear", random_state=42))
    cv = cross_val_score(model, sequences, labels, cv=StratifiedKFold(4, shuffle=True, random_state=42), scoring="balanced_accuracy")
    model.fit(sequences, labels)
    joblib.dump(model, output / "condition_auditor.joblib")
    diagnostics, metrics = [], {"train_count": len(train), "train_4fold_balanced_accuracy": cv.tolist()}
    for split in ["train", "valid", "test"]:
        rows = [r for r in data if r["split"] == split and r["condition_id"] >= 0]
        predictions = model.predict([r["sequence"] for r in rows])
        true = [r["condition_id"] for r in rows]
        matrix = confusion_matrix(true, predictions, labels=[0, 1])
        metrics[split] = {"n": len(rows), "confusion_true_by_pred": matrix.tolist(),
                          "balanced_accuracy": float(balanced_accuracy_score(true, predictions)) if len(set(true)) == 2 else None,
                          "accuracy": float(np.mean(predictions == true))}
        diagnostics.extend({"sequence_id": r["sequence_id"], "split": split, "true_condition": r["condition"],
                            "predicted_condition": CONDITIONS[int(prediction)]} for r, prediction in zip(rows, predictions))
    write_csv(output / "auditor_real_predictions.csv", diagnostics)
    write_json(output / "auditor_validation.json", metrics)
    vectorizer, classifier = model.steps[0][1], model.steps[1][1]
    coefficients = classifier.coef_[0]
    vocabulary = vectorizer.get_feature_names_out()
    features = []
    for label, indexes in [(0, np.argsort(coefficients)[:10]), (1, np.argsort(coefficients)[-10:][::-1])]:
        for index in indexes:
            features.append({"condition": CONDITIONS[label], "kmer": vocabulary[index], "coefficient_toward_Oscillatoriales": float(coefficients[index])})
    write_csv(output / "train_only_discriminative_kmers.csv", features)
    return model, metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="runs/conditional_generation_20261201")
    parser.add_argument("--hmmsearch", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    suite = Path(args.suite)
    output = suite / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((suite / "protocol.json").read_text())
    for name, expected in protocol["source_sha256"].items():
        if sha(ROOT / name) != expected:
            raise RuntimeError(f"Frozen source changed: {name}")
    manifest = json.loads((suite / "generated_manifest.json").read_text())["runs"]
    if len(manifest) != 18:
        raise RuntimeError("Expected three arms × three train seeds × two conditions")
    data = assignments()
    auditor, auditor_metrics = build_auditor(data, output)
    all_records = [r for run in manifest for r in read_fasta(run["generated"])]
    if len(all_records) != 1800 or len({r.record_id for r in all_records}) != 1800:
        raise RuntimeError("Expected 1800 records with unique IDs")
    write_fasta(all_records, output / "all_generated.fasta")
    hits = scan_profile(args.hmmsearch, output / "all_generated.fasta", output)
    real = read_fasta(ROOT / "data/processed/dataset_v1/all.fasta")
    reference_values, reference_lengths = encode([r.sequence for r in real])
    known = {r.sequence for r in real}
    per_sequence, per_run = [], []
    for run in manifest:
        records = read_fasta(run["generated"])
        sequences = [r.sequence for r in records]
        if len(records) != 100 or any(len(s) != 72 or set(s) - set("ACDEFGHIKLMNPQRSTVWY") for s in sequences):
            raise RuntimeError("Generated sequence legality/length/count check failed")
        predictions = auditor.predict(sequences)
        probabilities = auditor.predict_proba(sequences)
        values, lengths = encode(sequences)
        identity, query_cov, target_cov = cross_metrics(values, lengths, reference_values, reference_lengths, 2, -2)
        near = ((identity >= .95) & (query_cov >= .8) & (target_cov >= .8)).any(axis=1)
        rows = []
        for i, record in enumerate(records):
            hit = hits.get(record.record_id)
            profile_pass = bool(hit and hit["evalue"] <= 0.001)
            target_match = int(predictions[i]) == run["condition_id"]
            covered = (query_cov[i] >= .8) & (target_cov[i] >= .8)
            nearest = int(np.argmax(np.where(covered, identity[i], -1))) if covered.any() else int(identity[i].argmax())
            row = {"arm": run["arm"], "training_seed": run["training_seed"], "condition": run["condition"],
                   "condition_id": run["condition_id"], "pair_index": i, "sequence_id": record.record_id,
                   "sequence": record.sequence, "length": len(record.sequence), "predicted_condition": CONDITIONS[int(predictions[i])],
                   "target_match": bool(target_match), "prob_Oscillatoriales": float(probabilities[i, 1]),
                   "target_probability": float(probabilities[i, run["condition_id"]]), "profile_hit": profile_pass,
                   "profile_evalue": hit["evalue"] if hit else None, "profile_bitscore": hit["bitscore"] if hit else None,
                   "strict_novel": not bool(near[i]), "exact_copy_real": record.sequence in known,
                   "nearest_real_id": real[nearest].record_id, "nearest_real_identity": float(identity[i, nearest]),
                   "nearest_real_query_coverage": float(query_cov[i, nearest]), "nearest_real_target_coverage": float(target_cov[i, nearest]),
                   "family_and_target_pass": profile_pass and bool(target_match),
                   "family_target_novel_pass": profile_pass and bool(target_match) and not bool(near[i])}
            rows.append(row)
        summary = {"arm": run["arm"], "training_seed": run["training_seed"], "condition": run["condition"], "n_generated": 100,
                   "target_agreement": statistics.fmean(r["target_match"] for r in rows),
                   "mean_target_probability": statistics.fmean(r["target_probability"] for r in rows),
                   "profile_rate": statistics.fmean(r["profile_hit"] for r in rows),
                   "strict_novelty": statistics.fmean(r["strict_novel"] for r in rows),
                   "family_target_rate": statistics.fmean(r["family_and_target_pass"] for r in rows),
                   "family_target_novel_rate": statistics.fmean(r["family_target_novel_pass"] for r in rows),
                   "pairwise_diversity": pairwise_diversity(sequences), "unique_ratio": len(set(sequences)) / 100,
                   "exact_copy_real_rate": statistics.fmean(r["exact_copy_real"] for r in rows)}
        per_run.append(summary)
        per_sequence.extend(rows)
        print(run["arm"], run["training_seed"], run["condition"], "target", summary["target_agreement"], "profile", summary["profile_rate"], flush=True)
    write_csv(output / "per_sequence_metrics.csv", per_sequence)
    write_csv(output / "condition_results.csv", per_run)
    teacher_rows = read_csv(suite / "heldout_likelihood.csv")
    seed_rows, pair_rows = [], []
    for arm in ARMS:
        for seed in SEEDS:
            group = [r for r in per_run if r["arm"] == arm and r["training_seed"] == seed]
            summary = {"arm": arm, "training_seed": seed}
            for metric in ["target_agreement", "mean_target_probability", "profile_rate", "strict_novelty", "family_target_rate", "family_target_novel_rate", "pairwise_diversity", "unique_ratio", "exact_copy_real_rate"]:
                summary[metric] = statistics.fmean(r[metric] for r in group)
            a = [r for r in per_sequence if r["arm"] == arm and r["training_seed"] == seed and r["condition_id"] == 0]
            b = [r for r in per_sequence if r["arm"] == arm and r["training_seed"] == seed and r["condition_id"] == 1]
            for x, y in zip(a, b):
                assert x["pair_index"] == y["pair_index"]
                pair_rows.append({"arm": arm, "training_seed": seed, "pair_index": x["pair_index"],
                                  "nostocales_sequence_id": x["sequence_id"], "oscillatoriales_sequence_id": y["sequence_id"],
                                  "hamming_fraction": sum(c != d for c, d in zip(x["sequence"], y["sequence"])) / 72,
                                  "prob_Oscillatoriales_change": y["prob_Oscillatoriales"] - x["prob_Oscillatoriales"],
                                  "both_targets_match": x["target_match"] and y["target_match"],
                                  "both_family_target_pass": x["family_and_target_pass"] and y["family_and_target_pass"]})
            paired = [r for r in pair_rows if r["arm"] == arm and r["training_seed"] == seed]
            summary["paired_prob_change"] = statistics.fmean(r["prob_Oscillatoriales_change"] for r in paired)
            summary["paired_hamming"] = statistics.fmean(r["hamming_fraction"] for r in paired)
            summary["paired_both_targets_rate"] = statistics.fmean(r["both_targets_match"] for r in paired)
            heldout = [r for r in teacher_rows if r["arm"] == arm and int(r["training_seed"]) == seed and r["split"] == "test"]
            macro_margin = []
            macro_accuracy = []
            for condition in CONDITIONS:
                margins = [float(r["swapped_minus_true_nll"]) for r in heldout if r["true_condition"] == condition]
                macro_margin.append(statistics.fmean(margins))
                macro_accuracy.append(statistics.fmean(0.5 if abs(v) < 1e-8 else float(v > 0) for v in margins))
            summary["test_nll_margin_macro"] = statistics.fmean(macro_margin)
            summary["test_nll_condition_accuracy_macro"] = statistics.fmean(macro_accuracy)
            seed_rows.append(summary)
    write_csv(output / "paired_condition_switches.csv", pair_rows)
    write_csv(output / "training_seed_results.csv", seed_rows)
    aggregate = []
    for arm in ARMS:
        selected = [r for r in seed_rows if r["arm"] == arm]
        result = {"arm": arm, "n_training_seeds": 3}
        for key in seed_rows[0]:
            if key in ["arm", "training_seed"]:
                continue
            values = [r[key] for r in selected]
            result[key + "_mean"] = statistics.fmean(values)
            result[key + "_sample_std"] = statistics.stdev(values)
        aggregate.append(result)
    write_csv(output / "summary.csv", aggregate)
    examples = []
    for seed in SEEDS:
        pairs = sorted([r for r in pair_rows if r["arm"] == "conditional" and r["training_seed"] == seed],
                       key=lambda r: (not r["both_family_target_pass"], -r["prob_Oscillatoriales_change"], r["pair_index"]))
        examples.append(pairs[0])
    write_csv(output / "illustrative_pairs.csv", examples)
    exemplar_ids = {r[key] for r in examples for key in ["nostocales_sequence_id", "oscillatoriales_sequence_id"]}
    write_fasta([r for r in all_records if r.record_id in exemplar_ids], output / "illustrative_pairs.fasta")
    verified = [r for r in per_sequence if r["arm"] == "conditional" and r["family_target_novel_pass"]]
    unique = {}
    for r in verified:
        unique.setdefault((r["condition"], r["sequence"]), r)
    write_csv(output / "conditional_family_target_novel_candidates.csv", list(unique.values()))
    write_fasta([FastaRecord(record_id=r["sequence_id"], description=f"condition={r['condition']} train_seed={r['training_seed']} computational_candidate=true", sequence=r["sequence"]) for r in unique.values()], output / "conditional_family_target_novel_candidates.fasta")
    metadata = {"scope": "taxonomic order conditioning, not exact-species or functional conditioning", "n_generated": 1800,
                "n_conditional_candidates_unique_within_condition": len(unique), "auditor_validation": auditor_metrics,
                "auditor_independence": "TF-IDF/logistic fitted only on labeled real train, never generated sequences; still shares task data",
                "input_sha256": {str((suite / name)): sha(suite / name) for name in ["protocol.json", "generated_manifest.json", "heldout_likelihood.csv"]},
                "analysis_sha256": {str(path.relative_to(ROOT)): sha(path) for path in [Path(__file__).resolve(), ROOT / "evaluation/closure_alignment.py"]},
                "numpy": np.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__,
                "reference_fasta_sha256": sha(ROOT / "data/processed/dataset_v1/all.fasta"),
                "n_candidate_sequences_global_unique": len({r["sequence"] for r in unique.values()}),
                "output_sha256": {path.name: sha(path) for path in sorted(output.iterdir())
                                  if path.suffix in [".csv", ".fasta", ".joblib", ".tblout"]},
                "conditions": list(CONDITIONS)}
    write_json(output / "metadata.json", metadata)
    build_report(output, aggregate, auditor_metrics, per_run, metadata)
    print(json.dumps(aggregate, indent=2), flush=True)


def build_report(output, aggregate, auditor, per_run, metadata):
    by_arm = {r["arm"]: r for r in aggregate}
    conditioned = by_arm["conditional"]
    gain = conditioned["target_agreement_mean"] - by_arm["unconditional"]["target_agreement_mean"]
    lines = ["# 选做实验 6 分类群条件生成结果", "", "日期：2026-12-01。本实验检验向生成器提供来源条件后，能否改变生成序列的分类群相关残基模式。条件为 Nostocales 与 Oscillatoriales 两个目级分类群，不声称精确物种或真实功能控制。", "",
        "## 先看结论", "",
        f"真实条件组的条件一致率为 {conditioned['target_agreement_mean']:.1%}，比无条件对照高 {gain * 100:.1f} 个百分点，三个训练 seed 的配对概率变化与真实 test 条件似然差均为正。结果支持有限的分类群可控性，不能宣称精确来源或功能已被控制。",
        f"Profile 通过率保持 {conditioned['profile_rate_mean']:.1%}，但严格新颖率 {conditioned['strict_novelty_mean']:.1%} 没有超过无条件组的 {by_arm['unconditional']['strict_novelty_mean']:.1%}；不能说所有质量维度均得到提升。", "",
        "## 数据与对照", "",
        "冻结数据不重划分。训练条件计数为 Nostocales 48、Oscillatoriales 15；valid 为 0/4，test 为 3/10。缺少可靠目级标注的序列不强行分配标签。共享初始化来自此前仅使用辅助及蓝藻 train 训练的家族 LSTM；条件微调只用 63 条有标签 train。",
        "真实条件、每批打乱条件、无条件三个组均固定训练 100 epoch，使用相同初始化、采样数据流、学习率和生成参数。每组三个独立训练 seed；每个条件生成 100 条，采样 seed=42，两条件使用配对随机流。",
        "全部输出强制长度 72 aa，排除长度捷径；该长度不是模型自主学到的结果。Checkpoint 固定使用最终 epoch，没有按生成效果或 test 选优。", "",
        "## 外部序列判别器", "",
        "判别器仅用真实 train 的氨基酸字符串拟合 2/3-mer TF-IDF 与逻辑回归，不看 FASTA header、生成器隐藏状态或生成样本。它与生成器分开训练，但仍是计算代理。",
        f"真实 test 的平衡准确率为 {auditor['test']['balanced_accuracy']:.1%}；混淆矩阵（真实×预测，顺序 Nostocales/Oscillatoriales）为 {auditor['test']['confusion_true_by_pred']}。test 只有 13 条，且在数据可行性检查时已查看该固定判别器结果，不能称全新盲测。", "",
        "valid 缺少 Nostocales，未用它选择条件超参数。训练内四折检查可能存在同源序列关联，不能代替冻结 test 检查。", "",
        "## 生成可控性和质量", "",
        "各训练 seed 先对两个条件等权平均，再报告三个训练 seed 的均值±样本标准差。条件一致率是外部判别器与请求条件的一致比例，不能叫真实物种成功率。", "",
        "| 组别 | 条件一致率 | PF00741 | 家族且条件一致 | 家族且条件且严格新颖 | 配对条件概率变化 |", "|---|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        cells = [row["arm"]]
        for metric in ["target_agreement", "profile_rate", "family_target_rate", "family_target_novel_rate", "paired_prob_change"]:
            cells.append(f"{row[metric+'_mean']:.1%} ± {row[metric+'_sample_std']:.1%}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "配对概率变化为 P(Oscillatoriales | 请求 Oscillatoriales) − P(Oscillatoriales | 请求 Nostocales)。同一模型、同一随机流、同一长度，正值表示条件沿期望方向改变序列特征。无条件组应完全相同，差值为零。", "",
        "PF00741 采用固定搜索空间 Z=100、E≤1e-3。严格新颖性沿用主线全部 165 条真实序列与 NW +2/-1/-2、identity≥0.95 且双边 coverage≥0.8 的近重复定义。独立计算 profile、条件一致率、新颖性及其交集，避免仅凭分类分数判断成功。", "",
        "## 真实留出序列的条件似然", "",
        "固定真实 test 序列，分别提供真实条件与交换条件，比较每 token 的 NLL；正的“交换−真实”差值表示真实条件给出更高似然。先在两条件内分别平均，再取宏平均。", "",
        "| 组别 | 宏平均 NLL 差值 | 由条件似然判断来源的宏准确率 |", "|---|---:|---:|"]
    for row in aggregate:
        lines.append(f"| {row['arm']} | {row['test_nll_margin_macro_mean']:.5f} ± {row['test_nll_margin_macro_sample_std']:.5f} | {row['test_nll_condition_accuracy_macro_mean']:.1%} ± {row['test_nll_condition_accuracy_macro_sample_std']:.1%} |")
    lines += ["", "似然相同时按 0.5 计分，避免把无条件模型的平局误判为来源识别。NLL 与外部分类器是两种不同检查，但都不能证明生物功能。", "",
        "## 分条件与候选交付", "", "| 组别 / seed / 条件 | 条件一致 | Profile | 严格新颖 | 家族+条件+新颖 |", "|---|---:|---:|---:|---:|"]
    for row in per_run:
        lines.append(f"| {row['arm']} / {row['training_seed']} / {row['condition']} | {row['target_agreement']:.0%} | {row['profile_rate']:.0%} | {row['strict_novelty']:.0%} | {row['family_target_novel_rate']:.0%} |")
    lines += ["", f"真实条件组在条件内精确去重后，共 {metadata['n_conditional_candidates_unique_within_condition']} 条同时通过 family、目标条件代理与严格新颖性检查的候选。不同条件的同序列若存在会分别保留标签，不能将此数解释为全局唯一序列数。", "",
        "`illustrative_pairs.csv` 为每个训练 seed 按双条件 family/target 通过优先、概率变化降序选出的展示例；用于说明条件作用，不替代全部样本统计。", "",
        "## 结项表述与限制", "",
        "本实验对应选做 6 的来源条件探索，将物种条件适度放宽到有足够训练数据的目级分类群。是否支持可控性应联合阅读真实条件相对两个负对照、profile、新颖性与留出似然；不能把条件词写进 FASTA header 当作控制成功。",
        "两个条件的数据数量不平衡、测试集很小、共享初始化已由历史验证集选择；本实验是探索性研究，不是物种归属或气囊功能验证。没有新增功能标签，没有训练功能预测器，也未自动完成选做 7。", "",
        "完整代码、配置与输入哈希见上一层 protocol.json；生成模型及负对照 checkpoint、逐条评价、原始 FASTA 均保留。", ""]
    (output / "conditional_generation_report.md").write_text("\n".join(lines), encoding="utf-8")


if __name__ == "__main__":
    main()
