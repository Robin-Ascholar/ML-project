#!/usr/bin/env python3
"""Evaluate the final training suite, paired ablation and joint candidates."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.fasta import FastaRecord, read_fasta, write_fasta
from evaluation.closure_alignment import cross_metrics, encode, pairwise_diversity, validate_against_reference
from evaluation.evaluate_all import aa_composition, aa_composition_l1
from evaluation.analyze_plm_embeddings import (
    embed_sequences, generated_vs_real_mmd, l2_normalize, nearest_distances,
)

CANONICAL = set("ACDEFGHIKLMNPQRSTVWY")
MAIN_MODELS = ["LSTM", "VAE", "GAN"]


def json_write(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def csv_write(path: Path, rows) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def hydrophobic_run(sequence: str) -> int:
    best = current = 0
    for aa in sequence:
        current = current + 1 if aa in "AILMFWVY" else 0
        best = max(best, current)
    return best


def profile_scan(executable, path, output, profile=None):
    output.mkdir(parents=True, exist_ok=True)
    profile = profile or ROOT / "data/processed/dataset_v1/profiles/PF00741.hmm"
    command = [str(executable), "--cpu", "2", "--noali", "--tblout", str(output / "hits.tblout"), "--domtblout", str(output / "domains.domtblout"), "-E", "0.001", str(profile), str(path)]
    with (output / "hmmsearch.txt").open("w") as handle:
        result = subprocess.run(command, stdout=handle, stderr=subprocess.PIPE, text=True)
    if result.returncode:
        raise RuntimeError(f"HMMER failed: {result.stderr}")
    hits = {}
    for line in (output / "hits.tblout").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        hits[parts[0]] = {"evalue": float(parts[4]), "bit_score": float(parts[5])}
    for line in (output / "domains.domtblout").read_text().splitlines():
        if line.startswith("#") or not line.strip():
            continue
        parts = line.split()
        if parts[0] not in hits:
            continue
        domain = {"domain_evalue": float(parts[12]), "sequence_coverage": (int(parts[18]) - int(parts[17]) + 1) / int(parts[2]), "model_coverage": (int(parts[16]) - int(parts[15]) + 1) / int(parts[5])}
        hit = hits[parts[0]]
        if "domain_evalue" not in hit or domain["domain_evalue"] < hit["domain_evalue"]:
            hit.update(domain)
    return hits


def build_train_core(hmmsearch, mafft, output):
    """Realign only train; PF00741 is 39 aa and cannot assess full length."""
    folder = output / "train_core"
    folder.mkdir(parents=True, exist_ok=True)
    alignment = folder / "train.mafft.fasta"
    with alignment.open("w") as stdout, (folder / "mafft.log").open("w") as stderr:
        subprocess.run([str(mafft), "--thread", "2", "--auto", str(ROOT / "data/processed/dataset_v1/train.fasta")], stdout=stdout, stderr=stderr, check=True)
    profile = folder / "blue_train_core.hmm"
    with (folder / "hmmbuild.log").open("w") as handle:
        subprocess.run([str(Path(hmmsearch).with_name("hmmbuild")), "--cpu", "2", "--amino", "-n", "Blue_train_core", str(profile), str(alignment)], stdout=handle, stderr=subprocess.STDOUT, check=True)
    real_hits = profile_scan(hmmsearch, ROOT / "data/processed/dataset_v1/all.fasta", folder / "real_reference_diagnostic", profile)
    review = []
    for record in read_fasta(ROOT / "data/processed/dataset_v1/all.fasta"):
        hit = real_hits.get(record.record_id, {})
        review.append({"sequence_id": record.record_id, "length": len(record.sequence), "core_evalue": hit.get("evalue"), "core_sequence_coverage": hit.get("sequence_coverage"), "core_model_coverage": hit.get("model_coverage"), "core_coverage_pass": bool(hit and hit.get("sequence_coverage", 0) >= 0.8 and hit.get("model_coverage", 0) >= 0.8 and hit.get("domain_evalue", 1) <= 0.001)})
    csv_write(folder / "real_coverage_diagnostic.csv", review)
    return profile


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="runs/closure_20261125")
    parser.add_argument("--hmmsearch", required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--model-id", default="facebook/esm2_t6_8M_UR50D")
    parser.add_argument("--include-budget-control", action="store_true")
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--mafft", default="mafft")
    args = parser.parse_args()
    os.chdir(ROOT)
    suite = Path(args.suite)
    output = Path(args.output_dir) if args.output_dir else suite / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    manifest = json.loads((suite / "run_manifest.json").read_text())
    protocol = json.loads((suite / "protocol.json").read_text())
    if len(list((suite / "steps").glob("*.json"))) != 27:
        raise SystemExit("Training suite is incomplete; all 27 recorded stages are required.")
    validation = validate_against_reference()
    json_write(output / "alignment_validation.json", validation)
    print("Alignment implementation validated against both historical definitions.", flush=True)
    core_profile = build_train_core(args.hmmsearch, args.mafft, output)
    with (output / "train_core/real_coverage_diagnostic.csv").open() as handle:
        real_core_review = list(csv.DictReader(handle))
    real = read_fasta(ROOT / "data/processed/dataset_v1/all.fasta")
    train = read_fasta(ROOT / "data/processed/dataset_v1/train.fasta")
    real_sequences = [r.sequence for r in real]
    train_sequences = [r.sequence for r in train]
    real_values, real_lengths = encode(real_sequences)
    train_values, train_lengths = encode(train_sequences)
    real_ids = [r.record_id for r in real]
    train_ids = {r.record_id for r in train}
    train_comp = aa_composition(train_sequences)
    runs = manifest["runs"] + [
        {"model": "AA-frequency", "training_seed": "baseline", "sampling_seed": 42, "generated": "runs/local_cpu_aa_frequency_seed42/generated.fasta", "checkpoint": None},
        {"model": "3-mer", "training_seed": "baseline", "sampling_seed": 42, "generated": "runs/local_cpu_kmer3_seed42/generated.fasta", "checkpoint": None},
    ]
    if args.include_budget_control:
        if len(list((suite / "budget_control/steps").glob("*.json"))) != 18:
            raise SystemExit("Matched-budget controls are incomplete.")
        runs.extend(json.loads((suite / "budget_control/run_manifest.json").read_text())["runs"])
    groups = [(item, read_fasta(item["generated"])) for item in runs]
    # Cache by sequence rather than record ID: generated IDs repeat across
    # training runs, but a protein's embedding must only depend on its sequence.
    unique_sequences = list(dict.fromkeys(real_sequences + [record.sequence for _, records in groups for record in records]))
    cache_key = hashlib.sha256(json.dumps({"sequences": unique_sequences, "model": args.model_id}).encode()).hexdigest()
    cache = output / "embeddings.npz"
    if cache.exists():
        cached = np.load(cache)
        if str(cached["cache_key"]) != cache_key:
            raise SystemExit("Embedding cache does not match the current inputs.")
        vectors = cached["embeddings"]
    else:
        print(f"Embedding {len(unique_sequences)} unique sequences with ESM-2.", flush=True)
        vectors = l2_normalize(embed_sequences(unique_sequences, args.model_id, 64, torch.device(args.device)))
        np.savez_compressed(cache, sequences=np.asarray(unique_sequences), embeddings=vectors, cache_key=cache_key)
    embedding_map = dict(zip(unique_sequences, vectors))
    real_embeddings = np.asarray([embedding_map[s] for s in real_sequences])
    train_embeddings = np.asarray([embedding_map[r.sequence] for r in real if r.record_id in train_ids])
    historical = np.load(ROOT / "runs/rq3_esm2_seed_retest/esm2_embeddings.npz")
    historic_map = {str(record_id): embedding for record_id, kind, embedding in zip(historical["ids"], historical["kinds"], historical["embeddings"]) if kind == "real"}
    max_difference = float(np.abs(real_embeddings - np.asarray([historic_map[i] for i in real_ids])).max())
    if max_difference > 1e-4:
        raise RuntimeError(f"Real embedding numerical drift {max_difference} exceeds declared 1e-4 tolerance; do not reuse the historical threshold.")
    print(f"Real embedding maximum absolute difference vs history: {max_difference:.3g}", flush=True)
    historical_meta = json.loads((ROOT / "runs/rq3_esm2_seed_retest/analysis_metadata.json").read_text())
    threshold = protocol["thresholds"]["embedding_distance"]
    bandwidth = historical_meta["rbf_bandwidth_squared"]
    validation.update(real_embedding_max_abs_difference=max_difference, real_embedding_tolerance=1e-4, reused_embedding_threshold=threshold)
    json_write(output / "alignment_validation.json", validation)
    summaries, all_rows = [], []
    for item, records in groups:
        model, seed = item["model"], item["training_seed"]
        key = f"{model}_seed{seed}"
        print(f"Evaluating {key}", flush=True)
        sequences = [r.sequence for r in records]
        n = len(sequences)
        values, lengths = encode(sequences)
        strict_identity, strict_qc, strict_tc = cross_metrics(values, lengths, real_values, real_lengths, 2, -2)
        legacy_identity, _, _ = cross_metrics(values, lengths, train_values, train_lengths)
        hits = profile_scan(args.hmmsearch, item["generated"], output / "profiles" / key)
        core_hits = profile_scan(args.hmmsearch, item["generated"], output / "core_profiles" / key, core_profile)
        embedding = np.asarray([embedding_map[s] for s in sequences])
        distances = nearest_distances(embedding, train_embeddings)
        mmd = generated_vs_real_mmd(embedding, real_embeddings, 200, np.random.default_rng(42), bandwidth)
        per_rows = []
        for i, record in enumerate(records):
            covered = (strict_qc[i] >= 0.8) & (strict_tc[i] >= 0.8)
            strict_novel = not np.any(covered & (strict_identity[i] >= 0.95))
            nearest = int(np.argmax(np.where(covered, strict_identity[i], -1))) if covered.any() else int(strict_identity[i].argmax())
            hit = hits.get(record.record_id)
            core_hit = core_hits.get(record.record_id)
            legal = bool(record.sequence) and set(record.sequence) <= CANONICAL
            in_range = 59 <= len(record.sequence) <= 91
            profile = hit is not None and hit["evalue"] <= 0.001
            compatible = float(distances[i]) <= threshold
            joint = bool(legal and in_range and profile and strict_novel and compatible)
            hydro = hydrophobic_run(record.sequence)
            full_domain = bool(core_hit and core_hit.get("sequence_coverage", 0) >= 0.8 and core_hit.get("model_coverage", 0) >= 0.8 and core_hit.get("domain_evalue", 1) <= 0.001)
            row = {
                "uid": f"{key}_{i:04d}", "model": model, "training_seed": seed,
                "sampling_seed": item["sampling_seed"], "sequence_id": record.record_id,
                "sequence": record.sequence, "length": len(record.sequence),
                "legal": bool(legal), "in_range": in_range, "profile_hit": profile,
                "profile_evalue": hit["evalue"] if hit else None,
                "profile_bit_score": hit["bit_score"] if hit else None,
                "profile_sequence_coverage": hit.get("sequence_coverage") if hit else None,
                "profile_model_coverage": hit.get("model_coverage") if hit else None,
                "profile_domain_evalue": hit.get("domain_evalue") if hit else None,
                "train_core_evalue": core_hit.get("evalue") if core_hit else None,
                "train_core_sequence_coverage": core_hit.get("sequence_coverage") if core_hit else None,
                "train_core_model_coverage": core_hit.get("model_coverage") if core_hit else None,
                "full_domain_coverage_pass": full_domain,
                "strict_novel": bool(strict_novel),
                "nearest_real_id": real[nearest].record_id,
                "nearest_real_identity": float(strict_identity[i, nearest]),
                "nearest_real_query_coverage": float(strict_qc[i, nearest]),
                "nearest_real_target_coverage": float(strict_tc[i, nearest]),
                "novel_train_legacy": bool(legacy_identity[i].max() < 0.95),
                "exact_copy_real": record.sequence in set(real_sequences),
                "embedding_distance": float(distances[i]), "embedding_compatible": bool(compatible),
                "max_hydrophobic_run": hydro, "hydrophobic_pass": hydro <= 7,
                "joint_pass": joint, "joint_plus_hydrophobic_pass": joint and hydro <= 7,
                "joint_full_domain_pass": joint and hydro <= 7 and full_domain,
                "fasta_source": item["generated"],
            }
            per_rows.append(row)
        joint_sequences = [r["sequence"] for r in per_rows if r["joint_pass"]]
        final_sequences = list(dict.fromkeys(r["sequence"] for r in per_rows if r["joint_plus_hydrophobic_pass"]))
        summary = {
            "model": model, "training_seed": seed, "sampling_seed": item["sampling_seed"], "n_generated": n,
            "profile_hit_rate": statistics.fmean(r["profile_hit"] for r in per_rows),
            "strict_novelty": statistics.fmean(r["strict_novel"] for r in per_rows),
            "legacy_train_novelty": statistics.fmean(r["novel_train_legacy"] for r in per_rows),
            "pairwise_diversity": pairwise_diversity(sequences),
            "aa_l1": aa_composition_l1(aa_composition(sequences), train_comp),
            "exact_copy_real_rate": statistics.fmean(r["exact_copy_real"] for r in per_rows),
            "unique_ratio": len(set(sequences)) / n,
            "embedding_outlier_rate": statistics.fmean(not r["embedding_compatible"] for r in per_rows),
            "mmd2_median": float(np.median(mmd)),
            "valid_count": sum(r["legal"] and r["in_range"] for r in per_rows),
            "valid_profile_count": sum(r["legal"] and r["in_range"] and r["profile_hit"] for r in per_rows),
            "valid_profile_novel_count": sum(r["legal"] and r["in_range"] and r["profile_hit"] and r["strict_novel"] for r in per_rows),
            "joint_count": len(joint_sequences), "joint_rate": len(joint_sequences) / n,
            "joint_unique_count": len(set(joint_sequences)),
            "joint_plus_hydrophobic_count": sum(r["joint_plus_hydrophobic_pass"] for r in per_rows),
            "final_unique_count": len(final_sequences),
            "final_unique_diversity": pairwise_diversity(final_sequences),
            "coverage_reviewed_count": sum(r["joint_full_domain_pass"] for r in per_rows),
            "hydrophobic_pass_rate": statistics.fmean(r["hydrophobic_pass"] for r in per_rows),
        }
        summaries.append(summary)
        all_rows.extend(per_rows)
        csv_write(output / "per_run" / f"{key}.csv", per_rows)
        json_write(output / "per_run" / f"{key}.json", summary)
        csv_write(output / "training_seed_results.csv", summaries)
    csv_write(output / "per_sequence_joint_screen.csv", all_rows)
    aggregate = aggregate_models(summaries)
    csv_write(output / "training_seed_summary.csv", aggregate)
    paired = []
    for seed in protocol["training_seeds"]:
        with_pre = next(r for r in summaries if r["model"] == "LSTM" and r["training_seed"] == seed)
        without = next(r for r in summaries if r["model"] == "LSTM_no_pretrain" and r["training_seed"] == seed)
        for metric in ["profile_hit_rate", "strict_novelty", "pairwise_diversity", "aa_l1", "embedding_outlier_rate", "joint_rate"]:
            paired.append({"training_seed": seed, "metric": metric, "with_pretrain": with_pre[metric], "without_pretrain": without[metric], "difference_with_minus_without": with_pre[metric] - without[metric]})
    csv_write(output / "paired_pretraining_ablation.csv", paired)
    budget_paired = []
    if args.include_budget_control:
        for seed in protocol["training_seeds"]:
            aux = next(r for r in summaries if r["model"] == "LSTM_aux_budget" and r["training_seed"] == seed)
            blue = next(r for r in summaries if r["model"] == "LSTM_blue_budget" and r["training_seed"] == seed)
            for metric in ["profile_hit_rate", "strict_novelty", "pairwise_diversity", "aa_l1", "embedding_outlier_rate", "joint_rate"]:
                budget_paired.append({"training_seed": seed, "metric": metric, "auxiliary_data": aux[metric], "blue_only_resampled": blue[metric], "difference_aux_minus_blue": aux[metric] - blue[metric]})
        csv_write(output / "matched_budget_data_ablation.csv", budget_paired)
    eligible = [r for r in all_rows if r["model"] in MAIN_MODELS and r["joint_plus_hydrophobic_pass"]]
    pooled = {}
    for row in sorted(eligible, key=lambda r: (r["embedding_distance"], r["uid"])):
        pooled.setdefault(row["sequence"], row)
    candidates = list(pooled.values())
    csv_write(output / "deduplicated_candidates.csv", candidates)
    write_case_fasta(output / "deduplicated_candidates.fasta", candidates)
    buckets = {model: sorted([r for r in candidates if r["model"] == model], key=lambda r: (r["embedding_distance"], r["uid"])) for model in MAIN_MODELS}
    representatives = []
    while len(representatives) < 10 and any(buckets.values()):
        for model in MAIN_MODELS:
            if buckets[model] and len(representatives) < 10:
                representatives.append(buckets[model].pop(0))
    csv_write(output / "representative_candidates.csv", representatives)
    write_case_fasta(output / "representative_candidates.fasta", representatives)
    reviewed = [r for r in candidates if r["full_domain_coverage_pass"]]
    csv_write(output / "coverage_reviewed_candidates.csv", reviewed)
    write_case_fasta(output / "coverage_reviewed_candidates.fasta", reviewed)
    reviewed_buckets = {model: sorted([r for r in reviewed if r["model"] == model], key=lambda r: (r["embedding_distance"], r["uid"])) for model in MAIN_MODELS}
    reviewed_reps = []
    while len(reviewed_reps) < 10 and any(reviewed_buckets.values()):
        for model in MAIN_MODELS:
            if reviewed_buckets[model] and len(reviewed_reps) < 10:
                reviewed_reps.append(reviewed_buckets[model].pop(0))
    csv_write(output / "coverage_reviewed_representatives.csv", reviewed_reps)
    write_case_fasta(output / "coverage_reviewed_representatives.fasta", reviewed_reps)
    failures = []
    for model in MAIN_MODELS:
        selected = set()
        model_rows = [r for r in all_rows if r["model"] == model]
        conditions = [
            ("profile_and_novel_but_embedding_outlier", lambda r: r["profile_hit"] and r["strict_novel"] and not r["embedding_compatible"], "embedding_distance"),
            ("profile_pass_but_near_duplicate", lambda r: r["profile_hit"] and not r["strict_novel"], "nearest_real_identity"),
            ("profile_failure", lambda r: not r["profile_hit"], "embedding_distance"),
            ("preliminary_candidate_partial_domain", lambda r: r["joint_plus_hydrophobic_pass"] and not r["full_domain_coverage_pass"], "nearest_real_identity"),
        ]
        for reason, condition, sort_key in conditions:
            items = sorted([r for r in model_rows if condition(r) and r["uid"] not in selected], key=lambda r: (-r[sort_key], r["uid"]))[:2]
            for row in items:
                selected.add(row["uid"])
                failures.append({**row, "failure_reason": reason})
    csv_write(output / "failure_cases.csv", failures)
    write_case_fasta(output / "failure_cases.fasta", failures)
    metadata = {
        "protocol": protocol["protocol"], "training_seeds": protocol["training_seeds"],
        "sampling_seed": 42, "esm_model": "facebook/esm2_t6_8M_UR50D", "esm_model_source": args.model_id,
        "embedding_validation": validation, "n_unique_embedded": len(unique_sequences),
        "historical_rbf_bandwidth_squared": bandwidth,
        "historical_real_split_baseline": historical_meta["real_split_baseline"],
        "candidate_count_deduplicated": len(candidates), "representative_count": len(representatives),
        "coverage_reviewed_candidate_count": len(reviewed),
        "real_core_coverage_pass_count": sum(r["core_coverage_pass"] == "True" for r in real_core_review),
        "real_core_coverage_total": len(real_core_review),
        "domain_review_note": "Post-observation audit using a new core HMM built only from the 139 realigned training sequences. Single strongest domain iE<=1e-3, target coverage>=0.8, HMM coverage>=0.8. PF00741 is 39 aa and must not be required to cover 80% of full proteins. Not the preregistered primary joint metric.",
        "reference_split_note": "Novelty reference includes all 165 known sequences. Embedding threshold was calibrated on valid+test in prior analysis; exploratory screening, not fresh independent test performance.",
        "environment": {"torch": torch.__version__, "numpy": np.__version__, "python": sys.version},
    }
    json_write(output / "analysis_metadata.json", metadata)
    write_report(output, summaries, aggregate, paired, candidates, representatives, failures, metadata)
    if budget_paired:
        append_budget_report(output, aggregate, budget_paired)
    print(f"Completed joint analysis: {len(candidates)} unique main-model candidates, {len(representatives)} representatives.", flush=True)


def aggregate_models(summaries):
    metrics = ["profile_hit_rate", "strict_novelty", "pairwise_diversity", "aa_l1", "embedding_outlier_rate", "mmd2_median", "joint_rate", "final_unique_count"]
    out = []
    for model in [*MAIN_MODELS, "LSTM_no_pretrain", "LSTM_aux_budget", "LSTM_blue_budget"]:
        rows = [r for r in summaries if r["model"] == model]
        if not rows:
            continue
        summary = {"model": model, "n_training_seeds": len(rows)}
        for metric in metrics:
            values = [r[metric] for r in rows]
            summary[f"{metric}_mean"] = statistics.fmean(values)
            summary[f"{metric}_sample_std"] = statistics.stdev(values)
        out.append(summary)
    return out


def write_case_fasta(path, rows):
    records = [FastaRecord(record_id=r["uid"], description=f"model={r['model']} train_seed={r['training_seed']} profile={r['profile_evalue']} novelty={r['strict_novel']} embedding_distance={r['embedding_distance']:.6f}", sequence=r["sequence"]) for r in rows]
    if records:
        write_fasta(records, path)
    else:
        path.write_text("", encoding="utf-8")


def write_report(output, summaries, aggregate, paired, candidates, representatives, failures, metadata):
    lines = [
        "# GV02-01 结项补强实验报告", "", "日期：2026-11-25。所有新训练配置和筛选阈值在运行前固定；本轮结果独立于 10 月历史表保存。", "",
        "## 1. 实验设计", "",
        "- LSTM/VAE/GAN 均重新训练 seed=42/7/123，每个 checkpoint 固定生成 seed=42、原始 100 条；下表的标准差为三个独立训练 run 的样本标准差。",
        "- LSTM 采用辅助预训练再蓝藻微调；VAE 经验长度控制；GAN 输出本表保留原始采样，不提前过滤补足 100 条。",
        "- 旧 VAE 保存 checkpoint 的规则与后期训练代码不同，因此不将历史 seed42 与本轮新 seed 混为严格重复；本轮统一使用验证最优 VAE。",
        "- 预训练消融只移除辅助预训练阶段；架构、微调设置和生成参数固定，但额外预训练的数据与计算预算不能被本对照分离。", "",
        "## 2. 独立训练稳定性", "",
        "| 模型 | Profile | 严格新颖率 | 多样性 | AA L1↓ | ESM-2 离群率↓ | 联合通过率 |", "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for row in aggregate:
        def fmt(metric, percent=False):
            mean, std = row[f"{metric}_mean"], row[f"{metric}_sample_std"]
            return f"{mean:.1%} ± {std:.1%}" if percent else f"{mean:.3f} ± {std:.3f}"
        lines.append(f"| {row['model']} | {fmt('profile_hit_rate', True)} | {fmt('strict_novelty', True)} | {fmt('pairwise_diversity')} | {fmt('aa_l1')} | {fmt('embedding_outlier_rate', True)} | {fmt('joint_rate', True)} |")
    lines += ["", "所有单 seed 数值见 `training_seed_results.csv`。三次训练仍是课程规模的稳定性检查，不能据此宣称统计显著性或架构普遍优越。", "", "## 3. LSTM 辅助预训练配对消融", "", "| 指标 | 有预训练 − 无预训练，三个训练 seed 的平均差值 |", "|---|---:|"]
    for metric in ["profile_hit_rate", "strict_novelty", "pairwise_diversity", "aa_l1", "embedding_outlier_rate", "joint_rate"]:
        delta = statistics.fmean(r["difference_with_minus_without"] for r in paired if r["metric"] == metric)
        lines.append(f"| {metric} | {delta:+.4f} |")
    lines += ["", "差值的方向需结合指标解释：profile/新颖性/多样性/联合率越高越好；AA L1、离群率越低越好。无预训练组只训练与微调阶段相同的最多 30 epoch、学习率 3e-4，因此结果不能证明额外数据优于等计算量的蓝藻从头训练。", "", "## 4. 联合筛选与去重候选", "",
        "依次检查：合法且长度 59–91 aa → PF00741 E≤1e-3 → 对全部 165 条真实序列严格新颖（identity<0.95，近重复需双边 coverage≥0.8）→ embedding 距离≤0.14885225892066956；另加疏水 run≤7，最终去重。", "",
        "| 模型 / 训练 seed | 原始数 | 合法/长度 | +Profile | +新颖性 | +嵌入兼容 | +疏水筛选 | 最终去重数 |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for row in summaries:
        lines.append(f"| {row['model']} / {row['training_seed']} | {row['n_generated']} | {row['valid_count']} | {row['valid_profile_count']} | {row['valid_profile_novel_count']} | {row['joint_count']} | {row['joint_plus_hydrophobic_count']} | {row['final_unique_count']} |")
    lines += ["", f"三个主模型的全部训练 run 合并、按序列精确去重后共有 **{len(candidates)} 条计算筛选候选**；代表候选 {len(representatives)} 条。AA-frequency、3-mer 与消融组保留为对照，不混入此候选交付数量。", "",
        "联合筛选的分母始终为原始生成数，不把补采样、过滤或去重后的数量伪装成原始成功率。集合层面的 AA L1 不作为单条序列阈值。", "",
        f"观察到部分 VAE 初筛候选存在片段重排后，额外将 139 条蓝藻 train 单独 MAFFT 比对并构建训练集专一 core HMM。复核要求 core 最强 domain 的独立 E≤1e-3，序列及 core HMM 双边覆盖均≥80%。共有 **{metadata['coverage_reviewed_candidate_count']} 条**初筛候选通过该复核。PF00741 本身只有 39 个匹配状态，不能要求它覆盖整条约 72 aa 蛋白的 80%。该规则是发现后的探索性审查，不改写前面的联合通过率；真实集的同规则覆盖诊断见 `train_core/real_coverage_diagnostic.csv`。优先交付 `coverage_reviewed_candidates.fasta` 与 `coverage_reviewed_representatives.fasta`，原初筛文件保留以便追溯。", "",
        f"作为敏感性检查，同一 core 覆盖规则通过 {metadata['real_core_coverage_pass_count']}/{metadata['real_core_coverage_total']} 条真实序列；未通过的真实记录为较长序列。因此该复核偏保守，不能将被筛出的初筛候选一概判为无效。", "",
        "## 5. 代表与失败案例", "",
        "代表选择预先固定为：联合通过且疏水 run≤7，跨 run 精确去重，每个模型内按 embedding 距离从小到大排列，再按 LSTM/VAE/GAN 轮流选取最多 10 条。用于展示，不是功能最优排名。", "",
        "| 代表候选 | 模型 | 长度 | 最近真实 identity | Profile E | 嵌入距离 |", "|---|---|---:|---:|---:|---:|"]
    for row in representatives:
        lines.append(f"| {row['uid']} | {row['model']} | {row['length']} | {row['nearest_real_identity']:.3f} | {row['profile_evalue']:.2g} | {row['embedding_distance']:.4f} |")
    lines += ["", f"失败案例共 {len(failures)} 条，覆盖 profile 通过但嵌入离群、profile 通过但近重复、profile 失败等实际存在的类型；详见 `failure_cases.csv`。未出现的类型不编造案例。", "",
        "## 6. 评价边界与复现", "",
        f"本轮与历史真实集嵌入的最大逐元素误差为 {metadata['embedding_validation']['real_embedding_max_abs_difference']:.3g}，低于预设 1e-4 容差，因此沿用旧阈值。",
        "严格新颖性使用最终整合器的 +2/-1/-2 比对；历史训练集新颖性与多样性使用 +1/-1/-1，两种新颖性不能直接比较。加速实现已与两个原实现逐对核对。",
        "ESM-2 距离阈值在历史分析中使用 valid+test 留出真实序列校准；本轮属于固定规则的探索性筛选，不是新的独立测试。MMD 与 embedding 是表示层证据，profile 是 family 证据，均不等同于表达/折叠/气囊组装验证。", "",
        "运行入口：`experiments/run_closure_training.py`、`evaluation/analyze_closure.py`。完整输入哈希、命令、checkpoint 哈希和运行时间见上一层 `protocol.json` 与 `steps/`。所有旧实验目录均保留。", "",
    ]
    (output / "closure_report.md").write_text("\n".join(lines), encoding="utf-8")


def append_budget_report(output, aggregate, paired):
    lines = ["", "## 7. 补充：匹配训练更新预算的辅助数据对照", "",
        "首次的删除预训练组明显欠训练，因此追加此控制。两组均完整执行前阶段 40×14=560 个 batch 更新和微调 30×5=150 个更新；均按验证损失选 checkpoint；只改变前阶段语料（441 条辅助+蓝藻，或仅 139 条蓝藻重采样成 441 个训练条目）。每组 3 个训练 seed、相同生成设置。该补充协议在运行前单独记录，不回溯伪装成首次协议。", "",
        "| 前阶段语料 | Profile | 严格新颖率 | 多样性 | AA L1↓ | 嵌入离群率↓ | 联合通过率 |", "|---|---:|---:|---:|---:|---:|---:|"]
    for row in aggregate:
        if row["model"] not in ["LSTM_aux_budget", "LSTM_blue_budget"]:
            continue
        cells = [row["model"]]
        for metric in ["profile_hit_rate", "strict_novelty", "pairwise_diversity", "aa_l1", "embedding_outlier_rate", "joint_rate"]:
            cells.append(f"{row[f'{metric}_mean']:.3f} ± {row[f'{metric}_sample_std']:.3f}")
        lines.append("| " + " | ".join(cells) + " |")
    lines += ["", "该结果用于区分额外训练预算与辅助数据的影响。不能仅据删除预训练组的 0% profile 宣称辅助数据必不可少。两种语料仍有样本重复权重和阶段分布差异，三次训练不足以支撑普遍性结论。", ""]
    with (output / "closure_report.md").open("a", encoding="utf-8") as handle:
        handle.write("\n".join(lines))


if __name__ == "__main__":
    main()
