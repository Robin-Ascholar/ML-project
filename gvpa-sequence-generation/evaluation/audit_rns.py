#!/usr/bin/env python3
"""Reproducible GvpA-local RNS stress test; no generator training or filtering.

Data are read from one pinned Git commit, without switching/merging branches.
The pretrained encoder is loaded offline. Natural train sequences and their
shuffles form the reference bank; valid calibrates empirical thresholds, test
only evaluates. Global-fold/function conclusions are intentionally out of scope.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import csv
from dataclasses import asdict, dataclass
import hashlib
import io
import json
import platform
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
REPO = PROJECT.parent
sys.path.insert(0, str(PROJECT))
from evaluation.rns_core import (
    AMINO_ACIDS, alignment_statistics, auc, composition_distance,
    diagnostic_zone, empirical_threshold, mutate_positions, nearest_natural,
    normalize, paired_bootstrap_auc, rns_scores, sequence_positions,
    shuffled_sequence, stable_seed,
)

SOURCE_COMMIT = "968be848330b05ce9f993697de2f045577048287"
MODEL_ID = "facebook/esm2_t6_8M_UR50D"
MODEL_REVISION = "c731040fcd8d73dceaa04b0a8e6329b345b0f5df"
MODEL_SHA256 = "24c5fa474c48f3b754b86efe752d5f189d2bcd88190fa2270fc92b2ef3034189"
DATA = "gvpa-sequence-generation/data/processed/dataset_v1"
RUNS = "gvpa-sequence-generation/runs"
CONTROL_TYPES = ["shuffle", "core_preserved_shuffle", "mutate_conserved", "mutate_variable"]


@dataclass
class Record:
    uid: str
    source_id: str
    sequence: str
    group: str
    kind: str
    split: str
    parent_id: str = ""
    replicate_seed: int = -1
    changed_positions: str = ""
    locked_positions: str = ""


def read_fasta_text(text: str) -> list[tuple[str, str]]:
    result, name, chunks = [], None, []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        if line.startswith(">"):
            if name is not None:
                result.append((name, "".join(chunks).upper()))
            name, chunks = line[1:].split()[0], []
        elif name is None:
            raise ValueError("FASTA residues precede a header")
        else:
            chunks.append(line)
    if name is not None:
        result.append((name, "".join(chunks).upper()))
    if not result or len({name for name, _ in result}) != len(result):
        raise ValueError("Empty FASTA or duplicate identifiers")
    return result


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        raise ValueError(f"No rows for {path}")
    with path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def digest(value: bytes) -> str:
    return hashlib.sha256(value).hexdigest()


class GitSource:
    def __init__(self, ref: str):
        self.commit = subprocess.check_output(
            ["git", "rev-parse", f"{ref}^{{commit}}"], cwd=REPO, text=True
        ).strip()
        self.files: dict[str, str] = {}

    def read(self, path: str) -> bytes:
        value = subprocess.check_output(["git", "show", f"{self.commit}:{path}"], cwd=REPO)
        self.files[path] = digest(value)
        return value

    def fasta(self, path: str) -> list[tuple[str, str]]:
        return read_fasta_text(self.read(path).decode())

    def json(self, path: str) -> Any:
        return json.loads(self.read(path))


def load_records(source: GitSource) -> tuple[list[Record], list[dict[str, Any]], dict[str, str]]:
    all_sequences = dict(source.fasta(f"{DATA}/all.fasta"))
    aligned = dict(source.fasta(f"{DATA}/all.mafft.fasta"))
    seen: set[str] = set()
    records = []
    for split in ["train", "valid", "test"]:
        for name, sequence in source.fasta(f"{DATA}/{split}.fasta"):
            if name in seen or all_sequences.get(name) != sequence or aligned[name].replace("-", "") != sequence:
                raise ValueError("Frozen split/alignment integrity failure")
            seen.add(name)
            records.append(Record(f"real::{name}", name, sequence, f"real_{split}", "real", split, name))
    if seen != set(all_sequences) or len(set(all_sequences.values())) != len(all_sequences):
        raise ValueError("Frozen real data must be unique and exhaustively split")
    seeds_manifest = source.json(f"{RUNS}/rq3_seed_manifest.json")
    for item in seeds_manifest["runs"]:
        for name, sequence in source.fasta(f"{RUNS}/{item['generated']}"):
            records.append(Record(f"{item['model']}::{name}", name, sequence, item["model"], item["model_type"], "generated"))
    final_manifest = source.json(f"{RUNS}/final_model_manifest.json")
    for item in final_manifest["runs"]:
        if item["model_type"] == "baseline":
            for name, sequence in source.fasta(f"{RUNS}/{item['generated']}"):
                records.append(Record(f"{item['model']}::{name}", name, sequence, item["model"], "baseline", "generated"))
    for record in records:
        if not record.sequence or set(record.sequence) - set(AMINO_ACIDS):
            raise ValueError(f"Illegal/empty sequence: {record.uid}")
    stats = alignment_statistics([aligned[r.source_id] for r in records if r.split == "train"])
    return records, stats, aligned


def build_controls(
    real: list[Record], aligned: dict[str, str], stats: list[dict[str, Any]],
    seeds: list[int], mutations: int,
) -> list[Record]:
    result = []
    eligible = [i for i, row in enumerate(stats) if row["occupancy"] >= .9]
    ordered = sorted(eligible, key=lambda i: (stats[i]["entropy_bits"], i))
    high = set(ordered[:max(mutations, len(ordered) // 4)])
    low = set(ordered[-max(mutations, len(ordered) // 4):])
    if high & low:
        raise ValueError("Not enough disjoint high/low conservation columns")
    locked_cols = {i for i in eligible if stats[i]["modal_fraction"] >= .95}
    for record in real:
        if record.split not in {"valid", "test"}:
            continue
        mapping = sequence_positions(aligned[record.source_id])
        locked = sorted(mapping[i] for i in locked_cols if i in mapping)
        for seed in seeds:
            for kind in CONTROL_TYPES:
                rng = np.random.default_rng(stable_seed(seed, record.source_id, kind))
                if kind in {"shuffle", "core_preserved_shuffle"}:
                    lock = locked if kind == "core_preserved_shuffle" else []
                    sequence = shuffled_sequence(record.sequence, rng, lock)
                else:
                    columns = high if kind == "mutate_conserved" else low
                    available = sorted(mapping[i] for i in columns if i in mapping)
                    if len(available) < mutations:
                        raise ValueError(f"Too few mutation sites: {record.uid}")
                    sites = sorted(map(int, rng.choice(available, size=mutations, replace=False)))
                    sequence = mutate_positions(record.sequence, sites, rng)
                    lock = []
                changed = [str(i + 1) for i, (a, b) in enumerate(zip(record.sequence, sequence)) if a != b]
                result.append(Record(
                    f"control::{record.source_id}::{kind}::{seed}", record.source_id,
                    sequence, f"control_{kind}", "control", record.split,
                    record.source_id, seed, ";".join(changed), ";".join(str(i + 1) for i in lock),
                ))
    return result


def build_backgrounds(train: list[Record], seeds: list[int], max_ratio: int) -> list[Record]:
    result = []
    forbidden = {r.sequence for r in train}
    for seed in seeds:
        used = set()
        for record in train:
            for replica in range(max_ratio):
                rng = np.random.default_rng(stable_seed("background", seed, record.source_id, replica))
                for attempt in range(100):
                    sequence = shuffled_sequence(record.sequence, rng)
                    if sequence not in forbidden and sequence not in used:
                        break
                else:
                    raise RuntimeError("Could not construct unique random reference")
                used.add(sequence)
                result.append(Record(
                    f"background::{seed}::{record.source_id}::{replica}", record.source_id,
                    sequence, "random_reference", "background", "train",
                    record.source_id, seed, str(replica), "",
                ))
    return result


def embed(records: list[Record], model_dir: Path, batch_size: int, device: str, cache: Path) -> tuple[np.ndarray, dict[str, Any]]:
    import torch
    import transformers
    from transformers import AutoModel, AutoTokenizer
    fingerprint = digest(json.dumps(
        {"inputs": [(r.uid, r.sequence) for r in records], "weights": MODEL_SHA256, "pooling": "residue_mean_last"},
        ensure_ascii=False, sort_keys=True,
    ).encode())
    if cache.exists():
        saved = np.load(cache, allow_pickle=False)
        if str(saved["fingerprint"].item()) != fingerprint:
            raise RuntimeError("Embedding cache belongs to different inputs; choose a new output directory")
        print("Reusing checksum-matched embedding cache", flush=True)
        return saved["embeddings"].copy(), {
            "cache_reused": True, "fingerprint": fingerprint,
            "original_runtime": json.loads(str(saved["runtime_json"].item())) if "runtime_json" in saved else None,
        }
    weight_path = model_dir / "model.safetensors"
    if digest(weight_path.read_bytes()) != MODEL_SHA256:
        raise ValueError("Encoder weights do not match the pinned public model")
    torch.manual_seed(42)
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable")
    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    model = AutoModel.from_pretrained(str(model_dir), local_files_only=True, add_pooling_layer=False).eval().to(device)
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(records), batch_size):
            encoded = tokenizer(
                [r.sequence for r in records[start:start + batch_size]],
                padding=True, return_tensors="pt", return_special_tokens_mask=True,
            )
            special = encoded.pop("special_tokens_mask").to(device)
            encoded = {key: value.to(device) for key, value in encoded.items()}
            mask = encoded["attention_mask"].bool() & ~special.bool()
            hidden = model(**encoded).last_hidden_state
            vectors.append(((hidden * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True)).cpu().numpy())
            if start == 0 or (start // batch_size) % 10 == 0:
                print(f"Embedded {min(start + batch_size, len(records))}/{len(records)} sequences", flush=True)
    embeddings = normalize(np.concatenate(vectors)).astype(np.float32)
    info = {"cache_reused": False, "fingerprint": fingerprint, "device": device,
            "torch": torch.__version__, "transformers": transformers.__version__, "dtype": "float32"}
    np.savez_compressed(
        cache, embeddings=embeddings, ids=np.asarray([r.uid for r in records]),
        sequence_sha256=np.asarray([digest(r.sequence.encode()) for r in records]),
        fingerprint=np.asarray(fingerprint), runtime_json=np.asarray(json.dumps(info)),
    )
    del model
    if device == "cuda":
        torch.cuda.empty_cache()
    return embeddings, info


def verify_previous_embeddings(source: GitSource, records: list[Record], vectors: np.ndarray) -> dict[str, Any]:
    old_path = f"{RUNS}/rq3_esm2_seed_retest/esm2_embeddings.npz"
    old = np.load(io.BytesIO(source.read(old_path)), allow_pickle=False)
    lookup = {(r.source_id, "Real cyanobacterial GvpA" if r.kind == "real" else r.group): i for i, r in enumerate(records)}
    indexes = [lookup[(str(name), str(label))] for name, label in zip(old["ids"], old["labels"])]
    error = float(np.max(np.abs(normalize(old["embeddings"]) - vectors[indexes])))
    if error > 1e-4:
        raise RuntimeError(f"Fresh encoder does not reproduce old embeddings: max error {error}")
    return {"path": old_path, "rows": len(indexes), "maximum_absolute_component_error": error, "tolerance": 1e-4}


def profile_scan(source: GitSource, records: list[Record], output: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import pyhmmer
    alphabet = pyhmmer.easel.Alphabet.amino()
    block = pyhmmer.easel.DigitalSequenceBlock(alphabet, [
        pyhmmer.easel.TextSequence(name=f"r{i}".encode(), sequence=r.sequence).digitize(alphabet)
        for i, r in enumerate(records)
    ])
    with pyhmmer.plan7.HMMFile(io.BytesIO(source.read(f"{DATA}/profiles/PF00741.hmm"))) as handle:
        hmm = next(handle)
    # Fixed Z=100 removes query-pool size as a confounder. --max-style filters
    # permit stress-test controls to receive scores even when weak matches.
    hits = next(pyhmmer.hmmer.hmmsearch(
        hmm, block, cpus=2, Z=100, E=1000, domE=1000,
        F1=1, F2=1, F3=1, bias_filter=False,
    ))
    with (output / "pf00741_scan.tblout").open("wb") as handle:
        hits.write(handle, format="targets")
    results = [{"profile_hit": False, "profile_bitscore": "", "profile_evalue_z100": ""} for _ in records]
    for hit in hits:
        name = hit.name.decode() if isinstance(hit.name, bytes) else hit.name
        index = int(name[1:])
        results[index] = {
            "profile_hit": bool(hit.evalue <= 1e-3),
            "profile_bitscore": float(hit.score), "profile_evalue_z100": float(hit.evalue),
        }
    return results, {"pyhmmer": pyhmmer.__version__, "profile": "PF00741.24", "Z": 100,
                     "evalue_cutoff": 1e-3, "filter_mode": "max sensitivity; not identical to historical default-filter CLI"}


def exclusions(queries: list[Record], references: list[Record], train: list[Record]) -> np.ndarray:
    train_parent_by_sequence = {r.sequence: r.source_id for r in train}
    result = np.zeros((len(queries), len(references)), dtype=bool)
    for i, query in enumerate(queries):
        parent = query.parent_id if query.parent_id in {r.source_id for r in train} else train_parent_by_sequence.get(query.sequence)
        result[i] = [r.sequence == query.sequence or (bool(parent) and r.parent_id == parent) for r in references]
    return result


def stress_metrics(rows: list[dict[str, Any]], repeats: int) -> list[dict[str, Any]]:
    result = []
    for split in ["valid", "test"]:
        natural_rows = [r for r in rows if r["kind"] == "real" and r["split"] == split]
        for control in CONTROL_TYPES:
            controls = [r for r in rows if r["kind"] == "control" and r["split"] == split and r["group"] == f"control_{control}"]
            for metric in ["rns", "nearest_train_cosine", "aa_composition_l1", "profile_failure"]:
                def score(row):
                    return 1.0 - float(row["profile_hit"]) if metric == "profile_failure" else float(row[metric])
                natural = {r["source_id"]: score(r) for r in natural_rows}
                perturbed = defaultdict(list)
                for row in controls:
                    perturbed[row["parent_id"]].append(score(row))
                point, lower, upper = paired_bootstrap_auc(natural, perturbed, repeats, stable_seed(split, control, metric))
                validation = [score(r) for r in rows if r["kind"] == "real" and r["split"] == "valid"]
                threshold = empirical_threshold(validation)
                result.append({"split": split, "control": control, "metric": metric,
                               "n_parents": len(natural), "n_controls": len(controls),
                               "auroc": point, "parent_bootstrap_q025": lower, "parent_bootstrap_q975": upper,
                               "valid_empirical_threshold": threshold,
                               "natural_alert_rate": float(np.mean([v > threshold for v in natural.values()])),
                               "control_alert_rate": float(np.mean([score(r) > threshold for r in controls]))})
    return result


def make_cases(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cases = []
    real_alerts = sorted([r for r in rows if r["kind"] == "real" and r["rns_alert"]], key=lambda r: -r["rns"])
    generated = [r for r in rows if r["split"] == "generated" and r["kind"] != "baseline"]
    categories = [
        ("known_real_rns_alert_not_a_rejection", real_alerts),
        ("profile_pass_but_both_alert", sorted([r for r in generated if r["profile_hit"] and r["diagnostic_zone"] == "distance_and_rns_alert"], key=lambda r: -r["rns"])),
        ("distance_only_do_not_call_nonfunctional", sorted([r for r in generated if r["diagnostic_zone"] == "distance_only_unresolved"], key=lambda r: -r["nearest_train_cosine"])),
        ("rns_only_proxy_conflict", sorted([r for r in generated if r["diagnostic_zone"] == "rns_only_conflict"], key=lambda r: -r["rns"])),
    ]
    for label, candidates in categories:
        for row in candidates[:3]:
            cases.append({"case": label, "uid": row["uid"], "group": row["group"],
                          "profile_hit": row["profile_hit"], "rns": row["rns"],
                          "nearest_train_cosine": row["nearest_train_cosine"], "diagnostic_zone": row["diagnostic_zone"]})
    return cases


def mutation_pairs(rows: list[dict[str, Any]], repeats: int) -> list[dict[str, Any]]:
    result = []
    for split in ["valid", "test"]:
        for metric in ["rns", "nearest_train_cosine", "aa_composition_l1", "profile_failure"]:
            per_parent = defaultdict(lambda: defaultdict(list))
            for row in rows:
                if row["kind"] == "control" and row["split"] == split and row["group"] in {"control_mutate_conserved", "control_mutate_variable"}:
                    score = 1 - float(row["profile_hit"]) if metric == "profile_failure" else float(row[metric])
                    per_parent[row["parent_id"]][row["group"]].append(score)
            differences = np.asarray([
                np.mean(v["control_mutate_conserved"]) - np.mean(v["control_mutate_variable"])
                for v in per_parent.values()
            ])
            rng = np.random.default_rng(stable_seed("paired", split, metric))
            means = [float(np.mean(rng.choice(differences, size=len(differences), replace=True))) for _ in range(repeats)]
            result.append({"split": split, "metric": metric, "n_parents": len(differences),
                           "mean_conserved_minus_variable": float(differences.mean()),
                           "parent_bootstrap_q025": float(np.quantile(means, .025)),
                           "parent_bootstrap_q975": float(np.quantile(means, .975))})
    return result


def summarize(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped = defaultdict(list)
    for row in rows:
        key = row["group"] + (f" / {row['split']}" if row["kind"] == "control" else "")
        grouped[key].append(row)
    result = []
    for group, values in grouped.items():
        zones = Counter(r["diagnostic_zone"] for r in values)
        result.append({
            "group": group, "n": len(values), "profile_hit_rate": float(np.mean([r["profile_hit"] for r in values])),
            "rns_mean": float(np.mean([r["rns"] for r in values])),
            "rns_q25": float(np.quantile([r["rns"] for r in values], .25)),
            "rns_q75": float(np.quantile([r["rns"] for r in values], .75)),
            "rns_alert_rate": float(np.mean([r["rns_alert"] for r in values])),
            "distance_alert_rate": float(np.mean([r["distance_alert"] for r in values])),
            "distance_and_rns_alert_rate": zones["distance_and_rns_alert"] / len(values),
            "distance_only_unresolved_rate": zones["distance_only_unresolved"] / len(values),
            "no_alert_rate": zones["no_alert_at_this_resolution"] / len(values),
        })
    return result


def report(output: Path, metadata: dict[str, Any], groups: list[dict[str, Any]], stress: list[dict[str, Any]], pairs: list[dict[str, Any]], cases: list[dict[str, Any]], sensitivity: list[dict[str, Any]]) -> None:
    calibration = metadata["calibration"]
    lines = [
        "# GvpA：RNS 与 ESM2 评价压力测试及优化", "",
        "本报告由实际序列、实际 ESM2 推理和 PF00741 扫描生成，不含模拟嵌入或功能标签。", "",
        "## 先看结论", "",
        "RNS 可补充表示可靠性诊断，但不是全面优于最近训练序列距离的新指标。两者源自同一 ESM2 嵌入，不能称独立生物学验证。最终方案保留两条轴及其冲突，不用加权总分掩盖差异。", "",
        "## 1. 方法与改动", "",
        "- 文献依据：[Prabakaran & Bromberg, Nature Methods 2026](https://doi.org/10.1038/s41592-026-03028-7)。实现其随机近邻比例定义，而非调用作者软件；本实验是家族局部适配，不是原文全局实验的完整复现。",
        f"- 数据固定到 Git `{metadata['source_commit']}`，不切换或覆盖当前工作分支。",
        "- 自然参照只使用 139 条 train；每条 train 独立打乱 1 或 5 次形成随机背景。主设置为自然:随机=1:1、k=10、背景 seed=17。另测 k=5/20 和背景 seed=29/43。",
        "- 对照来自 valid/test 父序列，使用 3 个扰动种子；包括完全打乱、保守核心锁定后打乱、4 个保守位点突变、4 个可变位点突变。没有预设这些对照全部无功能。",
        "- 保守性只按 train 残基计算，但复用冻结的全体 MAFFT 对齐坐标；存在对齐层面的转导信息，不能称严格从头盲测。",
        "- 使用同一预训练 ESM2 的最后层残基均值，排除特殊与 padding token；余弦近邻，不将查询放入随机背景。排除精确自身及 train 父序列的整个派生背景族。",
        f"- 阈值仅用 {calibration['n_valid']} 条 valid 的经验 95% 分位数：RNS > {calibration['rns_threshold']:.6g}、最近 train 余弦距离 > {calibration['distance_cosine_threshold']:.6g} 为告警。阈值相等不告警。",
        "- 这些阈值没有分布无关或 conformal 覆盖保证；valid 很小，且历史项目曾用留出数据做分析，本次 test 只是协议固定后的评估，不是全新外部测试。",
        "- 父序列 bootstrap 避免把三次扰动当成独立样本，但没有消除不同父序列之间的同源关联；区间不能解释为生物功能差异的显著性。",
        "- 重算真实留出样本的实际告警率，不再把所有真实序列的离群标记强制置零。RNS 与距离分开解释，不输出单一功能分数、不自动丢弃候选。",
        "- Profile 使用 PyHMMER，固定搜索空间 Z=100 和 E≤1e-3，并开启最大敏感度；与历史默认过滤器扫描略有不同，历史结果不被覆盖。", "",
        "## 2. 真实序列、生成序列与压力对照", "",
        "RNS 表示随机背景近邻占比；高分是表示/背景相似性告警，不是无功能概率。", "",
        "| 组别 | n | Profile | 平均 RNS | RNS 告警 | 距离告警 | 双告警 | 仅距离、待解释 |",
        "|---|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in groups:
        lines.append(f"| {row['group']} | {row['n']} | {row['profile_hit_rate']:.1%} | {row['rns_mean']:.3f} | {row['rns_alert_rate']:.1%} | {row['distance_alert_rate']:.1%} | {row['distance_and_rns_alert_rate']:.1%} | {row['distance_only_unresolved_rate']:.1%} |")
    lines += ["", "## 3. 测试集配对扰动的区分能力", "",
              "高分方向均为更接近人工扰动；AUROC=0.5 为随机区分。区间按父序列重采样，而不是把同一父序列的三次扰动当作独立样本。每种对照仅 13 个测试父序列，区间仅为探索性区间。", "",
              "| 对照 | 指标 | AUROC | 父序列 bootstrap 95% 区间 |", "|---|---|---:|---|" ]
    for row in stress:
        if row["split"] == "test":
            lines.append(f"| {row['control']} | {row['metric']} | {row['auroc']:.3f} | [{row['parent_bootstrap_q025']:.3f}, {row['parent_bootstrap_q975']:.3f}] |")
    lines += ["", "### 在相同 valid-only 校准规则下的告警率", "",
              "下表是人工扰动被检出的比例，不是失功能检出率。不能把较高检出率单独视作更好的生物学预测。", "",
              "| 测试扰动 | RNS 告警 | 距离告警 |", "|---|---:|---:|" ]
    for control in CONTROL_TYPES:
        current = {r["metric"]: r for r in stress if r["split"] == "test" and r["control"] == control}
        lines.append(f"| {control} | {current['rns']['control_alert_rate']:.1%} | {current['nearest_train_cosine']['control_alert_rate']:.1%} |")
    lines += ["", "RNS 在部分固定阈值压力对照中告警更多，但其 AUROC 未超过距离；可变位点轻微扰动也不能被 RNS 稳定区分。这些结果应一起报告，不能只选有利数字。", ""]
    lines += ["", "## 4. 相同 4 个突变：位置敏感性", "",
              "表中差值为保守位点突变减去可变位点突变；两组突变数量相同，但氨基酸组成变化并非严格匹配，因此不是纯结构因果实验。", "",
              "| 指标 | test 父序列平均差值 | 父序列 bootstrap 95% 区间 |", "|---|---:|---|" ]
    for row in pairs:
        if row["split"] == "test":
            lines.append(f"| {row['metric']} | {row['mean_conserved_minus_variable']:.5f} | [{row['parent_bootstrap_q025']:.5f}, {row['parent_bootstrap_q975']:.5f}] |")
    configurations = sorted({(r["background_seed"], r["random_to_natural_ratio"], r["k"]) for r in sensitivity})
    rankings, threshold_values = 0, []
    for seed, ratio, k in configurations:
        current = [r for r in sensitivity if r["background_seed"] == seed and r["random_to_natural_ratio"] == ratio and r["k"] == k]
        means = {kind: np.mean([r["rns_mean"] for r in current if r["group"].startswith(kind)]) for kind in ["LSTM", "VAE", "GAN"]}
        rankings += bool(means["LSTM"] < means["VAE"] < means["GAN"])
        threshold_values.append(current[0]["valid_threshold"])
    lines += ["", "### 随机背景与 k 的敏感性", "",
              f"18 组配置中，三种深度模型按采样组平均的 RNS 顺序 LSTM < VAE < GAN 在 {rankings}/{len(configurations)} 组成立。校准阈值却在 {min(threshold_values):.3f}–{max(threshold_values):.3f} 之间变化，不能跨背景比例直接沿用阈值。", "",
              "## 5. 如何解释优化后的诊断", "",
              "| 距离告警 | RNS 告警 | 解释边界 |", "|---|---|---|",
              "| 否 | 否 | 当前分辨率下无告警；不是功能通过。 |",
              "| 是 | 否 | 离开训练近邻，但不接近本实验随机背景：待解释的新颖/偏移候选，不能自动判无效。 |",
              "| 否 | 是 | 两种代理冲突，需要案例检查。 |",
              "| 是 | 是 | 同时出现家族距离与随机背景相似性告警，优先人工复查。 |", "",
              "### 具体案例", "",
              "真实序列也可能触发告警；候选是否失功能需要额外验证。以下案例用于暴露代理之间的冲突，而不是发布淘汰名单。", "",
              "| 类型 | 序列 | Profile | RNS | 最近 train 余弦距离 |", "|---|---|---|---:|---:|" ]
    for case in cases:
        lines.append(f"| {case['case']} | `{case['uid']}` | {case['profile_hit']} | {case['rns']:.2f} | {case['nearest_train_cosine']:.5f} |")
    lines += ["", "## 6. 结果文件", "",
              "- `per_sequence_audit.csv`：逐条序列、RNS、距离、profile、对照位置及双轴诊断。",
              "- `group_summary.csv`：组别汇总；`stress_test_auc.csv`：按 split 分开的配对评估。",
              "- `sensitivity_summary.csv`：18 个 k/比例/背景种子配置，逐配置用 valid 校准。",
              "- `mutation_position_pairs.csv`：同编辑数的位点对照。",
              "- `case_studies.csv`：真实告警、profile/嵌入冲突、仅距离告警的可追溯案例。",
              "- `records.csv`、`audit_sequences.fasta`、`training_conservation.csv`：完整输入和训练保守性。",
              "- `embeddings.npz`：真实计算的嵌入缓存和序列哈希；`metadata.json`：源码、数据、模型与参数溯源。",
              "- `figures/*.svg`：可缩放科学图，不依赖二维投影下结论。", "",
              "## 7. 不能据此声称什么", "",
              "不能声称真实功能、组装、折叠得到验证；不能把本地 GvpA 背景 RNS 当成论文的全蛋白空间分数；不能把 RNS=0 解读为充分学到了 GvpA 分布；也不能把同一模型的多个采样种子说成独立训练复测。", ""]
    (output / "RNS_评估优化报告.md").write_text("\n".join(lines), encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-ref", default=SOURCE_COMMIT)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, default=PROJECT / "runs/rns_audit_v1")
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--bootstrap-repeats", type=int, default=1000)
    args = parser.parse_args()
    if args.batch_size < 1 or args.bootstrap_repeats < 100:
        parser.error("batch-size must be positive; bootstrap-repeats must be >=100")
    start = time.time()
    output = args.output_dir.resolve()
    output.mkdir(parents=True, exist_ok=True)
    source = GitSource(args.source_ref)
    records, stats, aligned = load_records(source)
    real = [r for r in records if r.kind == "real"]
    train = [r for r in real if r.split == "train"]
    controls = build_controls(real, aligned, stats, [101, 211, 307], 4)
    query = records + controls
    backgrounds = build_backgrounds(train, [17, 29, 43], 5)
    all_records = query + backgrounds
    write_csv(output / "records.csv", [asdict(r) for r in all_records])
    write_csv(output / "training_conservation.csv", stats)
    with (output / "audit_sequences.fasta").open("w") as handle:
        for i, r in enumerate(all_records):
            handle.write(f">r{i} {r.uid}\n{r.sequence}\n")
    print(f"Queries={len(query)}, train references={len(train)}, random reference sequences={len(backgrounds)}", flush=True)
    vectors, embedding_info = embed(all_records, args.model_dir.resolve(), args.batch_size, args.device, output / "embeddings.npz")
    previous_match = verify_previous_embeddings(source, records, vectors[:len(records)])
    print(f"Old embedding verification: {previous_match}", flush=True)
    profiles, profile_info = profile_scan(source, query, output)
    train_indexes = [i for i, r in enumerate(query) if r.kind == "real" and r.split == "train"]
    train_vectors = vectors[train_indexes]
    d_train = nearest_natural(vectors[:len(query)], train_vectors, exclusions(query, train, train))
    valid_indexes = [i for i, r in enumerate(query) if r.kind == "real" and r.split == "valid"]
    distance_threshold = empirical_threshold(d_train[valid_indexes])
    sensitivity = []
    primary = None
    primary_threshold = None
    background_offset = len(query)
    for seed in [17, 29, 43]:
        for ratio in [1, 5]:
            selected = [(i, r) for i, r in enumerate(backgrounds) if r.replicate_seed == seed and int(r.changed_positions) < ratio]
            refs = train + [r for _, r in selected]
            ref_vectors = np.concatenate([train_vectors, vectors[[background_offset + i for i, _ in selected]]])
            scores = rns_scores(vectors[:len(query)], ref_vectors, [False] * len(train) + [True] * len(selected), [5, 10, 20], exclusions(query, refs, train))
            for k, values in scores.items():
                threshold = empirical_threshold(values[valid_indexes])
                if seed == 17 and ratio == 1 and k == 10:
                    primary, primary_threshold = values, threshold
                grouped_indexes = defaultdict(list)
                for i, row in enumerate(query):
                    key = row.group + (f" / {row.split}" if row.kind == "control" else "")
                    grouped_indexes[key].append(i)
                for group, indexes in grouped_indexes.items():
                    sensitivity.append({"background_seed": seed, "random_to_natural_ratio": ratio, "k": k,
                                        "group": group, "n": len(indexes), "rns_mean": float(values[indexes].mean()),
                                        "valid_threshold": threshold, "rns_alert_rate": float(np.mean(values[indexes] > threshold))})
    assert primary is not None and primary_threshold is not None
    train_counts = Counter("".join(r.sequence for r in train))
    denominator = sum(train_counts.values())
    train_composition = {aa: train_counts[aa] / denominator for aa in AMINO_ACIDS}
    rows = []
    for i, record in enumerate(query):
        row = asdict(record)
        row.update({"length": len(record.sequence), "rns": float(primary[i]),
                    "nearest_train_cosine": float(d_train[i]),
                    "nearest_train_unit_l2": float(np.sqrt(2 * d_train[i])),
                    "aa_composition_l1": composition_distance(record.sequence, train_composition),
                    "rns_alert": bool(primary[i] > primary_threshold),
                    "distance_alert": bool(d_train[i] > distance_threshold),
                    "diagnostic_zone": diagnostic_zone(float(d_train[i]), float(primary[i]), distance_threshold, primary_threshold)})
        row.update(profiles[i])
        rows.append(row)
    groups = summarize(rows)
    stress = stress_metrics(rows, args.bootstrap_repeats)
    pairs = mutation_pairs(rows, args.bootstrap_repeats)
    cases = make_cases(rows)
    write_csv(output / "per_sequence_audit.csv", rows)
    write_csv(output / "group_summary.csv", groups)
    write_csv(output / "stress_test_auc.csv", stress)
    write_csv(output / "sensitivity_summary.csv", sensitivity)
    write_csv(output / "mutation_position_pairs.csv", pairs)
    write_csv(output / "case_studies.csv", cases)
    metadata = {
        "source_commit": source.commit, "source_files_sha256": source.files,
        "implementation_sha256": {
            name: digest((PROJECT / name).read_bytes()) for name in [
                "evaluation/audit_rns.py", "evaluation/rns_core.py", "evaluation/rns_figures.py",
                "evaluation/score_rns.py", "tests/test_rns_audit.py", "requirements-rns.txt",
            ]
        },
        "command": sys.argv,
        "encoder": {"model_id": MODEL_ID, "revision": MODEL_REVISION, "weights_sha256": MODEL_SHA256,
                    "pooling": "last-layer mean, residue tokens only", "normalization": "unit L2; cosine distances", **embedding_info},
        "previous_embedding_verification": previous_match,
        "n_query_sequences": len(query), "n_background_sequences": len(backgrounds),
        "n_train": len(train), "n_valid": len(valid_indexes), "n_test": sum(r.kind == "real" and r.split == "test" for r in query),
        "primary": {"k": 10, "background_seed": 17, "random_to_natural_ratio": 1},
        "sensitivity": {"ks": [5, 10, 20], "background_seeds": [17, 29, 43], "random_to_natural_ratios": [1, 5]},
        "controls": {"seeds": [101, 211, 307], "mutations": 4, "core_occupancy": .9, "core_modal_fraction": .95,
                     "mutation_site_selection": "disjoint top/bottom entropy quartiles on train-occupied alignment columns"},
        "calibration": {"n_valid": len(valid_indexes), "quantile": .95, "comparison": "strictly greater than threshold",
                        "rns_threshold": primary_threshold, "distance_cosine_threshold": distance_threshold,
                        "distance_unit_l2_threshold": float(np.sqrt(2 * distance_threshold)), "coverage_guarantee": False},
        "profile_scan": profile_info, "bootstrap": {"unit": "source parent sequence", "repeats": args.bootstrap_repeats},
        "python": sys.version, "platform": platform.platform(), "numpy": np.__version__,
        "elapsed_seconds": time.time() - start,
    }
    (output / "metadata.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    report(output, metadata, groups, stress, pairs, cases, sensitivity)
    from evaluation.rns_figures import build_figures
    build_figures(output, rows, groups, stress, sensitivity, metadata)
    print(json.dumps({"output": str(output), "queries": len(query), "elapsed_seconds": time.time() - start,
                      "calibration": metadata["calibration"]}, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
