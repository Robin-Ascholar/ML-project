#!/usr/bin/env python3
"""Cross-audit fixed conditional decoding refinement without test-based selection."""
from __future__ import annotations

import argparse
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
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score, confusion_matrix
from sklearn.model_selection import StratifiedGroupKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import ARMS, CONDITIONS, SEEDS, assignments, sha, write_csv, write_json
from evaluation.closure_alignment import encode, cross_metrics
from src.fasta import FastaRecord, read_fasta, write_fasta


def csv_rows(path):
    with Path(path).open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def scan(executable, profile, fasta, output):
    output.mkdir(parents=True, exist_ok=True)
    with (output / "hmmsearch.log").open("w") as f:
        subprocess.run([str(executable), "--cpu", "2", "--noali", "-Z", "100", "-E", ".001",
            "--tblout", str(output / "hits.tbl"), "--domtblout", str(output / "domains.tbl"),
            str(profile), str(fasta)], stdout=f, stderr=subprocess.STDOUT, check=True)
    hits = {}
    for line in (output / "hits.tbl").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        hits[p[0]] = {"evalue": float(p[4]), "bitscore": float(p[5])}
    for line in (output / "domains.tbl").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        p = line.split()
        if p[0] not in hits:
            continue
        domain = {"ievalue": float(p[12]), "qcov": (int(p[18])-int(p[17])+1)/int(p[2]),
                  "mcov": (int(p[16])-int(p[15])+1)/int(p[5])}
        if domain["ievalue"] < hits[p[0]].get("ievalue", float("inf")):
            hits[p[0]].update(domain)
    return hits


def fit_plm_auditor(data, embeddings, index, output):
    train = [r for r in data if r["split"] == "train" and r["condition_id"] >= 0]
    x = np.asarray([embeddings[index[r["sequence"]]] for r in train])
    y = np.asarray([r["condition_id"] for r in train])
    metadata = {r["sequence_id"]: r for r in csv_rows(ROOT / "data/processed/dataset_v1/metadata.csv")}
    groups = np.asarray([metadata[r["sequence_id"]]["cluster95_component"] for r in train])
    model = make_pipeline(StandardScaler(), LogisticRegression(C=1., class_weight="balanced", solver="liblinear", random_state=42))
    folds = list(StratifiedGroupKFold(4, shuffle=True, random_state=42).split(x, y, groups)) if len(set(groups)) >= 4 else []
    feasible = bool(folds) and all(len(set(y[test])) == 2 and len(set(y[tr])) == 2 for tr, test in folds)
    cv = cross_val_score(model, x, y, cv=folds, scoring="balanced_accuracy").tolist() if feasible else []
    model.fit(x, y)
    joblib.dump(model, output / "plm_auditor.joblib")
    result = {"model": "L2 ESM2 t6_8M mean pooling + StandardScaler + balanced logistic C1",
              "training_count": len(train), "n_cluster95_groups": len(set(groups)),
              "group_cv_balanced_accuracy": cv, "group_cv_feasible": feasible,
              "group_cv_note": "Unavailable when fewer than four groups or folds lack both classes; no random-fold substitute",
              "heldout_used_for_selection": False}
    predictions = []
    for split in ["train", "valid", "test"]:
        selected = [r for r in data if r["split"] == split and r["condition_id"] >= 0]
        true = np.asarray([r["condition_id"] for r in selected])
        predicted = model.predict(np.asarray([embeddings[index[r["sequence"]]] for r in selected]))
        result[split] = {"n": len(selected), "balanced_accuracy": float(balanced_accuracy_score(true, predicted)) if len(set(true)) == 2 else None,
                         "confusion_matrix": confusion_matrix(true, predicted, labels=[0, 1]).tolist()}
        predictions.extend({"id": r["sequence_id"], "split": split, "true_condition": r["condition"], "predicted_condition": CONDITIONS[int(pred)]} for r, pred in zip(selected, predicted))
    write_json(output / "plm_auditor_validation.json", result)
    write_csv(output / "plm_real_predictions.csv", predictions)
    return model, result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", type=Path, default=ROOT / "runs/conditional_refinement_20261202")
    parser.add_argument("--hmmsearch", required=True)
    args = parser.parse_args()
    os.chdir(ROOT)
    suite, output = args.suite, args.suite / "analysis"
    output.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((suite / "protocol.json").read_text())
    for path, digest in protocol["source_sha256"].items():
        if sha(ROOT / path) != digest:
            raise RuntimeError(f"Changed experiment input: {path}")
    manifest = json.loads((suite / "manifest.json").read_text())["runs"]
    if len(manifest) != 108:
        raise RuntimeError("Expected 3 arms x 3 train seeds x 2 scales x 3 sample seeds x 2 conditions")
    cache = np.load(suite / "embeddings.npz")
    sequences, embeddings = cache["sequences"].tolist(), cache["embeddings"]
    index = {s: i for i, s in enumerate(sequences)}
    data = assignments()
    plm, validation = fit_plm_auditor(data, embeddings, index, output)
    original = Path(protocol["source"])
    kmer = joblib.load(original / "analysis/condition_auditor.joblib")
    kmer_probs = kmer.predict_proba(sequences)[:, 1]
    plm_probs = plm.predict_proba(embeddings)[:, 1]
    pf = scan(args.hmmsearch, ROOT / "data/processed/dataset_v1/profiles/PF00741.hmm", suite / "unique_sequences.fasta", output / "pf00741")
    core = scan(args.hmmsearch, ROOT / "runs/closure_20261125/final_analysis/train_core/blue_train_core.hmm", suite / "unique_sequences.fasta", output / "train_core")
    real = read_fasta(ROOT / "data/processed/dataset_v1/all.fasta")
    print(f"Scoring strict novelty against 165 real sequences: {len(sequences)} unique sequences", flush=True)
    identity, qc, tc = cross_metrics(*encode(sequences), *encode([r.sequence for r in real]), 2, -2)
    novel = ~((identity >= .95) & (qc >= .8) & (tc >= .8)).any(axis=1)
    known = {r.sequence for r in real}
    unique_rows = []
    for i, sequence in enumerate(sequences):
        uid = f"u{i:05d}"
        ph, ch = pf.get(uid, {}), core.get(uid, {})
        unique_rows.append({"sequence": sequence, "prob_kmer_Oscillatoriales": float(kmer_probs[i]),
            "prob_plm_Oscillatoriales": float(plm_probs[i]), "profile_pass": bool(ph and ph["evalue"] <= .001),
            "core_coverage_pass": bool(ch and ch.get("ievalue", 1) <= .001 and ch.get("qcov", 0) >= .8 and ch.get("mcov", 0) >= .8),
            "strict_novel": bool(novel[i]), "exact_copy_real": sequence in known,
            "profile_evalue": ph.get("evalue"), "core_qcov": ch.get("qcov"), "core_mcov": ch.get("mcov")})
    write_csv(output / "unique_sequence_metrics.csv", unique_rows)
    runs, rows, pairs = [], [], []
    flags = ["kmer_target", "plm_target", "both_auditors_target", "profile_pass", "core_coverage_pass", "strict_novel", "exact_copy_real", "joint_pass"]
    for run in manifest:
        if sha(ROOT / run["generated"]) != run["sha256"]:
            raise RuntimeError("Generated FASTA hash changed")
        records = read_fasta(ROOT / run["generated"])
        if len(records) != 100 or any(len(r.sequence) != 72 or set(r.sequence) - set("ACDEFGHIKLMNPQRSTVWY") for r in records):
            raise RuntimeError("Invalid generated outputs")
        per_run = []
        for position, record in enumerate(records):
            metric = unique_rows[index[record.sequence]]
            target_k = int(metric["prob_kmer_Oscillatoriales"] > .5) == run["condition_id"]
            target_p = int(metric["prob_plm_Oscillatoriales"] > .5) == run["condition_id"]
            row = {k: run[k] for k in ["arm", "training_seed", "guidance", "sampling_seed", "condition", "condition_id"]}
            row.update({"sequence_id": record.record_id, "pair_index": position, **metric,
                "kmer_target": target_k, "plm_target": target_p, "both_auditors_target": target_k and target_p,
                "joint_pass": target_k and target_p and metric["profile_pass"] and metric["core_coverage_pass"] and metric["strict_novel"]})
            per_run.append(row)
        summary = {k: run[k] for k in ["arm", "training_seed", "guidance", "sampling_seed", "condition"]}
        summary.update({flag: statistics.fmean(r[flag] for r in per_run) for flag in flags})
        summary["unique_ratio"] = len({r.sequence for r in records}) / 100
        runs.append(summary)
        rows.extend(per_run)
    write_csv(output / "per_sequence_metrics.csv", rows)
    write_csv(output / "condition_results.csv", runs)
    for arm in ARMS:
        for seed in SEEDS:
            for guidance in [1., 2.]:
                for sample_seed in protocol["sampling_seeds"]:
                    selected = [r for r in rows if r["arm"] == arm and r["training_seed"] == seed and r["guidance"] == guidance and r["sampling_seed"] == sample_seed]
                    a = [r for r in selected if r["condition_id"] == 0]
                    b = [r for r in selected if r["condition_id"] == 1]
                    pairs.append({"arm": arm, "training_seed": seed, "guidance": guidance, "sampling_seed": sample_seed,
                        "kmer_probability_change": statistics.fmean(y["prob_kmer_Oscillatoriales"]-x["prob_kmer_Oscillatoriales"] for x, y in zip(a, b)),
                        "plm_probability_change": statistics.fmean(y["prob_plm_Oscillatoriales"]-x["prob_plm_Oscillatoriales"] for x, y in zip(a, b)),
                        "hamming_fraction": statistics.fmean(sum(c != d for c, d in zip(x["sequence"], y["sequence"]))/72 for x, y in zip(a, b))})
    write_csv(output / "paired_switches.csv", pairs)
    seed_rows = []
    for arm in ARMS:
        for guidance in [1., 2.]:
            for seed in SEEDS:
                selected = [r for r in runs if r["arm"] == arm and r["training_seed"] == seed and r["guidance"] == guidance]
                row = {"arm": arm, "guidance": guidance, "training_seed": seed}
                row.update({flag: statistics.fmean(r[flag] for r in selected) for flag in flags + ["unique_ratio"]})
                selected_pairs = [r for r in pairs if r["arm"] == arm and r["training_seed"] == seed and r["guidance"] == guidance]
                row.update({metric: statistics.fmean(r[metric] for r in selected_pairs) for metric in ["kmer_probability_change", "plm_probability_change", "hamming_fraction"]})
                seed_rows.append(row)
    write_csv(output / "training_seed_results.csv", seed_rows)
    aggregate = []
    for arm in ARMS:
        for guidance in [1., 2.]:
            selected = [r for r in seed_rows if r["arm"] == arm and r["guidance"] == guidance]
            row = {"arm": arm, "guidance": guidance, "n_training_seeds": 3, "n_sampling_seeds_per_training": 3}
            for key in selected[0]:
                if key in ["arm", "guidance", "training_seed"]:
                    continue
                values = [r[key] for r in selected]
                row[key + "_mean"] = statistics.fmean(values)
                row[key + "_sample_std"] = statistics.stdev(values)
            aggregate.append(row)
    write_csv(output / "summary.csv", aggregate)
    differences = []
    for arm in ARMS:
        for seed in SEEDS:
            a, b = [next(r for r in seed_rows if r["arm"] == arm and r["training_seed"] == seed and r["guidance"] == g) for g in [1., 2.]]
            for metric in flags + ["unique_ratio", "kmer_probability_change", "plm_probability_change", "hamming_fraction"]:
                differences.append({"arm": arm, "training_seed": seed, "metric": metric, "scale1": a[metric], "scale2": b[metric], "difference": b[metric]-a[metric]})
    write_csv(output / "paired_guidance_differences.csv", differences)
    candidates = {}
    for r in rows:
        if r["arm"] == "conditional" and r["guidance"] == 2 and r["joint_pass"]:
            candidates.setdefault((r["condition"], r["sequence"]), r)
    write_csv(output / "refined_candidates.csv", list(candidates.values()))
    write_fasta([FastaRecord(r["sequence_id"], f"requested_order={r['condition']} computational_candidate=true guidance=2", r["sequence"]) for r in candidates.values()], output / "refined_candidates.fasta")
    write_json(output / "metadata.json", {"date": "2026-12-02", "n_generated": len(rows), "n_candidates_condition_deduplicated": len(candidates),
        "n_candidates_global_unique": len({r["sequence"] for r in candidates.values()}),
        "limitations": ["Two sequence proxies are correlated and not biological truth", "Order, not species or function", "Historical test not blind and only 13 records", "Scale fixed before refinement, not independently validated optimum", "Decoding did not retrain or change original test NLL"],
        "input_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [suite/"protocol.json", suite/"manifest.json", suite/"embeddings.npz", Path(__file__).resolve()]},
        "numpy": np.__version__, "sklearn": sklearn.__version__, "joblib": joblib.__version__})
    for r in aggregate:
        print(r["arm"], r["guidance"], {k: round(r[k+"_mean"], 4) for k in ["kmer_target", "plm_target", "profile_pass", "strict_novel", "joint_pass"]}, flush=True)


if __name__ == "__main__":
    main()
