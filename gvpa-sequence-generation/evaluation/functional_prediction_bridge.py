#!/usr/bin/env python3
"""Prepare blinded optional-7 inputs and validate genuine external predictions.

No mock predictor, family HMM or taxonomy classifier is used as a functional
model. The summarize step requires real predictions and stated provenance.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import sha, write_csv, write_json
from src.fasta import FastaRecord, read_fasta, write_fasta


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def sequence_sha(sequence):
    return hashlib.sha256(sequence.encode("ascii")).hexdigest()


def prepare(output):
    sources = [(f"real_{split}", "real", "", "", ROOT / f"data/processed/dataset_v1/{split}.fasta") for split in ["train", "valid", "test"]]
    main = json.loads((ROOT / "runs/final_model_manifest.json").read_text())
    for item in main["runs"][:2]:
        sources.append((item["model"], "baseline", "42", "42", ROOT / "runs" / item["generated"]))
    closure = json.loads((ROOT / "runs/closure_20261125/run_manifest.json").read_text())["runs"]
    for item in closure:
        if item["model"] in ["LSTM", "VAE", "GAN"]:
            sources.append((item["model"], "deep", str(item["training_seed"]), str(item["sampling_seed"]), ROOT / item["generated"]))
    refinement = ROOT / "runs/conditional_refinement_20261202/manifest.json"
    if refinement.exists():
        for item in json.loads(refinement.read_text())["runs"]:
            if item["arm"] == "conditional" and item["guidance"] == 2:
                sources.append((f"conditional_scale2_{item['condition']}", "conditional", str(item["training_seed"]), str(item["sampling_seed"]), ROOT / item["generated"]))
    rows, records, inputs = [], [], {}
    for group, kind, training_seed, sampling_seed, path in sources:
        inputs[str(path.relative_to(ROOT))] = sha(path)
        for record in read_fasta(path):
            uid = f"fp{len(rows):06d}"
            rows.append({"sequence_id": uid, "sequence_sha256": sequence_sha(record.sequence), "sequence": record.sequence,
                "group": group, "kind": kind, "training_seed": training_seed, "sampling_seed": sampling_seed,
                "original_id": record.record_id, "source": str(path.relative_to(ROOT))})
            records.append(FastaRecord(uid, "", record.sequence))
    output.mkdir(parents=True, exist_ok=True)
    if (output / "predictions.csv").exists():
        raise ValueError("Predictions already present. Prepare into a new directory to avoid mismatched IDs.")
    write_fasta(records, output / "predictor_input.fasta")
    write_csv(output / "sequence_mapping.csv", rows)
    write_csv(output / "prediction_request.csv", [{"sequence_id": r["sequence_id"], "sequence_sha256": r["sequence_sha256"]} for r in rows])
    write_json(output / "predictor_metadata_template.json", {
        "predictor_id": "", "model_artifact_sha256": "", "target_definition": "", "negative_label": "", "positive_label": "",
        "training_data_description": "", "validation_description": "", "validation_metric_name": "", "validation_metric_value": None,
        "ood_validation_description": "", "training_overlap_with_evaluation": "unknown",
        "threshold": .5, "is_mock": False,
        "instruction": "Fill with evidence from a genuinely trained functional predictor. Template itself is NOT provenance. Return sequence_id,sequence_sha256,prob_target CSV; do not infer labels from source headers."})
    write_json(output / "status.json", {"status": "awaiting_genuine_external_predictor", "date": "2026-12-02", "n_records": len(rows),
        "n_unique_sequences": len({r["sequence"] for r in rows}), "source_sha256": inputs,
        "input_sha256": sha(output / "predictor_input.fasta"), "mapping_sha256": sha(output / "sequence_mapping.csv"),
        "predictions_run": False, "optional7_complete": False})
    print(f"Prepared {len(rows)} blinded inputs. No function predictions were made.")


def validate_metadata(metadata):
    required_text = ["predictor_id", "target_definition", "negative_label", "positive_label", "training_data_description", "validation_description", "validation_metric_name", "ood_validation_description"]
    for key in required_text:
        if not isinstance(metadata.get(key), str) or not metadata[key].strip():
            raise ValueError(f"Missing functional-model provenance: {key}")
    if metadata.get("is_mock") is not False:
        raise ValueError("Mock or unspecified predictors cannot support optional 7")
    digest = metadata.get("model_artifact_sha256", "")
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest.lower()):
        raise ValueError("A model artifact SHA256 is required")
    if metadata.get("training_overlap_with_evaluation") not in ["no", "yes", "unknown"]:
        raise ValueError("Training overlap must be declared as no, yes or unknown")
    metric = metadata.get("validation_metric_value")
    if not isinstance(metric, (float, int)) or not math.isfinite(metric):
        raise ValueError("A finite validation metric is required")
    threshold = metadata.get("threshold")
    if not isinstance(threshold, (int, float)) or not 0 < threshold < 1:
        raise ValueError("Fixed prediction threshold must be in (0,1)")


def validate_predictions(mapping, predictions):
    indexed = {r["sequence_id"]: r for r in mapping}
    if len(indexed) != len(mapping):
        raise ValueError("Duplicate mapping IDs")
    output, seen = [], set()
    for row in predictions:
        uid = row.get("sequence_id")
        if uid not in indexed or uid in seen:
            raise ValueError("Unknown or duplicate prediction ID")
        seen.add(uid)
        if row.get("sequence_sha256") != indexed[uid]["sequence_sha256"]:
            raise ValueError("Prediction does not match the requested sequence SHA256")
        value = float(row["prob_target"])
        if not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("prob_target must be finite and within [0,1]")
        output.append({**indexed[uid], "prob_target": value})
    if seen != set(indexed):
        raise ValueError("Predictions do not cover every requested sequence")
    # Deterministic sequence-only inference must not depend on model/source labels.
    repeated = {}
    for row in output:
        digest = row["sequence_sha256"]
        if digest in repeated and abs(repeated[digest] - row["prob_target"]) > 1e-6:
            raise ValueError("Identical sequences have inconsistent probabilities; check stochastic inference or header leakage")
        repeated[digest] = row["prob_target"]
    return output


def summarize(bundle, predictions_path, metadata_path):
    metadata = json.loads(metadata_path.read_text())
    validate_metadata(metadata)
    status = json.loads((bundle / "status.json").read_text())
    for key, name in [("input_sha256", "predictor_input.fasta"), ("mapping_sha256", "sequence_mapping.csv")]:
        if sha(bundle / name) != status[key]:
            raise ValueError(f"Prediction bundle changed: {name}")
    rows = validate_predictions(read_csv(bundle / "sequence_mapping.csv"), read_csv(predictions_path))
    results = []
    for key in sorted({(r["group"], r["training_seed"], r["sampling_seed"]) for r in rows}):
        selected = [r for r in rows if (r["group"], r["training_seed"], r["sampling_seed"]) == key]
        values = [r["prob_target"] for r in selected]
        results.append({"group": key[0], "training_seed": key[1], "sampling_seed": key[2], "n": len(values),
            "mean_probability": statistics.fmean(values), "median_probability": statistics.median(values),
            "predicted_positive_fraction": statistics.fmean(v >= metadata["threshold"] for v in values),
            "note": "Predicted distribution, not measured functional success"})
    write_csv(bundle / "functional_distribution_per_run.csv", results)
    write_json(bundle / "prediction_analysis_metadata.json", {"external_metadata": metadata,
        "provenance_verification": "User-supplied metadata; not independently certified by this adapter",
        "predictions_sha256": sha(predictions_path), "predictor_metadata_sha256": sha(metadata_path),
        "independent_evaluation_claim_allowed": metadata["training_overlap_with_evaluation"] == "no",
        "biological_function_validated": False})
    status.update({"status": "external_predictions_imported_pending_review", "predictions_run": True,
                   "optional7_complete": False, "review_note": "Review target relevance, provenance and OOD robustness before claiming optional 7 complete"})
    write_json(bundle / "status.json", status)
    print("Validated predictions and wrote per-run predicted distributions. These are not biological assays.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare")
    prep.add_argument("--output", type=Path, default=ROOT / "runs/optional7_functional_audit_20261202")
    summary = commands.add_parser("summarize")
    summary.add_argument("--bundle", required=True, type=Path)
    summary.add_argument("--predictions", required=True, type=Path)
    summary.add_argument("--metadata", required=True, type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.output)
    else:
        summarize(args.bundle, args.predictions, args.metadata)


if __name__ == "__main__":
    main()
