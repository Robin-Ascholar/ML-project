#!/usr/bin/env python3
"""Run the public ProteInfer GO model on the optional-7 anonymous sequence bundle.

This is a sequence-only, external-model proxy for gas-vesicle-related GO labels.
It is not the GV01-02/GV01-03 model and does not establish experimental function.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics

AA = "ACDEFGHIKLMNPQRSTVWY"
TARGETS = {"gas_vesicle": "GO:0031411", "gas_vesicle_organization": "GO:0031412", "gas_vesicle_shell": "GO:0033172",
           "structural_molecule_activity": "GO:0005198"}
MODEL_URL = "https://storage.googleapis.com/brain-genomics-public/research/proteins/proteinfer/models/zipped_models/noxpd2_cnn_swissprot_go_random_swiss-cnn_for_swissprot_go_random-13703706.tar.gz"


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def run(args: argparse.Namespace) -> None:
    import numpy as np
    import tensorflow as tf

    with (args.bundle / "sequence_mapping.csv").open(newline="", encoding="utf-8") as handle:
        mapping = list(csv.DictReader(handle))
    if args.limit:
        mapping = mapping[:args.limit]
    if not mapping or len({r["sequence_id"] for r in mapping}) != len(mapping):
        raise ValueError("Empty bundle or duplicate sequence IDs")
    for row in mapping:
        if hashlib.sha256(row["sequence"].encode("ascii")).hexdigest() != row["sequence_sha256"]:
            raise ValueError(f"Sequence hash mismatch: {row['sequence_id']}")
        if set(row["sequence"]) - set(AA):
            raise ValueError(f"Unsupported residues: {row['sequence_id']}")
    unique = dict((r["sequence_sha256"], r["sequence"]) for r in mapping)
    model = tf.saved_model.load(str(args.model_dir))
    predict = model.signatures["serving_default"]
    vocab_fn = model.signatures["label_vocab"]
    dummy = tf.zeros((1, 32, 20), dtype=tf.float32)
    labels = [x.decode("utf-8") for x in vocab_fn(sequence=dummy, sequence_length=tf.constant([32], tf.int32))["output"].numpy()]
    indices = {name: labels.index(go_id) for name, go_id in TARGETS.items()}
    matrix = np.eye(len(AA), dtype=np.float32)
    aa_index = {aa: i for i, aa in enumerate(AA)}
    scores = {}
    items = sorted(unique.items(), key=lambda kv: (len(kv[1]), kv[0]))
    for offset in range(0, len(items), args.batch_size):
        batch = items[offset:offset + args.batch_size]
        lengths = np.array([len(seq) for _, seq in batch], dtype=np.int32)
        x = np.zeros((len(batch), int(lengths.max()), len(AA)), dtype=np.float32)
        for i, (_, seq) in enumerate(batch):
            x[i, :len(seq)] = matrix[[aa_index[c] for c in seq]]
        output = predict(sequence=tf.convert_to_tensor(x), sequence_length=tf.convert_to_tensor(lengths))["output"].numpy()
        for i, (sha, _) in enumerate(batch):
            scores[sha] = {name: float(output[i, idx]) for name, idx in indices.items()}
        if (offset // args.batch_size + 1) % 25 == 0 or offset + len(batch) == len(items):
            print(f"Predicted {min(offset + len(batch), len(items))}/{len(items)} unique sequences", flush=True)
    args.output.mkdir(parents=True, exist_ok=True)
    pred_rows = [{"sequence_id": r["sequence_id"], "sequence_sha256": r["sequence_sha256"], **scores[r["sequence_sha256"]]} for r in mapping]
    write_csv(args.output / "go_predictions.csv", pred_rows, ["sequence_id", "sequence_sha256", *TARGETS])
    merged = [{**r, **scores[r["sequence_sha256"]]} for r in mapping]
    per_run = []
    keys = sorted({(r["group"], r["kind"], r["training_seed"], r["sampling_seed"]) for r in merged})
    for group, kind, train_seed, sample_seed in keys:
        subset = [r for r in merged if (r["group"], r["kind"], r["training_seed"], r["sampling_seed"]) == (group, kind, train_seed, sample_seed)]
        values = [r["gas_vesicle_shell"] for r in subset]
        per_run.append({"group": group, "kind": kind, "training_seed": train_seed, "sampling_seed": sample_seed,
                        "n": len(values), "shell_mean_score": statistics.fmean(values),
                        "shell_median_score": statistics.median(values),
                        "shell_fraction_ge_0_5": statistics.fmean(v >= 0.5 for v in values),
                        "shell_fraction_ge_0_9": statistics.fmean(v >= 0.9 for v in values)})
    write_csv(args.output / "per_run_summary.csv", per_run, list(per_run[0]))
    manifest = {"model": "Google Research ProteInfer SwissProt GO single model (random split)",
                "model_url": MODEL_URL, "model_archive_sha256": digest(args.archive),
                "target_terms": TARGETS, "target_indices": indices, "tensorflow_version": tf.__version__,
                "bundle_mapping_sha256": digest(args.bundle / "sequence_mapping.csv"),
                "bundle_fasta_sha256": digest(args.bundle / "predictor_input.fasta"),
                "n_records": len(mapping), "n_unique_sequences": len(unique), "batch_size": args.batch_size,
                "limit": args.limit, "thresholds": [0.5, 0.9],
                "caveats": ["This is not the GV01-02/GV01-03 predictor named in the assignment.",
                            "GO predictions are not measured gas-vesicle function.",
                            "Per-label validation, OOD calibration and training overlap with this dataset are unknown."]}
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps({"output": str(args.output), "records": len(mapping), "unique": len(unique), "runs": len(per_run)}, ensure_ascii=False), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--limit", type=int, default=0, help="Pilot only; zero runs the full bundle")
    args = parser.parse_args()
    if args.batch_size < 1 or args.limit < 0:
        parser.error("batch-size must be positive and limit nonnegative")
    run(args)


if __name__ == "__main__":
    main()
