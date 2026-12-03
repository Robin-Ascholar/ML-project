#!/usr/bin/env python3
"""Score a new FASTA against a completed audit's *frozen* RNS bank/thresholds.

No re-fitting on the candidate batch and no automatic biological rejection.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from evaluation.audit_rns import (
    AMINO_ACIDS, GitSource, Record, composition_distance, diagnostic_zone,
    digest, embed, exclusions, nearest_natural, profile_scan, read_fasta_text,
    rns_scores, write_csv,
)


def load_bank(audit_dir: Path):
    metadata = json.loads((audit_dir / "metadata.json").read_text(encoding="utf-8"))
    with (audit_dir / "records.csv").open(encoding="utf-8", newline="") as handle:
        items = list(csv.DictReader(handle))
    records = [Record(
        row["uid"], row["source_id"], row["sequence"], row["group"], row["kind"], row["split"],
        row["parent_id"], int(row["replicate_seed"]), row["changed_positions"], row["locked_positions"],
    ) for row in items]
    cache = np.load(audit_dir / "embeddings.npz", allow_pickle=False)
    if len(records) != len(cache["embeddings"]) or list(cache["ids"]) != [r.uid for r in records]:
        raise ValueError("Audit embedding records are inconsistent")
    if list(cache["sequence_sha256"]) != [digest(r.sequence.encode()) for r in records]:
        raise ValueError("Audit reference sequence checksum mismatch")
    train_indexes = [i for i, r in enumerate(records) if r.kind == "real" and r.split == "train"]
    primary = metadata["primary"]
    random_indexes = [i for i, r in enumerate(records) if r.kind == "background"
                      and r.replicate_seed == primary["background_seed"]
                      and int(r.changed_positions) < primary["random_to_natural_ratio"]]
    indexes = train_indexes + random_indexes
    return metadata, [records[i] for i in indexes], cache["embeddings"][indexes].copy(), len(train_indexes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--generated", type=Path, required=True)
    parser.add_argument("--audit-dir", type=Path, default=PROJECT / "runs/rns_audit_v1")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("batch-size must be positive")
    metadata, bank, bank_vectors, n_train = load_bank(args.audit_dir)
    sequences = read_fasta_text(args.generated.read_text(encoding="utf-8"))
    records = [Record(f"new::{name}", name, seq, "new_generated", "generated", "generated") for name, seq in sequences]
    if any(not r.sequence or set(r.sequence) - set(AMINO_ACIDS) for r in records):
        raise ValueError("Empty or noncanonical candidate sequences are not scored")
    output = args.output_dir.resolve()
    if output == args.audit_dir.resolve():
        raise ValueError("Use a separate output directory, not the frozen audit directory")
    output.mkdir(parents=True, exist_ok=True)
    vectors, embed_info = embed(records, args.model_dir.resolve(), args.batch_size, args.device, output / "embeddings.npz")
    train = bank[:n_train]
    mask = exclusions(records, bank, train)
    k = metadata["primary"]["k"]
    scores = rns_scores(vectors, bank_vectors, [False] * n_train + [True] * (len(bank) - n_train), [k], mask)[k]
    distances = nearest_natural(vectors, bank_vectors[:n_train], mask[:, :n_train])
    profiles, profile_info = profile_scan(GitSource(metadata["source_commit"]), records, output)
    composition = Counter("".join(r.sequence for r in train))
    total = sum(composition.values())
    composition = {aa: count / total for aa, count in composition.items()}
    calibration = metadata["calibration"]
    rows = []
    for i, record in enumerate(records):
        rows.append({
            "sequence_id": record.source_id, "sequence": record.sequence,
            "length": len(record.sequence), "exact_copy_train": any(record.sequence == r.sequence for r in train),
            "rns": float(scores[i]), "nearest_train_cosine": float(distances[i]),
            "aa_composition_l1": composition_distance(record.sequence, composition),
            "rns_alert": bool(scores[i] > calibration["rns_threshold"]),
            "distance_alert": bool(distances[i] > calibration["distance_cosine_threshold"]),
            "diagnostic_zone": diagnostic_zone(float(distances[i]), float(scores[i]), calibration["distance_cosine_threshold"], calibration["rns_threshold"]),
            **profiles[i],
        })
    write_csv(output / "per_sequence_rns.csv", rows)
    result = {
        "input_fasta_sha256": digest(args.generated.read_bytes()),
        "audit_metadata_sha256": digest((args.audit_dir / "metadata.json").read_bytes()),
        "frozen_bank_embeddings_sha256": digest((args.audit_dir / "embeddings.npz").read_bytes()),
        "n_sequences": len(rows), "primary": metadata["primary"], "calibration": calibration,
        "diagnostic_counts": dict(Counter(r["diagnostic_zone"] for r in rows)),
        "embedding_runtime": embed_info, "profile_scan": profile_info,
        "interpretation": "Computational diagnostics only. No filtering, functional pass/fail or threshold refitting.",
    }
    (output / "metadata.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
