"""Fixed data assignment and protocol for optional experiment 6."""
from __future__ import annotations

import csv
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CONDITIONS = ("Nostocales", "Oscillatoriales")
NEUTRAL_ID = 2
SEEDS = (42, 7, 123)
ARMS = ("conditional", "shuffled_condition", "unconditional")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def classify_lineage(record):
    # Lineage excludes the organism itself when the source record represents
    # an order-level multispecies taxon, so include its exact taxon name.
    lineage = {v.strip() for v in record["ncbi_taxonomy"].split(";")}
    lineage.add(record["ncbi_organism"].strip())
    found = [name for name in CONDITIONS if name in lineage]
    return found[0] if len(found) == 1 else None


def assignments():
    with (ROOT / "data/processed/dataset_v1/metadata.csv").open(newline="") as handle:
        source = list(csv.DictReader(handle))
    return [{"sequence_id": r["sequence_id"], "sequence": r["sequence"], "split": r["split"],
             "organism": r["ncbi_organism"], "taxonomy": r["ncbi_taxonomy"],
             "condition": classify_lineage(r) or "unassigned",
             "condition_id": CONDITIONS.index(classify_lineage(r)) if classify_lineage(r) else -1}
            for r in source]


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def write_csv(path, rows):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def protocol():
    files = [ROOT / "data/processed/dataset_v1/metadata.csv", ROOT / "configs/tokenizer.json",
             ROOT / "data/processed/dataset_v1/profiles/PF00741.hmm"]
    files.extend(ROOT / f"runs/closure_20261125/lstm_pretrain_seed{s}/checkpoint.pt" for s in SEEDS)
    return {
        "experiment": "optional_6_taxonomic_order_conditioning_v1", "date": "2026-12-01",
        "conditions": list(CONDITIONS), "taxonomy_resolution": "order, not species or measured function",
        "training_seeds": list(SEEDS), "arms": list(ARMS),
        "epochs": 100, "batch_size": 32, "lr": 0.0003, "weight_decay": 0.0001,
        "dropout": 0.3, "checkpoint_selection": "fixed final epoch, no validation/test selection",
        "initialization": "each seed uses its frozen auxiliary-pretrained checkpoint from closure_20261125",
        "sampler": "63 examples per epoch, replacement sampling; weights inverse TRUE condition counts; identical data stream for all arms",
        "shuffle_control": "permute condition IDs independently within each training batch using a dedicated RNG",
        "neutral_condition_id": NEUTRAL_ID,
        "generation": {"n_per_condition": 100, "sampling_seed": 42, "temperature": 1.0,
                       "length": 72, "paired_random_streams": True, "length_is_forced_not_learned": True},
        "external_auditor": {"features": "train-only char TF-IDF 2/3-mers, no headers",
                             "classifier": "LogisticRegression C=1, class_weight=balanced, liblinear, seed=42",
                             "cv": "4-fold stratified within train for sanity only; similarity leakage possible"},
        "primary_metrics": ["macro target-condition agreement", "condition switch effect under paired sampling",
                            "PF00741 and target-condition joint rate", "held-out true-vs-swapped-condition NLL"],
        "novelty": "all-165 reference, NW +2/-1/-2, identity>=0.95 with bilateral coverage>=0.8 defines near duplicate",
        "profile": "PF00741 E<=1e-3; fixed Z=100, default HMMER filters",
        "data_counts": {split: {name: sum(r["split"] == split and r["condition"] == name for r in assignments())
                                for name in CONDITIONS} for split in ["train", "valid", "test"]},
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in files},
        "limits": ["No species-level claim; no functional-attribute labels available.",
                   "The validation split has only Oscillatoriales; do not tune generation using its condition accuracy.",
                   "The fixed auditor was checked on the historical test split during feasibility assessment; not a new blind external test.",
                   "Generator training uses only the 63 labeled train records; the initialization already learned from frozen auxiliary plus blue train.",
                   "The auditor is an independent sequence classifier but still a computational proxy, not biological taxonomy/function proof."]
    }
