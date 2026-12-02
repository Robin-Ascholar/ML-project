#!/usr/bin/env python3
"""Matched-update LSTM data control after the stage-removal ablation."""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.run_closure_training import digest, write_json
from src.fasta import FastaRecord, read_fasta, write_fasta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", default="runs/closure_20261125")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    suite = Path(args.suite)
    output = suite / "budget_control"
    output.mkdir(parents=True, exist_ok=True)
    blue = read_fasta("data/processed/dataset_v1/train.fasta")
    auxiliary = read_fasta("data/processed/aux_pan_gvpa_v1/pretrain_plus_blue_train.fasta")
    # Three complete copies plus a deterministic evenly spaced remainder.
    import numpy as np
    n = len(auxiliary)
    indexes = list(range(len(blue))) * (n // len(blue))
    indexes += np.linspace(0, len(blue) - 1, n % len(blue), dtype=int).tolist()
    blue_path = output / "blue_train_resampled_441.fasta"
    records = [FastaRecord(record_id=f"resampled_{i:04d}", description=f"original={blue[index].record_id} repeated_training_example=true", sequence=blue[index].sequence) for i, index in enumerate(indexes)]
    write_fasta(records, blue_path)
    protocol = {
        "name": "matched_update_data_control_v1", "seeds": [42, 7, 123],
        "pretrain_epochs": 40, "pretrain_updates_per_epoch": 14,
        "finetune_epochs": 30, "finetune_updates_per_epoch": 5,
        "early_stopping": False, "checkpoint_selection": "minimum_validation_loss",
        "blue_unique_sequences": len(blue), "blue_training_items": n,
        "blue_resampling": "three full copies plus evenly spaced remainder, shared across seeds",
        "blue_fasta_sha256": digest(blue_path),
        "aux_fasta_sha256": digest(ROOT / "data/processed/aux_pan_gvpa_v1/pretrain_plus_blue_train.fasta"),
        "note": "Declared after observing the weak stage-removal control. Does not modify the primary protocol or its results.",
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists() and json.loads(protocol_path.read_text()) != protocol:
        raise SystemExit("Existing budget-control protocol differs.")
    write_json(protocol_path, protocol)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    stages, runs = [], []
    for seed in protocol["seeds"]:
        for arm, train in [("LSTM_aux_budget", "data/processed/aux_pan_gvpa_v1/pretrain_plus_blue_train.fasta"), ("LSTM_blue_budget", str(blue_path))]:
            pre = output / f"{arm}_pre_seed{seed}"
            fine = output / f"{arm}_seed{seed}"
            common = ["--seed", str(seed), "--dropout", "0.3", "--weight-decay", "0.0001", "--patience", "0", "--device", args.device]
            for phase, path, options in [
                ("pre", pre, ["--epochs", "40", "--lr", "0.001", "--train", train]),
                ("fine", fine, ["--epochs", "30", "--lr", "0.0003", "--train", "data/processed/dataset_v1/train.fasta", "--init-checkpoint", str(pre / "checkpoint.pt")]),
            ]:
                stages.append({"name": f"{arm}_{phase}_{seed}", "command": [sys.executable, "-u", "experiments/train_lstm.py", *common, *options, "--output-dir", str(path)], "artifact": str(path / "checkpoint.pt")})
            stages.append({"name": f"{arm}_generate_{seed}", "command": [sys.executable, "-u", "experiments/generate_lstm.py", "--checkpoint", str(fine / "checkpoint.pt"), "--output", str(fine / "generated.fasta"), "--temperature", "1.0", "--seed", "42", "--num-seqs", "100", "--device", args.device], "artifact": str(fine / "generated.fasta")})
            runs.append({"model": arm, "training_seed": seed, "sampling_seed": 42, "generated": str(fine / "generated.fasta"), "checkpoint": str(fine / "checkpoint.pt")})
    write_json(output / "run_manifest.json", {"protocol": str(protocol_path), "runs": runs})
    for i, stage in enumerate(stages, 1):
        done_path = output / "steps" / f"{stage['name']}.json"
        stage["script_sha256"] = digest(ROOT / stage["command"][2])
        if done_path.exists():
            done = json.loads(done_path.read_text())
            if done["stage"] != stage or done["artifact_sha256"] != digest(Path(stage["artifact"])):
                raise SystemExit(f"Recorded step no longer matches: {done_path}")
            print(f"[{i}/{len(stages)}] reuse {stage['name']}", flush=True)
            continue
        if Path(stage["artifact"]).exists():
            raise SystemExit(f"Untracked artifact exists: {stage['artifact']}")
        log = output / "logs" / f"{stage['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        print(f"[{i}/{len(stages)}] start {stage['name']}", flush=True)
        started = time.time()
        with log.open("w") as handle:
            result = subprocess.run(stage["command"], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"Step failed; see {log}")
        write_json(done_path, {"stage": stage, "elapsed_seconds": time.time() - started, "artifact_sha256": digest(Path(stage["artifact"]))})
        print(f"[{i}/{len(stages)}] done ({time.time()-started:.1f}s)", flush=True)
    print("Matched-update controls completed.", flush=True)


if __name__ == "__main__":
    main()
