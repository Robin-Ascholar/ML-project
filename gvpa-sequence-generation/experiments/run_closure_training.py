#!/usr/bin/env python3
"""Run the preregistered final-training and paired LSTM ablation suite.

All outputs are isolated from the historical runs. Completed steps can be
resumed only when their recorded command and script hash still match.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_json(path: Path, value: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs/closure_20261125")
    parser.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    args = parser.parse_args()
    import torch

    os.chdir(ROOT)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env.update(OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4", PYTHONUNBUFFERED="1")
    sources = [
        *sorted((ROOT / "src/models").glob("*.py")),
        ROOT / "src/data/dataset.py",
        *sorted((ROOT / "experiments").glob("train_*.py")),
        *sorted((ROOT / "experiments").glob("generate_*.py")),
        ROOT / "configs/tokenizer.json",
        *sorted((ROOT / "data/processed/dataset_v1").glob("*.fasta")),
        ROOT / "data/processed/aux_pan_gvpa_v1/pretrain_plus_blue_train.fasta",
        ROOT / "data/processed/aux_pan_gvpa_v1/blue_finetune_train.fasta",
    ]
    protocol = {
        "protocol": "closure_20261125_v1",
        "training_seeds": [42, 7, 123],
        "sampling_seed": 42,
        "n_generated_per_run": 100,
        "device": args.device,
        "environment": {"python": sys.version, "torch": torch.__version__, "platform": platform.platform(), "cuda": torch.version.cuda},
        "input_sha256": {str(path.relative_to(ROOT)): digest(path) for path in sources},
        "thresholds": {"identity": 0.95, "bilateral_coverage": 0.8, "pf00741_evalue": 0.001, "embedding_distance": 0.14885225892066956, "max_hydrophobic_run": 7},
        "notes": [
            "All three seeds are newly trained with the current identical selection rule within each model.",
            "LSTM/VAE use best validation checkpoint; GAN uses epoch 150.",
            "GAN files are raw generations; joint screening reports the additional hydrophobic filter without replenishment.",
            "The pretraining ablation includes extra pretraining compute and data as a treatment package.",
        ],
    }
    protocol_path = output / "protocol.json"
    if protocol_path.exists():
        existing = json.loads(protocol_path.read_text())
        if existing != protocol:
            raise SystemExit("Existing protocol/environment differs; choose a new output directory rather than overwriting a mixed suite.")
    else:
        write_json(protocol_path, protocol)
    stages = []
    runs = []

    def add_stage(name: str, script: str, options: list[str], artifact: Path) -> None:
        command = [sys.executable, "-u", script, *options, "--device", args.device]
        stages.append({"name": name, "command": command, "artifact": str(artifact), "script_sha256": digest(ROOT / script)})

    for seed in protocol["training_seeds"]:
        common = ["--seed", str(seed)]
        pre = output / f"lstm_pretrain_seed{seed}"
        lstm = output / f"lstm_seed{seed}"
        scratch = output / f"lstm_no_pretrain_seed{seed}"
        vae = output / f"vae_seed{seed}"
        gan = output / f"gan_seed{seed}"
        lstm_arch = ["--dropout", "0.3", "--weight-decay", "0.0001", "--patience", "8"]
        add_stage(f"pretrain_lstm_{seed}", "experiments/train_lstm.py", [*common, *lstm_arch, "--epochs", "40", "--lr", "0.001", "--train", "data/processed/aux_pan_gvpa_v1/pretrain_plus_blue_train.fasta", "--output-dir", str(pre)], pre / "checkpoint.pt")
        add_stage(f"finetune_lstm_{seed}", "experiments/train_lstm.py", [*common, *lstm_arch, "--epochs", "30", "--lr", "0.0003", "--train", "data/processed/dataset_v1/train.fasta", "--init-checkpoint", str(pre / "checkpoint.pt"), "--output-dir", str(lstm)], lstm / "checkpoint.pt")
        add_stage(f"ablate_lstm_{seed}", "experiments/train_lstm.py", [*common, *lstm_arch, "--epochs", "30", "--lr", "0.0003", "--train", "data/processed/dataset_v1/train.fasta", "--output-dir", str(scratch)], scratch / "checkpoint.pt")
        add_stage(f"train_vae_{seed}", "experiments/train_vae.py", [*common, "--epochs", "50", "--beta", "0.01", "--output-dir", str(vae)], vae / "checkpoint.pt")
        add_stage(f"train_gan_{seed}", "experiments/train_gan.py", [*common, "--epochs", "150", "--composition-weight", "20", "--hydrophobic-run-weight", "100", "--output-dir", str(gan)], gan / "checkpoint.pt")
        for model, path, generation in [
            ("LSTM", lstm, ["--temperature", "1.0"]),
            ("LSTM_no_pretrain", scratch, ["--temperature", "1.0"]),
            ("VAE", vae, ["--length-mode", "empirical", "--latent-scale", "0.75", "--temperature", "0.6"]),
            ("GAN", gan, ["--temperature", "0.1"]),
        ]:
            family = "lstm" if model.startswith("LSTM") else model.lower()
            add_stage(f"generate_{model}_{seed}", f"experiments/generate_{family}.py", ["--checkpoint", str(path / "checkpoint.pt"), "--output", str(path / "generated.fasta"), "--num-seqs", "100", "--seed", "42", *generation], path / "generated.fasta")
            runs.append({"model": model, "training_seed": seed, "sampling_seed": 42, "generated": str(path / "generated.fasta"), "checkpoint": str(path / "checkpoint.pt")})
    write_json(output / "run_manifest.json", {"protocol": str(protocol_path), "runs": runs})
    for index, stage in enumerate(stages, start=1):
        done_path = output / "steps" / f"{stage['name']}.json"
        if done_path.exists():
            done = json.loads(done_path.read_text())
            if done.get("stage") != stage or not Path(stage["artifact"]).exists() or done.get("artifact_sha256") != digest(Path(stage["artifact"])):
                raise SystemExit(f"Recorded step does not match current artifact: {done_path}")
            print(f"[{index}/{len(stages)}] reuse {stage['name']}", flush=True)
            continue
        if Path(stage["artifact"]).exists():
            raise SystemExit(f"Untracked artifact already exists: {stage['artifact']}")
        print(f"[{index}/{len(stages)}] start {stage['name']}", flush=True)
        log = output / "logs" / f"{stage['name']}.log"
        log.parent.mkdir(parents=True, exist_ok=True)
        started = time.time()
        with log.open("w") as handle:
            result = subprocess.run(stage["command"], env=env, stdout=handle, stderr=subprocess.STDOUT)
        if result.returncode:
            raise SystemExit(f"Step failed ({result.returncode}); see {log}")
        write_json(done_path, {"stage": stage, "elapsed_seconds": time.time() - started, "artifact_sha256": digest(Path(stage["artifact"]))})
        print(f"[{index}/{len(stages)}] done {stage['name']} ({time.time()-started:.1f}s)", flush=True)
    print("All training and generation stages completed.", flush=True)


if __name__ == "__main__":
    main()
