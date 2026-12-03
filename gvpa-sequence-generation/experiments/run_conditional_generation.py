#!/usr/bin/env python3
"""Optional experiment 6: paired taxonomy conditioning with negative controls."""
from __future__ import annotations

import argparse
import copy
import json
import os
from pathlib import Path
import sys
import time

import torch
from torch import nn
from torch.utils.data import DataLoader, WeightedRandomSampler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import (ARMS, CONDITIONS, NEUTRAL_ID, SEEDS, assignments, protocol, sha, write_csv, write_json)
from src.data.dataset import ProteinTokenizer, collate_batch
from src.fasta import FastaRecord, write_fasta
from src.models.conditional_lstm import ConditionalLSTMGenerator
from src.checkpoints import load_checkpoint


def make_model(source, tokenizer, device):
    args = source["args"]
    model = ConditionalLSTMGenerator(vocab_size=len(tokenizer.token_to_id), pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id, unk_id=tokenizer.unk_id,
        embedding_dim=args.get("embedding_dim", 64), hidden_dim=args.get("hidden_dim", 128),
        num_layers=args.get("num_layers", 2), dropout=args.get("dropout", 0.3))
    missing, unexpected = model.load_state_dict(source["model_state"], strict=False)
    if missing != ["condition_embedding.weight"] or unexpected:
        raise ValueError(f"Unexpected checkpoint layout: {missing}, {unexpected}")
    return model.to(device)


def token_items(rows, tokenizer):
    result = []
    for row in rows:
        ids = tokenizer.encode(row["sequence"])
        result.append({"id": row["sequence_id"], "sequence": row["sequence"], "input_ids": ids[:-1], "labels": ids[1:], "condition_id": row["condition_id"]})
    return result


def train_one(seed, arm, design, training, tokenizer, source, device, output):
    torch.manual_seed(seed)
    model = make_model(source, tokenizer, device)
    items = token_items(training, tokenizer)
    counts = {i: sum(row["condition_id"] == i for row in training) for i in range(2)}
    weights = [1 / counts[row["condition_id"]] for row in training]
    sampler = WeightedRandomSampler(weights, len(training), replacement=True, generator=torch.Generator().manual_seed(seed + 1000))
    def collate(batch):
        result = collate_batch(batch, tokenizer.pad_id)
        result["conditions"] = [row["condition_id"] for row in batch]
        return result
    loader = DataLoader(items, batch_size=design["batch_size"], sampler=sampler, collate_fn=collate,
                        generator=torch.Generator().manual_seed(seed + 2000))
    shuffle_rng = torch.Generator().manual_seed(seed + 3000)
    optimizer = torch.optim.AdamW(model.parameters(), lr=design["lr"], weight_decay=design["weight_decay"])
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_id, reduction="none")
    history = []
    for epoch in range(1, design["epochs"] + 1):
        model.train()
        losses = []
        for batch in loader:
            inputs = torch.tensor(batch["input_ids"], dtype=torch.long, device=device)
            targets = torch.tensor(batch["labels"], dtype=torch.long, device=device)
            conditions = torch.tensor(batch["conditions"], dtype=torch.long)
            if arm == "shuffled_condition":
                conditions = conditions[torch.randperm(len(conditions), generator=shuffle_rng)]
            elif arm == "unconditional":
                conditions = torch.full_like(conditions, NEUTRAL_ID)
            logits = model(inputs, conditions.to(device))
            token_loss = criterion(logits.transpose(1, 2), targets)
            loss = (token_loss.sum(dim=1) / (targets != tokenizer.pad_id).sum(dim=1)).mean()
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            losses.append(float(loss.detach().cpu()))
        history.append({"epoch": epoch, "train_loss": sum(losses) / len(losses)})
    output.mkdir(parents=True, exist_ok=True)
    torch.save({"model_state": model.state_dict(), "source_args": source["args"], "training_seed": seed,
                "arm": arm, "protocol": design, "history": history}, output / "checkpoint.pt")
    write_json(output / "train_log.json", history)
    return model


@torch.no_grad()
def heldout_likelihood(model, rows, arm, tokenizer, device):
    model.eval()
    result = []
    for row in rows:
        ids = tokenizer.encode(row["sequence"])
        inputs = torch.tensor([ids[:-1]], device=device)
        targets = torch.tensor([ids[1:]], device=device)
        scores = []
        for condition in [0, 1]:
            supplied = NEUTRAL_ID if arm == "unconditional" else condition
            logits = model(inputs, torch.tensor([supplied], device=device))
            loss = torch.nn.functional.cross_entropy(logits.transpose(1, 2), targets)
            scores.append(float(loss.cpu()))
        true, swapped = scores[row["condition_id"]], scores[1 - row["condition_id"]]
        result.append({"sequence_id": row["sequence_id"], "split": row["split"], "true_condition": row["condition"],
                       "nll_condition_0": scores[0], "nll_condition_1": scores[1], "true_condition_nll": true,
                       "swapped_condition_nll": swapped, "swapped_minus_true_nll": swapped - true})
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", default="runs/conditional_generation_20261201")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(4)
    output = Path(args.output_dir)
    output.mkdir(parents=True, exist_ok=True)
    design = protocol()
    design["implementation_sha256"] = {str(p.relative_to(ROOT)): sha(p) for p in [Path(__file__).resolve(), ROOT / "experiments/conditional_design.py", ROOT / "src/models/conditional_lstm.py"]}
    if (output / "protocol.json").exists() and json.loads((output / "protocol.json").read_text()) != design:
        raise SystemExit("Existing experiment protocol differs. Use a new output directory.")
    write_json(output / "protocol.json", design)
    rows = assignments()
    write_csv(output / "condition_assignments.csv", rows)
    train = [r for r in rows if r["split"] == "train" and r["condition_id"] >= 0]
    heldout = [r for r in rows if r["split"] in ["valid", "test"] and r["condition_id"] >= 0]
    tokenizer = ProteinTokenizer.from_json("configs/tokenizer.json")
    all_likelihoods, manifest = [], []
    for seed in SEEDS:
        source = load_checkpoint(f"runs/closure_20261125/lstm_pretrain_seed{seed}/checkpoint.pt", map_location="cpu")
        for arm in ARMS:
            path = output / f"{arm}_seed{seed}"
            started = time.time()
            print(f"Training {arm}, seed={seed}", flush=True)
            if (path / "checkpoint.pt").exists():
                model = make_model(source, tokenizer, args.device)
                saved = load_checkpoint(path / "checkpoint.pt", map_location=args.device)
                if saved["protocol"] != design or len(saved["history"]) != design["epochs"]:
                    raise SystemExit("Existing checkpoint does not match fixed protocol")
                model.load_state_dict(saved["model_state"])
            else:
                model = train_one(seed, arm, design, train, tokenizer, source, args.device, path)
            for label, condition in enumerate(CONDITIONS):
                supplied = NEUTRAL_ID if arm == "unconditional" else label
                generated = model.generate_conditioned([supplied] * 100, length=72, temperature=1.0, seed=42)
                records = [FastaRecord(record_id=f"{arm}_s{seed}_c{label}_{i:04d}", description=f"target_order={condition} train_seed={seed} sample_seed=42 fixed_length=72", sequence=tokenizer.decode(tokens)) for i, tokens in enumerate(generated)]
                fasta = path / f"generated_{condition}.fasta"
                write_fasta(records, fasta)
                manifest.append({"arm": arm, "training_seed": seed, "condition": condition, "condition_id": label,
                                 "sampling_seed": 42, "generated": str(fasta), "checkpoint_sha256": sha(path / "checkpoint.pt")})
            likelihoods = heldout_likelihood(model, heldout, arm, tokenizer, args.device)
            likelihoods = [{"arm": arm, "training_seed": seed, **r} for r in likelihoods]
            write_csv(path / "heldout_likelihood.csv", likelihoods)
            all_likelihoods.extend(likelihoods)
            print(f"Done {arm} seed={seed}: {time.time() - started:.1f}s", flush=True)
    write_csv(output / "heldout_likelihood.csv", all_likelihoods)
    write_json(output / "generated_manifest.json", {"runs": manifest})
    write_json(output / "environment.json", {"python": sys.version, "torch": torch.__version__, "cuda": torch.version.cuda, "device": args.device})
    print("Nine training runs and paired conditional generation completed.", flush=True)


if __name__ == "__main__":
    main()
