#!/usr/bin/env python3
"""Fixed-budget contrastive condition decoding; preserve the optional-6 v1 runs."""
from __future__ import annotations

import argparse
import csv
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import CONDITIONS, NEUTRAL_ID, assignments, sha, write_csv, write_json
from src.data.dataset import ProteinTokenizer
from src.fasta import FastaRecord, read_fasta, write_fasta
from src.models.conditional_lstm import ConditionalLSTMGenerator

SAMPLE_SEEDS = (42, 17, 29)
GUIDANCE = (1.0, 2.0)


def load_model(path, device):
    saved = torch.load(path, map_location="cpu", weights_only=False)
    config = saved["source_args"]
    tokenizer = ProteinTokenizer.from_json(ROOT / "configs/tokenizer.json")
    model = ConditionalLSTMGenerator(len(tokenizer.token_to_id), tokenizer.pad_id,
        tokenizer.bos_id, tokenizer.eos_id, tokenizer.unk_id,
        embedding_dim=config.get("embedding_dim", 64), hidden_dim=config.get("hidden_dim", 128),
        num_layers=config.get("num_layers", 2), dropout=config.get("dropout", .3))
    model.load_state_dict(saved["model_state"])
    return model.to(device).eval(), tokenizer


@torch.inference_mode()
def contrastive_generate(model, supplied, opposite, *, scale=1., count=100, seed=42, length=72):
    if scale < 1 or count < 1 or length < 1:
        raise ValueError("scale>=1, count>=1, length>=1 required")
    # Preserve the exact original generation implementation for baseline.
    if scale == 1:
        return model.generate_conditioned([supplied] * count, length=length, seed=seed)
    model.eval()
    device = next(model.parameters()).device
    labels = torch.tensor([supplied, opposite], device=device)
    vectors = model.condition_embedding(labels)
    current = torch.full((count, 1), model.bos_id, dtype=torch.long, device=device)
    state_target = state_opposite = None
    random = torch.Generator(device=device).manual_seed(seed)
    outputs = []
    for _ in range(length):
        embedding = model.embedding(current)
        ht, state_target = model.lstm(embedding + vectors[0], state_target)
        ho, state_opposite = model.lstm(embedding + vectors[1], state_opposite)
        target, other = model.output(ht[:, -1]), model.output(ho[:, -1])
        logits = other + scale * (target - other)
        for token in [model.pad_id, model.bos_id, model.eos_id, model.unk_id]:
            if token is not None:
                logits[:, token] = -torch.inf
        current = torch.multinomial(torch.softmax(logits, dim=-1), 1, generator=random)
        outputs.append(current[:, 0])
    return torch.stack(outputs, dim=1).cpu().tolist()


def embed_unique(sequences, model_path, device):
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModel.from_pretrained(model_path, local_files_only=True).to(device).eval()
    vectors = []
    with torch.inference_mode():
        for start in range(0, len(sequences), 64):
            inputs = tokenizer(sequences[start:start + 64], padding=True, return_tensors="pt", return_special_tokens_mask=True)
            special = inputs.pop("special_tokens_mask").to(device)
            inputs = {k: v.to(device) for k, v in inputs.items()}
            hidden = model(**inputs).last_hidden_state
            mask = inputs["attention_mask"].bool() & ~special.bool()
            pooled = (hidden * mask[..., None]).sum(1) / mask.sum(1, keepdim=True)
            vectors.append(pooled.cpu().numpy())
    values = np.concatenate(vectors)
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=ROOT / "runs/conditional_generation_20261201")
    parser.add_argument("--output", type=Path, default=ROOT / "runs/conditional_refinement_20261202")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--esm-model", type=Path, default=Path("/home/robin/.cache/huggingface/hub/models--facebook--esm2_t6_8M_UR50D/snapshots/c731040fcd8d73dceaa04b0a8e6329b345b0f5df"))
    args = parser.parse_args()
    os.chdir(ROOT)
    torch.set_num_threads(4)
    old = json.loads((args.source / "generated_manifest.json").read_text())["runs"]
    profiles = [ROOT / "data/processed/dataset_v1/profiles/PF00741.hmm",
                ROOT / "runs/closure_20261125/final_analysis/train_core/blue_train_core.hmm"]
    source_protocol = json.loads((args.source / "protocol.json").read_text())
    for section in ["source_sha256", "implementation_sha256"]:
        for path, digest in source_protocol[section].items():
            if sha(ROOT / path) != digest:
                raise RuntimeError(f"Original experiment input changed: {path}")
    checkpoints = sorted({(ROOT / Path(r["generated"])).parent / "checkpoint.pt" for r in old})
    source_files = checkpoints + profiles + [ROOT / "data/processed/dataset_v1/all.fasta", ROOT / "data/processed/dataset_v1/metadata.csv",
        args.source / "analysis/condition_auditor.joblib", Path(__file__).resolve()]
    model_files = [p for p in args.esm_model.iterdir() if p.is_file()]
    design = {"date": "2026-12-02", "scale": list(GUIDANCE), "sampling_seeds": list(SAMPLE_SEEDS),
        "training_seeds": [42, 7, 123], "n_per_condition": 100, "length": 72, "temperature": 1.,
        "source": str(args.source), "esm_model": str(args.esm_model),
        "formula": "logits = logits_opposite + scale * (logits_target - logits_opposite); both conditioned states follow the SAME generated prefix",
        "selection": "scale 2 fixed before this refinement; scale 1 retained; no model retraining or test-based tuning",
        "plm_auditor": "train-only L2 ESM2 mean embeddings, StandardScaler + LogisticRegression C1 balanced liblinear seed42",
        "validation": "train-only 4fold StratifiedGroupKFold on frozen cluster95; historical valid/test diagnostics only",
        "reporting": "average conditions then sampling seeds within each train seed; sample SD across THREE train seeds, not nine independent training runs",
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in source_files},
        "esm_files_sha256": {p.name: sha(p) for p in model_files}}
    output = args.output
    output.mkdir(parents=True, exist_ok=True)
    if (output / "protocol.json").exists() and json.loads((output / "protocol.json").read_text()) != design:
        raise RuntimeError("Protocol differs; use a fresh output directory")
    write_json(output / "protocol.json", design)
    manifest, combined = [], []
    for checkpoint in checkpoints:
        base = next(r for r in old if (ROOT / Path(r["generated"])).parent == checkpoint.parent)
        model, tokenizer = load_model(checkpoint, args.device)
        for scale in GUIDANCE:
            for sample_seed in SAMPLE_SEEDS:
                for label, condition in enumerate(CONDITIONS):
                    supplied, opposite = (NEUTRAL_ID, NEUTRAL_ID) if base["arm"] == "unconditional" else (label, 1-label)
                    tokens = contrastive_generate(model, supplied, opposite, scale=scale, seed=sample_seed)
                    key = f"{base['arm']}_t{base['training_seed']}_g{int(scale)}_s{sample_seed}_c{label}"
                    records = [FastaRecord(f"{key}_{i:04d}", f"requested_order={condition} guidance={scale} fixed_length=72", tokenizer.decode(t)) for i, t in enumerate(tokens)]
                    if scale == 1 and sample_seed == 42:
                        original = next(r for r in old if r["arm"] == base["arm"] and r["training_seed"] == base["training_seed"] and r["condition_id"] == label)
                        if [r.sequence for r in records] != [r.sequence for r in read_fasta(original["generated"])]:
                            raise RuntimeError("Scale1 does not reproduce original generation")
                    path = output / "generated" / f"{key}.fasta"
                    write_fasta(records, path)
                    manifest.append({"arm": base["arm"], "training_seed": base["training_seed"], "guidance": scale,
                        "sampling_seed": sample_seed, "condition": condition, "condition_id": label,
                        "generated": str(path.relative_to(ROOT)), "sha256": sha(path)})
                    combined.extend(records)
        print(f"Generated {base['arm']} train seed {base['training_seed']}", flush=True)
    write_json(output / "manifest.json", {"runs": manifest})
    write_fasta(combined, output / "all_generated.fasta")
    sequences = sorted({r.sequence for r in combined} | {r["sequence"] for r in assignments()})
    write_csv(output / "unique_sequences.csv", [{"sequence": s, "uid": f"u{i:05d}"} for i, s in enumerate(sequences)])
    write_fasta([FastaRecord(f"u{i:05d}", "", s) for i, s in enumerate(sequences)], output / "unique_sequences.fasta")
    vectors = embed_unique(sequences, args.esm_model, args.device)
    np.savez_compressed(output / "embeddings.npz", sequences=np.asarray(sequences), embeddings=vectors)
    write_json(output / "environment.json", {"torch": torch.__version__, "numpy": np.__version__, "device": args.device,
        "gpu": torch.cuda.get_device_name() if args.device.startswith("cuda") else None,
        "n_generated": len(combined), "n_unique_embedded": len(sequences)})
    print(f"Completed {len(combined)} outputs and {len(sequences)} unique embeddings", flush=True)


if __name__ == "__main__":
    main()
