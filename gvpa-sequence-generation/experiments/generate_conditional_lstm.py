#!/usr/bin/env python3
"""Generate fixed-length GvpA candidates under a requested taxonomic order."""
from __future__ import annotations

import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import CONDITIONS, NEUTRAL_ID
from src.data.dataset import ProteinTokenizer
from src.fasta import FastaRecord, write_fasta
from src.models.conditional_lstm import ConditionalLSTMGenerator


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--num-seqs", type=int, default=100)
    parser.add_argument("--length", type=int, default=72)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    if args.num_seqs < 1:
        parser.error("--num-seqs must be positive")
    torch.set_num_threads(4)
    from src.checkpoints import load_checkpoint
    saved = load_checkpoint(args.checkpoint, map_location="cpu")
    config = saved["source_args"]
    tokenizer = ProteinTokenizer.from_json(ROOT / "configs/tokenizer.json")
    model = ConditionalLSTMGenerator(
        vocab_size=len(tokenizer.token_to_id), pad_id=tokenizer.pad_id,
        bos_id=tokenizer.bos_id, eos_id=tokenizer.eos_id, unk_id=tokenizer.unk_id,
        embedding_dim=config.get("embedding_dim", 64), hidden_dim=config.get("hidden_dim", 128),
        num_layers=config.get("num_layers", 2), dropout=config.get("dropout", 0.3))
    model.load_state_dict(saved["model_state"])
    model.to(args.device)
    supplied = NEUTRAL_ID if saved["arm"] == "unconditional" else CONDITIONS.index(args.condition)
    tokens = model.generate_conditioned([supplied] * args.num_seqs, length=args.length,
                                        temperature=args.temperature, seed=args.seed)
    records = [FastaRecord(record_id=f"{saved['arm']}_s{saved['training_seed']}_{args.condition}_{i:04d}",
        description=f"requested_order={args.condition} computational_candidate=true fixed_length={args.length}",
        sequence=tokenizer.decode(ids)) for i, ids in enumerate(tokens)]
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    write_fasta(records, output)
    print(f"Wrote {len(records)} fixed-length candidates to {output}. Requested labels are not biological verification.")


if __name__ == "__main__":
    main()
