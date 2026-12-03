#!/usr/bin/env python3
"""Generate with the fixed optional-6 contrastive decoding refinement."""
import argparse
from pathlib import Path
import sys

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import CONDITIONS, NEUTRAL_ID
from experiments.refine_conditional_generation import contrastive_generate, load_model
from src.fasta import FastaRecord, write_fasta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--condition", required=True, choices=CONDITIONS)
    parser.add_argument("--guidance", type=float, default=2.)
    parser.add_argument("--count", type=int, default=100)
    parser.add_argument("--length", type=int, default=72)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    model, tokenizer = load_model(args.checkpoint, args.device)
    from src.checkpoints import load_checkpoint
    neutral = load_checkpoint(args.checkpoint, map_location="cpu")["arm"] == "unconditional"
    label = CONDITIONS.index(args.condition)
    a, b = (NEUTRAL_ID, NEUTRAL_ID) if neutral else (label, 1-label)
    tokens = contrastive_generate(model, a, b, scale=args.guidance, count=args.count, seed=args.seed, length=args.length)
    records = [FastaRecord(f"guided_{i:04d}", f"requested_order={args.condition} scale={args.guidance} computational_candidate=true",
                           tokenizer.decode(t)) for i, t in enumerate(tokens)]
    write_fasta(records, args.output)
    print(f"Saved {len(records)} candidates to {args.output}; requested order is not biological verification.")


if __name__ == "__main__":
    main()
