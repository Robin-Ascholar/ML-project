"""Select a fixed-size library from NEW FASTA results of score_rns.py.

Frozen natural reference bank; candidate batch never refits bandwidth/quality.
This CLI is distinct from the benchmark experiment optimize_soft_qd.py.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from optimize_soft_qd import PROJECT, read_csv, write_csv, sha
from soft_qd_core import unit, training_bandwidth, kernel, quality_proxy, greedy_select, score, reliable_pool_rewards


def select_scored(scores_dir, audit_dir, output, k, rns_floor=.25, reference_mode="dual"):
    scores_dir, audit_dir, output = [Path(p).resolve() for p in [scores_dir,audit_dir,output]]
    for source in [scores_dir,audit_dir]:
        if output == source or output in source.parents or source in output.parents:
            raise ValueError("Use separate, non-overlapping output and source directories")
    if output.exists() and any(output.iterdir()):
        raise ValueError("Output directory must be new or empty")
    if isinstance(k,bool) or int(k) != k or k < 1:
        raise ValueError("k must be a positive integer")
    if reference_mode not in ["train","dual"]:
        raise ValueError("Reference mode must be train or dual")
    source_meta = json.loads((scores_dir/"metadata.json").read_text(encoding="utf-8"))
    if source_meta["audit_metadata_sha256"] != sha(audit_dir/"metadata.json"):
        raise ValueError("Scores belong to a different frozen RNS audit")
    if source_meta["frozen_bank_embeddings_sha256"] != sha(audit_dir/"embeddings.npz"):
        raise ValueError("Frozen reference embeddings changed")
    rows = read_csv(scores_dir/"per_sequence_rns.csv")
    records = read_csv(audit_dir/"records.csv")
    natural_scores = {r["uid"]:r for r in read_csv(audit_dir/"per_sequence_audit.csv")}
    with np.load(audit_dir/"embeddings.npz", allow_pickle=False) as archive:
        if list(archive["ids"].astype(str)) != [r["uid"] for r in records]:
            raise ValueError("Reference embedding order mismatch")
        train_idx = [i for i,r in enumerate(records) if r["kind"]=="real" and r["split"]=="train"]
        train_z = unit(archive["embeddings"][train_idx])
    with np.load(scores_dir/"embeddings.npz", allow_pickle=False) as archive:
        if list(archive["ids"].astype(str)) != ["new::"+r["sequence_id"] for r in rows]:
            raise ValueError("Candidate embedding order mismatch")
        if list(archive["sequence_sha256"].astype(str)) != [hashlib.sha256(r["sequence"].encode()).hexdigest() for r in rows]:
            raise ValueError("Candidate sequence hashes mismatch")
        z = unit(archive["embeddings"])
    training_sequences = {records[i]["sequence"] for i in train_idx}
    bounds = min(map(len,training_sequences)),max(map(len,training_sequences))
    median_bits = float(np.median([float(natural_scores[records[i]["uid"]]["profile_bitscore"]) for i in train_idx]))
    kept, excluded, seen = [], [], set()
    for i in sorted(range(len(rows)), key=lambda i:(hashlib.sha256(rows[i]["sequence"].encode()).hexdigest(),rows[i]["sequence_id"])):
        r = rows[i]
        sequence = r["sequence"]
        reasons = []
        if not sequence or set(sequence)-set("ACDEFGHIKLMNPQRSTVWY"):
            reasons.append("noncanonical")
        if not bounds[0]<=len(sequence)<=bounds[1]:
            reasons.append("outside_train_length")
        if r["profile_hit"]!="True":
            reasons.append("profile_fail")
        if sequence in training_sequences:
            reasons.append("exact_train_copy")
        if sequence in seen:
            reasons.append("duplicate_sequence")
        seen.add(sequence)
        if reasons:
            excluded.append(dict(sequence_id=r["sequence_id"],reasons=";".join(reasons)))
        else:
            kept.append(i)
    if len(kept)<k:
        raise ValueError(f"Only {len(kept)} admissible unique candidates for k={k}; budget not silently reduced")
    sigma = training_bandwidth(train_z,5)
    q = quality_proxy([float(rows[i]["profile_bitscore"]) for i in kept],
                      [float(rows[i]["rns"]) for i in kept],median_bits,rns_floor)
    reward = kernel(z[kept],train_z,sigma)*q[:,None]
    if reference_mode == "dual":
        reward = reliable_pool_rewards(kernel(z[kept],train_z,sigma),kernel(z[kept],z[kept],sigma),q,.5)
    chosen,gains = greedy_select(reward,k)
    selection, fasta = [], []
    for rank,local in enumerate(chosen):
        r = rows[kept[local]]
        selection.append(dict(rank=rank+1,sequence_id=r["sequence_id"],sequence=r["sequence"],
            quality_proxy=float(q[local]),rns=float(r["rns"]),profile_bitscore=float(r["profile_bitscore"]),marginal_gain=gains[rank]))
        fasta.append(f">{r['sequence_id']} rank={rank+1} q={q[local]:.6f} rns={float(r['rns']):.2f}\n{r['sequence']}")
    output.mkdir(parents=True,exist_ok=True)
    write_csv(output/"selected.csv",selection)
    if excluded:
        write_csv(output/"excluded.csv",excluded)
    (output/"selected.fasta").write_text("\n".join(fasta)+"\n",encoding="utf-8")
    metadata = dict(n_input=len(rows),n_eligible=len(kept),k=k,rns_floor=rns_floor,reference_mode=reference_mode,
        sigma_train_only=sigma,train_median_bitscore=median_bits,objective=score(reward,chosen),
        source_audit=str(audit_dir),source_scores=str(scores_dir),
        input_sha256={str(p):sha(p) for p in [scores_dir/"metadata.json",scores_dir/"per_sequence_rns.csv",scores_dir/"embeddings.npz",audit_dir/"metadata.json",audit_dir/"embeddings.npz",audit_dir/"records.csv",audit_dir/"per_sequence_audit.csv"]},
        implementation_sha256={str(p.relative_to(PROJECT)):sha(p) for p in [Path(__file__),Path(__file__).with_name("soft_qd_core.py")]},
        interpretation="Computational fixed-pool selection only; no function probability, no generator retraining, no biological validation.")
    (output/"metadata.json").write_text(json.dumps(metadata,ensure_ascii=False,indent=2),encoding="utf-8")
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scores-dir",type=Path,required=True,help="Completed score_rns.py output")
    parser.add_argument("--audit-dir",type=Path,default=PROJECT/"runs/rns_audit_v1")
    parser.add_argument("--output-dir",type=Path,required=True)
    parser.add_argument("--k",type=int,required=True)
    parser.add_argument("--rns-floor",type=float,default=.25)
    parser.add_argument("--reference-mode",choices=["train","dual"],default="dual",help="Dual is the explicitly exploratory 1:1 natural/candidate-reference extension")
    args = parser.parse_args()
    print(json.dumps(select_scored(args.scores_dir,args.audit_dir,args.output_dir,args.k,args.rns_floor,args.reference_mode),ensure_ascii=False))


if __name__ == "__main__":
    main()
