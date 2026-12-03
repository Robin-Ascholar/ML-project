#!/usr/bin/env python3
"""Check closure provenance, training budgets and screening-count consistency."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.fasta import read_fasta


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rows(path):
    with path.open(encoding="utf-8", newline="") as handle:
        return list(csv.DictReader(handle))


def verify_recorded_source(name, expected, source_commit=None):
    """Check historical Python against an explicit Git revision, never data.

    A model repair must not be undone merely to satisfy a historical hash.
    Frozen data/checkpoints are always checked in the current working tree.
    """
    if source_commit is not None and Path(name).suffix == ".py":
        content = subprocess.check_output(
            ["git", "show", f"{source_commit}:gvpa-sequence-generation/{name}"], cwd=ROOT
        )
        actual = hashlib.sha256(content).hexdigest()
        origin = f"git:{source_commit}"
    else:
        actual = sha(ROOT / name)
        origin = "working_tree"
    if actual != expected:
        raise AssertionError(f"Recorded source/input checksum mismatch: {name} ({origin})")
    return {"path": name, "sha256": expected, "verified_from": origin}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-commit", help="Explicit historical Git commit for .py checks only; data stay strict.")
    parser.add_argument("--output", type=Path, help="New validation JSON path; default preserves the historical output location.")
    args = parser.parse_args()
    source_commit = None
    if args.source_commit is not None:
        source_commit = subprocess.check_output(
            ["git", "rev-parse", "--verify", f"{args.source_commit}^{{commit}}"], cwd=ROOT, text=True
        ).strip()
    suite = ROOT / "runs/closure_20261125"
    analysis = suite / "final_analysis"
    protocol = json.loads((suite / "protocol.json").read_text())
    source_verification = [verify_recorded_source(name, expected, source_commit)
                           for name, expected in protocol["input_sha256"].items()]
    step_files = sorted((suite / "steps").glob("*.json")) + sorted((suite / "budget_control/steps").glob("*.json"))
    assert len(step_files) == 45
    for path in step_files:
        step = json.loads(path.read_text())
        assert sha(ROOT / step["stage"]["artifact"]) == step["artifact_sha256"], path
        script = step["stage"]["command"][2]
        source_verification.append(verify_recorded_source(script, step["stage"]["script_sha256"], source_commit))
    for path in (suite / "budget_control").glob("*/train_log.json"):
        history = json.loads(path.read_text())
        expected = 40 if "_pre_seed" in path.parent.name else 30
        assert len(history) == expected, path
    raw = rows(analysis / "per_sequence_joint_screen.csv")
    summaries = rows(analysis / "training_seed_results.csv")
    assert len(raw) == 2000 and len(summaries) == 20
    for summary in summaries:
        group = [r for r in raw if r["model"] == summary["model"] and r["training_seed"] == summary["training_seed"]]
        assert len(group) == 100
        assert sum(r["joint_pass"] == "True" for r in group) == int(summary["joint_count"])
        assert sum(r["joint_full_domain_pass"] == "True" for r in group) == int(summary["coverage_reviewed_count"])
        assert abs(sum(r["strict_novel"] == "True" for r in group) / 100 - float(summary["strict_novelty"])) < 1e-12
        counts = [int(summary[f]) for f in ["n_generated", "valid_count", "valid_profile_count", "valid_profile_novel_count", "joint_count", "joint_plus_hydrophobic_count", "coverage_reviewed_count"]]
        assert all(a >= b for a, b in zip(counts, counts[1:])), summary
    for name in ["deduplicated_candidates", "representative_candidates", "coverage_reviewed_candidates", "coverage_reviewed_representatives", "failure_cases"]:
        table = rows(analysis / f"{name}.csv")
        fasta = read_fasta(analysis / f"{name}.fasta")
        assert [r["sequence"] for r in table] == [r.sequence for r in fasta], name
        if name != "failure_cases":
            assert len({r["sequence"] for r in table}) == len(table)
            assert all(r["joint_plus_hydrophobic_pass"] == "True" for r in table)
        if name.startswith("coverage_reviewed"):
            assert all(r["full_domain_coverage_pass"] == "True" for r in table)
    aggregates = rows(analysis / "training_seed_summary.csv")
    for row in aggregates:
        per_model = [r for r in summaries if r["model"] == row["model"]]
        assert len(per_model) == 3
        for metric in ["profile_hit_rate", "strict_novelty", "joint_rate", "aa_l1", "embedding_outlier_rate"]:
            values = [float(r[metric]) for r in per_model]
            np.testing.assert_allclose(np.mean(values), float(row[f"{metric}_mean"]), atol=1e-12)
            np.testing.assert_allclose(np.std(values, ddof=1), float(row[f"{metric}_sample_std"]), atol=1e-12)
    reviewed = rows(analysis / "coverage_reviewed_candidates.csv")
    result = {
        "status": "passed", "training_and_generation_steps_verified": len(step_files),
        "run_count": len(summaries), "generated_sequence_count": len(raw),
        "reviewed_unique_candidates": len(reviewed),
        "reviewed_candidates_by_model": dict(Counter(r["model"] for r in reviewed)),
        "historical_source_commit": source_commit,
        "source_verification": source_verification,
        "source_sha256": {str(p.relative_to(ROOT)): sha(p) for p in [
            ROOT / "experiments/run_closure_training.py", ROOT / "experiments/run_closure_budget_control.py",
            ROOT / "evaluation/analyze_closure.py", ROOT / "evaluation/closure_alignment.py",
            ROOT / "evaluation/plot_closure_results.py", Path(__file__).resolve(),
        ]},
    }
    destination = args.output or analysis / "validation_results.json"
    destination.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
