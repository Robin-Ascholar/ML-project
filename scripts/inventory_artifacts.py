#!/usr/bin/env python3
"""Register existing published artifacts without deleting/migrating their bytes."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "gvpa-sequence-generation"
sys.path.insert(0, str(PROJECT))
from repository_hygiene import tracked_paths, is_metadata

BASELINE = "d3c8fbec799ecd779031bff6a6350780d9136b6e"
LEDGER = PROJECT / "artifacts/manifest.json"
COMPATIBILITY = PROJECT / "artifacts/source_compatibility.json"


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory():
    files = {}
    for name in tracked_paths():
        path = ROOT / name
        if not path.is_file() or is_metadata(name):
            continue
        if path.suffix not in {".pt", ".pth", ".npz"} and path.stat().st_size <= 5 * 1024 * 1024:
            continue
        parents = [path.parent, *list(path.parents)[:4]]
        protocols = sorted({str((parent / candidate).relative_to(ROOT)).replace("\\", "/")
            for parent in parents if parent == ROOT or ROOT in parent.parents
            for candidate in ["protocol.json", "design.json", "training_metadata.json", "metadata.json", "train_log.json"]
            if (parent / candidate).is_file()})
        files[name] = {"sha256": digest(path), "bytes": path.stat().st_size,
                       "registered_at_source_commit": BASELINE,
                       "protocol_or_log_paths": protocols,
                       "role": "checkpoint" if path.suffix in {".pt", ".pth"} else "published_experiment_artifact"}
    return {"schema": "artifact_inventory_v1", "date": "2026-12-03", "files": files,
            "policy": "Existing artifacts retained for reproducibility; new large binaries require explicit registration or external release. No history rewrite."}


def source_compatibility():
    files = {}
    names = subprocess.check_output(["git", "diff", "--name-only", BASELINE, "--", "gvpa-sequence-generation"], cwd=ROOT, text=True).splitlines()
    for name in names:
        path = ROOT / name
        if path.suffix != ".py" or not path.exists() or "/tests/" in name:
            continue
        original = subprocess.check_output(["git", "show", f"{BASELINE}:{name}"], cwd=ROOT)
        files[path.relative_to(PROJECT).as_posix()] = {
            "historical_sha256": hashlib.sha256(original).hexdigest(), "current_sha256": digest(path),
            "reason": "Reviewed engineering hardening; historical scientific results are not regenerated or relabeled."}
    return {"schema": "reviewed_source_pairs_v1", "historical_commit": BASELINE, "files": files}


def verify(checkpoints=False):
    document = json.loads(LEDGER.read_text(encoding="utf-8"))
    count = 0
    for name, item in document["files"].items():
        path = ROOT / name
        if not path.exists() or digest(path) != item["sha256"]:
            raise ValueError(f"Published artifact changed/missing: {name}")
        if checkpoints and item["role"] == "checkpoint":
            from src.checkpoints import load_checkpoint
            load_checkpoint(path)
            count += 1
    sources = json.loads(COMPATIBILITY.read_text(encoding="utf-8"))
    for name, item in sources["files"].items():
        if digest(PROJECT / name) != item["current_sha256"]:
            raise ValueError(f"Reviewed source changed: {name}")
        original = subprocess.check_output(
            ["git", "show", f"{sources['historical_commit']}:gvpa-sequence-generation/{name}"], cwd=ROOT)
        if hashlib.sha256(original).hexdigest() != item["historical_sha256"]:
            raise ValueError(f"Historical source object mismatch: {name}")
    print(json.dumps({"verified_artifacts": len(document["files"]), "restricted_checkpoints_loaded": count,
                      "reviewed_source_pairs_verified": len(sources["files"])}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="Create/update reviewed ledgers; inspect diff before commit")
    parser.add_argument("--load-checkpoints", action="store_true")
    args = parser.parse_args()
    if args.write:
        LEDGER.parent.mkdir(parents=True, exist_ok=True)
        for path, data in [(LEDGER, inventory()), (COMPATIBILITY, source_compatibility())]:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    verify(args.load_checkpoints)


if __name__ == "__main__":
    main()
