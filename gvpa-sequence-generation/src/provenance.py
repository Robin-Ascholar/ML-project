"""Verify historical sources without pretending hardened code ran old experiments."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import subprocess

PROJECT = Path(__file__).resolve().parents[1]


def verify_source_hash(name, expected, root=PROJECT):
    """Allow only byte-identical code or an explicitly reviewed old/new pair.

    Frozen data never use the Git fallback. A changed current source must match
    the reviewed new hash; arbitrary edits cannot be hidden by an old Git blob.
    Historical result JSON/checkpoints and their recorded hashes stay unchanged.
    """
    root = Path(root)
    current = hashlib.sha256((root / name).read_bytes()).hexdigest()
    if current == expected:
        return "working_tree"
    ledger = root / "artifacts/source_compatibility.json"
    if Path(name).suffix != ".py" or not ledger.exists():
        raise ValueError(f"Checksum mismatch: {name}")
    specification = json.loads(ledger.read_text(encoding="utf-8"))
    item = specification["files"].get(name)
    if not item or current != item["current_sha256"] or expected != item["historical_sha256"]:
        raise ValueError(f"Unregistered source change: {name}")
    content = subprocess.check_output(
        ["git", "show", f"{specification['historical_commit']}:gvpa-sequence-generation/{name}"], cwd=root)
    if hashlib.sha256(content).hexdigest() != expected:
        raise ValueError(f"Historical Git source mismatch: {name}")
    return "git:" + specification["historical_commit"]
