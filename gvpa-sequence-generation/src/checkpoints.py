"""Restricted checkpoint loading. No automatic unsafe-pickle fallback."""
from __future__ import annotations

import hashlib
import io
import json
from pathlib import Path
import re
import warnings

import torch

PROJECT = Path(__file__).resolve().parents[1]


def load_checkpoint(source, map_location="cpu", expected_sha256=None):
    """Restricted loading for trusted checkpoints; this is not a security sandbox.

    Registered repository checkpoints are also checked against the frozen
    artifact ledger. An arbitrary external file is NOT made trustworthy by a
    checksum; it still passes weights_only=True. Never allowlist arbitrary globals.
    PyTorch <=2.9.1 has known weights-only vulnerabilities (CVE-2026-24747).
    """
    version = re.match(r"(\d+)\.(\d+)", torch.__version__)
    if version is None or tuple(map(int, version.groups())) < (2, 10):
        warnings.warn(
            "This PyTorch version has known weights_only loading vulnerabilities. "
            "Load only trusted local/frozen checkpoints; use PyTorch >=2.10.0 "
            "to address CVE-2026-24747. Restricted loading is not a sandbox.",
            RuntimeWarning,
            stacklevel=2,
        )
    if isinstance(source, (str, Path)):
        path = Path(source).resolve()
        ledger = PROJECT / "artifacts/manifest.json"
        if ledger.exists():
            try:
                relative = path.relative_to(PROJECT.parent).as_posix()
            except ValueError:
                relative = None
            item = json.loads(ledger.read_text(encoding="utf-8"))["files"].get(relative)
            if item:
                if expected_sha256 is not None and expected_sha256 != item["sha256"]:
                    raise ValueError("Explicit checksum conflicts with artifact ledger")
                expected_sha256 = item["sha256"]
        content = path.read_bytes()
    else:
        # Pinned Git blobs are passed as BytesIO; hash and load the same bytes.
        content = source.read()
    if expected_sha256 and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError("Checkpoint SHA256 mismatch")
    return torch.load(io.BytesIO(content), map_location=map_location, weights_only=True)
