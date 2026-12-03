#!/usr/bin/env python3
"""Check portable tracked paths; optionally quarantine only OS/Python metadata."""
from __future__ import annotations

import argparse
import json
from pathlib import Path, PurePosixPath
import re
import shutil
import subprocess

ROOT = Path(__file__).resolve().parents[1]


def tracked_paths(root=ROOT):
    data = subprocess.check_output(["git", "ls-files", "-z"], cwd=root)
    return [p for p in data.decode("utf-8").split("\0") if p]


def is_metadata(name):
    parts = PurePosixPath(name).parts
    return (parts[-1] == ".DS_Store" or name.endswith(":Zone.Identifier")
            or "__pycache__" in parts or name.endswith((".pyc", ".pyo")))


def path_errors(name):
    errors = []
    for part in PurePosixPath(name).parts:
        if any(ord(c) < 32 or c in '<>:"\\|?*' for c in part):
            errors.append("Windows-invalid character")
        if part.endswith((" ", ".")):
            errors.append("trailing dot/space")
        if re.fullmatch(r"CON|PRN|AUX|NUL|COM[1-9]|LPT[1-9]", part.split(".")[0], re.I):
            errors.append("Windows device name")
    return sorted(set(errors))


def check(paths, root=ROOT, allowlist=None):
    approved = allowlist or {}
    errors, seen = [], {}
    for name in paths:
        errors.extend(f"{name}: {reason}" for reason in path_errors(name))
        if is_metadata(name):
            errors.append(f"{name}: OS metadata/Python cache")
        folded = name.casefold()
        if folded in seen and seen[folded] != name:
            errors.append(f"case-insensitive collision: {seen[folded]} / {name}")
        seen[folded] = name
        path = root / name
        if path.is_file() and path.stat().st_size > 5 * 1024 * 1024:
            # Old published artifacts are grandfathered by an explicit ledger,
            # not by a blanket runs/ exception. Their hash is checked separately.
            if name not in approved:
                errors.append(f"{name}: >5 MiB without artifact registration")
    return errors


def quarantine(destination, root=ROOT):
    destination = Path(destination).resolve()
    if destination == root or root in destination.parents:
        raise ValueError("Backup destination must be outside the repository")
    selected = [p for p in tracked_paths(root) if is_metadata(p) and (root / p).is_file()]
    if destination.exists() and any(destination.iterdir()):
        raise ValueError("Choose an empty backup destination")
    destination.mkdir(parents=True, exist_ok=True)
    for name in selected:
        target = destination / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(root / name), str(target))
    (destination / "quarantine_manifest.json").write_text(
        json.dumps({"repository": str(root), "files": selected}, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--working-tree", action="store_true", help="Ignore locally removed tracked paths before commit")
    parser.add_argument("--quarantine", type=Path, help="Move tracked metadata to an external empty backup; never stages files")
    args = parser.parse_args()
    if args.quarantine:
        selected = quarantine(args.quarantine)
        print(json.dumps({"moved": len(selected), "backup": str(args.quarantine)}, ensure_ascii=False))
        return
    paths = tracked_paths()
    if args.working_tree:
        paths = [p for p in paths if (ROOT / p).exists()]
    ledger = ROOT / "gvpa-sequence-generation/artifacts/manifest.json"
    approved = json.loads(ledger.read_text(encoding="utf-8"))["files"] if ledger.exists() else {}
    errors = check(paths, allowlist=approved)
    print("\n".join(errors) if errors else f"PASS: {len(paths)} portable tracked paths")
    raise SystemExit(bool(errors))


if __name__ == "__main__":
    main()
