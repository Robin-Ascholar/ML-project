#!/usr/bin/env python3
"""Separate fast CPU API tests from saved-artifact scientific regressions."""
import argparse
import json
from pathlib import Path
import sys
import time
import unittest

ROOT = Path(__file__).resolve().parents[1]
PROJECT = ROOT / "gvpa-sequence-generation"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(PROJECT))


def flatten(suite):
    for item in suite:
        if isinstance(item, unittest.TestSuite):
            yield from flatten(item)
        else:
            yield item


def is_artifact(test):
    name = test.id()
    return any(marker in name for marker in ["Saved", ".ArtifactTests.", ".FrozenDataTests.", "test_vae_alignment."])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--suite", choices=["fast", "artifacts", "all"], default="fast")
    parser.add_argument("--report", type=Path)
    args = parser.parse_args()
    tests = list(flatten(unittest.defaultTestLoader.discover(str(PROJECT / "tests"))))
    tests += list(flatten(unittest.defaultTestLoader.discover(
        str(PROJECT / "novelty_evaluation/tests"), top_level_dir=str(PROJECT))))
    chosen = [t for t in tests if args.suite == "all" or is_artifact(t) == (args.suite == "artifacts")]
    start = time.monotonic()
    result = unittest.TextTestRunner(verbosity=2).run(unittest.TestSuite(chosen))
    report = {"suite": args.suite, "tests_run": result.testsRun, "failures": len(result.failures),
              "errors": len(result.errors), "skipped": len(result.skipped),
              "omitted_by_suite_selection": len(tests)-len(chosen), "elapsed_seconds": time.monotonic()-start,
              "successful": result.wasSuccessful()}
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        args.report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report))
    raise SystemExit(not result.wasSuccessful())


if __name__ == "__main__":
    main()
