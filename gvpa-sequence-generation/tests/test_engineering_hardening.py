"""Portable, no-download regressions for the 2026-12-03 engineering fixes."""
import hashlib
import io
import json
import os
from pathlib import Path
import pickle
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
import warnings
from unittest.mock import patch

import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
ROOT = PROJECT.parent
sys.path.insert(0, str(PROJECT))
sys.path.insert(0, str(ROOT / "scripts"))
from experiments.train_vae import run_epoch
from src.models.vae import SequenceVAE
from src.checkpoints import load_checkpoint
from src.novelty import qualifying_near_duplicate, strict_novelty
from src.provenance import verify_source_hash
from evaluation.vae_metrics import python_nw
from src.alignment import global_align
from novelty_evaluation.sequence_metrics import evaluate_sequence_set
from repository_hygiene import check, is_metadata, path_errors, quarantine


class ValidationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.model = SequenceVAE(24, 0, 1, 2, embedding_dim=8, hidden_dim=12, latent_dim=4)
        batch = {"input_ids": [[1, 4, 5], [1, 6, 7]], "labels": [[4, 5, 2], [6, 7, 2]]}
        self.batches = [batch]

    def test_repeated_validation_is_exact(self):
        first = run_epoch(self.model, self.batches, 0, .01, "cpu", None)
        torch.rand(200)
        second = run_epoch(self.model, self.batches, 0, .01, "cpu", None)
        self.assertEqual(first, second)

    def test_validation_never_reparameterizes_or_builds_grad_graph(self):
        original = self.model.decode_teacher_forced
        def decode(inputs, z):
            self.assertFalse(torch.is_grad_enabled())
            return original(inputs, z)
        with patch.object(self.model, "reparameterize", side_effect=AssertionError("validation sampled z")), \
             patch.object(self.model, "decode_teacher_forced", side_effect=decode):
            run_epoch(self.model, self.batches, 0, .01, "cpu", None)
        self.assertTrue(all(p.grad is None for p in self.model.parameters()))

    def test_vanilla_validation_loader_does_not_consume_training_rng(self):
        # Even a caller that omits DataLoader(generator=...) remains isolated.
        loader = DataLoader([0, 1], batch_size=2, collate_fn=lambda _: self.batches[0])
        before = torch.get_rng_state().clone()
        run_epoch(self.model, loader, 0, .01, "cpu", None)
        self.assertTrue(torch.equal(before, torch.get_rng_state()))

    def test_training_still_samples_latent_and_updates_weights(self):
        optimizer = torch.optim.AdamW(self.model.parameters(), lr=.001)
        old = self.model.mu.weight.detach().clone()
        with patch.object(self.model, "reparameterize", wraps=self.model.reparameterize) as sample:
            run_epoch(self.model, self.batches, 0, .01, "cpu", optimizer)
            self.assertEqual(sample.call_count, 1)
        self.assertFalse(torch.equal(old, self.model.mu.weight))


class StrictNoveltyTests(unittest.TestCase):
    def test_coverage_threshold_boundaries_and_short_fragment(self):
        self.assertTrue(qualifying_near_duplicate(.95, .8, .8))
        self.assertFalse(qualifying_near_duplicate(1., 1., .2))
        self.assertFalse(qualifying_near_duplicate(.9499, 1., 1.))

    def test_bad_thresholds_rejected(self):
        for value in [0, -1, 1.1, float("nan")]:
            with self.assertRaises(ValueError):
                qualifying_near_duplicate(1, 1, 1, coverage_threshold=value)

    def test_checks_all_references_not_only_highest_identity(self):
        q = "ACDEFGHIKLMNPQRSTVWY"
        refs = [SimpleNamespace(record_id="low_coverage", sequence=q+"C"*30),
                SimpleNamespace(record_id="qualifying", sequence=q[:-1]+"A")]
        row = strict_novelty(q, refs, min_length=20, max_length=50)
        self.assertFalse(row["strict_novel_at_threshold"])
        self.assertEqual(row["near_duplicate_reference_id"], "qualifying")
        self.assertEqual(row["n_qualifying_near_duplicates"], 1)

    def test_invalid_outputs_do_not_become_novel_successes(self):
        refs = [SimpleNamespace(record_id="r", sequence="ACDEFG")]
        for q in ["", "AC", "ACDEXG", "ACDEFGACDEFG"]:
            row = strict_novelty(q, refs, min_length=6, max_length=6)
            self.assertFalse(row["valid_for_strict_novelty"])
            self.assertIsNone(row["strict_novel_at_threshold"])

    def test_shared_alignment_matches_frozen_exact_nw(self):
        rng = random.Random(42)
        for _ in range(50):
            q = "".join(rng.choices("ACDE", k=rng.randrange(1, 15)))
            t = "".join(rng.choices("ACDE", k=rng.randrange(1, 15)))
            old = python_nw(q, t)
            new = global_align(q, t)
            for a, b in zip(old, [new.identity, new.query_coverage, new.target_coverage, new.full_length_identity]):
                self.assertAlmostEqual(float(a), b)

    def test_standalone_module_uses_same_near_duplicate_decision(self):
        refs = [SimpleNamespace(record_id="a", sequence="ACDEFG"), SimpleNamespace(record_id="b", sequence="ACDEYG")]
        generated = [SimpleNamespace(record_id="q", sequence="ACDQWG")]
        rows, _ = evaluate_sequence_set(generated, refs)
        strict = strict_novelty(generated[0].sequence, refs, min_length=6, max_length=6)
        self.assertEqual(rows[0]["near_duplicate"], strict["near_duplicate"])

    def test_cli_default_checks_heldout_and_legacy_is_explicit(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1")
        with tempfile.TemporaryDirectory(prefix="gvpa-novelty-v2-") as folder:
            p = Path(folder)
            for name, sequence in [("train", "C"*20), ("valid", "ACDEFGHIKLMNPQRSTVWY"),
                                   ("test", "D"*20), ("generated", "ACDEFGHIKLMNPQRSTVWY")]:
                (p / f"{name}.fa").write_text(f">{name}\n{sequence}\n", encoding="utf-8")
            base = [sys.executable, str(PROJECT / "evaluation/evaluate_all.py")]
            for name in ["train", "valid", "test", "generated"]:
                base += ["--"+name, str(p / f"{name}.fa")]
            for version, expected in [("strict-v0.2", 0.), ("legacy-v0.1", 1.)]:
                command = base + ["--metric-version", version, "--output-dir", str(p/version)]
                result = subprocess.run(command, env=env, capture_output=True, text=True)
                self.assertEqual(result.returncode, 0, result.stderr)
                metric = json.loads((p/version/"metrics.json").read_text())
                self.assertEqual(metric["novel_sequence_rate"], expected)
                self.assertEqual(metric["strict_novel_yield_raw"], 0.)
                self.assertIsNone(metric["faithfulness_rate"])
                self.assertEqual(metric["strict_reference_count"], 3)
                repeated = subprocess.run(command, env=env, capture_output=True, text=True)
                self.assertNotEqual(repeated.returncode, 0)


class RestrictedCheckpointTests(unittest.TestCase):
    def test_old_pytorch_emits_security_warning(self):
        with patch.object(torch, "__version__", "2.9.1+cpu"), patch.object(torch, "load", return_value={}), self.assertWarnsRegex(RuntimeWarning, "not a sandbox"):
            load_checkpoint(io.BytesIO(b"trusted fixture"))

    def test_patched_version_keeps_restricted_loading(self):
        with patch.object(torch, "__version__", "2.10.0+cpu"), patch.object(torch, "load", return_value={}) as loader:
            with warnings.catch_warnings(record=True) as seen:
                warnings.simplefilter("always")
                load_checkpoint(io.BytesIO(b"trusted fixture"))
            self.assertFalse(seen)
            self.assertIs(loader.call_args.kwargs["weights_only"], True)

    def test_safe_tensor_and_primitive_checkpoint_roundtrip(self):
        blob = io.BytesIO()
        torch.save({"model_state": {"weight": torch.ones(2)}, "args": {"seed": 42}}, blob)
        content = blob.getvalue()
        saved = load_checkpoint(io.BytesIO(content), expected_sha256=hashlib.sha256(content).hexdigest())
        self.assertTrue(torch.equal(saved["model_state"]["weight"], torch.ones(2)))

    def test_wrong_checksum_is_rejected_before_unpickling(self):
        with self.assertRaises(ValueError):
            load_checkpoint(io.BytesIO(b"not pickle"), expected_sha256="0"*64)

    def test_pickle_execution_payload_is_rejected_without_fallback(self):
        with tempfile.TemporaryDirectory(prefix="gvpa-checkpoint-safety-") as folder:
            marker = Path(folder)/"executed.txt"
            class Payload:
                def __reduce__(self):
                    return eval, (f"__import__('pathlib').Path({str(marker)!r}).write_text('unsafe')",)
            blob = io.BytesIO()
            torch.save(Payload(), blob)
            with self.assertRaises(pickle.UnpicklingError):
                load_checkpoint(io.BytesIO(blob.getvalue()))
            self.assertFalse(marker.exists())


class RepositoryHygieneTests(unittest.TestCase):
    def test_windows_bad_paths_and_device_names(self):
        for path in ["a:Zone.Identifier", "x/NUL.txt", "bad?/file", "x/file.", "x/trailing "]:
            self.assertTrue(path_errors(path), path)
        self.assertFalse(path_errors("gvpa-sequence-generation/合法文件.fasta"))

    def test_cache_detection_is_not_a_blanket_artifact_ignore(self):
        self.assertTrue(is_metadata("x/__pycache__/a.pyc"))
        self.assertTrue(is_metadata("x/.DS_Store"))
        self.assertFalse(is_metadata("runs/data.npz"))
        self.assertFalse(is_metadata("runs/checkpoint.pt"))

    def test_case_collision_rejected(self):
        with tempfile.TemporaryDirectory() as folder:
            self.assertTrue(check(["README.md", "readme.md"], root=Path(folder)))

    def test_large_files_require_explicit_registration(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"weights.pt").write_bytes(b"0"*(5*1024*1024+1))
            self.assertTrue(check(["weights.pt"], root=root))
            self.assertFalse(check(["weights.pt"], root=root, allowlist={"weights.pt": {}}))

    def test_quarantine_never_targets_repository(self):
        with self.assertRaises(ValueError):
            quarantine(ROOT / "backup")


class ProvenanceSafetyTests(unittest.TestCase):
    def test_current_unknown_edit_cannot_hide_behind_historical_source(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"changed.py").write_text("tampered", encoding="utf-8")
            (root/"artifacts").mkdir()
            (root/"artifacts/source_compatibility.json").write_text(json.dumps({"files": {
                "changed.py": {"current_sha256": "0"*64, "historical_sha256": "1"*64}}}), encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source_hash("changed.py", "1"*64, root=root)

    def test_data_never_uses_source_compatibility_fallback(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root/"data.fasta").write_text("modified", encoding="utf-8")
            with self.assertRaises(ValueError):
                verify_source_hash("data.fasta", "0"*64, root=root)


if __name__ == "__main__":
    unittest.main()
