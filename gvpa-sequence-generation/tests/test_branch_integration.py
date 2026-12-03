"""Cross-branch API, profile-missingness and historical provenance regressions."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from evaluation import evaluate_all
from evaluation.validate_closure import verify_recorded_source
from experiments.train_vae import parse_args
from src.fasta import FastaRecord

HISTORICAL_MAIN = "e8fb5e3522ce1a917fa87719f633bbf06d1c53e8"


class EvaluatorIntegrationTests(unittest.TestCase):
    def test_nearest_reference_is_not_truncated_to_twenty(self):
        records = [SimpleNamespace(record_id=f"decoy{i}", sequence="CCCCCC") for i in range(25)]
        records.append(SimpleNamespace(record_id="copy", sequence="ACDEFG"))
        nearest = evaluate_all.nearest_train("ACDEFG", records)
        self.assertEqual(nearest["record_id"], "copy")
        self.assertEqual(nearest["identity"], 1.0)

    def test_missing_profile_is_unknown_not_zero_faithfulness(self):
        sequence = FastaRecord("query", "", "ACDE")
        rows = [{"legal_chars": True, "length_in_train_range": True,
                 "exact_copy_train": False, "exact_copy_any_real": False,
                 "nearest_train_identity": .5, "novel_at_threshold": True,
                 "family_profile_hit": None, "faithful": None}]
        metrics = evaluate_all.summarize("test", [sequence], rows, [4],
                                        evaluate_all.aa_composition(["ACDE"]), .95, "not_run")
        self.assertIsNone(metrics["faithfulness_rate"])
        self.assertIsNone(metrics["family_profile_hit_rate"])
        self.assertIn("median_nearest_train_identity", metrics)
        self.assertIn("novel_below_90_identity_rate", metrics)

    def test_faithfulness_truth_table(self):
        self.assertIsNone(evaluate_all.faithfulness_value(True, True, None))
        self.assertTrue(evaluate_all.faithfulness_value(True, True, True))
        for flags in [(False, True, True), (True, False, True), (True, True, False)]:
            self.assertFalse(evaluate_all.faithfulness_value(*flags))

    def test_profile_not_requested_or_unavailable_is_not_scored(self):
        with tempfile.TemporaryDirectory(prefix="gvpa-merge-profile-") as folder:
            directory = Path(folder)
            values = dict(generated_path="query.fasta", generated=[], output_dir=directory,
                          profile_path=None, hmmsearch="hmmsearch", evalue=.001)
            self.assertEqual(evaluate_all.run_profile_scan(**values), ({}, "not_run"))
            values["profile_path"] = "profile.hmm"
            with patch.object(evaluate_all.subprocess, "run", side_effect=FileNotFoundError):
                self.assertEqual(evaluate_all.run_profile_scan(**values), ({}, "hmmsearch_unavailable"))

    def test_hmmsearch_error_is_not_mislabeled_as_no_hits(self):
        with tempfile.TemporaryDirectory(prefix="gvpa-merge-profile-") as folder:
            with patch.object(evaluate_all.subprocess, "run", return_value=SimpleNamespace(returncode=1, stderr="bad input")):
                with self.assertRaises(RuntimeError):
                    evaluate_all.run_profile_scan("query.fa", [], Path(folder), "profile.hmm", "hmmsearch", .001)

    def test_missing_tblout_is_not_mislabeled_as_no_hits(self):
        with tempfile.TemporaryDirectory(prefix="gvpa-merge-profile-") as folder:
            with patch.object(evaluate_all.subprocess, "run", return_value=SimpleNamespace(returncode=0, stderr="")):
                with self.assertRaises(RuntimeError):
                    evaluate_all.run_profile_scan("query.fa", [], Path(folder), "profile.hmm", "hmmsearch", .001)


class VAEInterfaceIntegrationTests(unittest.TestCase):
    def test_both_branches_training_options_remain_available(self):
        argv = ["train_vae.py", "--encoder-mode", "legacy_padded", "--checkpoint-selection", "final",
                "--weight-decay", ".01", "--beta-start", "0", "--kl-anneal-epochs", "2",
                "--init-checkpoint", "prior.pt", "--patience", "3"]
        with patch.object(sys, "argv", argv):
            args = parse_args()
        self.assertEqual(args.encoder_mode, "legacy_padded")
        self.assertEqual(args.checkpoint_selection, "final")
        self.assertEqual(args.kl_anneal_epochs, 2)
        self.assertEqual(args.init_checkpoint, "prior.pt")
        self.assertEqual(args.patience, 3)

    def test_new_training_defaults_keep_main_policy_and_padding_fix(self):
        with patch.object(sys, "argv", ["train_vae.py"]):
            args = parse_args()
        self.assertEqual(args.encoder_mode, "packed")
        self.assertEqual(args.checkpoint_selection, "best_valid")
        self.assertEqual(args.weight_decay, 0.)

    def test_pretrain_finetune_with_annealing_and_final_checkpoint(self):
        env = dict(os.environ, PYTHONDONTWRITEBYTECODE="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
        with tempfile.TemporaryDirectory(prefix="gvpa-merge-vae-") as folder:
            output = Path(folder)
            common = [sys.executable, str(ROOT / "experiments/train_vae.py"), "--epochs", "1",
                      "--embedding-dim", "8", "--hidden-dim", "12", "--latent-dim", "4", "--device", "cpu"]
            commands = [common + ["--output-dir", str(output / "pre")],
                        common + ["--output-dir", str(output / "fine"), "--init-checkpoint", str(output / "pre/checkpoint.pt"),
                                  "--beta-start", "0", "--kl-anneal-epochs", "2", "--checkpoint-selection", "final", "--patience", "2"]]
            for command in commands:
                completed = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
                self.assertEqual(completed.returncode, 0, completed.stderr)
            checkpoint = torch.load(output / "fine/checkpoint.pt", map_location="cpu")
            self.assertEqual(checkpoint["args"]["encoder_mode"], "packed")
            self.assertEqual(checkpoint["selected_epoch"], 1)
            self.assertAlmostEqual(checkpoint["history"][0]["beta"], .005)
            self.assertEqual(checkpoint["vae_schema_version"], "padding_v2")


class HistoricalProvenanceIntegrationTests(unittest.TestCase):
    def setUp(self):
        protocol = json.loads((ROOT / "runs/closure_20261125/protocol.json").read_text())
        self.hashes = protocol["input_sha256"]

    def test_historical_source_is_verified_without_reverting_padding_fix(self):
        name = "src/models/vae.py"
        actual = hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
        self.assertNotEqual(actual, self.hashes[name])
        with self.assertRaises(AssertionError):
            verify_recorded_source(name, self.hashes[name])
        record = verify_recorded_source(name, self.hashes[name], HISTORICAL_MAIN)
        self.assertEqual(record["verified_from"], "git:" + HISTORICAL_MAIN)
        self.assertEqual(hashlib.sha256((ROOT / name).read_bytes()).hexdigest(), actual)

    def test_historical_commit_never_bypasses_current_data_checks(self):
        name = "data/processed/dataset_v1/train.fasta"
        record = verify_recorded_source(name, self.hashes[name], HISTORICAL_MAIN)
        self.assertEqual(record["verified_from"], "working_tree")
        with self.assertRaises(AssertionError):
            verify_recorded_source(name, "0" * 64, HISTORICAL_MAIN)

    def test_incorrect_archived_hash_is_rejected(self):
        with self.assertRaises(AssertionError):
            verify_recorded_source("experiments/train_vae.py", "0" * 64, HISTORICAL_MAIN)


if __name__ == "__main__":
    unittest.main()
