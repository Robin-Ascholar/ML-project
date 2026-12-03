"""Optional-6 decoding invariants and optional-7 prediction safety checks."""
import copy
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.refine_conditional_generation import contrastive_generate
from experiments.conditional_design import sha
from evaluation.functional_prediction_bridge import sequence_sha, validate_metadata, validate_predictions
from src.data.dataset import ProteinTokenizer
from src.fasta import read_fasta
from src.models.conditional_lstm import ConditionalLSTMGenerator


class ContrastiveDecodingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4)
        t = ProteinTokenizer.from_json(ROOT / "configs/tokenizer.json")
        self.model = ConditionalLSTMGenerator(len(t.token_to_id), t.pad_id, t.bos_id, t.eos_id,
            t.unk_id, embedding_dim=8, hidden_dim=12, num_layers=1).eval()

    def test_scale_one_exactly_preserves_original(self):
        expected = self.model.generate_conditioned([0]*4, length=10, seed=5)
        self.assertEqual(contrastive_generate(self.model, 0, 1, count=4, length=10, seed=5), expected)

    def test_neutral_guidance_is_noop(self):
        a = contrastive_generate(self.model, 2, 2, count=4, length=10, seed=5, scale=1)
        b = contrastive_generate(self.model, 2, 2, count=4, length=10, seed=5, scale=2)
        self.assertEqual(a, b)

    def test_shared_generated_prefix_matches_full_forward_reference(self):
        model = self.model
        with torch.no_grad():
            model.condition_embedding.weight[0].fill_(.7)
            model.condition_embedding.weight[1].fill_(-.4)
        actual = contrastive_generate(model, 0, 1, count=3, length=8, seed=17, scale=2)
        inputs = torch.full((3, 1), model.bos_id, dtype=torch.long)
        random = torch.Generator().manual_seed(17)
        expected = []
        with torch.inference_mode():
            for _ in range(8):
                a = model(inputs, torch.tensor([0]*3))[:, -1]
                b = model(inputs, torch.tensor([1]*3))[:, -1]
                logits = b + 2*(a-b)
                logits[:, [model.pad_id, model.bos_id, model.eos_id, model.unk_id]] = -torch.inf
                current = torch.multinomial(logits.softmax(-1), 1, generator=random)
                inputs = torch.cat((inputs, current), dim=1)
                expected.append(current[:, 0])
        self.assertEqual(actual, torch.stack(expected, dim=1).tolist())

    def test_bad_parameters(self):
        for kwargs in [{"scale": .5}, {"count": 0}, {"length": 0}]:
            with self.assertRaises(ValueError):
                contrastive_generate(self.model, 0, 1, **kwargs)


class FunctionalBridgeTests(unittest.TestCase):
    def setUp(self):
        self.mapping = [{"sequence_id": "a", "sequence_sha256": sequence_sha("ACD")},
                        {"sequence_id": "b", "sequence_sha256": sequence_sha("ACD")}]
        self.predictions = [{**r, "prob_target": ".7"} for r in self.mapping]
        self.metadata = {key: "unit-test synthetic fixture, never scientific results" for key in [
            "predictor_id", "target_definition", "negative_label", "positive_label", "training_data_description",
            "validation_description", "validation_metric_name", "ood_validation_description"]}
        self.metadata.update({"model_artifact_sha256": "a"*64, "validation_metric_value": .8,
            "training_overlap_with_evaluation": "unknown", "is_mock": False, "threshold": .5})

    def test_valid_format(self):
        validate_metadata(self.metadata)
        self.assertEqual(len(validate_predictions(self.mapping, self.predictions)), 2)

    def test_reject_mock_or_missing_provenance(self):
        for change in [{"is_mock": True}, {"model_artifact_sha256": ""}, {"target_definition": ""}, {"validation_metric_value": None}]:
            with self.assertRaises(ValueError):
                validate_metadata({**self.metadata, **change})

    def test_reject_missing_duplicate_or_wrong_sequence(self):
        for predictions in [self.predictions[:1], [self.predictions[0]]*2,
            [{**self.predictions[0], "sequence_sha256": "wrong"}, self.predictions[1]]]:
            with self.assertRaises(ValueError):
                validate_predictions(self.mapping, predictions)

    def test_reject_invalid_probability_and_header_dependent_predictions(self):
        for probability in ["nan", "inf", "-0.1", "1.1", ".8"]:
            predictions = copy.deepcopy(self.predictions)
            predictions[1]["prob_target"] = probability
            with self.assertRaises(ValueError):
                validate_predictions(self.mapping, predictions)


class SavedRefinementTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = ROOT / "runs/conditional_refinement_20261202"
        if not (cls.suite / "analysis/summary.csv").exists():
            raise unittest.SkipTest("Complete refinement artifacts not present")
        cls.manifest = json.loads((cls.suite / "manifest.json").read_text())["runs"]

    def test_files_and_counts(self):
        self.assertEqual(len(self.manifest), 108)
        for run in self.manifest:
            self.assertEqual(sha(ROOT / run["generated"]), run["sha256"])
            records = read_fasta(ROOT / run["generated"])
            self.assertEqual(len(records), 100)
            self.assertTrue(all(len(r.sequence) == 72 and not set(r.sequence)-set("ACDEFGHIKLMNPQRSTVWY") for r in records))

    def test_original_scale1_seed42_unchanged(self):
        old = json.loads((ROOT / "runs/conditional_generation_20261201/generated_manifest.json").read_text())["runs"]
        for run in self.manifest:
            if run["guidance"] == 1 and run["sampling_seed"] == 42:
                original = next(r for r in old if all(r[k] == run[k] for k in ["arm", "training_seed", "condition_id"]))
                self.assertEqual([r.sequence for r in read_fasta(ROOT / run["generated"])], [r.sequence for r in read_fasta(ROOT / original["generated"])])

    def test_unconditional_scale_and_label_invariant(self):
        for seed in [42, 7, 123]:
            for sample in [42, 17, 29]:
                selected = [r for r in self.manifest if r["arm"] == "unconditional" and r["training_seed"] == seed and r["sampling_seed"] == sample]
                sequences = [[r.sequence for r in read_fasta(ROOT / item["generated"])] for item in selected]
                self.assertTrue(all(s == sequences[0] for s in sequences))

    def test_original_scoring_and_refinement_input_hashes(self):
        def rows(path):
            with path.open(newline="") as f:
                return list(csv.DictReader(f))
        old = rows(ROOT / "runs/conditional_generation_20261201/analysis/condition_results.csv")
        current = rows(self.suite / "analysis/condition_results.csv")
        for row in current:
            if row["guidance"] == "1.0" and row["sampling_seed"] == "42":
                original = next(r for r in old if all(r[k] == row[k] for k in ["arm", "training_seed", "condition"]))
                for new_metric, old_metric in [("kmer_target", "target_agreement"), ("profile_pass", "profile_rate"), ("strict_novel", "strict_novelty")]:
                    self.assertAlmostEqual(float(row[new_metric]), float(original[old_metric]))
        metadata = json.loads((self.suite / "analysis/metadata.json").read_text())
        for path, digest in metadata["input_sha256"].items():
            from src.provenance import verify_source_hash
            verify_source_hash(path, digest)
        protocol = json.loads((self.suite / "protocol.json").read_text())
        for path, digest in protocol["source_sha256"].items():
            from src.provenance import verify_source_hash
            verify_source_hash(path, digest)

    def test_hierarchical_mean_and_std(self):
        def rows(name):
            with (self.suite / "analysis" / name).open(newline="") as f:
                return list(csv.DictReader(f))
        seeds, conditions, summaries = rows("training_seed_results.csv"), rows("condition_results.csv"), rows("summary.csv")
        for row in seeds:
            selected = [r for r in conditions if all(r[k] == row[k] for k in ["arm", "guidance", "training_seed"])]
            self.assertEqual(len(selected), 6)
            for key in ["kmer_target", "plm_target", "joint_pass"]:
                self.assertAlmostEqual(float(row[key]), statistics.fmean(float(r[key]) for r in selected))
        for row in summaries:
            selected = [r for r in seeds if all(r[k] == row[k] for k in ["arm", "guidance"])]
            self.assertEqual(len(selected), 3)
            for key in ["kmer_target", "plm_target", "joint_pass"]:
                values = [float(r[key]) for r in selected]
                self.assertAlmostEqual(float(row[key+"_mean"]), statistics.fmean(values))
                self.assertAlmostEqual(float(row[key+"_sample_std"]), statistics.stdev(values))

    def test_functional_predictions_not_fabricated(self):
        bundle = ROOT / "runs/optional7_functional_audit_20261202"
        status = json.loads((bundle / "status.json").read_text())
        self.assertFalse(status["predictions_run"])
        self.assertFalse(status["optional7_complete"])
        self.assertEqual(len(read_fasta(bundle / "predictor_input.fasta")), 3065)
        self.assertTrue(all(not r.description for r in read_fasta(bundle / "predictor_input.fasta")))


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
