"""Model invariants and consistency of the saved optional-6 experiment."""
import csv
import json
from pathlib import Path
import statistics
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from experiments.conditional_design import ARMS, CONDITIONS, SEEDS, assignments, classify_lineage, sha
from src.data.dataset import ProteinTokenizer
from src.fasta import read_fasta
from src.models.conditional_lstm import ConditionalLSTMGenerator
from src.models.lstm import LSTMGenerator


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


class ConditionalModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(1)
        self.tokenizer = ProteinTokenizer.from_json(ROOT / "configs/tokenizer.json")
        t = self.tokenizer
        self.model = ConditionalLSTMGenerator(len(t.token_to_id), t.pad_id, t.bos_id, t.eos_id,
                                              t.unk_id, embedding_dim=8, hidden_dim=12, num_layers=1)
        self.model.eval()

    def test_zero_condition_matches_backbone(self):
        t = self.tokenizer
        base = LSTMGenerator(len(t.token_to_id), t.pad_id, t.bos_id, t.eos_id, t.unk_id,
                             embedding_dim=8, hidden_dim=12, num_layers=1)
        base.load_state_dict({k: v for k, v in self.model.state_dict().items() if not k.startswith("condition_")})
        base.eval()
        inputs = torch.tensor([[t.bos_id, 4, 5], [t.bos_id, 6, 7]])
        with torch.no_grad():
            torch.testing.assert_close(self.model(inputs, torch.tensor([0, 1])), base(inputs), rtol=0, atol=0)

    def test_condition_changes_logits(self):
        with torch.no_grad():
            self.model.condition_embedding.weight[1].fill_(1)
            inputs = torch.tensor([[self.tokenizer.bos_id, 4, 5]])
            self.assertFalse(torch.equal(self.model(inputs, torch.tensor([0])), self.model(inputs, torch.tensor([1]))))

    def test_generation_length_legality_and_reproducibility(self):
        a = self.model.generate_conditioned([0, 1], length=72, seed=17)
        b = self.model.generate_conditioned([0, 1], length=72, seed=17)
        self.assertEqual(a, b)
        for tokens in a:
            sequence = self.tokenizer.decode(tokens)
            self.assertEqual(len(sequence), 72)
            self.assertFalse(set(sequence) - set("ACDEFGHIKLMNPQRSTVWY"))

    def test_invalid_conditions_and_parameters(self):
        for conditions in [[], [-1], [3], [[0]]]:
            with self.assertRaises(ValueError):
                self.model.generate_conditioned(conditions)
        for kwargs in [{"length": 0}, {"temperature": 0}]:
            with self.assertRaises(ValueError):
                self.model.generate_conditioned([0], **kwargs)
        with self.assertRaises(ValueError):
            self.model(torch.tensor([[0], [0]]), torch.tensor([0]))


class SavedExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.suite = ROOT / "runs/conditional_generation_20261201"
        if not (cls.suite / "protocol.json").exists():
            raise unittest.SkipTest("Saved optional-6 artifacts not present")
        cls.protocol = json.loads((cls.suite / "protocol.json").read_text())

    def test_lineage_uses_exact_tokens(self):
        self.assertIsNone(classify_lineage({"ncbi_taxonomy": "fakeNostocales; Other", "ncbi_organism": "unknown"}))
        self.assertEqual(classify_lineage({"ncbi_taxonomy": "Bacteria; Cyanobacteria", "ncbi_organism": "Nostocales"}), "Nostocales")
        self.assertIsNone(classify_lineage({"ncbi_taxonomy": "Nostocales; Oscillatoriales", "ncbi_organism": "unknown"}))

    def test_counts_and_frozen_input_hashes(self):
        data = assignments()
        self.assertEqual(len(data), 165)
        for split, counts in {"train": [48, 15], "valid": [0, 4], "test": [3, 10]}.items():
            self.assertEqual([sum(r["split"] == split and r["condition"] == c for r in data) for c in CONDITIONS], counts)
        for section in ["source_sha256", "implementation_sha256"]:
            for path, expected in self.protocol[section].items():
                from src.provenance import verify_source_hash
                verify_source_hash(path, expected)

    def test_saved_runs_and_training_budget(self):
        manifest = json.loads((self.suite / "generated_manifest.json").read_text())["runs"]
        self.assertEqual(len(manifest), 18)
        keys = {(r["arm"], r["training_seed"], r["condition"]) for r in manifest}
        self.assertEqual(keys, {(a, s, c) for a in ARMS for s in SEEDS for c in CONDITIONS})
        for run in manifest:
            records = read_fasta(ROOT / run["generated"])
            self.assertEqual(len(records), 100)
            self.assertTrue(all(len(r.sequence) == 72 and not set(r.sequence) - set("ACDEFGHIKLMNPQRSTVWY") for r in records))
            path = self.suite / f"{run['arm']}_seed{run['training_seed']}"
            self.assertEqual(sha(path / "checkpoint.pt"), run["checkpoint_sha256"])
            history = json.loads((path / "train_log.json").read_text())
            self.assertEqual([r["epoch"] for r in history], list(range(1, 101)))

    def test_unconditional_pairing_is_exact(self):
        for seed in SEEDS:
            path = self.suite / f"unconditional_seed{seed}"
            a, b = [read_fasta(path / f"generated_{c}.fasta") for c in CONDITIONS]
            self.assertEqual([r.sequence for r in a], [r.sequence for r in b])
        rows = csv_rows(self.suite / "analysis/training_seed_results.csv")
        for row in rows:
            if row["arm"] == "unconditional":
                for metric in ["paired_hamming", "paired_prob_change", "test_nll_margin_macro"]:
                    self.assertEqual(float(row[metric]), 0)
                self.assertEqual(float(row["test_nll_condition_accuracy_macro"]), .5)

    def test_aggregation_matches_saved_seed_values(self):
        seeds = csv_rows(self.suite / "analysis/training_seed_results.csv")
        summary = csv_rows(self.suite / "analysis/summary.csv")
        for row in summary:
            selected = [r for r in seeds if r["arm"] == row["arm"]]
            self.assertEqual(len(selected), 3)
            for metric in selected[0]:
                if metric in ["arm", "training_seed"]:
                    continue
                values = [float(r[metric]) for r in selected]
                self.assertAlmostEqual(float(row[metric + "_mean"]), statistics.fmean(values))
                self.assertAlmostEqual(float(row[metric + "_sample_std"]), statistics.stdev(values))

    def test_analysis_hashes_and_per_sequence_accounting(self):
        analysis = self.suite / "analysis"
        metadata = json.loads((analysis / "metadata.json").read_text())
        for path, expected in metadata["input_sha256"].items():
            self.assertEqual(sha(ROOT / path), expected, path)
        for path, expected in metadata["analysis_sha256"].items():
            self.assertEqual(sha(ROOT / path), expected, path)
        for path, expected in metadata["output_sha256"].items():
            self.assertEqual(sha(analysis / path), expected, path)
        rows = csv_rows(analysis / "per_sequence_metrics.csv")
        self.assertEqual(len(rows), 1800)
        generated = {r.record_id: r.sequence for r in read_fasta(analysis / "all_generated.fasta")}
        for row in rows:
            self.assertEqual(row["sequence"], generated[row["sequence_id"]])
            expected_match = row["condition"] == row["predicted_condition"]
            self.assertEqual(row["target_match"] == "True", expected_match)
            expected_joint = expected_match and row["profile_hit"] == "True" and row["strict_novel"] == "True"
            self.assertEqual(row["family_target_novel_pass"] == "True", expected_joint)
        summaries = csv_rows(analysis / "condition_results.csv")
        for summary in summaries:
            selected = [r for r in rows if all(r[k] == summary[k] for k in ["arm", "training_seed", "condition"])]
            self.assertEqual(len(selected), 100)
            for metric, flag in [("target_agreement", "target_match"), ("profile_rate", "profile_hit"),
                                 ("strict_novelty", "strict_novel"), ("family_target_novel_rate", "family_target_novel_pass")]:
                self.assertAlmostEqual(float(summary[metric]), sum(r[flag] == "True" for r in selected) / 100)

    def test_frozen_fasta_agrees_with_metadata(self):
        data = assignments()
        fasta = read_fasta(ROOT / "data/processed/dataset_v1/all.fasta")
        self.assertEqual({r.record_id: r.sequence for r in fasta}, {r["sequence_id"]: r["sequence"] for r in data})


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()
