"""Unit and frozen-input integrity tests; no GPU/network needed."""
from collections import Counter
import csv
import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from evaluation.rns_core import (
    alignment_statistics, auc, composition_distance, cosine_distances,
    diagnostic_zone, empirical_threshold, mutate_positions, nearest_natural,
    normalize, paired_bootstrap_auc, rns_scores, sequence_positions,
    shuffled_sequence, stable_seed,
)
from evaluation.audit_rns import (
    GitSource, SOURCE_COMMIT, build_backgrounds, build_controls, exclusions,
    load_records, read_fasta_text,
)


class NeighbourTests(unittest.TestCase):
    def test_known_neighbours(self):
        ref = np.asarray([[1., 0.], [.9, .1], [0., 1.], [-1., 0.]])
        result = rns_scores(np.asarray([[1., 0.]]), ref, [False, True, False, True], [1, 2, 4])
        self.assertEqual(result[1][0], 0)
        self.assertEqual(result[2][0], .5)
        self.assertEqual(result[4][0], .5)

    def test_excluded_self(self):
        ref = np.asarray([[1., 0.], [.9, .1], [0., 1.]])
        mask = np.asarray([[True, False, False]])
        self.assertEqual(rns_scores(np.asarray([[1., 0.]]), ref, [False, True, False], [1], mask)[1][0], 1)

    def test_does_not_clamp_k(self):
        with self.assertRaises(ValueError):
            rns_scores(np.eye(2), np.eye(2), [False, True], [2], np.eye(2, dtype=bool))

    def test_zero_embeddings_fail(self):
        with self.assertRaises(ValueError):
            normalize(np.zeros((1, 2)))

    def test_nonfinite_embeddings_fail(self):
        with self.assertRaises(ValueError):
            normalize(np.asarray([[float("nan"), 1.]]))

    def test_invalid_k_fails(self):
        with self.assertRaises(ValueError):
            rns_scores(np.eye(2), np.eye(2), [False, True], [0])

    def test_label_shape_fails(self):
        with self.assertRaises(ValueError):
            rns_scores(np.eye(2), np.eye(2), [True], [1])

    def test_unit_euclidean_equivalence(self):
        values = normalize(np.asarray([[1., 2.], [3., 1.], [-1., 0.]]))
        squared = ((values[:, None, :] - values[None, :, :]) ** 2).sum(-1)
        np.testing.assert_allclose(squared, 2 * cosine_distances(values, values), atol=1e-12)

    def test_nearest_excludes_self(self):
        result = nearest_natural(np.eye(2), np.eye(2), np.eye(2, dtype=bool))
        np.testing.assert_array_equal(result, [1, 1])


class PerturbationTests(unittest.TestCase):
    def test_shuffle_preserves_composition_and_locks(self):
        original = "ACDEFGHIKLMNPQRSTVWY"
        result = shuffled_sequence(original, np.random.default_rng(3), [0, 2, 5])
        self.assertEqual(Counter(result), Counter(original))
        self.assertNotEqual(result, original)
        self.assertTrue(all(result[i] == original[i] for i in [0, 2, 5]))

    def test_homopolymer_shuffle_fails(self):
        with self.assertRaises(ValueError):
            shuffled_sequence("AAAA", np.random.default_rng(0))

    def test_exact_mutation_count(self):
        original = "ACDEFGHIKLMNPQRSTVWY"
        result = mutate_positions(original, [0, 3, 6, 10], np.random.default_rng(4))
        self.assertEqual(sum(a != b for a, b in zip(original, result)), 4)

    def test_duplicate_mutation_positions_fail(self):
        with self.assertRaises(ValueError):
            mutate_positions("ACDE", [1, 1], np.random.default_rng(0))

    def test_alignment_coordinate_map(self):
        self.assertEqual(sequence_positions("--AC-D"), {2: 0, 3: 1, 5: 2})

    def test_training_alignment_stats(self):
        stats = alignment_statistics(["A-C", "ACC"])
        self.assertEqual(stats[0]["modal_fraction"], 1)
        self.assertEqual(stats[1]["occupancy"], .5)

    def test_shuffle_composition_distance_is_invariant(self):
        reference = {"A": .5, "C": .5}
        self.assertEqual(composition_distance("AACC", reference), composition_distance("ACCA", reference))

    def test_deterministic_seed(self):
        self.assertEqual(stable_seed(42, "id", "kind"), stable_seed(42, "id", "kind"))
        self.assertNotEqual(stable_seed(42, "id", "kind"), stable_seed(43, "id", "kind"))


class EvaluationTests(unittest.TestCase):
    def test_auc_ties(self):
        self.assertEqual(auc([0, 0], [0, 0]), .5)
        self.assertEqual(auc([0, 0], [1, 1]), 1)
        self.assertEqual(auc([1, 1], [0, 0]), 0)

    def test_bootstrap_uses_parent_groups(self):
        natural = {"a": 0., "b": 0.}
        control = {"a": [1., 1., 1.], "b": [1., 1., 1.]}
        self.assertEqual(paired_bootstrap_auc(natural, control, 100, 42), (1, 1, 1))

    def test_calibration_not_forced_zero(self):
        threshold = empirical_threshold([.01, .02, .03])
        self.assertGreater(.10, threshold)

    def test_four_diagnostic_zones(self):
        self.assertEqual(diagnostic_zone(.1, 0, .2, 0), "no_alert_at_this_resolution")
        self.assertEqual(diagnostic_zone(.3, 0, .2, 0), "distance_only_unresolved")
        self.assertEqual(diagnostic_zone(.1, .1, .2, 0), "rns_only_conflict")
        self.assertEqual(diagnostic_zone(.3, .1, .2, 0), "distance_and_rns_alert")

    def test_fasta_rejects_duplicate_ids_and_empty_files(self):
        for text in ["", ">a\nAA\n>a\nCC\n"]:
            with self.assertRaises(ValueError):
                read_fasta_text(text)


class FrozenDataTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.records, cls.stats, cls.aligned = load_records(GitSource(SOURCE_COMMIT))
        cls.real = [r for r in cls.records if r.kind == "real"]
        cls.train = [r for r in cls.real if r.split == "train"]

    def test_frozen_counts(self):
        self.assertEqual(len(self.real), 165)
        self.assertEqual(len(self.train), 139)
        self.assertEqual(len(self.records), 1265)

    def test_paired_controls_integrity(self):
        controls = build_controls(self.real, self.aligned, self.stats, [101, 211, 307], 4)
        self.assertEqual(len(controls), 312)
        parents = {r.source_id: r for r in self.real}
        for control in controls:
            parent = parents[control.parent_id]
            self.assertIn(control.split, {"valid", "test"})
            self.assertEqual(len(control.sequence), len(parent.sequence))
            if "shuffle" in control.group:
                self.assertEqual(Counter(control.sequence), Counter(parent.sequence))
                for position in filter(None, control.locked_positions.split(";")):
                    self.assertEqual(control.sequence[int(position) - 1], parent.sequence[int(position) - 1])
            else:
                self.assertEqual(sum(a != b for a, b in zip(control.sequence, parent.sequence)), 4)

    def test_no_query_parent_in_background(self):
        backgrounds = build_backgrounds(self.train, [17], 1)
        self.assertEqual(len(backgrounds), 139)
        self.assertEqual(len({r.sequence for r in backgrounds}), 139)
        self.assertFalse({r.sequence for r in backgrounds} & {r.sequence for r in self.real})
        for bg, natural in zip(backgrounds, self.train):
            self.assertEqual(Counter(bg.sequence), Counter(natural.sequence))
        mask = exclusions([self.train[0]], self.train + backgrounds, self.train)
        self.assertEqual(mask.sum(), 2)

    def test_anonymous_exact_copy_excludes_whole_reference_family(self):
        from evaluation.audit_rns import Record
        backgrounds = build_backgrounds(self.train, [17], 1)
        query = Record("new", "new", self.train[0].sequence, "new", "generated", "generated")
        mask = exclusions([query], self.train + backgrounds, self.train)
        self.assertEqual(mask.sum(), 2)


@unittest.skipUnless((Path(__file__).resolve().parents[1] / "runs/rns_audit_v1/metadata.json").exists(), "Run the real audit first")
class SavedArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.directory = Path(__file__).resolve().parents[1] / "runs/rns_audit_v1"
        cls.metadata = json.loads((cls.directory / "metadata.json").read_text())
        with (cls.directory / "per_sequence_audit.csv").open() as handle:
            cls.rows = list(csv.DictReader(handle))

    def test_actual_embedding_input_counts(self):
        cache = np.load(self.directory / "embeddings.npz", allow_pickle=False)
        self.assertEqual(cache["embeddings"].shape, (3662, 320))
        self.assertEqual(len(self.rows), 1577)
        self.assertTrue(np.isfinite(cache["embeddings"]).all())

    def test_reproduces_previous_real_embeddings(self):
        verification = self.metadata["previous_embedding_verification"]
        self.assertEqual(verification["rows"], 1065)
        self.assertLess(verification["maximum_absolute_component_error"], 1e-4)

    def test_thresholds_are_valid_only(self):
        valid = [r for r in self.rows if r["kind"] == "real" and r["split"] == "valid"]
        self.assertEqual(len(valid), 13)
        for field, key in [("rns", "rns_threshold"), ("nearest_train_cosine", "distance_cosine_threshold")]:
            self.assertAlmostEqual(empirical_threshold(float(r[field]) for r in valid), self.metadata["calibration"][key])

    def test_real_alerts_not_forced_to_zero(self):
        real = [r for r in self.rows if r["kind"] == "real"]
        for row in real:
            self.assertEqual(row["rns_alert"] == "True", float(row["rns"]) > self.metadata["calibration"]["rns_threshold"])
        self.assertTrue(any(r["rns_alert"] == "True" for r in real))

    def test_composition_stress_is_exactly_chance(self):
        with (self.directory / "stress_test_auc.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        matches = [r for r in rows if r["control"] in {"shuffle", "core_preserved_shuffle"} and r["metric"] == "aa_composition_l1"]
        self.assertEqual(len(matches), 4)
        self.assertTrue(all(float(r["auroc"]) == .5 for r in matches))

    def test_all_sensitivity_configurations_are_present(self):
        with (self.directory / "sensitivity_summary.csv").open() as handle:
            rows = list(csv.DictReader(handle))
        self.assertEqual(len({(r["k"], r["background_seed"], r["random_to_natural_ratio"]) for r in rows}), 18)

    def test_reusable_scorer_matches_audit(self):
        path = self.directory / "scorer_smoke_valid/per_sequence_rns.csv"
        if not path.exists():
            self.skipTest("Run score_rns on valid.fasta for the scoring API regression")
        with path.open() as handle:
            scored = list(csv.DictReader(handle))
        expected = {r["source_id"]: r for r in self.rows if r["kind"] == "real" and r["split"] == "valid"}
        self.assertEqual(len(scored), 13)
        for row in scored:
            original = expected[row["sequence_id"]]
            self.assertAlmostEqual(float(row["rns"]), float(original["rns"]), places=7)
            self.assertAlmostEqual(float(row["nearest_train_cosine"]), float(original["nearest_train_cosine"]), places=6)
            self.assertEqual(row["diagnostic_zone"], original["diagnostic_zone"])


if __name__ == "__main__":
    unittest.main()
