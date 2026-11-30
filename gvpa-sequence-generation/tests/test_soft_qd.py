"""Unit tests + optional validation of the actual frozen experiment outputs."""
import csv
import hashlib
import itertools
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT / "evaluation"))
from soft_qd_core import (unit, squared_distances, training_bandwidth, kernel,
    quality_proxy, score, greedy_select, farthest_select, edit_distance, normalized_edit_distance, reliable_pool_rewards)


def reference_edit(a, b):
    row = list(range(len(b)+1))
    for i, ca in enumerate(a, 1):
        following = [i]
        for j, cb in enumerate(b, 1):
            following.append(min(row[j]+1, following[-1]+1, row[j-1]+(ca != cb)))
        row = following
    return row[-1]


class CoreTests(unittest.TestCase):
    def test_unit(self):
        np.testing.assert_allclose(unit([[3,4]]), [[.6,.8]])

    def test_invalid_embedding(self):
        for value in [[[0,0]], [[np.nan,1]], [1,2]]:
            with self.assertRaises(ValueError):
                unit(value)

    def test_distance_bounds_and_identity(self):
        x = np.array([[1,0],[0,1],[-1,0]])
        np.testing.assert_allclose(squared_distances(x,x), [[0,2,4],[2,0,2],[4,2,0]])

    def test_kernel_known(self):
        np.testing.assert_allclose(kernel([[1,0]],[[0,1]],1), [[np.exp(-1)]])

    def test_bandwidth_training_only(self):
        x = np.random.default_rng(1).normal(size=(8,4))
        distances = squared_distances(x,x)
        np.fill_diagonal(distances,np.inf)
        expected = np.sqrt(np.median(np.sort(distances,axis=1)[:,4]))
        self.assertAlmostEqual(training_bandwidth(x),expected)

    def test_invalid_bandwidth(self):
        for sigma in [0,-1,float('nan')]:
            with self.assertRaises(ValueError):
                kernel([[1,0]],[[1,0]],sigma)

    def test_quality_soft_not_hard(self):
        np.testing.assert_allclose(quality_proxy([100,100,50],[0,1,.5],100),[1,.25,.3125])

    def test_remove_rns(self):
        np.testing.assert_allclose(quality_proxy([50,100],[1,0],100,1),[.5,1])

    def test_invalid_quality(self):
        with self.assertRaises(ValueError):
            quality_proxy([100],[1.1],100)
        with self.assertRaises(ValueError):
            quality_proxy([100],[.1],100,-.2)

    def test_greedy_complementarity(self):
        rewards = np.array([[1.,0.],[.99,0.],[0.,.9]])
        chosen,gains = greedy_select(rewards,2)
        self.assertEqual(chosen,[0,2])
        self.assertAlmostEqual(sum(gains),score(rewards,chosen))
        self.assertGreater(score(rewards,chosen),score(rewards,[0,1]))

    def test_submodular_diminishing_returns(self):
        rng = np.random.default_rng(12)
        rewards = rng.random((8,9))
        for _ in range(100):
            order = rng.permutation(8)
            a,b,new = list(order[:2]),list(order[:4]),int(order[5])
            self.assertGreaterEqual(score(rewards,a+[new])-score(rewards,a)+1e-12,
                                    score(rewards,b+[new])-score(rewards,b))

    def test_greedy_toy_bound_exhaustive(self):
        rewards = np.random.default_rng(44).random((7,10))
        chosen,_ = greedy_select(rewards,3)
        optimum = max(score(rewards,s) for s in itertools.combinations(range(7),3))
        self.assertGreaterEqual(score(rewards,chosen),(1-np.exp(-1))*optimum)

    def test_gains_nonnegative_decreasing(self):
        _,gains = greedy_select(np.random.default_rng(4).random((20,9)),15)
        self.assertTrue(np.all(np.array(gains)>=0))
        self.assertTrue(np.all(np.diff(gains)<=1e-12))

    def test_cardinality_and_determinism(self):
        r = np.ones((5,3))
        self.assertEqual(greedy_select(r,5)[0],list(range(5)))
        self.assertEqual(greedy_select(r,3)[0],greedy_select(r,3)[0])

    def test_invalid_cardinality(self):
        for k in [0,4,1.5,True]:
            with self.assertRaises(ValueError):
                greedy_select(np.ones((3,2)),k)

    def test_invalid_rewards(self):
        for r in [[],[[-1]],[[float('nan')]],np.empty((2,0))]:
            with self.assertRaises(ValueError):
                greedy_select(r,1)

    def test_empty_score(self):
        self.assertEqual(score(np.ones((2,2)),[]),0.)

    def test_score_rejects_duplicates(self):
        with self.assertRaises(ValueError):
            score(np.ones((2,2)),[0,0])

    def test_farthest(self):
        z = np.array([[1.,0.],[.99,.01],[-1.,0.]])
        self.assertEqual(farthest_select(squared_distances(z,z),[1,.9,.5],2),[0,2])

    def test_edit_examples(self):
        for a,b in [('',''),('','AAA'),('kitten','sitting'),('AA','A'),('ACDE','ACDE'),('A'*91,'C'*70)]:
            self.assertEqual(edit_distance(a,b),reference_edit(a,b))

    def test_edit_random_against_dynamic_programming(self):
        rng = np.random.default_rng(12)
        for _ in range(120):
            a = ''.join(rng.choice(list('ACDE'),int(rng.integers(0,100))))
            b = ''.join(rng.choice(list('ACDE'),int(rng.integers(0,100))))
            self.assertEqual(edit_distance(a,b),reference_edit(a,b))
            self.assertEqual(edit_distance(b,a),reference_edit(a,b))

    def test_normalized_edit(self):
        self.assertEqual(normalized_edit_distance('',''),0.)
        self.assertEqual(normalized_edit_distance('ACDE','ACDF'),.25)

    def test_dual_reference_exact_objective(self):
        train = np.array([[1,.2],[.3,.8]])
        pool = np.array([[1,.1],[.1,1]])
        q = np.array([1.,.5])
        reward = reliable_pool_rewards(train,pool,q,.5)
        expected = .5*(q[0]*train[0]).mean() + .5*np.sum(q/q.sum()*q[0]*pool[0])
        self.assertAlmostEqual(score(reward,[0]),expected)

    def test_dual_reference_endpoints(self):
        train,pool,q = np.array([[1,.2],[.3,.8]]),np.eye(2),np.array([1.,.5])
        self.assertAlmostEqual(score(reliable_pool_rewards(train,pool,q,1),[0]),score(train*q[:,None],[0]))

    def test_dual_invalid_inputs(self):
        with self.assertRaises(ValueError):
            reliable_pool_rewards(np.ones((2,2)),np.ones((2,2)),[0,0],.5)
        with self.assertRaises(ValueError):
            reliable_pool_rewards(np.ones((2,2)),np.ones((2,2)),[1,1],1.5)


class ArtifactTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output = PROJECT / 'runs/soft_qd_v1'
        if not (cls.output/'metadata.json').exists():
            raise unittest.SkipTest('Run optimize_soft_qd.py to validate actual outputs')
        cls.meta = json.loads((cls.output/'metadata.json').read_text(encoding='utf-8'))
        def rows(name):
            with (cls.output/name).open(encoding='utf-8',newline='') as f:
                return list(csv.DictReader(f))
        cls.candidates = {r['uid']:r for r in rows('candidates.csv')}
        cls.selections = rows('selections.csv')
        cls.metrics = rows('selection_metrics.csv')
        cls.summary = rows('summary.csv')
        cls.sensitivity = rows('sensitivity_metrics.csv')

    def test_all_selections_same_budget_unique_admissible(self):
        groups = {}
        for r in self.selections:
            groups.setdefault((r['pool'],r['method'],r['selection_seed']),[]).append(r['uid'])
            self.assertIn(r['uid'],self.candidates)
        self.assertEqual(len(groups),4*66)
        for ids in groups.values():
            self.assertEqual(len(ids),50)
            self.assertEqual(len(set(ids)),50)

    def test_deduplicated_pool(self):
        sequences = [r['sequence'] for r in self.candidates.values()]
        self.assertEqual(len(sequences),len(set(sequences)))

    def test_seed_specific_pool_membership(self):
        for row in self.selections:
            if row['pool'].startswith('sample_seed_'):
                seed = row['pool'].rsplit('_',1)[1]
                self.assertIn(seed,self.candidates[row['uid']]['sample_seeds'].split(';'))

    def test_no_input_changes(self):
        audit = Path(self.meta['source_audit'])
        for name,digest in self.meta['audit_inputs_sha256'].items():
            self.assertEqual(hashlib.sha256((audit/name).read_bytes()).hexdigest(),digest)

    def test_implementation_matches_run(self):
        for name,digest in self.meta['implementation_sha256'].items():
            self.assertEqual(hashlib.sha256((PROJECT/name).read_bytes()).hexdigest(),digest)

    def test_baseline_count(self):
        self.assertEqual(len(self.summary),32)
        self.assertEqual(len(self.metrics),264)
        self.assertEqual(len(self.sensitivity),36)

    def test_fasta_matches_selection(self):
        for fasta in (self.output/'selected').glob('*/*.fasta'):
            lines = fasta.read_text().splitlines()
            self.assertEqual(len(lines),100)
            ids = [line[1:].split()[0] for line in lines[::2]]
            expected = [r['uid'] for r in self.selections if r['pool']==fasta.parent.name and r['method']==fasta.stem and r['selection_seed'] in ['-1','1000']]
            self.assertEqual(ids,expected)
            for uid,sequence in zip(ids,lines[1::2]):
                self.assertEqual(sequence,self.candidates[uid]['sequence'])

    def test_all_metrics_finite(self):
        for row in self.metrics:
            for key,value in row.items():
                if key not in ['pool','method']:
                    self.assertTrue(np.isfinite(float(value)),(key,value))


class ReusableSelectorTests(unittest.TestCase):
    def setUp(self):
        self.audit = PROJECT/'runs/rns_audit_v1'
        self.scores = self.audit/'scorer_smoke_valid'
        if not self.scores.exists():
            self.skipTest('Optional previous scoring smoke fixture unavailable')

    def test_reusable_selector_actual_scored_fixture(self):
        from select_soft_qd import select_scored
        # Interface smoke check ONLY: validation sequences are NOT research
        # candidates, and no performance claim is made from this fixture.
        with tempfile.TemporaryDirectory(prefix='gvpa-softqd-test-') as folder:
            output = Path(folder)/'selection'
            meta = select_scored(self.scores,self.audit,output,5)
            self.assertEqual(meta['k'],5)
            self.assertEqual(len((output/'selected.fasta').read_text().splitlines()),10)
            with self.assertRaises(ValueError):
                select_scored(self.scores,self.audit,output,5)

    def test_no_silent_budget_reduction(self):
        from select_soft_qd import select_scored
        with tempfile.TemporaryDirectory(prefix='gvpa-softqd-budget-') as folder:
            with self.assertRaisesRegex(ValueError,'budget not silently reduced'):
                select_scored(self.scores,self.audit,Path(folder)/'out',100)

    def test_no_input_overlap(self):
        from select_soft_qd import select_scored
        with self.assertRaisesRegex(ValueError,'non-overlapping'):
            select_scored(self.scores,self.audit,self.audit,5)


if __name__ == '__main__':
    unittest.main()
