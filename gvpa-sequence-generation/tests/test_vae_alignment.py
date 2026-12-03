import json
import csv
import hashlib
from pathlib import Path
import shutil
import sys
import tempfile
import unittest

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from evaluation.vae_metrics import python_nw,ExactAligner
from evaluation.audit_rns import GitSource,SOURCE_COMMIT


class AlignmentTests(unittest.TestCase):
    def test_known_identity_and_coverage(self):
        np.testing.assert_allclose(python_nw('ACDE','ACDE'),[1,1,1,1])
        np.testing.assert_allclose(python_nw('ACDE','ACDEF'),[1,1,.8,.8])

    def test_native_matches_scalar_both_project_scores(self):
        if not shutil.which('g++'):
            self.skipTest('Optional native accelerator compiler unavailable')
        rng=np.random.default_rng(7)
        refs=[''.join(rng.choice(list('ACDEFG'),int(rng.integers(2,50)))) for _ in range(15)]
        with tempfile.TemporaryDirectory(prefix='gvpa-vae-align-test-') as folder:
            for scoring in [(2,-1,-2),(1,-1,-1)]:
                aligner=ExactAligner(refs,folder,scoring=scoring)
                for query in refs[:5]+['ACDE','A'*70,'']:
                    np.testing.assert_allclose(aligner.metrics(query),np.stack([python_nw(query,s,scoring) for s in refs]))

    def test_strict_metrics_match_frozen_integrated_aligner(self):
        source=GitSource(SOURCE_COMMIT)
        code=source.read('gvpa-sequence-generation/evaluation/build_integrated_report.py')
        ns={'__file__':str(PROJECT/'evaluation/build_integrated_report.py'),'__name__':'frozen_alignment_test'}
        exec(compile(code,ns['__file__'],'exec'),ns)
        from types import SimpleNamespace
        refs=['ACDEFGHIK','ACDEFG','CCDEFGHIKL','ACDEFFGHIK']
        frozen=ns['ReferenceAligner']([SimpleNamespace(sequence=s) for s in refs])
        for query in refs+['AAAAACDE','AC']:
            expected=frozen.metrics_against_all(query)
            actual=np.stack([python_nw(query,s) for s in refs])
            np.testing.assert_allclose(actual[:,0],expected['identity'])
            np.testing.assert_allclose(actual[:,1],expected['query_coverage'])
            np.testing.assert_allclose(actual[:,2],expected['target_coverage'])


class SavedVAEExperimentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output=PROJECT/'runs/vae_padding_v1'
        if not (cls.output/'training_summary.json').exists():
            raise unittest.SkipTest('Run paired training first')

    def test_initial_weights_and_orders_match_each_training_seed(self):
        config=json.loads((self.output/'design.json').read_text())
        summary=json.loads((self.output/'training_summary.json').read_text())
        for seed in config['training_seeds']:
            rows=[r for r in summary if r['training_seed']==seed]
            self.assertEqual(len(rows),2)
            self.assertEqual(rows[0]['initial_state_sha256'],rows[1]['initial_state_sha256'])
            histories=[json.loads((self.output/f'{mode}_seed{seed}'/'train_log.json').read_text()) for mode in ['legacy_padded','packed']]
            self.assertEqual([r['train_order_sha256'] for r in histories[0]],[r['train_order_sha256'] for r in histories[1]])
            self.assertEqual(rows[0]['selected_epoch'],config['epochs'])
            self.assertEqual(rows[1]['selected_epoch'],config['epochs'])

    def test_training_inputs_remain_frozen(self):
        source=GitSource(SOURCE_COMMIT)
        for split in ['train','valid','test']:
            self.assertEqual((self.output/'inputs'/f'{split}.fasta').read_bytes(),source.read(f'gvpa-sequence-generation/data/processed/dataset_v1/{split}.fasta'))

    def test_saved_legacy_primary_matches_historical_outputs(self):
        from evaluation.audit_rns import read_fasta_text
        path=self.output/'legacy_padded_seed42/generated_empirical_s42.fasta'
        if not path.exists():
            self.skipTest('Run evaluation first')
        source=GitSource(SOURCE_COMMIT)
        historical=source.fasta('gvpa-sequence-generation/runs/formal_vae_50ep_seed42/generated_empirical_s0.75_t0.6_masked.fasta')
        actual=read_fasta_text(path.read_text())
        self.assertEqual([r[1] for r in historical],[r[1] for r in actual])

    def evaluation_rows(self,name):
        path=self.output/(name+'.csv')
        if not path.exists():
            self.skipTest('Run evaluation first')
        with path.open(encoding='utf-8',newline='') as handle:
            return list(csv.DictReader(handle))

    def test_actual_trained_padding_invariance(self):
        rows=self.evaluation_rows('posterior_summary')
        self.assertEqual(len(rows),18)
        for row in rows:
            if row['encoder_mode']=='packed':
                self.assertLess(float(row['max_abs_mu_append20pad']),1e-5)
                self.assertLess(float(row['max_abs_logvar_append20pad']),1e-5)
        self.assertGreater(max(float(r['max_abs_mu_append20pad']) for r in rows if r['encoder_mode']=='legacy_padded'),.01)

    def test_generation_counts_and_strict_novelty_trace(self):
        metrics=self.evaluation_rows('generation_metrics')
        per_sequence=self.evaluation_rows('per_sequence_generation')
        self.assertEqual(len(metrics),24)
        self.assertEqual(len(per_sequence),2400)
        for metric in metrics:
            group=f"{metric['encoder_mode']}/train{metric['training_seed']}/{metric['length_mode']}/sample{metric['sampling_seed']}"
            rows=[r for r in per_sequence if r['group']==group]
            self.assertEqual(len(rows),100)
            valid=[r for r in rows if r['valid_for_strict_novelty']=='True']
            self.assertEqual(len(valid),int(metric['n_valid_for_novelty']))
            if valid:
                self.assertAlmostEqual(sum(r['strict_novel_at_0_95']=='True' for r in valid)/len(valid),float(metric['strict_novel_rate_valid_only']))

    def test_latent_negative_controls_and_saved_greedy_outputs(self):
        summaries=self.evaluation_rows('latent_interventions')
        outputs=self.evaluation_rows('latent_intervention_sequences')
        self.assertEqual(len(summaries),6)
        self.assertEqual(len(outputs),960)
        for row in summaries:
            self.assertEqual(row['identical_z_common_uniforms_all_identical'],'True')
            greedy=[r['sequence'] for r in outputs if r['encoder_mode']==row['encoder_mode'] and r['training_seed']==row['training_seed'] and r['decoder_replicate']=='-1']
            self.assertEqual(len(greedy),32)
            self.assertAlmostEqual(len(set(greedy))/32,float(row['greedy_vary_z_unique_ratio']))

    def test_recorded_implementations_and_checkpoints(self):
        path=self.output/'evaluation_metadata.json'
        if not path.exists():
            self.skipTest('Run evaluation first')
        training=json.loads((self.output/'training_metadata.json').read_text())
        evaluation=json.loads(path.read_text())
        for metadata in [training,evaluation]:
            for name,digest in metadata['implementation_sha256'].items():
                from src.provenance import verify_source_hash
                verify_source_hash(name, digest)
        for name,digest in evaluation['checkpoints_sha256'].items():
            self.assertEqual(hashlib.sha256((self.output/name).read_bytes()).hexdigest(),digest)


if __name__=='__main__':
    unittest.main()
