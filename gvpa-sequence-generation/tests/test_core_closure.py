"""Required-experiment closure: algorithms, pinned models and actual artifacts."""
import inspect
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import torch

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from evaluation.final_closure_core import (SequenceEvaluator,calibration,mmd2,
    matched_mmd,natural_mmd_baseline,squared_distance,acceptance_summary,
    longest_hydrophobic_run,require_new_output,frozen_module,sha)
from evaluation.audit_rns import GitSource,SOURCE_COMMIT,digest
from evaluation.evaluate_core_closure import read_csv,boolean,collect,existing_cache
from evaluation.vae_metrics import python_nw
from src.fasta import read_fasta


class UnifiedMetricTests(unittest.TestCase):
    def setUp(self):
        self.folder=tempfile.TemporaryDirectory(prefix='gvpa-closure-metric-')
        self.addCleanup(self.folder.cleanup)
        self.ev=SequenceEvaluator(['ACDEFG','ACDEFA'],['ACDEFG','ACDEFA','CCDEFG'],self.folder.name)

    def test_exact_natural_and_train_are_separate(self):
        row=self.ev.detail('CCDEFG')
        self.assertTrue(row['exact_natural_copy'])
        self.assertFalse(row['exact_train_copy'])
        self.assertFalse(row['strict_novel'])

    def test_invalid_length_cannot_be_successful_novelty(self):
        row=self.ev.detail('ACD')
        self.assertFalse(row['valid_for_novelty'])
        self.assertIsNone(row['strict_novel'])

    def test_noncanonical_cannot_be_successful_novelty(self):
        self.assertFalse(self.ev.detail('ACDEXG')['valid_for_novelty'])

    def test_strict_novelty_checks_all_references_and_coverage(self):
        for s in ['ACDEFG','CCDEFG','YYYYYY','ACDEFA']:
            a=np.stack([python_nw(s,r) for r in self.ev.natural])
            expected=not np.any((a[:,0]>=.95)&(a[:,1]>=.8)&(a[:,2]>=.8))
            self.assertEqual(self.ev.detail(s)['strict_novel'],expected)

    def test_raw_faithful_unique_denominators(self):
        r=self.ev.summary(['YYYYYY','YYYYYY','ACDEFG','ACD'],[True,True,False,True])
        self.assertEqual(r['n_raw'],4)
        self.assertEqual(r['n_valid'],3)
        self.assertEqual(r['n_faithful'],2)
        self.assertEqual(r['n_unique_faithful'],1)
        self.assertAlmostEqual(r['faithful_novel_yield'],.5)
        self.assertAlmostEqual(r['unique_faithful_novel_yield'],.25)

    def test_pair_diversity_is_original_nw_definition(self):
        sequences=['ACDEFG','ACDEFA','YYYYYY']
        expected=np.mean([1-python_nw(a,b,(1,-1,-1))[0] for i,a in enumerate(sequences) for b in sequences[i+1:]])
        self.assertAlmostEqual(self.ev.diversity(sequences),expected)

    def test_diversity_faithful_excludes_profile_failures(self):
        row=self.ev.summary(['ACDEFG','ACDEFG','YYYYYY'],[True,True,False])
        self.assertEqual(row['nw_diversity_faithful'],0.)
        self.assertGreater(row['nw_diversity_all'],0.)
        self.assertIsNone(row['nw_diversity_unique_faithful'])

    def test_no_profile_pass_keeps_zero_yield_and_missing_diversity(self):
        row=self.ev.summary(['ACDEFG'],[False])
        self.assertEqual(row['faithful_novel_yield'],0.)
        self.assertIsNone(row['strict_novel_faithful_only'])
        self.assertIsNone(row['nw_diversity_faithful'])

    def test_empty_or_mismatched_summary_rejected(self):
        for seq,hits in [([],[]),(['ACDEFG'],[])]:
            with self.assertRaises(ValueError): self.ev.summary(seq,hits)

    def test_empty_sequence_is_invalid_not_a_novel_success(self):
        row=self.ev.summary(['','ACDEFG'],[False,True])
        self.assertEqual(row['legal_rate'],.5)
        self.assertEqual(row['n_valid'],1)
        self.assertEqual(row['faithful_novel_yield'],0.)


class CalibrationAndCostTests(unittest.TestCase):
    def setUp(self):
        rng=np.random.default_rng(1)
        self.train=rng.normal(size=(20,8)); self.valid=rng.normal(size=(4,8))

    def test_calibrator_has_no_test_argument(self):
        self.assertEqual(list(inspect.signature(calibration).parameters),['train','valid','valid_ids'])

    def test_threshold_and_bandwidth_reconstruct_exactly(self):
        cal=calibration(self.train,self.valid,['a','b','c','d'])
        expected=np.quantile(np.sqrt(squared_distance(self.valid,self.train).min(axis=1)),.95)
        self.assertAlmostEqual(cal['unit_l2_threshold_valid_q95'],expected)
        d=squared_distance(self.train,self.train)
        self.assertAlmostEqual(cal['bandwidth_squared_train_only'],np.median(d[np.triu_indices(20,1)]))

    def test_invalid_calibration_rejected(self):
        with self.assertRaises(ValueError): calibration(self.train,self.valid,['a'])

    def test_mmd_is_zero_on_identical_sets(self):
        self.assertAlmostEqual(mmd2(self.train,self.train,1.),0.)

    def test_mmd_repeated_subsampling_is_reproducible(self):
        self.assertEqual(matched_mmd(self.train,self.valid,1.,4,20),matched_mmd(self.train,self.valid,1.,4,20))

    def test_natural_baseline_uses_disjoint_observations(self):
        with self.assertRaises(ValueError): natural_mmd_baseline(self.train,1.,11)

    def test_mmd_bad_sample_size_rejected(self):
        with self.assertRaises(ValueError): matched_mmd(self.train,self.valid,1.,5)

    def test_hydrophobic_run_and_filter_denominator(self):
        self.assertEqual(longest_hydrophobic_run('ACAILMFWVYEA'),8)
        row=acceptance_summary(['A'*8,'ACDEFG','CCCCCC'],target=2)
        self.assertEqual(row['accepted_indexes'],[1,2])
        self.assertEqual(row['n_attempted'],3)
        self.assertEqual(row['n_accepted'],2)
        self.assertAlmostEqual(row['acceptance_rate'],2/3)
        self.assertTrue(row['target_met'])

    def test_empty_filter_does_not_claim_success(self):
        row=acceptance_summary([],target=1)
        self.assertFalse(row['target_met']); self.assertEqual(row['acceptance_rate'],0.)

    def test_nonempty_output_is_not_overwritten(self):
        with tempfile.TemporaryDirectory(prefix='gvpa-closure-output-') as directory:
            require_new_output(directory)
            with self.assertRaises(ValueError): require_new_output(directory)

    def test_invalid_csv_boolean_rejected(self):
        with self.assertRaises(ValueError): boolean('not_run')


class PinnedModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source=GitSource(SOURCE_COMMIT)

    def test_frozen_lstm_masks_unk_and_checkpoint_roundtrip(self):
        module=frozen_module(self.source,'src/models/lstm.py','_test_closure_lstm')
        model=module.LSTMGenerator(24,0,1,2,unk_id=3,embedding_dim=4,hidden_dim=6,num_layers=1)
        with torch.no_grad():
            model.output.weight.zero_(); model.output.bias.zero_(); model.output.bias[3]=1000.
        ids=model.generate(3,6,min_len=3,temperature=1.,device='cpu')
        self.assertTrue(all(not(set(s)&{0,1,2,3}) for s in ids))
        self.assertTrue(all(3<=len(s)<=6 for s in ids))
        with tempfile.TemporaryDirectory(prefix='gvpa-closure-model-') as folder:
            path=Path(folder)/'checkpoint.pt'; torch.save(model.state_dict(),path)
            copy=module.LSTMGenerator(24,0,1,2,unk_id=3,embedding_dim=4,hidden_dim=6,num_layers=1)
            copy.load_state_dict(torch.load(path,map_location='cpu'))
            torch.manual_seed(42); first=model.generate(3,6,min_len=3,device='cpu')
            torch.manual_seed(42); second=copy.generate(3,6,min_len=3,device='cpu')
            self.assertEqual(first,second)

    def test_frozen_gan_sampling_and_checkpoint_roundtrip(self):
        module=frozen_module(self.source,'src/models/gan.py','_test_closure_gan')
        model=module.SequenceGANGenerator(8,20,latent_dim=4,hidden_dim=6)
        copy=module.SequenceGANGenerator(8,20,latent_dim=4,hidden_dim=6)
        copy.load_state_dict(model.state_dict())
        lengths=torch.tensor([4,6,8])
        a=model.sample(lengths,generator=torch.Generator().manual_seed(42))
        b=copy.sample(lengths,generator=torch.Generator().manual_seed(42))
        self.assertEqual(a,b); self.assertEqual(list(map(len,a)),[4,6,8])
        self.assertTrue(all(0<=i<20 for seq in a for i in seq))


class SavedClosureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.output=PROJECT/'runs/core_closure_v1'
        if not (cls.output/'evaluation_complete.json').exists():
            raise unittest.SkipTest('Run core closure evaluation first')
        cls.rows=read_csv(cls.output/'per_sequence_metrics.csv')
        cls.groups=read_csv(cls.output/'unified_group_metrics.csv')

    def test_frozen_inputs(self):
        source=GitSource(SOURCE_COMMIT)
        for name in ['train','valid','test','all']:
            self.assertEqual((self.output/f'inputs/{name}.fasta').read_bytes(),
                source.read(f'gvpa-sequence-generation/data/processed/dataset_v1/{name}.fasta'))

    def test_training_pairs_and_equal_compute(self):
        summary=json.loads((self.output/'lstm_training_summary.json').read_text())
        self.assertEqual(len(summary),9)
        from experiments.run_vae_padding_ablation import state_hash
        for row in summary:
            path=self.output/f"lstm/{row['arm']}_seed{row['training_seed']}/checkpoint.pt"
            checkpoint=torch.load(path,map_location='cpu')
            self.assertEqual(checkpoint['run_metadata'],row)
            self.assertEqual(state_hash(checkpoint['model_state']),row['selected_state_sha256'])
        for seed in [42,7,123]:
            rows=[r for r in summary if r['training_seed']==seed]
            self.assertEqual(len({r['initial_state_sha256'] for r in rows}),1)
            self.assertEqual(len({tuple(r['finetune_order_hashes']) for r in rows}),1)
            warm=[r['warmup_steps'] for r in rows if r['arm']!='no_pretrain']
            self.assertEqual(warm,[560,560])
            self.assertEqual({r['finetune_steps'] for r in rows},{150})

    def test_checkpoint_selection_uses_validation_nll(self):
        summary=json.loads((self.output/'lstm_training_summary.json').read_text())
        logs=read_csv(self.output/'lstm_training_log.csv')
        for row in summary:
            candidates=[r for r in logs if r['arm']==row['arm'] and r['training_seed']==str(row['training_seed']) and r['stage']=='finetune']
            best=min(candidates,key=lambda r:float(r['valid_token_nll']))
            self.assertEqual(row['best_valid_epoch'],int(best['epoch']))
            self.assertAlmostEqual(row['best_valid_token_nll'],float(best['valid_token_nll']))

    def test_sweep_center_is_historical_repaired_output(self):
        sweep=read_csv(self.output/'vae_sweep_design.csv')
        self.assertEqual(len(sweep),27)
        for seed in [42,7,123]:
            new=read_fasta(self.output/f'vae_sweep/packed_train{seed}_scale0.75_temp0.6.fasta')
            old=read_fasta(PROJECT/f'runs/vae_padding_v1/packed_seed{seed}/generated_empirical_s42.fasta')
            self.assertEqual([r.sequence for r in new],[r.sequence for r in old])

    def test_gan_filter_trace_and_raw_budget(self):
        trace=read_csv(self.output/'gan_filter_attempts.csv')
        summary=read_csv(self.output/'gan_filter_summary.csv')
        for row in summary:
            records=[r for r in trace if r['sampling_seed']==row['sampling_seed']]
            self.assertEqual(len(records),int(row['n_attempted']))
            accepted=[r['sequence'] for r in records if r['accepted']=='True']
            self.assertEqual(len(accepted),100)
            saved=read_fasta(self.output/f"gan_filter/accepted100_s{row['sampling_seed']}.fasta")
            self.assertEqual([r.sequence for r in saved],accepted)
            raw=read_fasta(self.output/f"gan_filter/raw_first100_s{row['sampling_seed']}.fasta")
            self.assertEqual([r.sequence for r in raw],[r['sequence'] for r in records[:100]])

    def test_query_and_embedding_identity(self):
        manifest=collect(self.output)
        self.assertEqual(len(manifest),7265)
        self.assertEqual(len(self.groups),74)
        with np.load(self.output/'embeddings.npz',allow_pickle=False) as archive:
            self.assertEqual(list(archive['ids']),[r['uid'] for r in manifest])
            self.assertEqual(list(archive['sequence_sha256']),[digest(r['sequence'].encode()) for r in manifest])

    def test_valid_only_calibration_reconstructs(self):
        with np.load(self.output/'embeddings.npz',allow_pickle=False) as archive:
            z=archive['embeddings']
        train=[i for i,r in enumerate(self.rows) if r['kind']=='real' and r['split']=='train']
        valid=[i for i,r in enumerate(self.rows) if r['kind']=='real' and r['split']=='valid']
        expected=calibration(z[train],z[valid],[self.rows[i]['uid'] for i in valid])
        actual=json.loads((self.output/'rq3_calibration.json').read_text())
        self.assertEqual(expected,actual)

    def test_real_test_alerts_are_measured_not_forced(self):
        cal=json.loads((self.output/'rq3_calibration.json').read_text())
        actual=[r for r in self.rows if r['kind']=='real' and r['split']=='test']
        flags=[float(r['nearest_train_unit_l2'])>cal['unit_l2_threshold_valid_q95'] for r in actual]
        self.assertEqual(flags,[r['distance_alert_valid_only']=='True' for r in actual])
        summary=next(r for r in self.groups if r['group']=='real_test')
        self.assertAlmostEqual(float(summary['distance_alert_rate']),np.mean(flags))

    def test_equal_raw_model_budgets_and_fixed_other_models(self):
        pools=read_csv(self.output/'library_pool_audit.csv')
        self.assertEqual(len(pools),7)
        self.assertEqual(len({r['fixed_lstm_gan_sequences_sha256'] for r in pools}),1)
        for r in pools:
            self.assertEqual(json.loads(r['raw_model_counts_json']),{'lstm':300,'vae':300,'gan':300})
            self.assertEqual(int(r['n_raw']),900)

    def test_every_selection_has_unique_fifty_members(self):
        from collections import defaultdict
        grouped=defaultdict(list)
        for r in read_csv(self.output/'library_selections.csv'):
            grouped[(r['pool'],r['method'],r['selection_seed'])].append(r)
        self.assertEqual(len(grouped),462)
        for rows in grouped.values():
            self.assertEqual(len(rows),50)
            self.assertEqual(len({r['sequence'] for r in rows}),50)
            self.assertEqual([int(r['rank']) for r in rows],list(range(1,51)))

    def test_library_strict_novelty_reconstructs(self):
        from collections import defaultdict
        groups=defaultdict(list)
        for row in read_csv(self.output/'library_selections.csv'):
            groups[(row['pool'],row['method'],row['selection_seed'])].append(row)
        for row in read_csv(self.output/'library_selection_metrics.csv'):
            values=groups[(row['pool'],row['method'],row['selection_seed'])]
            expected=np.mean([r['strict_novel']=='True' for r in values])
            self.assertAlmostEqual(float(row['strict_novel_valid_only']),expected)
            self.assertAlmostEqual(float(row['faithful_novel_yield']),expected)

    def test_selected_fastas_match_manifest(self):
        rows=read_csv(self.output/'library_selections.csv')
        for path in sorted((self.output/'libraries').rglob('*.fasta')):
            selected=[r for r in rows if r['pool']==path.parent.name and r['method']==path.stem
                      and r['selection_seed'] in ['-1','1000']]
            records=read_fasta(path)
            self.assertEqual([r.sequence for r in records],[r['sequence'] for r in selected])
            self.assertEqual([r.record_id for r in records],[r['candidate_uid'] for r in selected])

    def test_all_reported_denominators_reconstruct(self):
        for group in self.groups:
            rows=[r for r in self.rows if r['group']==group['group']]
            valid=[r for r in rows if r['valid_for_novelty']=='True']
            passed=[r for r in valid if r['profile_hit']=='True']
            self.assertEqual(int(group['n_raw']),len(rows))
            self.assertEqual(int(group['n_valid']),len(valid))
            self.assertEqual(int(group['n_faithful']),len(passed))
            self.assertAlmostEqual(float(group['faithful_novel_yield']),sum(r['strict_novel']=='True' for r in passed)/len(rows))

    def test_tsne_contains_prespecified_inputs_only(self):
        rows=read_csv(self.output/'tsne_coordinates.csv')
        self.assertEqual(len(rows),565)
        self.assertEqual(sum(r['label'].startswith('Natural') for r in rows),165)
        self.assertEqual(sum(r['label']=='Repaired VAE train42' for r in rows),100)

    def test_provenance_checksums(self):
        metadata=json.loads((self.output/'evaluation_metadata.json').read_text())
        for key in ['reused_files_sha256','input_sha256','implementation_sha256']:
            for name,value in metadata[key].items():
                from src.provenance import verify_source_hash
                verify_source_hash(name, value)
        self.assertFalse(metadata['biological_validation'])

    def test_provisional_reference_sensitivity_is_evaluation_only(self):
        metadata=json.loads((self.output/'provisional_reference_design.json').read_text())
        self.assertEqual(len(metadata['excluded_ids']),3)
        self.assertEqual(metadata['retained_split_counts'],{'train':138,'valid':12,'test':12})
        self.assertNotIn('13 valid',metadata['calibration']['note'])
        rows=read_csv(self.output/'provisional_reference_sensitivity.csv')
        self.assertEqual(len(rows),71)
        self.assertTrue(all(float(r['strict_novel_delta'])>=-1e-12 for r in rows))

    def test_prior_moments_reconstruct_from_training_posteriors(self):
        rows=read_csv(self.output/'vae_prior_moment_diagnostics.csv')
        self.assertEqual(len(rows),3)
        for row in rows:
            path=PROJECT/f"runs/vae_padding_v1/packed_seed{row['training_seed']}/posterior_parameters.npz"
            with np.load(path,allow_pickle=False) as archive:
                mu=archive['train_mu'].astype(float); lv=archive['train_logvar'].astype(float)
            variance=np.mean(np.exp(lv)+mu**2,axis=0)-mu.mean(axis=0)**2
            self.assertAlmostEqual(float(row['aggregate_mean_l2']),np.linalg.norm(mu.mean(axis=0)))
            self.assertAlmostEqual(float(row['aggregate_variance_mean']),variance.mean())
            self.assertEqual(sha(path),row['posterior_archive_sha256'])

    def test_derived_report_provenance(self):
        metadata=json.loads((self.output/'report_metadata.json').read_text())
        self.assertEqual(sha(PROJECT/'evaluation/report_core_closure.py'),metadata['implementation_sha256'])
        for name,value in metadata['input_sha256'].items():
            self.assertEqual(sha(self.output/name),value)
        self.assertEqual(len(metadata['lstm_checkpoints_sha256']),9)
        for name,value in metadata['lstm_checkpoints_sha256'].items():
            self.assertEqual(sha(self.output/name),value)

    def test_saved_library_nw_diversity_reconstructs(self):
        candidates=read_fasta(self.output/'libraries/historical/soft_qd_reliable_pool.fasta')
        sequences=[r.sequence for r in candidates]
        train=[r['sequence'] for r in self.rows if r['kind']=='real' and r['split']=='train']
        natural=[r['sequence'] for r in self.rows if r['kind']=='real']
        with tempfile.TemporaryDirectory(prefix='gvpa-closure-library-test-') as directory:
            evaluator=SequenceEvaluator(train,natural,directory)
            actual=evaluator.diversity(sequences)
        metric=next(r for r in read_csv(self.output/'library_selection_metrics.csv')
                    if r['pool']=='historical' and r['method']=='soft_qd_reliable_pool')
        self.assertAlmostEqual(actual,float(metric['nw_diversity_all']))

    def test_auxiliary_copies_are_not_novel_against_all_known(self):
        design=json.loads((self.output/'auxiliary_known_reference_design.json').read_text())
        self.assertEqual(design['n_all_known'],467)
        self.assertEqual(design['n_auxiliary_only'],302)
        summaries=read_csv(self.output/'auxiliary_known_reference_summary.csv')
        self.assertEqual(len(summaries),71)
        for row in summaries:
            self.assertLessEqual(float(row['strict_novel_all_known']),float(row['strict_novel_all165'])+1e-12)
        for row in read_csv(self.output/'auxiliary_known_reference_per_sequence.csv'):
            if row['exact_auxiliary_copy']=='True':
                self.assertEqual(row['strict_novel_all_known'],'False')


if __name__=='__main__':
    unittest.main()
