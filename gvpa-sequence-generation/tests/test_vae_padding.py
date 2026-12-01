"""Padding correctness and controlled latent generation; CPU, no model download."""
import sys
import os
import subprocess
import tempfile
from pathlib import Path
import unittest

import torch

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.models.vae import SequenceVAE, vae_losses


class PaddingTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(8)
        self.model = SequenceVAE(24,0,1,2,embedding_dim=8,hidden_dim=12,latent_dim=4,unk_id=3).eval()
        self.x = torch.tensor([[1,4,5,6,7]])

    def test_append_pad_invariance(self):
        a = self.model.encode(self.x)
        b = self.model.encode(torch.cat([self.x,torch.zeros(1,20,dtype=torch.long)],dim=1))
        for left,right in zip(a,b):
            torch.testing.assert_close(left,right,rtol=1e-5,atol=1e-6)

    def test_batch_composition_invariance_unsorted(self):
        mu,logvar = self.model.encode(self.x)
        other = torch.tensor([[1,4,5,6,7,8,9,10],[1,4,5,6,7,0,0,0],[1,4,0,0,0,0,0,0]])
        bm,bl = self.model.encode(other)
        torch.testing.assert_close(mu[0],bm[1],rtol=1e-5,atol=1e-6)
        torch.testing.assert_close(logvar[0],bl[1],rtol=1e-5,atol=1e-6)

    def test_explicit_lengths_match_inference(self):
        for a,b in zip(self.model.encode(self.x),self.model.encode(self.x,torch.tensor([5]))):
            torch.testing.assert_close(a,b)

    def test_invalid_padding(self):
        for x in [torch.zeros(1,3,dtype=torch.long),torch.tensor([[1,0,4]]),torch.empty((0,2),dtype=torch.long)]:
            with self.assertRaises(ValueError):
                self.model.encode(x)

    def test_invalid_lengths(self):
        with self.assertRaises(ValueError):
            self.model.encode(self.x,torch.tensor([4]))

    def test_legacy_control_retains_padding_sensitivity(self):
        self.model.encoder_mode = "legacy_padded"
        a = self.model.encode(self.x)[0]
        b = self.model.encode(torch.cat([self.x,torch.zeros(1,20,dtype=torch.long)],dim=1))[0]
        self.assertGreater(float((a-b).abs().max()),1e-4)

    def test_no_padding_same_as_legacy(self):
        expected = self.model.encode(self.x)
        self.model.encoder_mode = "legacy_padded"
        for a,b in zip(expected,self.model.encode(self.x)):
            torch.testing.assert_close(a,b,rtol=1e-5,atol=1e-6)

    def test_state_dict_compatibility(self):
        legacy = SequenceVAE(24,0,1,2,embedding_dim=8,hidden_dim=12,latent_dim=4,encoder_mode="legacy_padded")
        legacy.load_state_dict(self.model.state_dict(),strict=True)

    def test_padding_embedding_no_gradient(self):
        self.model.train()
        x = torch.tensor([[1,4,5,0],[1,4,5,6]])
        y = torch.tensor([[4,5,2,0],[4,5,6,2]])
        out = self.model(x)
        losses = vae_losses(out['logits'],y,out['mu'],out['logvar'],0,.01)
        losses['total'].backward()
        self.assertTrue(bool(torch.isfinite(self.model.encoder.weight_ih_l0.grad).all()))
        self.assertEqual(float(self.model.embedding.weight.grad[0].abs().sum()),0.)


class GenerationTests(unittest.TestCase):
    setUp = PaddingTests.setUp
    def test_fixed_latent_and_uniforms_reproducible(self):
        z = torch.ones(2,4)
        u = torch.rand(12,2,generator=torch.Generator().manual_seed(3))
        kwargs=dict(num_sequences=2,max_len=12,latent_vectors=z,sampling_uniforms=u)
        a = self.model.generate(**kwargs)
        torch.manual_seed(1234)
        self.assertEqual(a,self.model.generate(**kwargs))

    def test_identical_latent_common_randomness_identical_output(self):
        u = torch.rand(12,1).expand(12,3)
        result = self.model.generate(3,12,latent_vectors=torch.ones(3,4),sampling_uniforms=u)
        self.assertEqual(result[0],result[1])
        self.assertEqual(result[1],result[2])

    def test_empirical_lengths_exact_and_no_special_tokens(self):
        result = self.model.generate(3,12,target_lengths=torch.tensor([4,7,12]),latent_vectors=torch.zeros(3,4))
        self.assertEqual(list(map(len,result)),[4,7,12])
        self.assertTrue(all(token>=4 for sequence in result for token in sequence))

    def test_invalid_latent_and_uniforms(self):
        with self.assertRaises(ValueError):
            self.model.generate(2,12,latent_vectors=torch.ones(3,4))
        with self.assertRaises(ValueError):
            self.model.generate(2,12,sampling_uniforms=torch.ones(12,2))

    def test_invalid_target_lengths(self):
        with self.assertRaises(ValueError):
            self.model.generate(2,12,target_lengths=torch.tensor([3.,3.5]))

    @unittest.skipUnless(torch.cuda.is_available(),'CUDA unavailable')
    def test_cuda_common_uniforms_under_deterministic_mode(self):
        old=torch.are_deterministic_algorithms_enabled()
        os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG',':4096:8')
        try:
            torch.use_deterministic_algorithms(True)
            self.model.to('cuda')
            output=self.model.generate(3,12,latent_vectors=torch.ones(3,4,device='cuda'),
                target_lengths=torch.full((3,),12,device='cuda'),
                sampling_uniforms=torch.rand(12,1,device='cuda').expand(12,3))
            self.assertEqual(output[0],output[1])
            self.assertEqual(output[1],output[2])
        finally:
            torch.use_deterministic_algorithms(old)


class CLITests(unittest.TestCase):
    def test_training_generation_round_trip_and_no_overwrite(self):
        env=dict(os.environ,PYTHONDONTWRITEBYTECODE='1',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1')
        with tempfile.TemporaryDirectory(prefix='gvpa-vae-cli-test-') as folder:
            directory=Path(folder)
            train=[sys.executable,str(PROJECT/'experiments/train_vae.py'),'--output-dir',str(directory/'trained'),
                '--epochs','1','--embedding-dim','8','--hidden-dim','12','--latent-dim','4','--device','cpu']
            completed=subprocess.run(train,cwd=PROJECT,env=env,capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            checkpoint=torch.load(directory/'trained/checkpoint.pt',map_location='cpu')
            self.assertEqual(checkpoint['args']['encoder_mode'],'packed')
            generate=[sys.executable,str(PROJECT/'experiments/generate_vae.py'),'--checkpoint',str(directory/'trained/checkpoint.pt'),
                '--output',str(directory/'new.fasta'),'--num-seqs','3','--min-len','59','--max-len','91',
                '--length-mode','empirical','--device','cpu']
            completed=subprocess.run(generate,cwd=PROJECT,env=env,capture_output=True,text=True)
            self.assertEqual(completed.returncode,0,completed.stderr)
            from src.fasta import read_fasta
            records=read_fasta(directory/'new.fasta')
            self.assertEqual(len(records),3)
            self.assertTrue(all(59<=len(r.sequence)<=91 for r in records))
            for command in [train,generate]:
                completed=subprocess.run(command,cwd=PROJECT,env=env,capture_output=True,text=True)
                self.assertNotEqual(completed.returncode,0)


if __name__=='__main__':
    unittest.main()
