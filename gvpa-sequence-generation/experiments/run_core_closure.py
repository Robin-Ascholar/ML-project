"""Isolated required-experiment closure; no checkout, merge or old-file edits.

Pinned LSTM pretraining ablation, repaired VAE sampling sweep, GAN filter cost,
then unified evaluation / train-valid-test RQ3 / equal-budget library selection.
"""
from __future__ import annotations

import os
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
import argparse
import copy
import io
from pathlib import Path
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))
from src.data.dataset import ProteinTokenizer, FastaSequenceDataset, collate_batch
from src.models.vae import SequenceVAE
from src.checkpoints import load_checkpoint
from src.fasta import FastaRecord, write_fasta
from evaluation.audit_rns import GitSource, SOURCE_COMMIT, DATA, digest, write_csv
from evaluation.final_closure_core import (frozen_module, sha, dump_json,
    require_new_output, acceptance_summary, longest_hydrophobic_run)
from experiments.run_vae_padding_ablation import reset_seed, state_hash

ARMS = ['no_pretrain', 'blue_compute_control', 'aux_pretrain']


def design():
    return dict(source_commit=SOURCE_COMMIT, training_seeds=[42,7,123],
        lstm_arms=ARMS, pretrain_epochs=40, finetune_epochs=30,
        pretrain_lr=.001, finetune_lr=.0003, batch_size=32,
        dropout=.3, weight_decay=.0001, checkpoint_selection='minimum valid token NLL after fine-tuning',
        pretrain_checkpoint='final; no early stopping', embedding_dim=64, hidden_dim=128, num_layers=2,
        lstm_temperature=1., lstm_min_len=59, lstm_max_len=91, n_generated=100,
        sampling_seed=42, vae_temperatures=[.4,.6,.8], vae_scales=[.5,.75,1.],
        vae_length_mode='empirical train distribution; externally constrained',
        gan_sampling_seeds=[42,7,123], gan_temperature=.1, gan_filter_max_run=7,
        gan_target=100, gan_max_attempts=10000,
        library_budget=50, selection_repeats=30, rns_floor=.25, dual_train_weight=.5,
        mmd_repeats=200, tsne_seed=42,
        selection_rule='All settings reported. No test-based checkpoint, temperature or library parameter selection.',
        historical_boundary='Previously inspected heldout data; not an external blind test.',
        isolation='Read pinned modules with git show; do not replace current branch model entrypoints.')


def save_generated(path, sequences, prefix, description=''):
    write_fasta([FastaRecord(f'{prefix}_{i:04d}', description, s) for i,s in enumerate(sequences)], path)


def epoch(model, dataset, tokenizer, device, optimizer, batch_size, order_generator):
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=optimizer is not None,
        generator=order_generator, collate_fn=lambda items: collate_batch(items, tokenizer.pad_id))
    model.train(optimizer is not None)
    total, tokens, order = 0., 0, []
    for batch in loader:
        x = torch.tensor(batch['input_ids'], device=device)
        y = torch.tensor(batch['labels'], device=device)
        with torch.set_grad_enabled(optimizer is not None):
            logits = model(x)
            nll = torch.nn.functional.cross_entropy(logits.flatten(0,1), y.flatten(),
                        ignore_index=tokenizer.pad_id, reduction='sum')
            n = int(y.ne(tokenizer.pad_id).sum())
            loss = nll/n
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                    raise RuntimeError('Nonfinite gradient')
                optimizer.step()
        total += float(nll.detach().cpu()); tokens += n; order.extend(batch['ids'])
    return total/tokens, digest('\n'.join(order).encode()), len(loader)


def train_lstm(output, source, config, tokenizer, device):
    frozen = frozen_module(source, 'src/models/lstm.py', '_closure_pinned_lstm')
    blue = FastaSequenceDataset(output/'inputs/train.fasta', tokenizer)
    valid = FastaSequenceDataset(output/'inputs/valid.fasta', tokenizer)
    aux = FastaSequenceDataset(output/'inputs/aux_plus_blue.fasta', tokenizer)
    logs, summaries = [], []
    for seed in config['training_seeds']:
        reset_seed(seed)
        initial = frozen.LSTMGenerator(len(tokenizer.token_to_id), tokenizer.pad_id,
            tokenizer.bos_id, tokenizer.eos_id, unk_id=tokenizer.unk_id,
            embedding_dim=64, hidden_dim=128, num_layers=2, dropout=config['dropout']).to(device)
        initial_state = copy.deepcopy(initial.state_dict())
        initial_hash = state_hash(initial_state)
        # Exactly 441 observations and 14 optimizer steps per warmup epoch,
        # in BOTH warmup arms. Repetition only draws from the 139 blue TRAINs.
        indexes = np.random.default_rng(seed+2100).permutation(len(blue))
        repeated_blue = [blue[int(indexes[i % len(blue)])] for i in range(len(aux))]
        for arm in ARMS:
            start = time.monotonic()
            reset_seed(seed)
            model = frozen.LSTMGenerator(len(tokenizer.token_to_id), tokenizer.pad_id,
                tokenizer.bos_id, tokenizer.eos_id, unk_id=tokenizer.unk_id,
                embedding_dim=64, hidden_dim=128, num_layers=2, dropout=config['dropout']).to(device)
            model.load_state_dict(initial_state)
            directory = output/'lstm'/f'{arm}_seed{seed}'; directory.mkdir(parents=True)
            warmup_steps = 0
            if arm != 'no_pretrain':
                warmup = aux if arm=='aux_pretrain' else repeated_blue
                reset_seed(seed+3100)
                generator = torch.Generator().manual_seed(seed+4100)
                optimizer = torch.optim.AdamW(model.parameters(), lr=config['pretrain_lr'],
                                              weight_decay=config['weight_decay'])
                for number in range(1, config['pretrain_epochs']+1):
                    loss, order, steps = epoch(model,warmup,tokenizer,device,optimizer,config['batch_size'],generator)
                    warmup_steps += steps
                    logs.append(dict(arm=arm,training_seed=seed,stage='pretrain',epoch=number,
                        train_token_nll=loss,valid_token_nll=None,order_sha256=order,n_steps=steps))
            before_fine = state_hash(model.state_dict())
            reset_seed(seed+5100)
            generator = torch.Generator().manual_seed(seed+6100)
            optimizer = torch.optim.AdamW(model.parameters(),lr=config['finetune_lr'],
                                         weight_decay=config['weight_decay'])
            best, best_epoch, best_state = float('inf'), None, None
            fine_orders, fine_steps = [], 0
            for number in range(1,config['finetune_epochs']+1):
                loss, order, steps = epoch(model,blue,tokenizer,device,optimizer,config['batch_size'],generator)
                valid_loss, _, _ = epoch(model,valid,tokenizer,device,None,config['batch_size'],None)
                fine_steps += steps; fine_orders.append(order)
                logs.append(dict(arm=arm,training_seed=seed,stage='finetune',epoch=number,
                    train_token_nll=loss,valid_token_nll=valid_loss,order_sha256=order,n_steps=steps))
                if valid_loss < best:
                    best, best_epoch = valid_loss, number
                    best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            model.load_state_dict(best_state)
            metadata = dict(arm=arm,training_seed=seed,initial_state_sha256=initial_hash,
                before_finetune_sha256=before_fine,selected_state_sha256=state_hash(best_state),
                best_valid_epoch=best_epoch,best_valid_token_nll=best,
                warmup_steps=warmup_steps,finetune_steps=fine_steps,
                finetune_order_hashes=fine_orders,elapsed_seconds=time.monotonic()-start,
                architecture=dict(embedding_dim=64,hidden_dim=128,num_layers=2,dropout=config['dropout']))
            torch.save(dict(model_state=best_state,run_metadata=metadata,experiment_config=config),directory/'checkpoint.pt')
            torch.manual_seed(config['sampling_seed'])
            if device=='cuda': torch.cuda.manual_seed_all(config['sampling_seed'])
            ids = model.generate(config['n_generated'],config['lstm_max_len'],min_len=config['lstm_min_len'],
                                 temperature=config['lstm_temperature'],device=device)
            if any(set(row)&{tokenizer.pad_id,tokenizer.bos_id,tokenizer.eos_id,tokenizer.unk_id} for row in ids):
                raise RuntimeError('Special token leaked from pinned LSTM')
            save_generated(directory/'generated.fasta',[tokenizer.decode(row) for row in ids],
                           f'lstm_{arm}_train{seed}_sample42','frozen_module=true')
            summaries.append(metadata)
            print(f'LSTM completed: {arm} train={seed}, valid NLL={best:.4f}, epoch={best_epoch}',flush=True)
        chosen = [r for r in summaries if r['training_seed']==seed]
        if len({tuple(r['finetune_order_hashes']) for r in chosen})!=1:
            raise RuntimeError('LSTM arms did not share fine-tuning order')
        if chosen[1]['warmup_steps']!=chosen[2]['warmup_steps']:
            raise RuntimeError('Compute control did not match warmup steps')
    write_csv(output/'lstm_training_log.csv',logs)
    dump_json(output/'lstm_training_summary.json',summaries)


def vae_sweep(output, config, tokenizer, device):
    from src.fasta import read_fasta
    lengths = torch.tensor([len(r.sequence) for r in read_fasta(output/'inputs/train.fasta')],device=device)
    rows = []
    for seed in config['training_seeds']:
        checkpoint_path = PROJECT/f'runs/vae_padding_v1/packed_seed{seed}/checkpoint.pt'
        saved = load_checkpoint(checkpoint_path,map_location=device)
        model = SequenceVAE(len(tokenizer.token_to_id),tokenizer.pad_id,tokenizer.bos_id,tokenizer.eos_id,
                            unk_id=tokenizer.unk_id,encoder_mode='packed').to(device)
        model.load_state_dict(saved['model_state']); model.eval()
        for scale in config['vae_scales']:
            for temperature in config['vae_temperatures']:
                generator = torch.Generator(device=device).manual_seed(42)
                target = lengths[torch.randint(len(lengths),(100,),device=device,generator=generator)]
                z = torch.randn((100,model.latent_dim),device=device,generator=generator)*scale
                tokens = model.generate(100,int(lengths.max()),latent_vectors=z,target_lengths=target,
                    min_len=int(lengths.min()),temperature=temperature,generator=generator)
                sequences = [tokenizer.decode(s) for s in tokens]
                key=f'packed_train{seed}_scale{scale:g}_temp{temperature:g}'
                path=output/'vae_sweep'/f'{key}.fasta'; path.parent.mkdir(exist_ok=True)
                save_generated(path,sequences,key,'sampling_seed=42 length_mode=empirical')
                center = scale==.75 and temperature==.6
                if center:
                    original=[r.sequence for r in read_fasta(PROJECT/f'runs/vae_padding_v1/packed_seed{seed}/generated_empirical_s42.fasta')]
                    if sequences!=original: raise RuntimeError('VAE sweep center differs from the frozen repaired experiment')
                rows.append(dict(group=key,training_seed=seed,scale=scale,temperature=temperature,
                                 center_matches_frozen=center,checkpoint_sha256=sha(checkpoint_path)))
        print(f'VAE sweep completed: train={seed}, nine declared configurations',flush=True)
    write_csv(output/'vae_sweep_design.csv',rows)


def gan_filter_diagnostic(output, source, config):
    # CPU sampling makes elapsed/acceptance traces reproducible on CPU-only hosts.
    module = frozen_module(source,'src/models/gan.py','_closure_pinned_gan')
    path='gvpa-sequence-generation/runs/opt_gan_composition_hydro_seed42/checkpoint.pt'
    checkpoint = load_checkpoint(io.BytesIO(source.read(path)),map_location='cpu')
    args=checkpoint['args']; alphabet=checkpoint['alphabet']
    model=module.SequenceGANGenerator(checkpoint['max_len'],len(alphabet),args['latent_dim'],args['hidden_dim'])
    model.load_state_dict(checkpoint['generator_state']); model.eval()
    lengths=torch.tensor(checkpoint['length_values'],dtype=torch.long)
    summaries,trace=[],[]
    for seed in config['gan_sampling_seeds']:
        rng=torch.Generator().manual_seed(seed); sequences=[]; accepted=[]; attempts=0
        start=time.monotonic()
        while len(accepted)<100 and attempts<config['gan_max_attempts']:
            n=min(100-len(accepted),config['gan_max_attempts']-attempts)
            chosen=lengths[torch.randint(len(lengths),(n,),generator=rng)]
            generated=model.sample(chosen,temperature=config['gan_temperature'],generator=rng)
            for tokens in generated:
                sequence=''.join(alphabet[i] for i in tokens)
                keep=longest_hydrophobic_run(sequence)<=config['gan_filter_max_run']
                trace.append(dict(sampling_seed=seed,attempt=attempts,sequence=sequence,
                                  longest_hydrophobic_run=longest_hydrophobic_run(sequence),accepted=keep))
                sequences.append(sequence); attempts+=1
                if keep: accepted.append(sequence)
        if len(accepted)!=100: raise RuntimeError('GAN filter did not reach declared target')
        directory=output/'gan_filter'; directory.mkdir(exist_ok=True)
        save_generated(directory/f'raw_first100_s{seed}.fasta',sequences[:100],f'gan_raw_sample{seed}')
        save_generated(directory/f'accepted100_s{seed}.fasta',accepted,f'gan_accepted_sample{seed}')
        save_generated(directory/f'all_attempts_s{seed}.fasta',sequences,f'gan_attempt_sample{seed}')
        summary=acceptance_summary(sequences,target=100)
        summary.pop('accepted_indexes')
        summaries.append(dict(sampling_seed=seed,**summary,elapsed_seconds=time.monotonic()-start,
            generation_device='cpu',training_seed=42,checkpoint_git_path=path))
    write_csv(output/'gan_filter_summary.csv',summaries)
    write_csv(output/'gan_filter_attempts.csv',trace)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'runs/core_closure_v1')
    parser.add_argument('--stage',choices=['train','evaluate','all'],default='all')
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--model-dir',type=Path,required=True,help='Existing offline pinned ESM2 weights')
    args=parser.parse_args()
    config=design(); source=GitSource(SOURCE_COMMIT)
    torch.set_num_threads(1); torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True; torch.use_deterministic_algorithms(True)
    if args.stage in ['train','all']:
        output=require_new_output(args.output_dir)
        dump_json(output/'design.json',config)
        inputs=output/'inputs'; inputs.mkdir()
        for name in ['train.fasta','valid.fasta','test.fasta','all.fasta']:
            (inputs/name).write_bytes(source.read(f'{DATA}/{name}'))
        (inputs/'aux_plus_blue.fasta').write_bytes(source.read('gvpa-sequence-generation/data/processed/aux_pan_gvpa_v1/pretrain_plus_blue_train.fasta'))
        (inputs/'tokenizer.json').write_bytes(source.read('gvpa-sequence-generation/configs/tokenizer.json'))
        tokenizer=ProteinTokenizer.from_json(inputs/'tokenizer.json')
        train_lstm(output,source,config,tokenizer,args.device)
        vae_sweep(output,config,tokenizer,args.device)
        gan_filter_diagnostic(output,source,config)
        dump_json(output/'training_metadata.json',dict(source_commit=source.commit,source_files_sha256=source.files,
            implementation_sha256={str(Path(__file__).relative_to(PROJECT)):sha(__file__)},
            torch=torch.__version__,numpy=np.__version__,device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,command=sys.argv))
    else:
        output=args.output_dir.resolve()
        import json
        if json.loads((output/'design.json').read_text())!=config:
            raise ValueError('Experiment design differs from the saved training design')
    if args.stage in ['evaluate','all']:
        from evaluation.evaluate_core_closure import evaluate
        evaluate(output,args.model_dir.resolve(),args.device)


if __name__=='__main__':
    main()
