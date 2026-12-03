"""Paired VAE retraining: only the encoder padding treatment changes.

No historical outputs are overwritten. The historical-primary protocol is
made explicit: AdamW weight_decay=.01, 50 epochs, FINAL checkpoint, beta=.01.
Not a bitwise rerun of historical GPU kernels or historical generation tools.
"""
from __future__ import annotations

import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
import argparse
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
from torch.utils.data import DataLoader

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT))
from src.models.vae import SequenceVAE,vae_losses
from src.data.dataset import ProteinTokenizer,FastaSequenceDataset,collate_batch
from evaluation.audit_rns import GitSource,SOURCE_COMMIT,DATA


def state_hash(state):
    digest=hashlib.sha256()
    for key,value in sorted(state.items()):
        digest.update(key.encode()); digest.update(value.detach().cpu().numpy().tobytes())
    return digest.hexdigest()


def reset_seed(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def run_epoch(model,loader,pad,beta,device,optimizer=None):
    model.train(optimizer is not None)
    totals={key:[] for key in ['total','reconstruction','kl']}
    token_nll,token_count,kl_sum,samples=0.,0,0.,0
    order=[]
    for batch in loader:
        x=torch.tensor(batch['input_ids'],dtype=torch.long,device=device)
        y=torch.tensor(batch['labels'],dtype=torch.long,device=device)
        with torch.set_grad_enabled(optimizer is not None):
            out=model(x)
            loss=vae_losses(out['logits'],y,out['mu'],out['logvar'],pad,beta)
            if optimizer is not None:
                optimizer.zero_grad(set_to_none=True)
                loss['total'].backward()
                if any(p.grad is not None and not bool(torch.isfinite(p.grad).all()) for p in model.parameters()):
                    raise RuntimeError('Nonfinite gradient; no silent clipping or skipped update')
                optimizer.step()
        for key in totals:
            totals[key].append(float(loss[key].detach().cpu()))
        count=int(y.ne(pad).sum())
        token_nll+=float(loss['reconstruction'].detach().cpu())*count
        token_count+=count
        kl_sum+=float(loss['kl'].detach().cpu())*len(x)
        samples+=len(x)
        order.extend(batch['ids'])
    result={key:float(np.mean(values)) for key,values in totals.items()}
    result.update(reconstruction_token_mean=token_nll/token_count,kl_sample_mean=kl_sum/samples)
    return result,hashlib.sha256('\n'.join(order).encode()).hexdigest()


def train_all(output,config,device,resume):
    source=GitSource(SOURCE_COMMIT)
    inputs=output/'inputs'; inputs.mkdir(exist_ok=True)
    for name in ['train.fasta','valid.fasta','test.fasta']:
        (inputs/name).write_bytes(source.read(f'{DATA}/{name}'))
    (inputs/'tokenizer.json').write_bytes(source.read('gvpa-sequence-generation/configs/tokenizer.json'))
    tokenizer=ProteinTokenizer.from_json(inputs/'tokenizer.json')
    rows=[]
    for seed in config['training_seeds']:
        for mode in ['legacy_padded','packed']:
            directory=output/f'{mode}_seed{seed}'
            directory.mkdir(exist_ok=True)
            checkpoint_path=directory/'checkpoint.pt'
            if resume and checkpoint_path.exists():
                from src.checkpoints import load_checkpoint
                saved=load_checkpoint(checkpoint_path,map_location='cpu')
                if saved.get('experiment_config')!=config or saved['encoder_mode']!=mode or saved['training_seed']!=seed:
                    raise ValueError('Cannot reuse checkpoint from a different experiment configuration')
                rows.append(saved['run_metadata']); print(f'Reusing completed {mode} seed={seed}',flush=True)
                continue
            reset_seed(seed)
            train=FastaSequenceDataset(inputs/'train.fasta',tokenizer)
            valid=FastaSequenceDataset(inputs/'valid.fasta',tokenizer)
            # Preserve the historical shuffle/RNG scheme; both arms reset it.
            train_loader=DataLoader(train,batch_size=config['batch_size'],shuffle=True,collate_fn=lambda x:collate_batch(x,tokenizer.pad_id))
            valid_loader=DataLoader(valid,batch_size=config['batch_size'],shuffle=False,collate_fn=lambda x:collate_batch(x,tokenizer.pad_id))
            model=SequenceVAE(len(tokenizer.token_to_id),tokenizer.pad_id,tokenizer.bos_id,tokenizer.eos_id,
                embedding_dim=64,hidden_dim=128,latent_dim=32,unk_id=tokenizer.unk_id,encoder_mode=mode).to(device)
            initial_hash=state_hash(model.state_dict())
            optimizer=torch.optim.AdamW(model.parameters(),lr=config['lr'],weight_decay=config['weight_decay'])
            history=[]; start=time.monotonic()
            for epoch in range(1,config['epochs']+1):
                train_row,order=run_epoch(model,train_loader,tokenizer.pad_id,config['beta'],device,optimizer)
                valid_row,_=run_epoch(model,valid_loader,tokenizer.pad_id,config['beta'],device)
                row=dict(epoch=epoch,train_order_sha256=order,
                    **{'train_'+k:v for k,v in train_row.items()},**{'valid_'+k:v for k,v in valid_row.items()})
                history.append(row)
                if epoch==1 or epoch%10==0 or epoch==config['epochs']:
                    print(json.dumps(dict(mode=mode,seed=seed,**row)),flush=True)
            best=min(history,key=lambda row:row['valid_total'])['epoch']
            metadata=dict(encoder_mode=mode,training_seed=seed,epochs=config['epochs'],selected_epoch=config['epochs'],
                best_valid_epoch_diagnostic_only=best,initial_state_sha256=initial_hash,
                final_state_sha256=state_hash(model.state_dict()),elapsed_seconds=time.monotonic()-start,
                final_train=history[-1],n_parameters=sum(p.numel() for p in model.parameters()))
            torch.save(dict(model_state={k:v.detach().cpu() for k,v in model.state_dict().items()},
                args=dict(embedding_dim=64,hidden_dim=128,latent_dim=32,encoder_mode=mode,
                          weight_decay=config['weight_decay'],epochs=config['epochs'],seed=seed,checkpoint_selection='final'),
                encoder_mode=mode,training_seed=seed,experiment_config=config,history=history,
                vae_schema_version='padding_v2',run_metadata=metadata),checkpoint_path)
            (directory/'train_log.json').write_text(json.dumps(history,indent=2),encoding='utf-8')
            rows.append(metadata)
    for seed in config['training_seeds']:
        a,b=[next(r for r in rows if r['training_seed']==seed and r['encoder_mode']==mode) for mode in ['legacy_padded','packed']]
        if a['initial_state_sha256']!=b['initial_state_sha256']:
            raise RuntimeError('Paired arms did not start from identical weights')
        histories=[json.loads((output/f'{mode}_seed{seed}'/'train_log.json').read_text()) for mode in ['legacy_padded','packed']]
        if [r['train_order_sha256'] for r in histories[0]]!=[r['train_order_sha256'] for r in histories[1]]:
            raise RuntimeError('Paired arms saw different minibatch orders')
    (output/'training_summary.json').write_text(json.dumps(rows,indent=2),encoding='utf-8')
    return source.files


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'runs/vae_padding_v1')
    parser.add_argument('--epochs',type=int,default=50)
    parser.add_argument('--training-seeds',type=int,nargs='+',default=[42,7,123])
    parser.add_argument('--device',choices=['cuda','cpu'],default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--stage',choices=['train','evaluate','all'],default='all')
    parser.add_argument('--resume',action='store_true')
    parser.add_argument('--rerun-training',action='store_true',help='With --resume, explicitly regenerate this experiment\'s named paired checkpoints; never use for historical model directories')
    parser.add_argument('--model-dir',type=Path,help='Optional offline frozen ESM2 weights for RNS cross-check')
    args=parser.parse_args()
    if args.epochs<1 or len(set(args.training_seeds))!=len(args.training_seeds):
        parser.error('Positive epochs and unique training seeds required')
    output=args.output_dir.resolve()
    if output.exists() and any(output.iterdir()) and not args.resume:
        parser.error('Output is nonempty; choose a new directory or explicitly --resume')
    output.mkdir(parents=True,exist_ok=True)
    config=dict(epochs=args.epochs,training_seeds=args.training_seeds,batch_size=32,lr=.001,beta=.01,
        weight_decay=.01,checkpoint_selection='final',embedding_dim=64,hidden_dim=128,latent_dim=32,
        sampling_seeds=[42,7,123],n_generated_per_sampling_seed=100,latent_scale=.75,temperature=.6,
        primary_length_mode='empirical',free_length_sampling_seed=42,free_min_len=1,
        latent_diagnostic_count=32,decoder_replicates=4,active_unit_variance_threshold=.01,
        selection='fixed protocol, no test-based tuning; no KL annealing or extra regularizer',
        scope='controlled retraining, not bitwise reproduction of historical run')
    design=output/'design.json'
    if design.exists() and json.loads(design.read_text())!=config:
        raise ValueError('Existing design differs; use a new output directory')
    design.write_text(json.dumps(config,indent=2),encoding='utf-8')
    torch.set_num_threads(1)
    torch.backends.cudnn.benchmark=False
    torch.backends.cudnn.deterministic=True
    torch.use_deterministic_algorithms(True)
    if args.stage in ['train','all']:
        source_files=train_all(output,config,args.device,args.resume and not args.rerun_training)
        runtime=dict(torch=torch.__version__,numpy=np.__version__,device=args.device,
            gpu=torch.cuda.get_device_name(0) if args.device=='cuda' else None,
            source_commit=SOURCE_COMMIT,source_files_sha256=source_files,command=sys.argv,
            implementation_sha256={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
                [Path(__file__),PROJECT/'src/models/vae.py',PROJECT/'src/data/dataset.py']})
        (output/'training_metadata.json').write_text(json.dumps(runtime,indent=2),encoding='utf-8')
    if args.stage in ['evaluate','all']:
        from evaluation.evaluate_vae_padding import evaluate
        evaluate(output,args.device,args.model_dir)


if __name__=='__main__':
    main()
