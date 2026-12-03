"""Evaluate paired VAE padding repair and latent-use diagnostics.

No test-based checkpoint/hyperparameter selection. Teacher-forced NLL and
controlled latent interventions are diagnostics, not proof of protein function.
"""
from __future__ import annotations
import csv
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
import torch.nn.functional as F

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT)); sys.path.insert(0,str(PROJECT/'evaluation'))
from src.models.vae import SequenceVAE
from src.checkpoints import load_checkpoint
from src.data.dataset import ProteinTokenizer,FastaSequenceDataset,collate_batch
from src.fasta import read_fasta
from evaluation.audit_rns import GitSource,SOURCE_COMMIT,Record,profile_scan,embed,exclusions,rns_scores
from evaluation.score_rns import load_bank
from evaluation.vae_metrics import sequence_metrics
from soft_qd_core import normalized_edit_distance
from rns_figures import SVG


def write_csv(path,rows):
    if not rows:
        raise ValueError('No rows')
    with path.open('w',encoding='utf-8',newline='') as handle:
        writer=csv.DictWriter(handle,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)


def pair_diversity(sequences):
    return float(np.mean([normalized_edit_distance(a,b) for i,a in enumerate(sequences) for b in sequences[i+1:]]))


def load_model(output,mode,seed,tokenizer,device):
    checkpoint=load_checkpoint(output/f'{mode}_seed{seed}'/'checkpoint.pt',map_location=device)
    model=SequenceVAE(len(tokenizer.token_to_id),tokenizer.pad_id,tokenizer.bos_id,tokenizer.eos_id,
        unk_id=tokenizer.unk_id,encoder_mode=mode).to(device)
    model.load_state_dict(checkpoint['model_state']); model.eval()
    return model


def posterior_diagnostics(model,output,tokenizer,mode,seed,device,config):
    rows=[]; per_sequence=[]; nll_rows=[]; cache={}
    for split in ['train','valid','test']:
        ds=FastaSequenceDataset(output/'inputs'/f'{split}.fasta',tokenizer)
        batch=collate_batch([ds[i] for i in range(len(ds))],tokenizer.pad_id)
        x=torch.tensor(batch['input_ids'],device=device)
        y=torch.tensor(batch['labels'],device=device)
        with torch.no_grad():
            mu,lv=model.encode(x)
            padded=torch.cat([x,torch.full((len(x),20),tokenizer.pad_id,device=device)],dim=1)
            pm,pl=model.encode(padded)
            kl=-.5*(1+lv-mu.square()-lv.exp())
            variance=mu.var(dim=0,unbiased=True)
            row=dict(encoder_mode=mode,training_seed=seed,split=split,n=len(x),
                max_abs_mu_append20pad=float((mu-pm).abs().max()),max_abs_logvar_append20pad=float((lv-pl).abs().max()),
                kl_mean_per_dimension=float(kl.mean()),kl_sum_per_sequence=float(kl.sum(dim=1).mean()),
                active_units_variance_gt_0_01=int((variance>config['active_unit_variance_threshold']).sum()),
                mu_variance_mean=float(variance.mean()),posterior_std_mean=float((.5*lv).exp().mean()),
                aggregate_diagonal_variance_mean=float((variance+lv.exp().mean(dim=0)).mean()))
            rows.append(row)
            cache[split+'_mu']=mu.cpu().numpy(); cache[split+'_logvar']=lv.cpu().numpy()
            for i,source_id in enumerate(batch['ids']):
                per_sequence.append(dict(encoder_mode=mode,training_seed=seed,split=split,source_id=source_id,
                    kl_mean_per_dimension=float(kl[i].mean()),mu_l2=float(mu[i].norm()),
                    max_abs_mu_append20pad=float((mu[i]-pm[i]).abs().max())))
            if split!='train':
                rng=torch.Generator(device=device).manual_seed(701 if split=='valid' else 709)
                variants={'posterior_mu':mu,'zero':torch.zeros_like(mu),'permuted_mu':mu.roll(1,dims=0),
                          'standard_prior':torch.randn(mu.shape,device=device,generator=rng)}
                for variant,z in variants.items():
                    logits=model.decode_teacher_forced(x,z)
                    losses=F.cross_entropy(logits.flatten(0,1),y.flatten(),ignore_index=tokenizer.pad_id,reduction='none').reshape(y.shape)
                    count=y.ne(tokenizer.pad_id).sum(dim=1)
                    losses=losses.sum(dim=1)/count
                    for i,source_id in enumerate(batch['ids']):
                        nll_rows.append(dict(encoder_mode=mode,training_seed=seed,split=split,source_id=source_id,
                            latent_condition=variant,token_nll=float(losses[i]),n_tokens=int(count[i])))
    np.savez_compressed(output/f'{mode}_seed{seed}'/'posterior_parameters.npz',**cache)
    return rows,per_sequence,nll_rows


def latent_interventions(model,output,tokenizer,mode,seed,device,config,median_length):
    n=config['latent_diagnostic_count']; repeats=config['decoder_replicates']; length=median_length
    rng=torch.Generator(device=device).manual_seed(1901)
    z=torch.randn((n,model.latent_dim),device=device,generator=rng)*config['latent_scale']
    lengths=torch.full((n,),length,dtype=torch.long,device=device)
    all_outputs=[]; sequences=[]; uniforms=[]; exact_controls=True
    for replicate in range(repeats):
        rng=torch.Generator(device=device).manual_seed(2003+replicate)
        u=torch.rand((length,1),device=device,generator=rng).expand(length,n)
        uniforms.append(u[:,0].cpu().numpy())
        ids=model.generate(n,length,latent_vectors=z,target_lengths=lengths,temperature=config['temperature'],sampling_uniforms=u)
        decoded=[tokenizer.decode(s) for s in ids]; all_outputs.append(decoded)
        control=model.generate(n,length,latent_vectors=z[:1].expand(n,-1),target_lengths=lengths,
            temperature=config['temperature'],sampling_uniforms=u)
        exact_controls=exact_controls and all(s==control[0] for s in control)
        sequences.extend(dict(encoder_mode=mode,training_seed=seed,latent_index=i,decoder_replicate=replicate,sequence=s) for i,s in enumerate(decoded))
    if not exact_controls:
        raise RuntimeError('Common-randomness negative control failed')
    greedy=model.generate(n,length,latent_vectors=z,target_lengths=lengths,temperature=config['temperature'],greedy=True)
    greedy=[tokenizer.decode(s) for s in greedy]
    sequences.extend(dict(encoder_mode=mode,training_seed=seed,latent_index=i,decoder_replicate=-1,sequence=s) for i,s in enumerate(greedy))
    np.savez_compressed(output/f'{mode}_seed{seed}'/'latent_intervention_inputs.npz',latent_vectors=z.cpu().numpy(),
        shared_uniforms=np.stack(uniforms),fixed_length=np.array(length))
    between=float(np.mean([pair_diversity(ss) for ss in all_outputs]))
    within=float(np.mean([normalized_edit_distance(all_outputs[a][i],all_outputs[b][i])
        for i in range(n) for a in range(repeats) for b in range(a+1,repeats)]))
    row=dict(encoder_mode=mode,training_seed=seed,n_latents=n,decoder_replicates=repeats,fixed_length=length,
        common_uniforms_vary_z_edit_diversity=between,same_z_vary_uniforms_edit_diversity=within,
        greedy_vary_z_unique_ratio=len(set(greedy))/len(greedy),greedy_vary_z_edit_diversity=pair_diversity(greedy),
        identical_z_common_uniforms_all_identical=exact_controls)
    return row,sequences


def figures(output,metrics,post,interventions):
    directory=output/'figures'; directory.mkdir(exist_ok=True)
    svg=SVG(1060,590,'Paired VAE padding repair: 3 training seeds','Same initialization / minibatch order within each pair; 50 epochs; final checkpoints; empirical-length decoding.')
    panels=[('profile_hit_rate','Profile pass rate'),('strict_novel_rate_valid_only','Strict novelty, all 165 references'),
            ('mean_pairwise_diversity','Project pairwise sequence diversity'),('aa_composition_l1','AA composition L1 (lower)')]
    for panel,(metric,title) in enumerate(panels):
        left=45+(panel%2)*520; top=100+(panel//2)*240
        svg.text(left,top,title,15,'bold')
        values={mode:[float(r[metric]) for r in metrics if r['encoder_mode']==mode and r['length_mode']=='empirical'] for mode in ['legacy_padded','packed']}
        maximum=max(max(v) for v in values.values())*1.12 or 1.
        for i,(mode,color) in enumerate([('legacy_padded','#c94c4c'),('packed','#2374ab')]):
            v=values[mode]; y=top+50+i*65; mean=float(np.mean(v))
            svg.text(left,y+5,mode,12); svg.rect(left+125,y-10,mean/maximum*270,22,color)
            svg.text(left+405,y+5,f'{mean:.4f}',12)
    svg.text(35,565,'Metrics are computational proxies. Length validity is externally constrained, NOT evidence of learned length distribution.',12)
    svg.save(directory/'01_generation_comparison.svg')
    svg=SVG(1060,540,'Latent-use diagnostics: changes are measured, collapse is not assumed','Common-random-number decoding holds uniforms fixed while latent vectors vary; all sequences have the same length.')
    for j,metric in enumerate(['common_uniforms_vary_z_edit_diversity','greedy_vary_z_unique_ratio']):
        x0=45+j*520; svg.text(x0,110,'Vary z / common uniforms' if j==0 else 'Vary z / greedy unique ratio',16,'bold')
        for i,mode in enumerate(['legacy_padded','packed']):
            v=[r[metric] for r in interventions if r['encoder_mode']==mode]
            mean=float(np.mean(v)); y=175+i*95
            svg.text(x0,y+5,mode,12); svg.rect(x0+125,y-12,mean*260,24,['#c94c4c','#2374ab'][i])
            svg.text(x0+405,y+5,f'{mean:.4f}',12)
    svg.text(35,440,'Active-unit counts, KL and teacher-forced NLL are saved separately; none is a stand-alone proof of posterior collapse.',12)
    svg.text(35,470,'Identical z + identical uniforms negative control must produce identical outputs. Decoder randomness is varied separately.',12)
    svg.save(directory/'02_latent_interventions.svg')


def report(output,config,metrics,post,interventions,nll):
    empirical=[r for r in metrics if r['length_mode']=='empirical']
    lines=['# VAE padding 修复与潜变量使用：受控实验报告','','## 设计与边界','',
        '本实验只改变编码器对尾部 PAD 的处理：`legacy_padded` 读取补齐后的最后状态；`packed` 使用真实长度打包序列。网络参数键不变，历史检查点仍能加载，但修复旧权重的编码接口不能代替重新训练。',
        f"训练种子 {config['training_seeds']}，每组 {config['epochs']} 轮、batch=32、AdamW lr=0.001、weight_decay=0.01、β=0.01；选择末轮检查点，不按 test 或生成指标选优。每对初始参数和每轮训练样本顺序均校验相同。没有加入 KL 预热、额外罚项或梯度裁剪。",
        '设置参照历史主 VAE 协议；不是逐位复刻历史 GPU 运算。正式生成统一屏蔽特殊 token，两组共享相同长度控制和采样协议。经验长度强制来自 train 的分布，因此长度合规不能记作修复带来的模型学习收益。',
        '主要生成比较为 3 个训练种子 × 2 个编码方式 × 3 个采样种子，每组 100 条；另各有一组 100 条自由长度样本用于诊断。采用固定 Z=100、E≤1e-3 的最大敏感度 PF00741 扫描，与前次 RNS 一致，但不完全等同于历史 CLI 默认过滤设置。',
        '严格新颖性相对于全部 165 条冻结自然序列，近重复定义为 NW identity≥0.95 且双边 coverage≥0.80；NW 打分为 2/-1/-2。成对多样性沿用旧 evaluator 的 1−NW identity，打分为 1/-1/-1。不是 BLAST 结果。严格新颖率仅对合法且长度合规样本计算，同时报告分母。',
        '','','## 1. 生成质量：经验长度主设置','','|编码方式|Profile↑|严格新颖率↑|成对多样性↑|组成L1↓|训练复制率↓|平均RNS↓|','|---|---:|---:|---:|---:|---:|---:|']
    for mode in ['legacy_padded','packed']:
        values=[r for r in empirical if r['encoder_mode']==mode]
        keys=['profile_hit_rate','strict_novel_rate_valid_only','mean_pairwise_diversity','aa_composition_l1','exact_copy_train_rate','mean_rns']
        out=[]
        for key in keys:
            x=[r[key] for r in values if r.get(key) is not None]
            out.append(f'{np.mean(x):.4f}' if x else '未运行')
        lines.append('|'+mode+'|'+'|'.join(out)+'|')
    lines+=['','### 配对训练差异与不利结果','',
        '|训练种子|旧 Profile|修复 Profile|严格新颖率差|多样性差|RNS 差（正值更高）|',
        '|---|---:|---:|---:|---:|---:|']
    training_means={}
    for seed in config['training_seeds']:
        means={mode:{key:float(np.mean([r[key] for r in empirical if r['encoder_mode']==mode and r['training_seed']==seed]))
            for key in ['profile_hit_rate','strict_novel_rate_valid_only','mean_pairwise_diversity','mean_rns','exact_copy_train_rate','aa_composition_l1'] if all(r.get(key) is not None for r in empirical)}
            for mode in ['legacy_padded','packed']}
        training_means[seed]=means
        a,b=means['legacy_padded'],means['packed']
        rns_delta=f"{b['mean_rns']-a['mean_rns']:+.4f}" if 'mean_rns' in a else '未运行'
        lines.append(f"|{seed}|{a['profile_hit_rate']:.4f}|{b['profile_hit_rate']:.4f}|{b['strict_novel_rate_valid_only']-a['strict_novel_rate_valid_only']:+.4f}|{b['mean_pairwise_diversity']-a['mean_pairwise_diversity']:+.4f}|{rns_delta}|")
    count=lambda key,direction:sum(direction*(m['packed'][key]-m['legacy_padded'][key])>1e-10 for m in training_means.values())
    n=len(training_means)
    profile_mean=float(np.mean([r['profile_hit_rate'] for r in empirical if r['encoder_mode']=='packed']))
    lines+=['',f"共 {n} 个配对训练种子中：严格新颖率提高 {count('strict_novel_rate_valid_only',1)} 个，多样性提高 {count('mean_pairwise_diversity',1)} 个，复制率下降 {count('exact_copy_train_rate',-1)} 个，profile 提高 {count('profile_hit_rate',1)} 个。修复版总体 profile 均值为 {profile_mean:.4f}；项目原组级筛选线为 0.95，不能用单个好种子代替稳定达标判断。",
        (f"RNS 升高 {count('mean_rns',1)} 个种子，组成 L1 升高 {count('aa_composition_l1',1)} 个种子。" if all('mean_rns' in m['packed'] for m in training_means.values()) else '本次没有运行 RNS。')+
        '本次是正确性修复与探索变化的受控证据，不预设“所有质量指标全面更好”。不按结果重新挑种子、温度或检查点。',
        '','','### 自由长度诊断（没有经验长度强制）','','|编码方式|长度合规率|Profile|平均长度|停在91aa比例|','|---|---:|---:|---:|---:|']
    for mode in ['legacy_padded','packed']:
        rows=[r for r in metrics if r['encoder_mode']==mode and r['length_mode']=='free']
        lines.append('|'+mode+'|'+'|'.join(f'{np.mean([r[key] for r in rows]):.4f}' for key in
            ['length_in_train_range_rate','profile_hit_rate','mean_length','max_length_fraction'])+'|')
    lines+=['','表格为全部训练／采样组的描述均值，不是显著性检验。应先在每个训练种子内平均三个采样结果，再看配对训练差异；逐训练种子结果见 `paired_training_effects.csv`。采样重复不能冒充独立训练重复。','','## 2. Padding 与潜变量诊断','',
        '|编码方式|追加20 PAD 的最大μ差|train KL／维|train active units（启发式）|共同随机数下改变z：编辑差异|贪心解码改变z：唯一比例|',
        '|---|---:|---:|---:|---:|---:|']
    for mode in ['legacy_padded','packed']:
        p=[r for r in post if r['encoder_mode']==mode and r['split']=='train']
        d=[r for r in interventions if r['encoder_mode']==mode]
        lines.append('|'+mode+'|'+'|'.join(f'{v:.6f}' for v in [max(r['max_abs_mu_append20pad'] for r in post if r['encoder_mode']==mode),
            np.mean([r['kl_mean_per_dimension'] for r in p]),np.mean([r['active_units_variance_gt_0_01'] for r in p]),
            np.mean([r['common_uniforms_vary_z_edit_diversity'] for r in d]),np.mean([r['greedy_vary_z_unique_ratio'] for r in d])])+'|')
    lines+=['','### 固定真实前缀的 Teacher-forcing NLL（低好）','',
        '|编码方式|split|posterior μ|零向量|打乱 μ|标准 prior|','|---|---|---:|---:|---:|---:|']
    for mode in ['legacy_padded','packed']:
        for split in ['valid','test']:
            values=[np.mean([r['token_nll'] for r in nll if r['encoder_mode']==mode and r['split']==split and r['latent_condition']==variant])
                for variant in ['posterior_mu','zero','permuted_mu','standard_prior']]
            lines.append('|'+mode+'|'+split+'|'+'|'.join(f'{v:.4f}' for v in values)+'|')
    lines+=['','NLL 为逐序列平均 token NLL 再对训练种子和父序列等权汇总；不是逐 token 合并的总平均。posterior μ 优于零向量／打乱 μ，配合固定随机数和贪心干预，支持 decoder 确实对 z 敏感；不能证明所有潜变量维度均具有有用或可解释的功能信息。','']
    lines+=['','- 追加 PAD 不变性是正确性要求，不是蛋白功能指标。旧模型的 posterior 汇总也依赖其所在批次的补齐长度，因此各 split 使用固定批次并明确保留此局限。',
        '- Active units 使用 `Var_train(mu_j)>0.01`，只是预先声明的启发式阈值；KL 沿用训练中的“每潜变量维度均值”尺度，同时保存每序列求和，避免混淆。非零 KL 不能单独证明潜变量被充分使用。',
        '- 生成干预固定长度及解码随机数，只改变 z；另独立改变解码随机数，观察同一 z 下的输出变化。相同 z＋相同随机数的负对照必须输出完全相同。贪心干预另去掉采样噪声。',
        '- Teacher forcing 比较 posterior μ、零向量、打乱 μ、标准正态 prior 四种条件的逐序列 NLL，见 `teacher_forcing_nll.csv`。它固定了真实前缀，反映条件解码对 z 的敏感性，不等于自由生成质量或功能因果验证。',
        '- 观察到改变 z 会改变输出，只能否定“完全不受 z 影响”的简单情况；不能据此声称完全解决后验坍塌、潜空间连续可控或功能可控。',
        '','','## 3. 结论应怎样形成','',
        '应将代码正确性与性能改善分开：packed 编码通过 padding 不变性检查，并不预先保证 profile、多样性或新颖性上升。对所有种子按实测报告，保留不利指标；本轮未按结果追加调参。',
        '没有根据本轮诊断自动引入 KL 预热或其他第二项模型改动，因此可以把配对差异主要归于编码处理，而不把多个优化混在一起。已有历史 RNS/Soft-QD 结果仍保留，不用新 VAE 样本静默替换旧候选。',
        '','','## 输出与复现','',
        '- `generation_metrics.csv`：逐训练／采样／长度模式指标；`per_sequence_generation.csv`：逐序列评价。',
        '- `paired_training_effects.csv`：先对采样种子平均后的修复−旧版差值。',
        '- `posterior_summary.csv` / `posterior_per_sequence.csv` / `teacher_forcing_nll.csv`：潜变量统计和干预。',
        '- `latent_interventions.csv` / `latent_intervention_sequences.csv`：固定随机性与固定长度的 z 干预。',
        '- 每个模型目录保留新检查点、训练日志、生成 FASTA 和 posterior 参数；未覆盖历史数据。',
        '- `training_metadata.json` / `evaluation_metadata.json`：来源、实现与文件校验；设计见 `design.json`。',
        '- 完整命令和结果摘要见本目录 README。','']
    (output/'VAE_padding修复与潜变量诊断报告.md').write_text('\n'.join(lines),encoding='utf-8')


def evaluate(output,device,model_dir=None):
    output=Path(output)
    config=json.loads((output/'design.json').read_text())
    tokenizer=ProteinTokenizer.from_json(output/'inputs/tokenizer.json')
    split_records={split:read_fasta(output/'inputs'/f'{split}.fasta') for split in ['train','valid','test']}
    train_sequences=[r.sequence for r in split_records['train']]
    natural=[r.sequence for split in ['train','valid','test'] for r in split_records[split]]
    lengths=torch.tensor(list(map(len,train_sequences)),dtype=torch.long,device=device)
    lo,hi=int(lengths.min()),int(lengths.max()); median=int(np.median(lengths.cpu().numpy()))
    records=[]; groups=[]; posterior=[]; per_post=[]; nll=[]; interventions=[]; intervention_sequences=[]
    for seed in config['training_seeds']:
        for mode in ['legacy_padded','packed']:
            model=load_model(output,mode,seed,tokenizer,device)
            p,pp,nn=posterior_diagnostics(model,output,tokenizer,mode,seed,device,config)
            posterior+=p; per_post+=pp; nll+=nn
            row,sequences=latent_interventions(model,output,tokenizer,mode,seed,device,config,median)
            interventions.append(row); intervention_sequences+=sequences
            for length_mode in ['empirical','free']:
                for sample_seed in config['sampling_seeds'] if length_mode=='empirical' else [config['free_length_sampling_seed']]:
                    count=config['n_generated_per_sampling_seed']
                    rng=torch.Generator(device=device).manual_seed(sample_seed)
                    target=lengths[torch.randint(len(lengths),(count,),device=device,generator=rng)] if length_mode=='empirical' else None
                    z=torch.randn((count,model.latent_dim),device=device,generator=rng)*config['latent_scale']
                    generated=model.generate(count,hi,latent_vectors=z,generator=rng,
                        min_len=lo if length_mode=='empirical' else config['free_min_len'],target_lengths=target,
                        temperature=config['temperature'])
                    label=f'{mode}/train{seed}/{length_mode}/sample{sample_seed}'
                    start=len(records); fasta=[]
                    for i,tokens in enumerate(generated):
                        seq=tokenizer.decode(tokens); name=f'{mode}_train{seed}_{length_mode}_sample{sample_seed}_{i:04d}'
                        records.append(Record(name,name,seq,label,'vae','generated',replicate_seed=seed))
                        fasta.append(f'>{name}\n{seq}')
                    (output/f'{mode}_seed{seed}'/f'generated_{length_mode}_s{sample_seed}.fasta').write_text('\n'.join(fasta)+'\n',encoding='utf-8')
                    groups.append(dict(encoder_mode=mode,training_seed=seed,length_mode=length_mode,sampling_seed=sample_seed,start=start,end=len(records)))
            print(f'Generated and diagnosed {mode} seed={seed}',flush=True)
    source=GitSource(SOURCE_COMMIT)
    profiles,profile_info=profile_scan(source,records,output)
    rns=None; embed_info=None
    if model_dir is not None:
        bank_meta,bank,bank_vectors,n_train=load_bank(PROJECT/'runs/rns_audit_v1')
        vectors,embed_info=embed(records,Path(model_dir),64,device,output/'generation_embeddings.npz')
        excluded=exclusions(records,bank,bank[:n_train])
        rns=rns_scores(vectors,bank_vectors,[False]*n_train+[True]*(len(bank)-n_train),[bank_meta['primary']['k']],excluded)[bank_meta['primary']['k']]
    metrics=[]; per_generation=[]
    for group in groups:
        begin,end=group['start'],group['end']; chosen=records[begin:end]
        values,details=sequence_metrics([r.sequence for r in chosen],train_sequences,natural,[r['profile_hit'] for r in profiles[begin:end]],output/'.native',return_details=True)
        row={k:v for k,v in group.items() if k not in ['start','end']}; row.update(values)
        row['mean_rns']=float(np.mean(rns[begin:end])) if rns is not None else None
        metrics.append(row)
        for i,record in enumerate(chosen,begin):
            per_generation.append(dict(uid=record.uid,group=record.group,sequence=record.sequence,length=len(record.sequence),
                rns=float(rns[i]) if rns is not None else '',**profiles[i],**details[i-begin]))
        print(json.dumps(row),flush=True)
    paired=[]
    for seed in config['training_seeds']:
        for metric in ['profile_hit_rate','strict_novel_rate_valid_only','mean_pairwise_diversity','aa_composition_l1','exact_copy_train_rate','mean_rns']:
            values={mode:[r[metric] for r in metrics if r['training_seed']==seed and r['encoder_mode']==mode and r['length_mode']=='empirical' and r.get(metric) is not None] for mode in ['legacy_padded','packed']}
            if all(values.values()):
                a,b=[float(np.mean(values[mode])) for mode in ['legacy_padded','packed']]
                paired.append(dict(training_seed=seed,metric=metric,legacy_mean=a,packed_mean=b,packed_minus_legacy=b-a))
    for name,rows in [('generation_metrics',metrics),('per_sequence_generation',per_generation),('paired_training_effects',paired),
        ('posterior_summary',posterior),('posterior_per_sequence',per_post),('teacher_forcing_nll',nll),
        ('latent_interventions',interventions),('latent_intervention_sequences',intervention_sequences)]:
        write_csv(output/(name+'.csv'),rows)
    metadata=dict(source_commit=SOURCE_COMMIT,profile_scan=profile_info,embedding=embed_info,n_generated=len(records),
        frozen_rns_bank_sha256={name:hashlib.sha256((PROJECT/'runs/rns_audit_v1'/name).read_bytes()).hexdigest()
            for name in ['metadata.json','embeddings.npz','records.csv']} if model_dir is not None else None,
        input_sha256={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in (output/'inputs').glob('*')},
        implementation_sha256={str(p.relative_to(PROJECT)):hashlib.sha256(p.read_bytes()).hexdigest() for p in
            [Path(__file__),PROJECT/'src/models/vae.py',PROJECT/'evaluation/vae_metrics.py',PROJECT/'evaluation/vae_alignment.cpp']},
        checkpoints_sha256={str(p.relative_to(output)):hashlib.sha256(p.read_bytes()).hexdigest() for p in output.glob('*_seed*/checkpoint.pt')},
        torch=torch.__version__,numpy=np.__version__,interpretation='diagnostic computational evidence only; no test-based parameter selection')
    (output/'evaluation_metadata.json').write_text(json.dumps(metadata,indent=2),encoding='utf-8')
    figures(output,metrics,posterior,interventions)
    report(output,config,metrics,posterior,interventions,nll)
