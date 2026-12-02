"""Rebuild derived tables, scientific SVGs and a Chinese evidence report.

Reads completed core_closure outputs; never retrains/selects hyperparameters.
The provisional-record check changes evaluation references ONLY, not training.
"""
from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import sys

import numpy as np

PROJECT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT)); sys.path.insert(0,str(PROJECT/'evaluation'))
from evaluation.audit_rns import GitSource,SOURCE_COMMIT,write_csv,digest
from evaluation.evaluate_core_closure import read_csv
from evaluation.final_closure_core import sha,dump_json,calibration,squared_distance
from evaluation.vae_metrics import ExactAligner
from evaluation.rns_figures import SVG
from src.fasta import read_fasta

MEASURES=['profile_rate','strict_novel_valid_only','faithful_novel_yield',
          'nw_diversity_all','nw_diversity_faithful','exact_train_copy_rate',
          'aa_composition_l1','mean_rns','distance_alert_rate']


def aggregate(groups,key,measures=MEASURES):
    result=[]; grouped=defaultdict(list)
    for row in groups: grouped[key(row)].append(row)
    for label,rows in grouped.items():
        summary=dict(setting=label,n_groups=len(rows))
        for measure in measures:
            values=[float(r[measure]) for r in rows if r.get(measure) not in [None,'']]
            for suffix,func in [('mean',np.mean),('min',np.min),('max',np.max)]:
                summary[measure+'_'+suffix]=float(func(values)) if values else None
        result.append(summary)
    return result


def reference_sensitivity(output,rows):
    source=GitSource(SOURCE_COMMIT)
    import csv,io
    metadata=list(csv.DictReader(io.StringIO(source.read('gvpa-sequence-generation/data/processed/dataset_v1/metadata.csv').decode())))
    provisional={r['sequence_id'] for r in metadata if r['provisional_source_flag']}
    if len(provisional)!=3: raise ValueError('Expected the frozen three provisional records')
    real=[r for r in rows if r['kind']=='real']
    retained=[r for r in real if r['source_id'] not in provisional]
    references=[r['sequence'] for r in retained]
    aligner=ExactAligner(references,output/'.native')
    novelty={}
    for row in rows:
        if row['valid_for_novelty']!='True' or row['sequence'] in novelty: continue
        values=aligner.metrics(row['sequence'])
        novelty[row['sequence']]=not np.any((values[:,0]>=.95)&(values[:,1]>=.8)&(values[:,2]>=.8))
    with np.load(output/'embeddings.npz',allow_pickle=False) as archive: z=archive['embeddings']
    splits={split:[i for i,r in enumerate(rows) if r['kind']=='real' and r['split']==split and r['source_id'] not in provisional]
            for split in ['train','valid','test']}
    cal=calibration(z[splits['train']],z[splits['valid']],[rows[i]['uid'] for i in splits['valid']])
    cal['note']=f"Reference-only sensitivity: empirical threshold from {len(splits['valid'])} valid parents; no coverage guarantee."
    distances=np.sqrt(squared_distance(z,z[splits['train']]).min(axis=1))
    groups=defaultdict(list)
    for i,r in enumerate(rows):
        if r['kind']!='real': groups[r['group']].append(i)
    result=[]
    for group,indexes in groups.items():
        valid=[i for i in indexes if rows[i]['valid_for_novelty']=='True']
        old=float(np.mean([rows[i]['strict_novel']=='True' for i in valid])) if valid else None
        new=float(np.mean([novelty[rows[i]['sequence']] for i in valid])) if valid else None
        old_alert=float(np.mean([rows[i]['distance_alert_valid_only']=='True' for i in indexes]))
        new_alert=float(np.mean(distances[indexes]>cal['unit_l2_threshold_valid_q95']))
        result.append(dict(group=group,n_valid=len(valid),strict_novel_all165=old,strict_novel_retained162=new,
            strict_novel_delta=new-old if valid else None,distance_alert_all165=old_alert,
            distance_alert_retained162=new_alert,distance_alert_delta=new_alert-old_alert,
            scope='reference-only sensitivity, NOT removal-and-retraining; frozen profile and RNS unchanged'))
    write_csv(output/'provisional_reference_sensitivity.csv',result)
    dump_json(output/'provisional_reference_design.json',dict(excluded_ids=sorted(provisional),
        retained_split_counts={k:len(v) for k,v in splits.items()},calibration=cal,
        source_files_sha256=source.files,
        scope='Only evaluation reference sensitivity; training weights, original dataset and frozen RNS bank unchanged.'))
    return result


def prior_diagnostics(output):
    result=[]
    for seed in [42,7,123]:
        path=PROJECT/f'runs/vae_padding_v1/packed_seed{seed}/posterior_parameters.npz'
        with np.load(path,allow_pickle=False) as archive:
            mu=archive['train_mu'].astype(float); lv=archive['train_logvar'].astype(float)
        mean=mu.mean(axis=0)
        variance=np.mean(np.exp(lv)+mu**2,axis=0)-mean**2
        moment_kl=.5*(mean**2+variance-1-np.log(variance))
        centered=mu-mean
        covariance=centered.T@centered/len(mu)+np.diag(np.exp(lv).mean(axis=0))
        corr=covariance/np.sqrt(np.outer(variance,variance))
        offdiag=~np.eye(len(mean),dtype=bool)
        result.append(dict(training_seed=seed,n_train=len(mu),latent_dim=len(mean),
            aggregate_mean_l2=float(np.linalg.norm(mean)),aggregate_variance_mean=float(variance.mean()),
            aggregate_variance_min=float(variance.min()),aggregate_variance_max=float(variance.max()),
            mean_abs_offdiagonal_correlation=float(np.abs(corr[offdiag]).mean()),
            moment_matched_diagonal_gaussian_kl_to_standard_normal_per_dim=float(moment_kl.mean()),
            generation_scale_primary=.75,generation_prior_variance_primary=.75**2,
            posterior_archive_sha256=sha(path),
            interpretation='TRAIN-only aggregate moment diagnostic; mixture is not Gaussian; no causal explanation of generation quality.'))
    write_csv(output/'vae_prior_moment_diagnostics.csv',result)
    return result


def auxiliary_known_reference_audit(output,rows):
    """Check whether 'novel blue GvpA' is merely copying the auxiliary data.

    Keeps the primary all165 metric intact, adds an explicitly larger known
    reference set. No auxiliary sequences are added to training or selection.
    """
    natural={r['sequence'] for r in rows if r['kind']=='real'}
    auxiliary={r.sequence for r in read_fasta(output/'inputs/aux_plus_blue.fasta')}-natural
    aligner=ExactAligner(sorted(auxiliary),output/'.native')
    cache={}; details=[]
    for row in rows:
        if row['kind']=='real': continue
        sequence=row['sequence']
        if row['valid_for_novelty']=='True' and sequence not in cache:
            a=aligner.metrics(sequence)
            near=np.any((a[:,0]>=.95)&(a[:,1]>=.8)&(a[:,2]>=.8))
            cache[sequence]=dict(exact_auxiliary_copy=sequence in auxiliary,
                nearest_auxiliary_identity=float(a[:,0].max()),near_duplicate_auxiliary=bool(near))
        info=cache.get(sequence,dict(exact_auxiliary_copy=sequence in auxiliary,
                     nearest_auxiliary_identity=None,near_duplicate_auxiliary=None))
        novel=None if row['valid_for_novelty']!='True' else row['strict_novel']=='True' and not info['near_duplicate_auxiliary']
        details.append(dict(uid=row['uid'],group=row['group'],sequence=sequence,**info,
            valid_for_novelty=row['valid_for_novelty']=='True',strict_novel_all165=row['strict_novel']=='True',
            strict_novel_all_known=novel,profile_hit=row['profile_hit']=='True'))
    grouped=defaultdict(list)
    for row in details: grouped[row['group']].append(row)
    summaries=[]
    for group,values in grouped.items():
        valid=[r for r in values if r['valid_for_novelty']]
        summaries.append(dict(group=group,n_raw=len(values),n_known_natural=len(natural|auxiliary),
            n_auxiliary_only=len(auxiliary),exact_auxiliary_copy_rate=float(np.mean([r['exact_auxiliary_copy'] for r in values])),
            strict_novel_all165=float(np.mean([r['strict_novel_all165'] for r in valid])) if valid else None,
            strict_novel_all_known=float(np.mean([r['strict_novel_all_known'] for r in valid])) if valid else None,
            faithful_novel_yield_all_known=sum(bool(r['strict_novel_all_known']) and r['profile_hit'] for r in valid)/len(values)))
    write_csv(output/'auxiliary_known_reference_per_sequence.csv',details)
    write_csv(output/'auxiliary_known_reference_summary.csv',summaries)
    dump_json(output/'auxiliary_known_reference_design.json',dict(n_blue=len(natural),
        n_auxiliary_only=len(auxiliary),n_all_known=len(natural|auxiliary),
        auxiliary_input_sha256=sha(output/'inputs/aux_plus_blue.fasta'),
        scope='Known-reference sensitivity only; all165 primary metric unchanged; no hyperparameter/selection fitting.'))
    return summaries


def figures(output,lstm,sweep,libraries):
    svg=SVG(1120,700,'Controlled LSTM pretraining ablation: 3 training seeds',
        'Warmup arms match optimizer steps. Fine-tuning order and settings are shared; error bars are training-seed ranges.')
    labels={'no_pretrain':'No warmup / 30 fine-tune epochs',
            'blue_compute_control':'Blue-only compute-matched warmup','aux_pretrain':'Auxiliary + blue warmup'}
    for p,(metric,title) in enumerate([('profile_rate','Profile pass rate'),('faithful_novel_yield','Faithful + novel / RAW outputs'),
                                      ('nw_diversity_faithful','NW diversity, profile-passing only'),('exact_train_copy_rate','Exact TRAIN copies (lower)')]):
        left=35+(p%2)*550; top=105+(p//2)*265
        svg.text(left,top,title,15,'bold')
        vals=[r[metric+'_max'] for r in lstm if r[metric+'_max'] is not None]
        maximum=max(vals)*1.1 or 1.
        for j,row in enumerate(lstm):
            y=top+40+j*55; value=row[metric+'_mean']
            svg.text(left,y,labels[row['setting']],10)
            if value is None:
                svg.text(left+300,y,'undefined: no passing samples',10); continue
            svg.rect(left+280,y-13,value/maximum*170,17,['#8a959e','#e58c21','#2374ab'][j])
            svg.line(left+280+row[metric+'_min']/maximum*170,y-4,
                     left+280+row[metric+'_max']/maximum*170,y-4,'#23313e')
            svg.text(left+460,y,f'{value:.4f}',11)
    svg.text(35,675,'No-warmup arm uses fewer updates; only auxiliary versus blue-warmup isolates the data-content benefit.',11)
    svg.save(output/'figures/02_lstm_ablation.svg')
    svg=SVG(1120,660,'Repaired VAE: declared sampling trade-off, NOT best-setting selection',
        'Nine temperature/scale combinations; 3 trained repaired checkpoints; one sampling seed per checkpoint. All results retained.')
    for j,row in enumerate(sweep):
        x=95+float(row['strict_novel_valid_only_mean'])*800
        y=520-(float(row['profile_rate_mean'])-.75)/.25*350
        radius=4+float(row['nw_diversity_all_mean'])*24
        temperature=float(row['setting'].split('_temp')[1])
        color={.4:'#2374ab',.6:'#e58c21',.8:'#c94c4c'}[temperature]
        svg.circle(x,y,radius,color,.7)
        svg.text(x+radius+3,y,row['setting'],10)
    svg.line(95,520,900,520); svg.line(95,100,95,520)
    for tick in [.3,.4,.5,.6,.7,.8]: svg.text(95+tick*800,545,f'{tick:.1f}',11)
    for tick in [.8,.85,.9,.95,1.]: svg.text(45,524-(tick-.75)/.25*350,f'{tick:.2f}',11)
    svg.text(300,585,'Strict novelty (all 165 natural references)',13)
    svg.text(95,85,'PF00741 pass rate; bubble size = NW diversity',13)
    svg.text(35,630,'Higher novelty often costs profile fidelity and RNS reliability. No setting was promoted using held-out results.',11)
    svg.save(output/'figures/03_vae_tradeoff.svg')
    svg=SVG(1120,710,'Equal raw budgets: repaired VAE enters candidate-set selection',
        'Each pool: LSTM 300 + VAE 300 + GAN 300; choose 50. LSTM/GAN outputs fixed. Strict NW novelty, not edit novelty.')
    for j,seed in enumerate([42,7,123]):
        top=110+j*180
        svg.text(35,top,f'VAE training seed {seed}',14,'bold')
        for t,mode in enumerate(['legacy_padded','packed']):
            row=next(r for r in libraries if r['pool']==f'{mode}_train{seed}' and r['method']=='soft_qd_reliable_pool')
            y=top+40+t*48
            svg.text(35,y,mode,12)
            for k,(metric,label) in enumerate([('strict_novel_valid_only','strict novelty'),('nw_diversity_all','NW diversity'),('test_coverage','test coverage'),('quality_proxy','quality proxy')]):
                value=float(row[metric+'_mean'])
                svg.text(220+k*210,y,f'{label}: {value:.4f}',11)
    svg.text(35,685,'Changes are mixed across metrics/seeds. Test coverage is a kernel score, not a biological success rate.',11)
    svg.save(output/'figures/04_library_paired.svg')


def build(output):
    output=Path(output).resolve()
    if not (output/'evaluation_complete.json').exists(): raise ValueError('Finish evaluation before reporting')
    groups=read_csv(output/'unified_group_metrics.csv')
    rows=read_csv(output/'per_sequence_metrics.csv')
    lstm=aggregate([r for r in groups if r['experiment']=='lstm_ablation'],lambda r:r['group'].split('|')[1])
    lstm.sort(key=lambda r:['no_pretrain','blue_compute_control','aux_pretrain'].index(r['setting']))
    sweep=aggregate([r for r in groups if r['experiment']=='vae_sweep'],lambda r:r['group'].split('_scale')[1])
    for r in sweep: r['setting']='scale'+r['setting']
    write_csv(output/'lstm_ablation_summary.csv',lstm)
    write_csv(output/'vae_sweep_summary.csv',sweep)
    paired=[]
    for seed in [42,7,123]:
        arms={arm:next(r for r in groups if r['group']==f'lstm_ablation|{arm}|train{seed}') for arm in ['no_pretrain','blue_compute_control','aux_pretrain']}
        for control in ['no_pretrain','blue_compute_control']:
            for metric in MEASURES:
                if arms['aux_pretrain'][metric] and arms[control][metric]:
                    paired.append(dict(training_seed=seed,comparison='aux_pretrain_minus_'+control,metric=metric,
                        effect=float(arms['aux_pretrain'][metric])-float(arms[control][metric])))
    write_csv(output/'lstm_paired_effects.csv',paired)
    libraries=read_csv(output/'library_summary.csv'); paired=[]
    for seed in [42,7,123]:
        for method in dict.fromkeys(r['method'] for r in libraries):
            a=next(r for r in libraries if r['pool']==f'legacy_padded_train{seed}' and r['method']==method)
            b=next(r for r in libraries if r['pool']==f'packed_train{seed}' and r['method']==method)
            for metric in ['strict_novel_valid_only','nw_diversity_all','quality_proxy','test_coverage','mean_rns','n_vae_members']:
                paired.append(dict(training_seed=seed,method=method,metric=metric,legacy=float(a[metric+'_mean']),
                    packed=float(b[metric+'_mean']),packed_minus_legacy=float(b[metric+'_mean'])-float(a[metric+'_mean'])))
    write_csv(output/'library_paired_effects.csv',paired)
    sensitivity=reference_sensitivity(output,rows)
    prior=prior_diagnostics(output)
    known=auxiliary_known_reference_audit(output,rows)
    figures(output,lstm,sweep,libraries)
    cal=json.loads((output/'rq3_calibration.json').read_text())
    counts=json.loads((output/'evaluation_complete.json').read_text())
    scoring=json.loads((output/'evaluation_metadata.json').read_text())
    lines=['# 必做实验补强与评价闭环：实际结果报告','',
        '执行日期：2026-12-01。没有合并、切换或推送分支；没有改写任何历史模型、FASTA、RNS/Soft-QD 结果或冻结数据。没有实现他人正在负责的选做模块。',
        '', '## 1. 本次实际完成','',
        '- LSTM 三臂 × 三个独立训练种子：无预训练、蓝藻重复预训练（训练量对照）、辅助集预训练；共九个微调检查点。',
        '- 修复版 VAE：三个训练检查点 × 九组 temperature/latent-scale 配置，共 2,700 条新采样记录；中心配置与上一轮三组主样本完全一致。',
        '- GAN：三个采样种子的完整尝试与拒绝记录，区分原始 100 条预算和接受 100 条所需成本。',
        f"- 统一评价 {counts['n_queries']:,} 条查询记录、{counts['n_groups']} 个组；相同序列复用冻结嵌入，额外实际推理 {scoring['n_new_unique_esm2_queries']:,} 条唯一序列。记录数含历史复用、重复序列及真实序列，不等于独立生物学样本数。",
        '- 七个原始预算完全相同的候选池，每池八种方法、66 次选择，共 462 次选择；所有集合均为 50 条。',
        '- train-only 带宽、valid-only 阈值的 RQ3 复评，train/test 两种参照的高维 MMD、t-SNE 和真实留出告警记录。',
        '- 三条 provisional 来源记录的参考集敏感性，以及 VAE TRAIN 后验的一阶／二阶矩诊断。',
        '', '## 2. 统一指标：不再混用三种新颖性','',
        '家族检查为 PF00741.24、固定 Z=100、E≤1e-3、最大敏感度。它是序列家族约束，不是折叠或组装验证。',
        '严格新颖性相对全部 165 条自然序列：NW 2/-1/-2；只要存在 identity≥0.95 且双边 coverage≥0.80 的序列对，就视为近重复。不是 BLAST。',
        '多样性统一采用旧项目的 1−NW identity（1/-1/-1），分别报告全部输出、合格输出、去重合格输出。',
        '**合格且新颖产出率**＝合法＋长度合规＋profile通过＋严格新颖的条数／原始生成数；同时报告去重后的产出率。这样不能通过大量无效随机序列提高“有用新颖性”。',
        '历史 Soft-QD 的 Levenshtein 新颖率和编辑多样性保留，但不与本报告 NW 指标混为一谈。',
        '', '## 3. LSTM：额外数据是否有超出额外训练量的贡献？','',
        '网络相同（64/128、两层、dropout=0.3、weight_decay=1e-4），每个种子初始权重相同；两个预训练臂都是40轮、每轮441条、14个更新，共560步，lr=0.001。蓝藻对照仅重复139条train，不接触valid/test。',
        '三臂微调均为30轮、每轮5步，共150步，lr=0.0003，逐轮样本顺序相同。依据valid token NLL选择微调检查点；不按生成指标或test选检查点。预训练采用末轮，不提前停止。每臂生成100条，temperature=1、采样seed=42、长度限制59–91。',
        '', '|方案|Profile|严格新颖率|合格且新颖／原始|合格输出NW多样性|训练复制率|平均RNS|',
        '|---|---:|---:|---:|---:|---:|---:|']
    for r in lstm:
        values=[r[k+'_mean'] for k in ['profile_rate','strict_novel_valid_only','faithful_novel_yield','nw_diversity_faithful','exact_train_copy_rate','mean_rns']]
        lines.append('|'+r['setting']+'|'+'|'.join(f'{v:.4f}' if v is not None else '未定义' for v in values)+'|')
    lines += ['', '### 防止把复制辅助集误叫作新颖性','',
        '另外把辅助预训练中出现过的自然序列纳入已知参考；原165条指标不被替换。相同NW阈值、覆盖度规则下，检查相对更完整已知集合的新颖性。',
        '', '|方案|复制辅助序列比例|相对全部已知的严格新颖率|相对全部已知的合格且新颖产出率|',
        '|---|---:|---:|---:|']
    for arm in ['no_pretrain','blue_compute_control','aux_pretrain']:
        values=[r for r in known if r['group'].startswith('lstm_ablation|'+arm+'|')]
        lines.append('|'+arm+'|'+'|'.join(f"{np.mean([r[k] for r in values]):.4f}" for k in
            ['exact_auxiliary_copy_rate','strict_novel_all_known','faithful_novel_yield_all_known'])+'|')
    lines += ['',f"扩展已知参照包含{known[0]['n_known_natural']}条唯一自然序列（蓝藻165条之外的辅助序列为{known[0]['n_auxiliary_only']}条）。这检查是否只是记忆辅助集，不代表覆盖了所有数据库中已知的GvpA。"]
    lines += ['', '均值来自三个独立训练种子，每个只有一个采样种子；不是显著性检验。各种子和范围在CSV中保留。',
        '**关键对照是 aux_pretrain 对 blue_compute_control**：同等更新量下，辅助数据提高了严格新颖性与合格产出，减少训练复制，同时保持高profile通过率。这比“预训练对没有预训练”更能分离额外数据的贡献。',
        '无预训练臂只有30轮低学习率微调且生成profile为0；它说明该短训练协议不足，不能推断“LSTM从头训练永远不行”。训练轮数和更新量不同的无预训练臂不能当作唯一因果对照。额外数据臂也具有不同的同源／物种组成，因此贡献只适用于此辅助集和协议。',
        '', '## 4. VAE：修复后是否存在全面改善的采样甜点？','',
        '使用之前已经训练好的三个packed检查点，不再训练VAE。九组参数均事先固定：scale=0.5/0.75/1，temperature=0.4/0.6/0.8。每组100条，采样seed=42，外加经验长度控制。没有根据本次结果替换原默认配置。',
        '', '|配置|Profile|严格新颖率|合格且新颖／原始|全部输出NW多样性|RNS|','|---|---:|---:|---:|---:|---:|']
    for r in sweep:
        lines.append('|'+r['setting']+'|'+'|'.join(f"{r[k+'_mean']:.4f}" for k in ['profile_rate','strict_novel_valid_only','faithful_novel_yield','nw_diversity_all','mean_rns'])+'|')
    lines += ['', '本次九组配置的跨训练种子平均profile均未达到项目自己的0.95组级筛选线。低温通常更保守，高温通常增加新颖性和多样性，但RNS增大、profile下降；不能宣称找到三目标全面提高的配置。0.95是本项目规则，不是课程规定的生物学标准。',
        '潜变量矩诊断只使用train：保存聚合均值、方差、相关性与矩匹配对角高斯到标准正态的KL。真实聚合后验是混合分布，该KL不是混合分布的精确KL，也不能单独解释自由生成质量。本轮没有加入KL预热、改先验或新损失以追求好看结果。',
        f"三个训练种子的聚合潜变量均值L2为{min(r['aggregate_mean_l2'] for r in prior):.3f}–{max(r['aggregate_mean_l2'] for r in prior):.3f}，平均逐维方差为{min(r['aggregate_variance_mean'] for r in prior):.3f}–{max(r['aggregate_variance_mean'] for r in prior):.3f}，存在非零跨维相关。因此不能把聚合后验直接当成独立标准正态；但这只是继续研究先验匹配的线索，不是已经确定的性能原因。",
        '', '## 5. 候选集合：修复VAE是否改善最后选出的50条？','',
        '每池原始预算为LSTM 300＋VAE 300＋GAN 300。LSTM/GAN原始输出在七池完全固定；VAE分别为历史主结果，以及三个训练种子的legacy/packed。先统一去重、合法性、长度、profile与训练复制检查，合格池大小可以不同，但每种方法都选50条。',
        '因此没有把新VAE的900条一次加入、却让其他模型只有300条。三个VAE训练种子分别构池，不与LSTM/GAN独立重训稳定性混淆。',
        '', '|VAE训练种子|编码|Soft-QD严格新颖率|NW多样性|测试平滑覆盖|质量代理|VAE来源成员|','|---|---|---:|---:|---:|---:|---:|']
    for seed in [42,7,123]:
        for mode in ['legacy_padded','packed']:
            r=next(r for r in libraries if r['pool']==f'{mode}_train{seed}' and r['method']=='soft_qd_reliable_pool')
            lines.append(f'|{seed}|{mode}|'+ '|'.join(f"{float(r[k+'_mean']):.4f}" for k in ['strict_novel_valid_only','nw_diversity_all','test_coverage','quality_proxy','n_vae_members'])+'|')
    hist={r['method']:r for r in libraries if r['pool']=='historical'}
    lines += ['', '修复版在三个配对池的测试平滑覆盖均上升，但严格新颖性、NW多样性和质量代理并非所有种子都提高。seed42集合新颖性下降，seed7多样性略降，这些负面结果保留。说明“生成器正确性修复”不自动等于“最终集合全面提升”。',
        f"历史池统一口径下，双参考Soft-QD的严格新颖率为{float(hist['soft_qd_reliable_pool']['strict_novel_valid_only_mean']):.3f}，质量排序为{float(hist['quality_only']['strict_novel_valid_only_mean']):.3f}；NW多样性分别为{float(hist['soft_qd_reliable_pool']['nw_diversity_all_mean']):.4f}、{float(hist['quality_only']['nw_diversity_all_mean']):.4f}。这补齐了原来只报告编辑新颖性的空缺，但不更改旧报告中的编辑距离数值。",
        '测试覆盖是核覆盖分数，不是通过率。质量代理与RNS有共同定义，不能当作独立功能验证。随机与质量排序各重复30次；区间来自子集或同分打破，不是生物学置信区间。',
        '', '## 6. RQ3校准已规范，但数据规模仍有限','',
        f"带宽平方只用139条train估计：{cal['bandwidth_squared_train_only']:.8f}；单位L2距离阈值只用13条valid的95%分位：{cal['unit_l2_threshold_valid_q95']:.6f}。test不参与阈值或带宽拟合。",
        '逐序列距离与告警均实际计算。真实train使用留一最近邻；生成的训练复制保留距离0，并由复制率和严格新颖性揭示。真实test的零告警若出现，是计算结果，不是强制赋零。',
        'MMD使用训练带宽，并报告候选对train和对test两种参照，匹配样本数。自然基线来自train内部不相交子集；重采样区间不等于总体置信区间。test只有13条，不把小幅差异解释为统计显著。',
        't-SNE已实际生成，并保存565条输入的ID、哈希、坐标和参数；只做展示，不参与评分、阈值、参数选择或候选选择。历史UMAP/PCA不被覆盖。',
        '', '## 7. GAN筛选成本','', '|采样种子|总生成尝试|保留数|接受率|','|---|---:|---:|---:|']
    for r in read_csv(output/'gan_filter_summary.csv'):
        lines.append(f"|{r['sampling_seed']}|{r['n_attempted']}|{r['n_accepted']}|{float(r['acceptance_rate']):.4f}|")
    lines += ['', '保存每次尝试的实际序列、最长疏水连续长度与是否保留。原始100条与接受100条分开评价；筛选会增加尝试预算。为使本次成本诊断可在无GPU机器复跑，GAN采样使用CPU，因此不要求与旧GPU样本逐条相同；比较的是同一条CPU尝试流的过滤前后，不归因于重训。',
        '', '## 8. provisional参考敏感性与局限','',
        f"排除两条MAG及一条uncultured记录后，参考集由165变162。所有生成组严格新颖率的最大变化为{max(abs(float(r['strict_novel_delta'])) for r in sensitivity if r['strict_novel_delta'] is not None):.4f}；距离告警率最大变化为{max(abs(float(r['distance_alert_delta'])) for r in sensitivity):.4f}。详见逐组CSV与排除ID。",
        '这仅检查评价参照的敏感性。没有去掉这三条后重新训练，没有更换冻结RNS参照，因此不能说已经证明模型训练不受它们影响。',
        '', '## 9. 仍未声称完成的事项','',
        '- 按用户要求，没有整合分支，当前旧LSTM/GAN入口是否统一的问题仍待后续整合处理。新增实验通过固定Git源独立加载已修复模块，不覆盖现有入口。',
        '- 没有替他人实现选做模块、没有新建PPT或自动提交推送。',
        '- 没有完整拆解GAN每个训练罚项的独立贡献；本轮用更严格的LSTM数据/训练量消融补强必做消融，并单独量化GAN过滤。',
        '- 没有功能、折叠、表达或气囊组装验证。RNS、MMD、profile和覆盖只是计算代理。',
        '- 留出数据历史上已被研究过，本次是规范重评，不是全新盲测。没有声称在全新干净环境逐位复现；提供独立依赖与固定来源以便复跑。',
        '', '## 10. 复现与产物','',
        '从 `gvpa-sequence-generation/` 执行：', '', '```bash',
        'python -m pip install -r requirements-core-closure.txt',
        'PYTHONDONTWRITEBYTECODE=1 CUBLAS_WORKSPACE_CONFIG=:4096:8 \\',
        'OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \\',
        'python experiments/run_core_closure.py --stage all \\',
        '  --output-dir runs/core_closure_reproduction --device cuda \\',
        '  --model-dir /path/to/esm2_t6_8M_UR50D',
        'python evaluation/report_core_closure.py --output-dir runs/core_closure_reproduction',
        'python -m unittest discover -s tests -v', '```', '',
        '需要已有 `runs/rns_audit_v1/`、`runs/vae_padding_v1/` 和固定源提交968be848。ESM2目录必须替换为本机已有模型路径；不在仓库上传预训练模型。训练输出默认拒绝覆盖；评价可在未完成时复用相同输入嵌入缓存，完成后拒绝重复覆盖。',
        '主要输出：统一逐组/逐序列CSV；LSTM日志和检查点；VAE参数全表；GAN尝试流；七池全部选择清单及FASTA；RQ3校准、MMD和t-SNE；来源敏感性和潜变量矩；输入/源码/权重哈希。',
        '', '完整结果应看全部表格，不以任何单个最好种子、最好参数或二维投影作为项目结论。','']
    distribution=read_csv(output/'rq3_distribution_metrics.csv')
    lines += ['## 附表：统一校准后的RQ3主要结果','',
        '|组别|组数|对train的MMD²中位数之均值|平均距离告警率|','|---|---:|---:|---:|']
    for prefix,label in [('historical|LSTM','历史LSTM，三个采样种子'),('historical|VAE','历史VAE，三个采样种子'),
                         ('historical|GAN','历史GAN，三个采样种子'),
                         ('padding|legacy_padded','配对旧VAE，三个训练×三个采样'),
                         ('padding|packed','修复VAE，三个训练×三个采样')]:
        values=[r for r in distribution if r['reference']=='train' and r['group'].startswith(prefix)]
        lines.append(f"|{label}|{len(values)}|{np.mean([float(r['mmd2_median']) for r in values]):.6f}|{np.mean([float(r['distance_alert_rate']) for r in values]):.4f}|")
    lines += ['', '本表使用新的train-only带宽、valid-only阈值，不应与旧RQ3的数值逐项混用。修复版VAE的MMD均值反而更高，进一步说明探索增加并不等于更贴近自然嵌入分布。模型与真实序列的关系只能在表示层面解释，不据此认定功能失效。','']
    (output/'必做实验补强与评价闭环报告.md').write_text('\n'.join(lines),encoding='utf-8')
    inputs=['unified_group_metrics.csv','per_sequence_metrics.csv','library_summary.csv',
            'rq3_calibration.json','evaluation_metadata.json','gan_filter_summary.csv']
    dump_json(output/'report_metadata.json',dict(implementation_sha256=sha(__file__),
        input_sha256={name:sha(output/name) for name in inputs},
        lstm_checkpoints_sha256={str(p.relative_to(output)):sha(p) for p in sorted((output/'lstm').rglob('checkpoint.pt'))},
        posterior_sha256={f'packed_seed{r["training_seed"]}':r['posterior_archive_sha256'] for r in prior}))
    print(f'Report rebuilt: {output}/必做实验补强与评价闭环报告.md',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir',type=Path,default=PROJECT/'runs/core_closure_v1')
    build(parser.parse_args().output_dir)
