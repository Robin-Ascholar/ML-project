"""Unified independent outputs for required GvpA experiments.

All older outputs remain unchanged. Reuse requires matching sequence hashes;
new ESM2 queries use the frozen public weights and RNS reference bank.
"""
from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(PROJECT)); sys.path.insert(0,str(PROJECT/'evaluation'))
from src.fasta import read_fasta, FastaRecord, write_fasta
from evaluation.audit_rns import (Record,GitSource,SOURCE_COMMIT,embed,profile_scan,
    exclusions,rns_scores,write_csv,digest)
from evaluation.score_rns import load_bank
from evaluation.final_closure_core import (SequenceEvaluator,calibration,matched_mmd,
    natural_mmd_baseline,squared_distance,dump_json,sha)
from evaluation.soft_qd_core import (unit,training_bandwidth,kernel,quality_proxy,
    squared_distances,reliable_pool_rewards,normalized_edit_distance)
from evaluation.optimize_soft_qd import selections


def read_csv(path):
    with Path(path).open(encoding='utf-8',newline='') as stream:
        return list(csv.DictReader(stream))


def boolean(value):
    if value not in [True,False,'True','False']:
        raise ValueError(f'Invalid boolean: {value}')
    return value is True or value=='True'


def collect(output):
    """Traceable query manifest; 100 raw sequences per generation group."""
    rows=[]
    audit=PROJECT/'runs/rns_audit_v1'
    for row in read_csv(audit/'records.csv'):
        if row['kind']=='real' or row['split']=='generated':
            natural=row['kind']=='real'
            rows.append(dict(uid=row['uid'],source_id=row['source_id'],sequence=row['sequence'],
                group=row['group'] if natural else 'historical|'+row['group'],kind=row['kind'],
                split=row['split'],experiment='natural' if natural else 'historical',
                training_seed='historical',sampling_seed=row['group'].rsplit(' ',1)[-1] if not natural else '',
                source='runs/rns_audit_v1/records.csv',parent_id=row['parent_id']))
    for row in read_csv(PROJECT/'runs/vae_padding_v1/per_sequence_generation.csv'):
        mode,train,length,sample=row['group'].split('/')
        if length!='empirical': continue
        rows.append(dict(uid=row['uid'],source_id=row['uid'],sequence=row['sequence'],
            group='padding|'+row['group'],kind='vae',split='generated',experiment='vae_padding',
            training_seed=train[5:],sampling_seed=sample[6:],source='runs/vae_padding_v1/per_sequence_generation.csv',parent_id=''))
    for directory in ['lstm','vae_sweep','gan_filter']:
        for path in sorted((output/directory).rglob('*.fasta')):
            if path.name.startswith('all_attempts'): continue
            if directory=='lstm':
                arm,seed=path.parent.name.rsplit('_seed',1)
                group=f'lstm_ablation|{arm}|train{seed}'; sample='42'; kind='lstm'; experiment='lstm_ablation'
            elif directory=='vae_sweep':
                seed=path.stem.split('_')[1][5:]
                group='vae_sweep|'+path.stem; sample='42'; kind='vae'; experiment='vae_sweep'
            else:
                seed='42'; sample=path.stem.rsplit('_s',1)[1]
                group='gan_filter|'+path.stem; kind='gan'; experiment='gan_filter'
            records=read_fasta(path)
            if len(records)!=100: raise ValueError('Each generated group must contain 100 raw observations')
            for record in records:
                rows.append(dict(uid=group+'::'+record.record_id,source_id=record.record_id,sequence=record.sequence,
                    group=group,kind=kind,split='generated',experiment=experiment,
                    training_seed=seed,sampling_seed=sample,source=str(path.relative_to(PROJECT)),parent_id=''))
    if len({r['uid'] for r in rows})!=len(rows): raise ValueError('Query IDs are not unique')
    return rows


def existing_cache():
    vectors,profiles={},{}
    sources=[(PROJECT/'runs/rns_audit_v1','records.csv','embeddings.npz','per_sequence_audit.csv'),
             (PROJECT/'runs/vae_padding_v1','per_sequence_generation.csv','generation_embeddings.npz','per_sequence_generation.csv')]
    fingerprints={}
    for directory,record_name,embedding_name,profile_name in sources:
        records=read_csv(directory/record_name)
        scores=read_csv(directory/profile_name)
        by_uid={r['uid']:r for r in scores}
        with np.load(directory/embedding_name,allow_pickle=False) as archive:
            if list(archive['ids'].astype(str))!=[r['uid'] for r in records]:
                raise ValueError('Existing embeddings and sequence records differ')
            if list(archive['sequence_sha256'].astype(str))!=[digest(r['sequence'].encode()) for r in records]:
                raise ValueError('Existing sequence hash mismatch')
            for r,z in zip(records,archive['embeddings']):
                # Random background vectors are references, not scored queries.
                if r['uid'] not in by_uid:
                    continue
                vectors.setdefault(r['sequence'],z.copy())
                info=by_uid[r['uid']]
                profiles.setdefault(r['sequence'],dict(profile_hit=boolean(info['profile_hit']),
                    profile_bitscore=float(info['profile_bitscore']) if info['profile_bitscore'] else 0.,
                    profile_evalue_z100=float(info['profile_evalue_z100']) if info['profile_evalue_z100'] else None))
        for name in {record_name,embedding_name,profile_name,'metadata.json' if record_name=='records.csv' else 'evaluation_metadata.json'}:
            path=directory/name
            fingerprints[str(path.relative_to(PROJECT))]=sha(path)
    return vectors,profiles,fingerprints


def score_queries(output,rows,model_dir,device):
    vectors,profiles,fingerprints=existing_cache()
    fresh=list(dict.fromkeys(r['sequence'] for r in rows if r['sequence'] not in vectors))
    additional=output/'additional_scoring'; additional.mkdir(exist_ok=True)
    source=GitSource(SOURCE_COMMIT)
    embedding_runtime=None; scan_runtime=None
    if fresh:
        records=[Record('extra::'+digest(s.encode()),digest(s.encode()),s,'additional','generated','generated') for s in fresh]
        z,embedding_runtime=embed(records,model_dir,64,device,additional/'embeddings.npz')
        scores,scan_runtime=profile_scan(source,records,additional)
        for sequence,embedding,score in zip(fresh,z,scores):
            vectors[sequence]=embedding
            profiles[sequence]=dict(profile_hit=bool(score['profile_hit']),
                profile_bitscore=float(score['profile_bitscore']) if score['profile_bitscore']!='' else 0.,
                profile_evalue_z100=float(score['profile_evalue_z100']) if score['profile_evalue_z100']!='' else None)
        write_csv(additional/'records.csv',[asdict(r) for r in records])
        write_csv(additional/'profiles.csv',[dict(uid=r.uid,**s) for r,s in zip(records,scores)])
    z=unit(np.stack([vectors[r['sequence']] for r in rows])).astype(np.float32)
    metadata,bank,bank_z,n_train=load_bank(PROJECT/'runs/rns_audit_v1')
    records=[Record(r['uid'],r['source_id'],r['sequence'],r['group'],r['kind'],r['split'],r['parent_id']) for r in rows]
    excluded=exclusions(records,bank,bank[:n_train])
    scores=rns_scores(z,bank_z,[False]*n_train+[True]*(len(bank)-n_train),[metadata['primary']['k']],excluded)[metadata['primary']['k']]
    for i,row in enumerate(rows):
        row.update(profiles[row['sequence']]); row['rns']=float(scores[i])
        row['rns_alert']=bool(scores[i]>metadata['calibration']['rns_threshold'])
    np.savez_compressed(output/'embeddings.npz',embeddings=z,ids=np.array([r['uid'] for r in rows]),
        sequence_sha256=np.array([digest(r['sequence'].encode()) for r in rows]))
    return z,dict(n_queries=len(rows),n_unique_sequences=len({r['sequence'] for r in rows}),
        n_new_unique_esm2_queries=len(fresh),embedding_runtime=embedding_runtime,profile_runtime=scan_runtime,
        reused_files_sha256=fingerprints,source_files_sha256=source.files,
        profile_protocol='PF00741.24, max sensitivity, fixed Z=100, E<=1e-3; reused identical frozen protocol')


def group_evaluation(output,rows,z,evaluator,cal,split_indexes):
    grouped=defaultdict(list)
    for i,row in enumerate(rows): grouped[row['group']].append(i)
    summaries=[]; distributions=[]; baselines={}
    train=z[split_indexes['train']]; test=z[split_indexes['test']]
    bandwidth=cal['bandwidth_squared_train_only']
    threshold=cal['unit_l2_threshold_valid_q95']
    train_distances=np.sqrt(squared_distance(z,train).min(axis=1))
    # Train rows use leave-one-out distances; exact TRAIN copies in generated
    # groups retain distance zero and are separately exposed by copy/novelty.
    loo=squared_distance(train,train); np.fill_diagonal(loo,np.inf)
    train_distances[split_indexes['train']]=np.sqrt(loo.min(axis=1))
    for i,row in enumerate(rows):
        row.update(evaluator.detail(row['sequence']))
        row['nearest_train_unit_l2']=float(train_distances[i])
        row['distance_alert_valid_only']=bool(train_distances[i]>threshold)
    for group,indexes in grouped.items():
        sample=[rows[i] for i in indexes]; seq=[r['sequence'] for r in sample]
        summary=evaluator.summary(seq,[r['profile_hit'] for r in sample])
        summaries.append(dict(group=group,experiment=sample[0]['experiment'],kind=sample[0]['kind'],
            training_seed=sample[0]['training_seed'],sampling_seed=sample[0]['sampling_seed'],**summary,
            mean_rns=float(np.mean([r['rns'] for r in sample])),
            rns_alert_rate=float(np.mean([r['rns_alert'] for r in sample])),
            distance_alert_rate=float(np.mean([r['distance_alert_valid_only'] for r in sample]))))
        for reference_name,reference,size in [('train',train,min(len(indexes),len(train)//2)),
                                               ('test',test,min(len(indexes),len(test)))]:
            if size not in baselines:
                baselines[size]=natural_mmd_baseline(train,bandwidth,size)
            result=matched_mmd(z[indexes],reference,bandwidth,size)
            distributions.append(dict(group=group,reference=reference_name,
                interpretation='descriptive natural sample, not generator performance' if sample[0]['kind']=='real' else 'computational distribution diagnostic',
                **result,natural_disjoint_train_median=baselines[size]['median'],
                natural_disjoint_train_q95=baselines[size]['q95'],
                distance_alert_rate=summaries[-1]['distance_alert_rate']))
        print(f'Unified evaluation: {group}',flush=True)
    write_csv(output/'unified_group_metrics.csv',summaries)
    write_csv(output/'per_sequence_metrics.csv',rows)
    write_csv(output/'rq3_distribution_metrics.csv',distributions)
    dump_json(output/'rq3_natural_mmd_baselines.json',baselines)
    return summaries,distributions


def candidate_pool(rows,indexes,evaluator):
    grouped=defaultdict(list)
    for i in indexes: grouped[rows[i]['sequence']].append(i)
    candidates=[]; rejected=[]
    for sequence,origins in sorted(grouped.items(),key=lambda item:digest(item[0].encode())):
        i=min(origins,key=lambda i:rows[i]['uid']); r=rows[i]
        reasons=[]
        if not r['legal']: reasons.append('noncanonical')
        if not r['length_valid']: reasons.append('outside_train_length')
        if not r['profile_hit']: reasons.append('profile_fail')
        if r['exact_train_copy']: reasons.append('exact_train_copy')
        row=dict(uid='candidate_'+digest(sequence.encode())[:16],sequence=sequence,
            representative_index=i,origins_json=json.dumps([rows[j]['uid'] for j in origins]),
            models=';'.join(sorted({rows[j]['kind'] for j in origins})),
            profile_bitscore=r['profile_bitscore'],rns=r['rns'],strict_novel=r['strict_novel'],
            excluded_reasons=';'.join(reasons))
        (rejected if reasons else candidates).append(row)
    return candidates,rejected


def library_experiment(output,rows,z,evaluator,split_indexes,config):
    historic={kind:[i for i,r in enumerate(rows) if r['experiment']=='historical' and r['kind']==kind]
              for kind in ['lstm','vae','gan']}
    fixed=historic['lstm']+historic['gan']
    if any(len(v)!=300 for v in historic.values()): raise ValueError('Historical model budgets must each be 300')
    pools={'historical':fixed+historic['vae']}
    for seed in [42,7,123]:
        for mode in ['legacy_padded','packed']:
            indexes=[i for i,r in enumerate(rows) if r['experiment']=='vae_padding'
                     and r['group'].startswith(f'padding|{mode}/train{seed}/')]
            if len(indexes)!=300: raise ValueError('VAE replacement budget must be exactly 300')
            pools[f'{mode}_train{seed}']=fixed+indexes
    train=z[split_indexes['train']]; sigma=training_bandwidth(train,5)
    median=float(np.median([rows[i]['profile_bitscore'] for i in split_indexes['train']]))
    results=[]; chosen_rows=[]; pool_info=[]; all_candidates=[]; all_excluded=[]
    directory=output/'libraries'; directory.mkdir(exist_ok=True)
    for pool,indexes in pools.items():
        candidates,rejected=candidate_pool(rows,indexes,evaluator)
        raw_counts={kind:sum(rows[i]['kind']==kind for i in indexes) for kind in ['lstm','vae','gan']}
        if raw_counts!={'lstm':300,'vae':300,'gan':300}: raise ValueError('Unequal raw candidate budgets')
        n=len(candidates); k=config['library_budget']
        if n<k: raise ValueError('Insufficient eligible candidates; budget is not reduced')
        pool_info.append(dict(pool=pool,n_raw=len(indexes),n_unique=n+len(rejected),n_eligible=n,
            n_excluded_unique=len(rejected),raw_model_counts_json=json.dumps(raw_counts),
            fixed_lstm_gan_sequences_sha256=digest(json.dumps([rows[i]['sequence'] for i in fixed]).encode())))
        all_candidates.extend(dict(pool=pool,**r) for r in candidates)
        all_excluded.extend(dict(pool=pool,**r) for r in rejected)
        reps=[r['representative_index'] for r in candidates]; cz=z[reps]
        rns=np.array([r['rns'] for r in candidates]); bits=np.array([r['profile_bitscore'] for r in candidates])
        q=quality_proxy(bits,rns,median,.25); qp=quality_proxy(bits,rns,median,1.)
        kernels={split:kernel(cz,z[values],sigma) for split,values in split_indexes.items()}
        pair=squared_distances(cz,cz); pool_kernel=kernel(cz,cz,sigma)
        selected=selections(kernels['train'],q,qp,pair,pool_kernel,k,config['selection_repeats'])
        for method,selection_seed,indices,gains in selected:
            seq=[candidates[i]['sequence'] for i in indices]
            # Same strict novelty and NW diversity as raw model comparisons.
            values=evaluator.summary(seq,[True]*k)
            models={kind:sum(kind in candidates[i]['models'].split(';') for i in indices) for kind in ['lstm','vae','gan']}
            result=dict(pool=pool,method=method,selection_seed=selection_seed,**values,
                quality_proxy=float(q[indices].mean()),mean_rns=float(rns[indices].mean()),
                test_coverage=float(kernels['test'][indices].max(axis=0).mean()),
                valid_coverage=float(kernels['valid'][indices].max(axis=0).mean()),
                train_coverage=float(kernels['train'][indices].max(axis=0).mean()),
                n_lstm_members=models['lstm'],n_vae_members=models['vae'],n_gan_members=models['gan'])
            results.append(result)
            for rank,i in enumerate(indices):
                chosen_rows.append(dict(pool=pool,method=method,selection_seed=selection_seed,rank=rank+1,
                    candidate_uid=candidates[i]['uid'],sequence=candidates[i]['sequence'],models=candidates[i]['models'],
                    strict_novel=candidates[i]['strict_novel'],marginal_gain=gains[rank] if gains else None))
            if selection_seed in [-1,1000]:
                target=directory/pool/f'{method}.fasta'
                write_fasta([FastaRecord(candidates[i]['uid'],f'pool={pool} method={method} rank={rank+1}',candidates[i]['sequence'])
                             for rank,i in enumerate(indices)],target)
        print(f'Equal-budget library completed: {pool}; raw=900 eligible={n} selected={k}',flush=True)
    summary=[]; grouped=defaultdict(list)
    for r in results: grouped[(r['pool'],r['method'])].append(r)
    for (pool,method),values in grouped.items():
        row=dict(pool=pool,method=method,n_selections=len(values))
        for key in results[0]:
            if key in ['pool','method','selection_seed']: continue
            numbers=[r[key] for r in values if r[key] is not None]
            for suffix,func in [('mean',np.mean),('q025',lambda a:np.quantile(a,.025)),('q975',lambda a:np.quantile(a,.975))]:
                row[key+'_'+suffix]=float(func(numbers)) if numbers else None
        summary.append(row)
    write_csv(output/'library_pool_audit.csv',pool_info)
    write_csv(output/'library_candidates.csv',all_candidates)
    if all_excluded: write_csv(output/'library_exclusions.csv',all_excluded)
    write_csv(output/'library_selection_metrics.csv',results)
    write_csv(output/'library_selections.csv',chosen_rows)
    write_csv(output/'library_summary.csv',summary)
    return summary


def tsne_figure(output,rows,z):
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from evaluation.rns_figures import SVG
    chosen=[]; labels=[]
    for i,r in enumerate(rows):
        label=None
        if r['kind']=='real': label='Natural '+r['split']
        elif r['experiment']=='historical' and r['kind'] in ['lstm','vae','gan'] and r['group'].endswith('42'):
            label='Historical '+r['kind'].upper()
        elif r['group']=='padding|packed/train42/empirical/sample42': label='Repaired VAE train42'
        if label: chosen.append(i); labels.append(label)
    x=PCA(n_components=min(50,len(chosen)-1,z.shape[1]),random_state=42).fit_transform(z[chosen])
    coordinates=TSNE(n_components=2,perplexity=30,early_exaggeration=12.,learning_rate=200.,
        n_iter=1000,init='pca',random_state=42,metric='euclidean').fit_transform(x)
    projection=[dict(uid=rows[i]['uid'],sequence_sha256=digest(rows[i]['sequence'].encode()),
                label=label,tsne_x=float(xy[0]),tsne_y=float(xy[1])) for i,label,xy in zip(chosen,labels,coordinates)]
    write_csv(output/'tsne_coordinates.csv',projection)
    svg=SVG(1100,750,'Frozen ESM2: t-SNE (visualization only)',
        'Joint projection; seed=42, perplexity=30. High-dimensional metrics, NOT 2-D separation, support conclusions.')
    low=coordinates.min(axis=0); span=np.maximum(coordinates.max(axis=0)-low,1e-9)
    points=(coordinates-low)/span
    palette=['#23313e','#36998a','#8254a5','#2374ab','#e58c21','#c94c4c','#bd397b']
    for j,label in enumerate(dict.fromkeys(labels)):
        color=palette[j % len(palette)]
        for point in points[np.array(labels)==label]:
            svg.circle(60+point[0]*720,110+(1-point[1])*540,2.8,color,.55)
        svg.circle(820,130+j*38,4,color,1.)
        svg.text(834,135+j*38,label,12)
    svg.text(60,700,'t-SNE coordinates have no calibrated biological or metric meaning.',12)
    svg.save(output/'figures/01_tsne.svg')
    dump_json(output/'tsne_metadata.json',dict(seed=42,perplexity=30,n_iter=1000,
        n_queries=len(chosen),pca_dimensions=x.shape[1],input='L2-normalized frozen ESM2 residue mean embeddings',
        input_selection='All 165 natural; historical sampling seed42 for 3 models; repaired VAE train42 sampling42.',
        interpretation='Joint transductive visualization ONLY; never used for calibration, selection or quality claims.'))


def evaluate(output,model_dir,device):
    output=Path(output)
    marker=output/'evaluation_complete.json'
    if marker.exists(): raise ValueError('Evaluation already complete; use a new reproduction directory')
    config=json.loads((output/'design.json').read_text())
    rows=collect(output)
    write_csv(output/'query_manifest.csv',rows)
    z,runtime=score_queries(output,rows,model_dir,device)
    splits={split:[i for i,r in enumerate(rows) if r['kind']=='real' and r['split']==split] for split in ['train','valid','test']}
    if [len(splits[s]) for s in ['train','valid','test']]!=[139,13,13]: raise ValueError('Frozen split changed')
    cal=calibration(z[splits['train']],z[splits['valid']],[rows[i]['uid'] for i in splits['valid']])
    dump_json(output/'rq3_calibration.json',cal)
    evaluator=SequenceEvaluator([rows[i]['sequence'] for i in splits['train']],
        [r['sequence'] for r in rows if r['kind']=='real'],output/'.native')
    metrics,distribution=group_evaluation(output,rows,z,evaluator,cal,splits)
    libraries=library_experiment(output,rows,z,evaluator,splits,config)
    (output/'figures').mkdir(exist_ok=True)
    tsne_figure(output,rows,z)
    meta=dict(**runtime,source_commit=SOURCE_COMMIT,design_sha256=sha(output/'design.json'),
        input_sha256={str(p.relative_to(PROJECT)):sha(p) for p in sorted(output.rglob('*.fasta')) if 'libraries' not in p.parts},
        implementation_sha256={str(p.relative_to(PROJECT)):sha(p) for p in [Path(__file__),
            PROJECT/'evaluation/final_closure_core.py',PROJECT/'experiments/run_core_closure.py',
            PROJECT/'evaluation/vae_metrics.py',PROJECT/'evaluation/vae_alignment.cpp',
            PROJECT/'evaluation/soft_qd_core.py',PROJECT/'evaluation/optimize_soft_qd.py']},
        calibration='train-only bandwidth, valid-only threshold, test evaluation; no forced zero for natural test',
        strict_novelty='all 165 natural; NW 2/-1/-2; identity>=.95 AND bilateral coverage>=.8 is a near duplicate',
        diversity='NW 1/-1/-1; all / faithful / unique faithful; not BLAST',
        biological_validation=False)
    dump_json(output/'evaluation_metadata.json',meta)
    dump_json(marker,dict(n_groups=len(metrics),n_library_method_rows=len(libraries),n_queries=len(rows)))
    print(json.dumps(json.loads(marker.read_text())),flush=True)
