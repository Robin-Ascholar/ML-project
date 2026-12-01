"""Exact project sequence metrics; optional native acceleration, no BLAST claim."""
from __future__ import annotations
import ctypes
import hashlib
from pathlib import Path
import shutil
import subprocess

import numpy as np


def python_nw(query,target,scoring=(2,-1,-2)):
    match,mismatch,gap=scoring
    previous=[(j*gap,0,0) for j in range(len(target)+1)]
    for i,a in enumerate(query,1):
        current=[(i*gap,0,0)]
        for j,b in enumerate(target,1):
            diagonal=(previous[j-1][0]+(match if a==b else mismatch),previous[j-1][1]+(a==b),previous[j-1][2]+1)
            up=(previous[j][0]+gap,previous[j][1],previous[j][2])
            left=(current[j-1][0]+gap,current[j-1][1],current[j-1][2])
            current.append(max([diagonal,up,left],key=lambda item:item[0]))
        previous=current
    _,matches,pairs=previous[-1]
    return np.array([matches/pairs if pairs else 0.,pairs/max(len(query),1),pairs/max(len(target),1),matches/max(len(query),len(target),1)])


class ExactAligner:
    def __init__(self,sequences,cache_dir=None,scoring=(2,-1,-2),native=True):
        self.sequences=list(sequences)
        if not self.sequences or any(not s for s in self.sequences):
            raise ValueError('Nonempty reference sequences required')
        self.scoring=scoring
        self.lengths=np.array(list(map(len,self.sequences)),dtype=np.int32)
        self.width=int(self.lengths.max())
        self.references=np.zeros((len(self.sequences),self.width),dtype=np.uint8)
        for i,s in enumerate(self.sequences):
            self.references[i,:len(s)]=np.frombuffer(s.encode('ascii'),dtype=np.uint8)
        self.library=None
        self.backend='python_exact_slow'
        if native and cache_dir is not None and shutil.which('g++'):
            source=Path(__file__).with_name('vae_alignment.cpp')
            cache_dir=Path(cache_dir); cache_dir.mkdir(parents=True,exist_ok=True)
            path=cache_dir/('nw_'+hashlib.sha256(source.read_bytes()).hexdigest()[:16]+'.so')
            if not path.exists():
                subprocess.run(['g++','-std=c++11','-O3','-shared','-fPIC',str(source),'-o',str(path)],check=True,capture_output=True)
            self.library=ctypes.CDLL(str(path))
            self.library.gvpa_nw_many.argtypes=[ctypes.c_char_p,ctypes.c_int,ctypes.c_void_p,ctypes.c_void_p,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_int,ctypes.c_void_p]
            self.library.gvpa_nw_many.restype=None
            self.backend='native_exact_nw'

    def metrics(self,query):
        if self.library is None:
            return np.stack([python_nw(query,s,self.scoring) for s in self.sequences])
        result=np.empty((len(self.sequences),4),dtype=np.float64)
        self.library.gvpa_nw_many(query.encode('ascii'),len(query),self.references.ctypes.data,self.lengths.ctypes.data,
            len(self.sequences),self.width,*self.scoring,result.ctypes.data)
        return result


def sequence_metrics(sequences,train_sequences,all_natural,profile_hits,cache_dir,return_details=False):
    aligner=ExactAligner(all_natural,cache_dir)
    train_set,all_set=set(train_sequences),set(all_natural)
    lo,hi=min(map(len,train_sequences)),max(map(len,train_sequences))
    valid=[bool(s) and not (set(s)-set('ACDEFGHIKLMNPQRSTVWY')) and lo<=len(s)<=hi for s in sequences]
    strict=[]; maximum=[]; details=[]
    for s,ok in zip(sequences,valid):
        detail=dict(valid_for_strict_novelty=ok,strict_novel_at_0_95=None,
            nearest_reference_identity=None,nearest_reference_query_coverage=None,
            nearest_reference_target_coverage=None,n_qualifying_near_duplicates=None)
        if ok:
            a=aligner.metrics(s)
            near=(a[:,0]>=.95)&(a[:,1]>=.8)&(a[:,2]>=.8)
            strict.append(float(not np.any(near)))
            maximum.append(float(a[:,0].max()))
            best=int(np.argmax(a[:,0]))
            detail.update(strict_novel_at_0_95=not bool(np.any(near)),nearest_reference_identity=float(a[best,0]),
                nearest_reference_query_coverage=float(a[best,1]),nearest_reference_target_coverage=float(a[best,2]),
                n_qualifying_near_duplicates=int(near.sum()))
        details.append(detail)
    pair=ExactAligner(sequences,cache_dir,scoring=(1,-1,-1))
    similarities=np.stack([pair.metrics(s)[:,0] for s in sequences])
    upper=np.triu_indices(len(sequences),1)
    pair_div=float((1-similarities[upper]).mean()) if len(sequences)>1 else None
    composition=lambda ss: np.array([sum(s.count(a) for s in ss) for a in 'ACDEFGHIKLMNPQRSTVWY'],float)/max(sum(map(len,ss)),1)
    summary=dict(n=len(sequences),legal_rate=float(np.mean([bool(s) and not (set(s)-set('ACDEFGHIKLMNPQRSTVWY')) for s in sequences])),
        length_in_train_range_rate=float(np.mean(valid)),mean_length=float(np.mean(list(map(len,sequences)))),
        max_length_fraction=float(np.mean([len(s)==hi for s in sequences])),unique_ratio=len(set(sequences))/len(sequences),
        exact_copy_train_rate=float(np.mean([s in train_set for s in sequences])),
        exact_copy_any_real_rate=float(np.mean([s in all_set for s in sequences])),
        strict_novel_rate_valid_only=float(np.mean(strict)) if strict else None,n_valid_for_novelty=len(strict),
        mean_nearest_reference_identity_valid_only=float(np.mean(maximum)) if maximum else None,
        mean_pairwise_diversity=pair_div,aa_composition_l1=float(np.abs(composition(sequences)-composition(train_sequences)).sum()),
        profile_hit_rate=float(np.mean(profile_hits)),alignment_backend=aligner.backend)
    return (summary,details) if return_details else summary
