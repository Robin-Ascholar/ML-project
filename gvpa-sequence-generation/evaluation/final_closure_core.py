"""Shared, frozen-protocol diagnostics for the non-optional project closure.

No biological labels, no automatic hyperparameter selection. Historical
artifacts and current generator implementations are never modified here.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys
import types

import numpy as np

from evaluation.vae_metrics import ExactAligner
from evaluation.soft_qd_core import unit

ALPHABET = 'ACDEFGHIKLMNPQRSTVWY'


def frozen_module(source, relative_path, module_name):
    """Load an explicitly pinned repository module, WITHOUT branch merging."""
    path = 'gvpa-sequence-generation/' + relative_path
    module = types.ModuleType(module_name)
    module.__file__ = f'git:{source.commit}:{path}'
    sys.modules[module_name] = module
    exec(compile(source.read(path), module.__file__, 'exec'), module.__dict__)
    return module


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def dump_json(path, value):
    Path(path).write_text(json.dumps(value, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')


def require_new_output(path):
    path = Path(path).resolve()
    if path.exists() and any(path.iterdir()):
        raise ValueError('Output must be new or empty; historical outputs are not overwritten')
    path.mkdir(parents=True, exist_ok=True)
    (path / '.gitignore').write_text('.native/\n', encoding='utf-8')
    return path


class SequenceEvaluator:
    """One exact NW definition for every group and every selected library.

    Strict novelty: all frozen natural sequences, NW 2/-1/-2, identity .95
    and bilateral coverage .80. Diversity: historical NW 1/-1/-1. Illegal
    and out-of-range outputs do not count as successful novel candidates.
    """
    def __init__(self, train, natural, cache):
        self.train, self.natural = list(train), list(natural)
        self.train_set, self.natural_set = set(train), set(natural)
        self.low, self.high = min(map(len, train)), max(map(len, train))
        self.aligner = ExactAligner(natural, cache, scoring=(2, -1, -2))
        self.cache_dir = cache
        self.details_cache, self.diversity_cache = {}, {}
        counts = np.array([sum(s.count(a) for s in train) for a in ALPHABET], float)
        self.composition = counts / counts.sum()

    def detail(self, sequence):
        if sequence not in self.details_cache:
            legal = bool(sequence) and not (set(sequence) - set(ALPHABET))
            length_ok = self.low <= len(sequence) <= self.high
            valid = legal and length_ok
            row = dict(legal=legal, length_valid=length_ok, valid_for_novelty=valid,
                       strict_novel=None, nearest_identity=None,
                       nearest_query_coverage=None, nearest_target_coverage=None,
                       n_near_duplicates=None,
                       exact_train_copy=sequence in self.train_set,
                       exact_natural_copy=sequence in self.natural_set)
            if valid:
                values = self.aligner.metrics(sequence)
                near = (values[:, 0] >= .95) & (values[:, 1] >= .8) & (values[:, 2] >= .8)
                nearest = int(np.argmax(values[:, 0]))
                row.update(strict_novel=not bool(near.any()),
                           n_near_duplicates=int(near.sum()),
                           nearest_identity=float(values[nearest, 0]),
                           nearest_query_coverage=float(values[nearest, 1]),
                           nearest_target_coverage=float(values[nearest, 2]))
            self.details_cache[sequence] = row
        return dict(self.details_cache[sequence])

    def diversity(self, sequences):
        if len(sequences) < 2:
            return None
        # Preserve submitted order: NW tie breaking need not be symmetric.
        total, count = 0., 0
        for i, left in enumerate(sequences[:-1]):
            missing = list(dict.fromkeys(right for right in sequences[i+1:]
                          if (left, right) not in self.diversity_cache))
            nonempty = [right for right in missing if right]
            for right in missing:
                if not left or not right:
                    self.diversity_cache[(left, right)] = 1.
            if left and nonempty:
                aligner = ExactAligner(nonempty, self.cache_dir, scoring=(1, -1, -1))
                for right, identity in zip(nonempty, aligner.metrics(left)[:, 0]):
                    self.diversity_cache[(left, right)] = float(1 - identity)
            for right in sequences[i+1:]:
                total += self.diversity_cache[(left, right)]
                count += 1
        return total / count

    def summary(self, sequences, hits):
        if not sequences or len(sequences) != len(hits):
            raise ValueError('Nonempty matched sequence/profile arrays required')
        details = [self.detail(s) for s in sequences]
        valid = [i for i, r in enumerate(details) if r['valid_for_novelty']]
        passed = [i for i in valid if hits[i]]
        unique_pass = list(dict.fromkeys(sequences[i] for i in passed))
        composition = np.array([sum(s.count(a) for s in sequences) for a in ALPHABET], float)
        composition /= max(sum(map(len, sequences)), 1)
        novel = lambda indexes: float(np.mean([details[i]['strict_novel'] for i in indexes])) if indexes else None
        result = dict(n_raw=len(sequences), n_valid=len(valid), n_faithful=len(passed),
            n_unique_faithful=len(unique_pass), legal_rate=float(np.mean([r['legal'] for r in details])),
            length_valid_rate=float(np.mean([r['length_valid'] for r in details])),
            profile_rate=float(np.mean(hits)), faithful_rate=len(passed)/len(sequences),
            strict_novel_valid_only=novel(valid), strict_novel_faithful_only=novel(passed),
            faithful_novel_yield=sum(bool(details[i]['strict_novel']) for i in passed)/len(sequences),
            unique_faithful_novel_yield=sum(self.detail(s)['strict_novel'] for s in unique_pass)/len(sequences),
            exact_train_copy_rate=float(np.mean([r['exact_train_copy'] for r in details])),
            exact_natural_copy_rate=float(np.mean([r['exact_natural_copy'] for r in details])),
            unique_ratio=len(set(sequences))/len(sequences),
            nw_diversity_all=self.diversity(sequences),
            nw_diversity_faithful=self.diversity([sequences[i] for i in passed]),
            nw_diversity_unique_faithful=self.diversity(unique_pass),
            aa_composition_l1=float(np.abs(composition-self.composition).sum()))
        return result


def squared_distance(a, b):
    return np.maximum(0., np.minimum(4., 2 - 2 * unit(a) @ unit(b).T))


def calibration(train, valid, valid_ids):
    """NO test argument: bandwidth from train, distance threshold from valid."""
    if len(valid) != len(valid_ids) or len(train) < 4 or not len(valid):
        raise ValueError('Invalid calibration inputs')
    d = squared_distance(train, train)
    bandwidth2 = float(np.median(d[np.triu_indices(len(train), 1)]))
    if bandwidth2 <= 0:
        raise ValueError('Degenerate train-only bandwidth')
    distances = np.sqrt(squared_distance(valid, train).min(axis=1))
    return dict(bandwidth_squared_train_only=bandwidth2,
                unit_l2_threshold_valid_q95=float(np.quantile(distances, .95)),
                calibration_ids=list(valid_ids), n_train=len(train), n_valid=len(valid),
                note='Empirical threshold from 13 valid parents; no coverage guarantee; historically inspected data.')


def mmd2(a, b, bandwidth2):
    if bandwidth2 <= 0:
        raise ValueError('Positive bandwidth required')
    return float(np.exp(-squared_distance(a, a)/(2*bandwidth2)).mean()
                 + np.exp(-squared_distance(b, b)/(2*bandwidth2)).mean()
                 - 2*np.exp(-squared_distance(a, b)/(2*bandwidth2)).mean())


def matched_mmd(queries, reference, bandwidth2, size, repeats=200, seed=1703):
    if not 1 <= size <= min(len(queries), len(reference)):
        raise ValueError('Invalid matched MMD sample size')
    # Precompute kernels. The subsampling distribution is NOT a population CI.
    qq = np.exp(-squared_distance(queries, queries)/(2*bandwidth2))
    rr = np.exp(-squared_distance(reference, reference)/(2*bandwidth2))
    qr = np.exp(-squared_distance(queries, reference)/(2*bandwidth2))
    rng = np.random.default_rng(seed)
    values = []
    for _ in range(repeats):
        a = rng.choice(len(queries), size, replace=False)
        b = rng.choice(len(reference), size, replace=False)
        values.append(qq[np.ix_(a,a)].mean()+rr[np.ix_(b,b)].mean()-2*qr[np.ix_(a,b)].mean())
    return dict(mmd2_mean=float(np.mean(values)), mmd2_median=float(np.median(values)),
                mmd2_q025=float(np.quantile(values,.025)), mmd2_q975=float(np.quantile(values,.975)),
                matched_n=size, repeats=repeats)


def natural_mmd_baseline(train, bandwidth2, size, repeats=200):
    if size*2 > len(train):
        raise ValueError('Natural baseline requires disjoint halves')
    rng = np.random.default_rng(1703)
    values = []
    for _ in range(repeats):
        order = rng.permutation(len(train))
        values.append(mmd2(train[order[:size]], train[order[size:2*size]], bandwidth2))
    return dict(matched_n=size, median=float(np.median(values)), q95=float(np.quantile(values,.95)),
                q025=float(np.quantile(values,.025)), q975=float(np.quantile(values,.975)), repeats=repeats)


def longest_hydrophobic_run(sequence):
    longest = current = 0
    for aa in sequence:
        current = current+1 if aa in 'AILMFWVY' else 0
        longest = max(longest, current)
    return longest


def acceptance_summary(sequences, limit=7, target=100):
    accepted = [i for i,s in enumerate(sequences) if longest_hydrophobic_run(s) <= limit]
    return dict(n_attempted=len(sequences), n_accepted=len(accepted), target=target,
                target_met=len(accepted)>=target,
                acceptance_rate=len(accepted)/len(sequences) if sequences else 0.,
                accepted_indexes=accepted[:target])
