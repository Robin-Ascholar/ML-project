"""Accelerated exact NW metrics with the repository's scoring and tie rules.

Numba is optional; without it the same functions execute as Python. Pairwise
diversity retains the historical +1/-1/-1 score; strict novelty retains the
integrated report's +2/-1/-2 score. Ties prefer diagonal, then up, then left.
"""
from __future__ import annotations

import numpy as np

try:
    from numba import njit
except ImportError:
    def njit(*args, **kwargs):
        return lambda fn: fn


@njit(cache=True)
def alignment_counts(query, target, match_score=1, mismatch_score=-1, gap_score=-1):
    n, m = len(query), len(target)
    scores = np.zeros((n + 1, m + 1), dtype=np.int32)
    matches = np.zeros_like(scores)
    pairs = np.zeros_like(scores)
    for i in range(1, n + 1):
        scores[i, 0] = i * gap_score
    for j in range(1, m + 1):
        scores[0, j] = j * gap_score
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            equal = query[i - 1] == target[j - 1]
            diagonal = scores[i - 1, j - 1] + (match_score if equal else mismatch_score)
            up = scores[i - 1, j] + gap_score
            left = scores[i, j - 1] + gap_score
            if diagonal >= up and diagonal >= left:
                scores[i, j] = diagonal
                matches[i, j] = matches[i - 1, j - 1] + int(equal)
                pairs[i, j] = pairs[i - 1, j - 1] + 1
            elif up >= left:
                scores[i, j] = up
                matches[i, j] = matches[i - 1, j]
                pairs[i, j] = pairs[i - 1, j]
            else:
                scores[i, j] = left
                matches[i, j] = matches[i, j - 1]
                pairs[i, j] = pairs[i, j - 1]
    return matches[n, m], pairs[n, m]


@njit(cache=True)
def cross_metrics(queries, qlengths, targets, tlengths, match_score=1, gap_score=-1):
    identity = np.zeros((len(queries), len(targets)))
    qcov = np.zeros_like(identity)
    tcov = np.zeros_like(identity)
    for i in range(len(queries)):
        for j in range(len(targets)):
            matches, pairs = alignment_counts(queries[i, :qlengths[i]], targets[j, :tlengths[j]], match_score, -1, gap_score)
            identity[i, j] = matches / pairs if pairs else 0.0
            qcov[i, j] = pairs / qlengths[i] if qlengths[i] else 0.0
            tcov[i, j] = pairs / tlengths[j] if tlengths[j] else 0.0
    return identity, qcov, tcov


def encode(sequences):
    lengths = np.asarray([len(s) for s in sequences], dtype=np.int32)
    values = np.zeros((len(sequences), max(lengths, default=0)), dtype=np.uint8)
    for i, sequence in enumerate(sequences):
        values[i, :len(sequence)] = np.frombuffer(sequence.encode("ascii"), dtype=np.uint8)
    return values, lengths


def pairwise_diversity(sequences):
    if len(sequences) < 2:
        return None
    values, lengths = encode(sequences)
    identities, _, _ = cross_metrics(values, lengths, values, lengths)
    return float(np.mean(1 - identities[np.triu_indices(len(sequences), k=1)]))


def validate_against_reference():
    from evaluation.evaluate_all import global_identity
    from evaluation.build_integrated_report import ReferenceAligner
    from src.fasta import FastaRecord

    rng = np.random.default_rng(37)
    sequences = ["AAAA", "AA", "ACAC", "CACA", "ACDEFGHIKLMNPQRSTVWY"]
    sequences += ["".join(rng.choice(list("ACDE"), int(rng.integers(2, 18)))) for _ in range(12)]
    references = [FastaRecord(record_id=f"r{i}", description="", sequence=s) for i, s in enumerate(sequences)]
    values, lengths = encode(sequences)
    identity, qc, tc = cross_metrics(values, lengths, values, lengths)
    strict, sq, st = cross_metrics(values, lengths, values, lengths, 2, -2)
    aligner = ReferenceAligner(references)
    for i, left in enumerate(sequences):
        ref = aligner.metrics_against_all(left)
        for j, right in enumerate(sequences):
            np.testing.assert_allclose([identity[i, j], qc[i, j], tc[i, j]], global_identity(left, right), atol=1e-12)
        np.testing.assert_allclose(strict[i], ref["identity"], atol=1e-12)
        np.testing.assert_allclose(sq[i], ref["query_coverage"], atol=1e-12)
        np.testing.assert_allclose(st[i], ref["target_coverage"], atol=1e-12)
    return {"n_pairs_checked_per_definition": len(sequences) ** 2, "legacy_and_strict_alignment_match": True}
