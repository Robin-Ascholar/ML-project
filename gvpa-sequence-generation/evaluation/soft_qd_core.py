"""Discrete, reference-weighted Soft-QD adaptation; NOT gradient SQUAD.

F(S) = mean_r max_{i in S} q_i exp(-d(z_i,z_r)^2 / (2 sigma^2)).
For fixed nonnegative rewards this is a monotone submodular facility-location
objective. Greedy has its standard cardinality-constrained approximation
guarantee for THIS finite objective, not for protein function or the paper's
continuous integral. Only NumPy is required.
"""
from __future__ import annotations

import numpy as np


def unit(values):
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Expected finite matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero embedding")
    return values / norms


def squared_distances(a, b):
    a, b = unit(a), unit(b)
    if a.shape[1] != b.shape[1]:
        raise ValueError("Embedding dimensions differ")
    return np.maximum(0., np.minimum(4., 2. - 2. * (a @ b.T)))


def training_bandwidth(train, neighbour=5):
    """Median distance to the fifth other TRAIN sequence; no held-out data."""
    if not 1 <= neighbour < len(train):
        raise ValueError("Invalid bandwidth neighbour")
    d2 = squared_distances(train, train)
    np.fill_diagonal(d2, np.inf)
    sigma = float(np.sqrt(np.median(np.sort(d2, axis=1)[:, neighbour - 1])))
    if not np.isfinite(sigma) or sigma <= 1e-12:
        raise ValueError("Degenerate training bandwidth")
    return sigma


def kernel(candidates, reference, sigma):
    if not np.isfinite(sigma) or sigma <= 0:
        raise ValueError("Bandwidth must be positive")
    return np.exp(-squared_distances(candidates, reference) / (2. * sigma ** 2))


def quality_proxy(bitscores, rns, train_median_bitscore, rns_floor=.25):
    """Bounded family-score proxy with a soft, never binary RNS penalty.

    Neither term is a calibrated probability of assembly/function. The floor
    is a declared design assumption, not fitted against validation/test.
    """
    bitscores, rns = np.asarray(bitscores, float), np.asarray(rns, float)
    if bitscores.shape != rns.shape or not np.isfinite(bitscores).all() or not np.isfinite(rns).all():
        raise ValueError("Invalid quality arrays")
    if np.any((rns < 0) | (rns > 1)) or not 0 <= rns_floor <= 1 or train_median_bitscore <= 0:
        raise ValueError("Invalid RNS, floor or training score")
    return np.clip(bitscores / train_median_bitscore, 0., 1.) * (rns_floor + (1. - rns_floor) * (1. - rns))


def validate_rewards(rewards):
    rewards = np.asarray(rewards, dtype=np.float64)
    if rewards.ndim != 2 or not all(rewards.shape) or not np.isfinite(rewards).all() or np.any(rewards < 0):
        raise ValueError("Expected nonnegative, finite candidate-by-reference rewards")
    return rewards


def reliable_pool_rewards(train_kernel, pool_kernel, quality, train_weight=.5):
    """Exploratory dual-reference adaptation, NOT a claim from the paper.

    Half of the reference measure covers natural TRAIN sequences; half covers
    the admissible candidate pool, softly weighted by reference reliability q.
    Candidate quality still weights each emitter. No hard behavioural grid or
    RNS cut-off. Scaling makes score(rewards, S) equal the weighted objective.
    """
    train_kernel, pool_kernel = validate_rewards(train_kernel), validate_rewards(pool_kernel)
    quality = np.asarray(quality, float)
    n = len(quality)
    if train_kernel.shape[0] != n or pool_kernel.shape != (n,n):
        raise ValueError("Dual-reference kernel dimensions mismatch")
    if not np.isfinite(quality).all() or np.any(quality < 0) or quality.sum() <= 0 or not 0 <= train_weight <= 1:
        raise ValueError("Invalid quality/reference weight")
    width = train_kernel.shape[1] + n
    weighted = np.concatenate([train_kernel * (train_weight / train_kernel.shape[1]),
                               pool_kernel * ((1-train_weight) * quality / quality.sum())[None,:]], axis=1)
    return quality[:,None] * weighted * width


def score(rewards, selected):
    rewards = validate_rewards(rewards)
    selected = list(selected)
    if len(set(selected)) != len(selected) or any(i < 0 or i >= len(rewards) for i in selected):
        raise ValueError("Invalid selected indices")
    return float(rewards[selected].max(axis=0).mean()) if selected else 0.


def greedy_select(rewards, k):
    """Exact marginal-gain greedy, deterministic first-index tie breaking."""
    rewards = validate_rewards(rewards)
    if isinstance(k, bool) or int(k) != k or not 1 <= k <= len(rewards):
        raise ValueError("Cardinality must be integral and fit the pool")
    available = np.ones(len(rewards), dtype=bool)
    covered = np.zeros(rewards.shape[1])
    selected, gains = [], []
    for _ in range(int(k)):
        marginal = np.maximum(rewards - covered[None, :], 0.).mean(axis=1)
        marginal[~available] = -np.inf
        index = int(np.argmax(marginal))
        selected.append(index)
        gains.append(float(marginal[index]))
        covered = np.maximum(covered, rewards[index])
        available[index] = False
    return selected, gains


def farthest_select(d2, quality, k):
    """Max-min embedding diversity; fixed highest-quality starting point."""
    d2, quality = np.asarray(d2, float), np.asarray(quality, float)
    if d2.shape != (len(quality), len(quality)) or not np.isfinite(d2).all() or np.any(d2 < 0):
        raise ValueError("Invalid distances")
    if not np.isfinite(quality).all() or not 1 <= k <= len(quality):
        raise ValueError("Invalid quality/cardinality")
    selected = [int(np.argmax(quality))]
    nearest = d2[selected[0]].copy()
    while len(selected) < k:
        nearest[selected] = -np.inf
        selected.append(int(np.argmax(nearest)))
        nearest = np.minimum(nearest, d2[selected[-1]])
    return selected


def edit_distance(a: str, b: str) -> int:
    """Exact unit-cost Levenshtein via Myers bit-vector algorithm.

    This is NOT BLAST identity, alignment coverage, or a function metric.
    Python integers permit sequences longer than a machine word.
    """
    if len(a) > len(b):
        a, b = b, a
    if not a:
        return len(b)
    masks = {}
    for i, residue in enumerate(a):
        masks[residue] = masks.get(residue, 0) | (1 << i)
    positive, negative, distance = (1 << len(a)) - 1, 0, len(a)
    high = 1 << (len(a) - 1)
    for residue in b:
        equal = masks.get(residue, 0)
        xv = equal | negative
        xh = (((equal & positive) + positive) ^ positive) | equal
        ph, mh = negative | ~(xh | positive), positive & xh
        distance += bool(ph & high) - bool(mh & high)
        ph, mh = (ph << 1) | 1, mh << 1
        positive, negative = mh | ~(xv | ph), ph & xv
    return distance


def normalized_edit_distance(a, b):
    return edit_distance(a, b) / max(len(a), len(b), 1)
