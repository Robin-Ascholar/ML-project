"""Small, dependency-light primitives for a family-local RNS audit.

RNS is a neighbour *composition*, not a calibrated function probability. This
module implements cosine neighbourhoods with explicit exclusion of a query's
own reference family and exact sequence matches. It does not fit thresholds.
"""
from __future__ import annotations

from collections import Counter
import hashlib
import math
from typing import Any, Iterable

import numpy as np


AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"


def stable_seed(*parts: Any) -> int:
    digest = hashlib.sha256("|".join(map(str, parts)).encode()).digest()
    return int.from_bytes(digest[:8], "little") % (2 ** 32)


def normalize(values: np.ndarray) -> np.ndarray:
    values = np.asarray(values, dtype=np.float64)
    if values.ndim != 2 or not np.isfinite(values).all():
        raise ValueError("Embeddings must be a finite two-dimensional matrix")
    norms = np.linalg.norm(values, axis=1, keepdims=True)
    if np.any(norms <= 1e-12):
        raise ValueError("Zero-length embeddings cannot define cosine distance")
    return values / norms


def cosine_distances(query: np.ndarray, reference: np.ndarray) -> np.ndarray:
    return np.clip(1.0 - normalize(query) @ normalize(reference).T, 0.0, 2.0)


def rns_scores(
    query: np.ndarray,
    reference: np.ndarray,
    random_labels: Iterable[bool],
    ks: Iterable[int],
    excluded: np.ndarray | None = None,
) -> dict[int, np.ndarray]:
    """Fraction of random references among k closest admissible neighbours.

    Stable ordering makes ties reproducible, but a result with many ties must
    not be interpreted as exact biological discrimination. No query is silently
    included as its own neighbour, and k is never silently clamped.
    """
    distances = cosine_distances(query, reference)
    labels = np.asarray(list(random_labels), dtype=bool)
    if labels.shape != (reference.shape[0],):
        raise ValueError("One random/natural label is required per reference")
    ks = sorted(set(int(k) for k in ks))
    if not ks or ks[0] < 1:
        raise ValueError("Neighbour counts must be positive")
    if excluded is not None:
        excluded = np.asarray(excluded, dtype=bool)
        if excluded.shape != distances.shape:
            raise ValueError("Exclusion matrix does not match query/reference")
        distances[excluded] = np.inf
    if np.any(np.isfinite(distances).sum(axis=1) < ks[-1]):
        raise ValueError("Insufficient admissible neighbours for requested k")
    order = np.argsort(distances, axis=1, kind="stable")[:, :ks[-1]]
    cumulative = np.cumsum(labels[order], axis=1)
    return {k: cumulative[:, k - 1] / float(k) for k in ks}


def nearest_natural(
    query: np.ndarray, reference: np.ndarray, excluded: np.ndarray | None = None
) -> np.ndarray:
    distances = cosine_distances(query, reference)
    if excluded is not None:
        if np.asarray(excluded).shape != distances.shape:
            raise ValueError("Invalid natural-reference exclusion matrix")
        distances[np.asarray(excluded, dtype=bool)] = np.inf
    result = distances.min(axis=1)
    if not np.isfinite(result).all():
        raise ValueError("No admissible natural neighbour")
    return result


def shuffled_sequence(sequence: str, rng: np.random.Generator, locked: Iterable[int] = ()) -> str:
    """An exact-composition, length-preserving shuffle, respecting locked sites."""
    locked = set(locked)
    if any(index < 0 or index >= len(sequence) for index in locked):
        raise ValueError("Locked position outside sequence")
    positions = [i for i in range(len(sequence)) if i not in locked]
    original = [sequence[i] for i in positions]
    if len(set(original)) < 2:
        raise ValueError("Cannot create a changed shuffle of this free region")
    for _ in range(100):
        replacement = list(rng.permutation(original))
        if replacement != original:
            result = list(sequence)
            for i, residue in zip(positions, replacement):
                result[i] = residue
            return "".join(result)
    raise RuntimeError("Could not obtain a changed shuffle")


def mutate_positions(sequence: str, positions: Iterable[int], rng: np.random.Generator) -> str:
    positions = list(positions)
    if len(set(positions)) != len(positions):
        raise ValueError("Mutation positions must be distinct")
    if any(index < 0 or index >= len(sequence) for index in positions):
        raise ValueError("Mutation position outside sequence")
    result = list(sequence)
    for index in positions:
        result[index] = str(rng.choice([aa for aa in AMINO_ACIDS if aa != sequence[index]]))
    return "".join(result)


def alignment_statistics(aligned_train: list[str]) -> list[dict[str, Any]]:
    """Compute annotation from train residues only, on an existing alignment."""
    if not aligned_train or len({len(s) for s in aligned_train}) != 1:
        raise ValueError("A non-empty, equal-width training alignment is required")
    result = []
    for col, residues in enumerate(zip(*aligned_train)):
        counts = Counter(aa for aa in residues if aa != "-")
        n = sum(counts.values())
        frequencies = [v / n for v in counts.values()] if n else []
        result.append({
            "alignment_column_1based": col + 1,
            "occupancy": n / len(aligned_train),
            "modal_fraction": max(frequencies) if frequencies else 0.0,
            "entropy_bits": -sum(p * math.log2(p) for p in frequencies),
            "consensus": counts.most_common(1)[0][0] if n else "-",
        })
    return result


def sequence_positions(aligned_sequence: str) -> dict[int, int]:
    """Map zero-based alignment columns to zero-based ungapped positions."""
    result = {}
    position = 0
    for col, residue in enumerate(aligned_sequence):
        if residue != "-":
            result[col] = position
            position += 1
    return result


def composition_distance(sequence: str, reference_composition: dict[str, float]) -> float:
    if not sequence or set(sequence) - set(AMINO_ACIDS):
        raise ValueError("Expected a non-empty canonical protein")
    counts = Counter(sequence)
    return sum(abs(counts[aa] / len(sequence) - reference_composition.get(aa, 0.0)) for aa in AMINO_ACIDS)


def empirical_threshold(values: Iterable[float], quantile: float = 0.95) -> float:
    """An explicitly empirical quantile, with no conformal coverage claim."""
    values = np.asarray(list(values), dtype=float)
    if not len(values) or not np.isfinite(values).all() or not 0 <= quantile <= 1:
        raise ValueError("Invalid calibration values/quantile")
    return float(np.quantile(values, quantile))


def auc(natural_scores: Iterable[float], perturbed_scores: Iterable[float]) -> float:
    """AUROC with higher scores denoting perturbations, ties receiving 1/2."""
    natural = np.asarray(list(natural_scores), dtype=float)
    perturbed = np.asarray(list(perturbed_scores), dtype=float)
    if not len(natural) or not len(perturbed):
        raise ValueError("Both classes must be non-empty")
    differences = perturbed[:, None] - natural[None, :]
    return float(np.mean((differences > 0) + 0.5 * (differences == 0)))


def paired_bootstrap_auc(
    natural_by_parent: dict[str, float],
    perturbed_by_parent: dict[str, list[float]],
    repeats: int,
    seed: int,
) -> tuple[float, float, float]:
    """Resample source parents, NOT individual correlated perturbation replicas."""
    parents = sorted(set(natural_by_parent) & set(perturbed_by_parent))
    if not parents or repeats < 1:
        raise ValueError("Matched parents and a positive bootstrap count are required")
    def evaluate(sample):
        return auc(
            [natural_by_parent[parent] for parent in sample],
            [score for parent in sample for score in perturbed_by_parent[parent]],
        )
    rng = np.random.default_rng(seed)
    values = [evaluate(rng.choice(parents, size=len(parents), replace=True)) for _ in range(repeats)]
    return evaluate(parents), float(np.quantile(values, .025)), float(np.quantile(values, .975))


def diagnostic_zone(distance: float, rns: float, distance_threshold: float, rns_threshold: float) -> str:
    """Separate family distribution mismatch from random-background ambiguity."""
    far, random_like = distance > distance_threshold, rns > rns_threshold
    if far and random_like:
        return "distance_and_rns_alert"
    if far:
        return "distance_only_unresolved"
    if random_like:
        return "rns_only_conflict"
    return "no_alert_at_this_resolution"
