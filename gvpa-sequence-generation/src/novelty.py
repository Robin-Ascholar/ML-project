"""Canonical strict novelty: NW 2/-1/-2, any reference, bilateral coverage."""
from __future__ import annotations

from src.alignment import global_align

ALPHABET = frozenset("ACDEFGHIKLMNPQRSTVWY")
PROTOCOL = "strict_nw_v1: NW(2,-1,-2), identity>=threshold AND bilateral coverage>=threshold; all references"


def qualifying_near_duplicate(identity, query_coverage, target_coverage,
                              identity_threshold=.95, coverage_threshold=.80):
    if not 0 < identity_threshold <= 1 or not 0 < coverage_threshold <= 1:
        raise ValueError("Identity/coverage thresholds must be in (0,1]")
    return (identity >= identity_threshold and query_coverage >= coverage_threshold
            and target_coverage >= coverage_threshold)


def strict_novelty(query, references, *, min_length, max_length,
                   identity_threshold=.95, coverage_threshold=.80):
    references = list(references)
    if not references or any(not r.sequence for r in references):
        raise ValueError("Nonempty reference sequences required")
    qualifying_near_duplicate(0, 0, 0, identity_threshold, coverage_threshold)
    valid = bool(query) and not (set(query) - ALPHABET) and min_length <= len(query) <= max_length
    result = dict(valid_for_strict_novelty=bool(valid), strict_novel_at_threshold=None,
                  near_duplicate=False, n_qualifying_near_duplicates=None,
                  near_duplicate_reference_id=None)
    if not valid:
        return result
    hits = []
    for reference in references:
        aligned = global_align(query, reference.sequence)
        if qualifying_near_duplicate(aligned.identity, aligned.query_coverage, aligned.target_coverage,
                                      identity_threshold, coverage_threshold):
            hits.append(reference.record_id)
    result.update(strict_novel_at_threshold=not bool(hits), near_duplicate=bool(hits),
                  n_qualifying_near_duplicates=len(hits),
                  near_duplicate_reference_id=hits[0] if hits else None)
    return result
