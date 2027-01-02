"""Verdict rules for one atomic claim and for a claim made of several.

Each part is judged only on evidence retrieved for that part. The first matching rule
then decides the whole claim:

1. any part REFUTED -> REFUTED (a conjunction with a false part is false)
2. any part MIXED -> MIXED (sources disagree about that part)
3. any part without admissible evidence -> INSUFFICIENT_EVIDENCE
4. every part SUPPORTED -> SUPPORTED
"""

from __future__ import annotations

from collections.abc import Collection, Iterable

from .models import (
    AtomicClaim,
    ClaimAnalysis,
    Evidence,
    EvidenceAssessment,
    EvidenceStance,
    VerdictLabel,
)

_PRECEDENCE = (
    VerdictLabel.REFUTED,
    VerdictLabel.MIXED,
    VerdictLabel.INSUFFICIENT_EVIDENCE,
    VerdictLabel.SUPPORTED,
)


def judge_part(stances: Collection[EvidenceStance]) -> VerdictLabel:
    supported = EvidenceStance.SUPPORTS in stances
    contradicted = EvidenceStance.CONTRADICTS in stances
    if supported and contradicted:
        return VerdictLabel.MIXED
    if contradicted:
        return VerdictLabel.REFUTED
    if supported:
        return VerdictLabel.SUPPORTED
    return VerdictLabel.INSUFFICIENT_EVIDENCE


def judge_parts(
    atomic_claims: Iterable[AtomicClaim],
    evidence: Iterable[Evidence],
    assessments: Iterable[EvidenceAssessment],
) -> dict[str, VerdictLabel]:
    """Return a label for every atomic claim ID, including parts with no evidence."""
    stances: dict[str, list[EvidenceStance]] = {item.atomic_id: [] for item in atomic_claims}
    atomic_id_by_evidence = {item.evidence_id: item.atomic_id for item in evidence}
    for assessment in assessments:
        stances[atomic_id_by_evidence[assessment.evidence_id]].append(assessment.stance)
    return {atomic_id: judge_part(found) for atomic_id, found in stances.items()}


def combine_parts(labels: Collection[VerdictLabel]) -> VerdictLabel:
    return next(
        (label for label in _PRECEDENCE if label in labels), VerdictLabel.INSUFFICIENT_EVIDENCE
    )


def final_label(analysis: ClaimAnalysis, part_labels: Collection[VerdictLabel]) -> VerdictLabel:
    """The only label a finished run may carry, given its claim analysis and parts."""
    if not analysis.verifiable:
        return VerdictLabel.NON_VERIFIABLE
    combined = combine_parts(part_labels)
    if combined == VerdictLabel.SUPPORTED and analysis.strong_quantifiers:
        return VerdictLabel.MIXED
    return combined
