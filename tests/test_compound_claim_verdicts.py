"""A compound claim is judged part by part; one supported part never carries the others."""

import json

import pytest

from vericlaim.config import Settings
from vericlaim.db import Database
from vericlaim.domain.models import PublicRunResponse, VerdictLabel, VerificationResult
from vericlaim.providers.base import ProviderRequest, ProviderResponse
from vericlaim.providers.router import ProviderRouter
from vericlaim.retrieval.base import RetrievedRecord
from vericlaim.validation import DeterministicValidationError, validate_result
from vericlaim.workflow import VerificationWorkflow

PART_A = "Caching lowers latency"
PART_B = "sharding lowers cost"
CLAIM = f"{PART_A} and {PART_B}"


class PartRecords:
    """Return synthetic abstracts per topic; an absent topic retrieves nothing."""

    name = "part-records"

    def __init__(self, stances: dict[str, list[str]]):
        self.stances = stances

    def search(self, query: str, limit: int = 3) -> list[RetrievedRecord]:
        return [
            RetrievedRecord(
                source_id=f"https://example.test/{topic}/{index}",
                title="Synthetic abstract",
                source_type="test",
                url=None,
                doi=None,
                authors=[],
                published_at=None,
                abstract=f"{topic} study {index} reports {stance}",
                provenance="synthetic test source",
                evidence_level="ABSTRACT_AVAILABLE",
            )
            for topic, stances in self.stances.items()
            if topic in query.casefold()
            for index, stance in enumerate(stances)
        ]


class ExcerptStanceProvider:
    name = "stub"
    model = "stub"
    supports_structured_output = True

    def generate(self, request: ProviderRequest) -> ProviderResponse:
        text = "{}"
        if request.task == "evidence_classification":
            rows = json.loads(request.prompt.split("\n", 1)[1])
            text = json.dumps(
                [
                    {"evidence_id": row["evidence_id"], "stance": row["excerpt"].split()[-1]}
                    for row in rows
                ]
            )
        return ProviderResponse(provider=self.name, model=self.model, text=text)


def verify(caching: list[str], sharding: list[str], claim: str = CLAIM):
    settings = Settings(_env_file=None)
    router = ProviderRouter(settings, providers={"groq": ExcerptStanceProvider()})
    records = PartRecords({"caching": caching, "sharding": sharding})
    return VerificationWorkflow(settings, router=router, retrievers=[records]).verify(
        {"claim": claim}
    )


def part_verdicts(result) -> dict[str, str]:
    return {item.atomic_id: item.verdict.value for item in result.atomic_verdicts}


def cited_parts(result) -> set[str]:
    return {item.atomic_id for item in result.supporting_evidence}


@pytest.mark.parametrize("second_part", [[], ["NEUTRAL"]])
def test_evidence_for_first_part_only_is_insufficient(second_part):
    result = verify(["SUPPORTS"], second_part)

    assert result.verdict == VerdictLabel.INSUFFICIENT_EVIDENCE
    assert cited_parts(result) == {"C1"}
    assert PART_B in result.summary
    assert PART_A not in result.summary
    assert any(PART_B in item for item in result.verdict_details.missing_evidence)


def test_every_part_supported_is_supported_and_every_part_is_cited():
    result = verify(["SUPPORTS"] * 4, ["SUPPORTS"])

    assert result.verdict == VerdictLabel.SUPPORTED
    assert cited_parts(result) == {"C1", "C2"}


@pytest.mark.parametrize("first_part", [["SUPPORTS"], ["SUPPORTS", "CONTRADICTS"], []])
def test_a_contradicted_part_refutes_the_whole_claim(first_part):
    result = verify(first_part, ["CONTRADICTS"])

    assert result.verdict == VerdictLabel.REFUTED
    assert "C2" in {item.atomic_id for item in result.contradicting_evidence}
    assert PART_B in result.summary


@pytest.mark.parametrize("second_part", [["SUPPORTS"], []])
def test_conflicting_evidence_within_one_part_is_mixed(second_part):
    result = verify(["SUPPORTS", "CONTRADICTS"], second_part)

    assert result.verdict == VerdictLabel.MIXED


def test_no_evidence_for_any_part_is_insufficient():
    result = verify([], [])

    assert result.verdict == VerdictLabel.INSUFFICIENT_EVIDENCE
    assert result.supporting_evidence == result.contradicting_evidence == []


def test_strong_quantifier_still_downgrades_a_fully_supported_compound_claim():
    result = verify(["SUPPORTS"], ["SUPPORTS"], claim=f"{PART_A} and {PART_B} always")

    assert result.verdict == VerdictLabel.MIXED


@pytest.mark.parametrize(
    ("caching", "sharding", "forged"),
    [
        (["SUPPORTS"], [], VerdictLabel.SUPPORTED),
        (["SUPPORTS"], [], VerdictLabel.MIXED),
        (["SUPPORTS"], ["CONTRADICTS"], VerdictLabel.SUPPORTED),
        (["SUPPORTS"], ["SUPPORTS"], VerdictLabel.REFUTED),
        (["SUPPORTS"], ["SUPPORTS"], VerdictLabel.MIXED),
        (["SUPPORTS"], ["SUPPORTS"], VerdictLabel.NON_VERIFIABLE),
    ],
)
def test_validator_rejects_a_label_the_parts_do_not_justify(caching, sharding, forged):
    result = verify(caching, sharding)
    details = result.verdict_details.model_copy(update={"label": forged})
    invalid = result.model_copy(update={"verdict": forged, "verdict_details": details})

    with pytest.raises(DeterministicValidationError, match="per-part evidence"):
        validate_result(invalid)


@pytest.mark.parametrize(
    ("caching", "sharding", "expected"),
    [
        (["SUPPORTS"], [], {"C1": "SUPPORTED", "C2": "INSUFFICIENT_EVIDENCE"}),
        (["SUPPORTS"], ["SUPPORTS"], {"C1": "SUPPORTED", "C2": "SUPPORTED"}),
        (["SUPPORTS"], ["CONTRADICTS"], {"C1": "SUPPORTED", "C2": "REFUTED"}),
        ([], [], {"C1": "INSUFFICIENT_EVIDENCE", "C2": "INSUFFICIENT_EVIDENCE"}),
    ],
)
def test_each_part_result_is_stored_and_public(caching, sharding, expected):
    result = verify(caching, sharding)
    database = Database("sqlite:///:memory:")
    database.init()
    database.save(result)
    stored = database.get(result.run_id)

    assert part_verdicts(result) == expected
    assert part_verdicts(stored) == expected
    assert part_verdicts(PublicRunResponse.from_result(stored)) == expected


def test_non_verifiable_claim_has_no_part_results():
    result = verify(["SUPPORTS"], ["SUPPORTS"], claim=f"{PART_A} and {PART_B} best")

    assert result.verdict == VerdictLabel.NON_VERIFIABLE
    assert result.atomic_verdicts == []


@pytest.mark.parametrize("change", ["omit", "relabel"])
def test_validator_rejects_part_results_that_differ_from_the_evidence(change):
    result = verify(["SUPPORTS"], [])
    first, second = result.atomic_verdicts
    altered = {
        "omit": [first],
        "relabel": [first, second.model_copy(update={"verdict": VerdictLabel.SUPPORTED})],
    }[change]

    with pytest.raises(DeterministicValidationError, match="part results differ"):
        validate_result(result.model_copy(update={"atomic_verdicts": altered}))


def test_runs_stored_before_part_results_existed_still_load():
    payload = verify(["SUPPORTS"], ["SUPPORTS"]).model_dump(mode="json")
    payload.pop("atomic_verdicts")

    assert VerificationResult.model_validate(payload).atomic_verdicts == []
