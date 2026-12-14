import json
import pytest
from pydantic import ValidationError
from app.analysis import compute_all_stats
from app.render import (
    allowed_numbers_from_stats,
    assemble_market_brief,
    build_deterministic_narrative,
    find_ungrounded_numbers,
    to_json,
    to_markdown,
)
from app.schemas import MarketBrief


def _sample_stats():
    postings = [
        {"id": f"p{i}", "company": f"Co{i}", "description": "SQL Python", "salary_min": 800000 + i * 10000, "salary_max": 1000000 + i * 10000, "salary_is_predicted": False, "created": "2026-12-10T00:00:00Z"}
        for i in range(12)
    ]
    batches = [{"batch_index": 0, "skills_by_id": {p["id"]: ["SQL", "Python"] for p in postings}}]
    return compute_all_stats(
        postings=postings, batch_results=batches, country="in",
        retry_count=0, retries_exhausted=False, n_raw=15, n_after_dedupe=12,
    )


def test_outlook_and_summary_validators():
    stats = _sample_stats()
    narrative = build_deterministic_narrative({"role": "Data Analyst", "location": "Bangalore"}, stats)
    brief = assemble_market_brief(
        narrative=narrative, stats=stats, clarification_qa=[],
        retries=0, cache_hits=0, errors=[], assumptions=[], limitations=[], prompt_versions={"brief": "v1"},
    )
    data = brief.model_dump()

    bad_outlook = dict(data)
    bad_outlook["demand_level"] = {"label": "Easy to fill", "reason": "lots"}
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(bad_outlook)

    bad_summary = dict(data)
    bad_summary["summary"] = "Only one sentence."
    with pytest.raises(ValidationError):
        MarketBrief.model_validate(bad_summary)


def test_json_and_markdown_roundtrip():
    stats = _sample_stats()
    narrative = build_deterministic_narrative({"role": "Data Analyst", "location": "Bangalore"}, stats)
    brief = assemble_market_brief(
        narrative=narrative, stats=stats, clarification_qa=[],
        retries=0, cache_hits=1, errors=[], assumptions=[], limitations=[], prompt_versions={"brief": "v1"},
    )
    parsed = MarketBrief.model_validate(json.loads(to_json(brief)))
    assert parsed.recommendations.salary_band.currency == "INR"
    md = to_markdown(parsed)
    for heading in ("## Summary", "## Insights", "## Recommendations", "## Demand level", "## Run notes"):
        assert heading in md
    assert "based on 12 postings" in md


def test_number_guard_catches_invented_stats():
    stats = _sample_stats()
    allowed = allowed_numbers_from_stats(stats)
    assert find_ungrounded_numbers("Found 12 postings with median 955,000 INR.", allowed) == []
    assert find_ungrounded_numbers("Found 999 postings with median 42,000,000.", allowed) == ["999", "42,000,000"]


def test_demand_level_schema_permits_high_moderate_low():
    stats = _sample_stats()
    narrative = build_deterministic_narrative({"role": "Data Analyst", "location": "Bangalore"}, stats)
    brief = assemble_market_brief(
        narrative=narrative, stats=stats, clarification_qa=[],
        retries=0, cache_hits=0, errors=[], assumptions=[], limitations=[], prompt_versions={"write_brief": "v3"},
    )
    for lbl in ("High", "Moderate", "Low"):
        data = brief.model_dump()
        data["demand_level"]["label"] = lbl
        validated = MarketBrief.model_validate(data)
        assert validated.demand_level.label == lbl
