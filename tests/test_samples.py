import json
from pathlib import Path
from app.config import MIN_DISCLOSED
from app.schemas import MarketBrief


def test_committed_samples_validate_and_have_required_sections():
    for name, expect_qa in [("clear_request", False), ("ambiguous_request", True)]:
        jpath = Path("samples") / f"{name}.json"
        mpath = Path("samples") / f"{name}.md"
        assert jpath.exists() and mpath.exists()

        brief = MarketBrief.model_validate(json.loads(jpath.read_text()))
        if expect_qa:
            assert len(brief.run_notes.clarification) >= 1
        else:
            assert brief.run_notes.clarification == []

        band = brief.recommendations.salary_band
        if band.n_disclosed < MIN_DISCLOSED:
            assert band.low is None and band.high is None
            assert band.has_band is False

        md = mpath.read_text()
        for heading in ("## Summary", "## Insights", "## Recommendations", "## Hiring outlook", "## Run notes"):
            assert heading in md
        if expect_qa:
            assert "## Clarification (before the brief)" in md
        for insight in brief.insights:
            assert f"[{insight.confidence}]" in md
            unit = "posting" if insight.n_postings == 1 else "postings"
            assert f"based on {insight.n_postings} {unit}" in md
            if brief.run_notes.postings_relevant > 0:
                assert len(insight.evidence_tags) >= 1
