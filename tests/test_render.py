import re

from app.analysis import compute_all_stats
from app.render import assemble_market_brief, build_deterministic_narrative, to_markdown
from app.schemas import BriefNarrative


def _build_brief_for_disclosed(n_disclosed: int, n_total: int, *, n_predicted: int = 0, raw_float_prose: bool = False):
    postings = []
    for i in range(n_total):
        is_disc = i < n_disclosed
        is_pred = (not is_disc) and (i < n_disclosed + n_predicted)
        postings.append(
            {
                "id": f"p{i}",
                "title": "Backend Software Engineer",
                "company": f"Co{i}",
                "location": "Bangalore",
                "description": "Python SQL",
                "salary_min": 2550000.0 if (is_disc or is_pred) else None,
                "salary_max": 2550000.0 if (is_disc or is_pred) else None,
                "salary_is_predicted": is_pred,
                "created": "2026-12-10T00:00:00Z",
            }
        )
    batches = [{"batch_index": 0, "skills_by_id": {p["id"]: ["Python", "SQL"] for p in postings}}]
    stats = compute_all_stats(
        postings=postings,
        batch_results=batches,
        country="in",
        retry_count=0,
        retries_exhausted=False,
        n_raw=n_total,
        n_after_dedupe=n_total,
    )
    if raw_float_prose:
        narrative = BriefNarrative(
            summary="Found 41 postings. Employer disclosure share is 0.024.",
            insight_texts=[
                {"id": "demand", "statement": "41 postings found with 0.78 diversity."},
                {"id": "compensation", "statement": "1 disclosed posting gives 0.024 share and median 2550000.0 INR."},
                {"id": "skills", "statement": "Python appears at 0.268 share."},
            ],
            recommended_job_title="Backend Software Engineer",
            outlook_reason="Posting volume only.",
        )
    else:
        narrative = build_deterministic_narrative({"role": "Backend Software Engineer", "location": "Bangalore"}, stats)
    brief = assemble_market_brief(
        narrative=narrative,
        stats=stats,
        clarification_qa=[],
        retries=0,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=[],
        prompt_versions={"write_brief": "v1"},
    )
    return brief, to_markdown(brief)


def test_below_min_disclosed_suppresses_band_and_formats_2_4_pct():
    brief, md = _build_brief_for_disclosed(1, 41, n_predicted=10, raw_float_prose=True)
    band = brief.recommendations.salary_band
    assert band.low is None
    assert band.high is None
    assert band.has_band is False
    assert band.basis == "Insufficient disclosure (1 of 41 postings, 2.4%)"
    assert "No band recommended — Insufficient disclosure (1 of 41 postings, 2.4%)" in md
    assert "2550000.0" not in md
    assert "2,550,000" in md
    assert "2.4%" in md
    assert "0.024" not in md
    assert "based on 1 posting)" in md
    assert re.search(r"\b1\s+postings\b", md) is None


def test_five_disclosed_shows_band_and_excludes_predicted():
    brief, md = _build_brief_for_disclosed(5, 20, n_predicted=10)
    band = brief.recommendations.salary_band
    assert band.low is not None and band.high is not None
    assert band.has_band is True
    assert band.n_disclosed == 5
    assert "IQR of 5 employer-disclosed salaries" in band.basis
    assert "2,550,000-2,550,000 INR per year" in md


def test_total_matches_vs_sampled_vs_relevant_rendered():
    postings = [
        {
            "id": f"p{i}",
            "title": "Data Analyst",
            "company": f"Co{i}",
            "location": "Bangalore",
            "description": "Python SQL",
            "salary_min": None,
            "salary_max": None,
            "salary_is_predicted": False,
            "created": "2026-12-10T00:00:00Z",
        }
        for i in range(120)
    ]
    batches = [{"batch_index": 0, "skills_by_id": {p["id"]: ["Python", "SQL"] for p in postings}}]
    stats = compute_all_stats(
        postings=postings,
        batch_results=batches,
        country="in",
        retry_count=0,
        retries_exhausted=False,
        n_raw=125,
        n_after_dedupe=122,
        total_matches=180,
    )
    narrative = build_deterministic_narrative({"role": "Data Analyst", "location": "Bangalore"}, stats)
    brief = assemble_market_brief(
        narrative=narrative,
        stats=stats,
        clarification_qa=[],
        retries=0,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=[],
        prompt_versions={"write_brief": "v1"},
    )
    md = to_markdown(brief)
    assert brief.run_notes.total_matches == 180
    assert "180 total matches, 125 sampled, 120 relevant" in brief.summary
    assert "180 total matches, 125 sampled, 120 relevant" in md
    assert "within 30 days" not in brief.insights[0].statement.lower()
    assert "in the past 7 days" in brief.insights[0].statement


def test_zero_posting_outlook_reason_and_supply_caveat():
    stats = compute_all_stats(
        postings=[],
        batch_results=[],
        country="us",
        retry_count=2,
        retries_exhausted=True,
        n_raw=0,
        n_after_dedupe=0,
        total_matches=0,
    )
    narrative = build_deterministic_narrative({"role": "Engineer", "location": "Nowhere"}, stats)
    brief = assemble_market_brief(
        narrative=narrative,
        stats=stats,
        clarification_qa=[],
        retries=2,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=["No postings found."],
        prompt_versions={"write_brief": "v1"},
    )
    assert brief.hiring_outlook.label == "Competitive"
    assert "\n" not in brief.hiring_outlook.reason
    assert brief.hiring_outlook.reason.startswith("Insufficient evidence")
    assert "Low confidence" in brief.hiring_outlook.reason
    assert brief.hiring_outlook.reason.endswith("Based on posting volume only; does not measure candidate supply.")
