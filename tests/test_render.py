import re

from app.analysis import compute_all_stats
from app.render import (
    BANNED_PROSE_WORDS,
    allowed_numbers_from_stats,
    assemble_market_brief,
    build_deterministic_narrative,
    find_banned_interpretation_words,
    find_digits_in_prose,
    find_ungrounded_numbers,
    to_markdown,
)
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
                "description": "Seeking Backend Software Engineer experienced in Python, SQL, and cloud backend services.",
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
    assert band.is_indicative is True
    assert band.n_disclosed == 5
    assert "indicative (n < 10)" in band.basis
    assert "IQR of 5 employer-disclosed salaries" in band.basis
    assert "salariess" not in md
    assert "25.5-25.5 LPA" in md
    assert "25.5 LPA" in brief.insights[1].computed_line

    brief_10, md_10 = _build_brief_for_disclosed(10, 20)
    assert brief_10.recommendations.salary_band.is_indicative is False
    assert "indicative" not in brief_10.recommendations.salary_band.basis
    assert "25.5-25.5 LPA" in md_10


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
    assert brief.demand_level.label == "Low"
    assert "\n" not in brief.demand_level.reason
    assert brief.demand_level.reason.startswith("Insufficient evidence")
    assert "Low confidence" in brief.demand_level.reason
    assert brief.demand_level.reason.endswith("Based on posting volume only; does not measure candidate supply.")
    assert "Competitive means" not in brief.demand_level.reason
    assert "Demand rubric rated" not in brief.demand_level.reason


def test_derived_evidence_tags_reflect_actual_data():
    brief_full, md_full = _build_brief_for_disclosed(6, 12)
    # _build_brief_for_disclosed uses deterministic fallback (used_llm=False)
    for ins in brief_full.insights:
        assert ins.evidence_tags == ["Computed"]
        assert ins.computed_tag == "Computed"
        assert ins.interpretation_line is None
        assert ins.interpretation_tag is None
        assert ins.drawer_tag == "Observed"
        assert "Observed" not in ins.evidence_tags
    assert "[Observed]</summary>" in md_full
    assert "[Interpreted]" not in md_full

    # n_disclosed == 0 -> compensation still has Computed, no drawer Observed when evidence is empty
    stats_no_pay = compute_all_stats(
        postings=[{"id": "p1", "title": "Analyst", "company": "Co1", "description": "Seeking Data Analyst skilled in SQL, Python, and cloud data reporting.", "salary_is_predicted": False, "created": "2026-12-10T00:00:00Z"}],
        batch_results=[{"batch_index": 0, "skills_by_id": {"p1": ["SQL"]}}],
        country="in",
        retry_count=0,
        retries_exhausted=False,
        n_raw=1,
        n_after_dedupe=1,
        total_matches=1,
    )
    brief_no_pay = assemble_market_brief(
        narrative=BriefNarrative(
            summary="Demand exists locally. Disclosure is absent across listings.",
            insight_texts=[
                {"id": "demand", "statement": "Active demand is present."},
                {"id": "compensation", "statement": "Employers omitted pay figures."},
                {"id": "skills", "statement": "Core query skills appear in snippets."},
            ],
            recommended_job_title="Analyst",
            outlook_reason="Moderate employer interest.",
        ),
        stats=stats_no_pay,
        clarification_qa=[],
        retries=0,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=[],
        prompt_versions={"write_brief": "v2"},
        request={"role": "Analyst", "location": "Bangalore"},
        used_llm=True,
    )
    by_id = {i.id: i for i in brief_no_pay.insights}
    assert by_id["demand"].evidence_tags == ["Computed", "Interpreted"]
    assert by_id["demand"].computed_line.startswith("Found 1 relevant posting")
    assert by_id["demand"].computed_tag == "Computed"
    assert by_id["demand"].interpretation_line == "Active demand is present."
    assert by_id["demand"].interpretation_tag == "Interpreted"
    assert by_id["demand"].drawer_tag == "Observed"
    assert by_id["compensation"].evidence_tags == ["Computed", "Interpreted"]
    assert by_id["compensation"].drawer_tag is None
    assert by_id["skills"].evidence_tags == ["Computed", "Interpreted"]
    md_no_pay = to_markdown(brief_no_pay)
    assert "[Computed] Found 1 relevant posting" in md_no_pay
    assert "  - [Interpreted] Active demand is present." in md_no_pay
    assert "[Observed]</summary>" in md_no_pay

    # Zero postings -> no Computed/Interpreted/Observed tags anywhere
    stats_zero = compute_all_stats(
        postings=[], batch_results=[], country="us", retry_count=2, retries_exhausted=True, n_raw=0, n_after_dedupe=0, total_matches=0
    )
    brief_zero = assemble_market_brief(
        narrative=build_deterministic_narrative({"role": "Analyst", "location": "Nowhere"}, stats_zero),
        stats=stats_zero,
        clarification_qa=[],
        retries=2,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=["None"],
        prompt_versions={"write_brief": "v2"},
        used_llm=False,
    )
    for ins in brief_zero.insights:
        assert ins.evidence_tags == []
        assert ins.computed_tag is None
        assert ins.drawer_tag is None


def test_digit_guard_and_brief_numbers_match_stats():
    assert find_digits_in_prose("Employer demand is broad across sectors.") == []
    assert find_digits_in_prose("Found 99 postings with 15% lift.") == ["99", "15%"]

    brief_full, _ = _build_brief_for_disclosed(6, 12)
    postings = [
        {"id": f"p{i}", "title": "Analyst", "company": f"Co{i}", "description": "Seeking Data Analyst skilled in SQL, Python, and analytical dashboards.", "salary_min": 800000 + i * 50000, "salary_max": 900000 + i * 50000, "salary_is_predicted": False, "created": "2026-12-10T00:00:00Z"}
        for i in range(6)
    ]
    stats = compute_all_stats(
        postings=postings,
        batch_results=[{"batch_index": 0, "skills_by_id": {p["id"]: ["SQL"] for p in postings}}],
        country="in",
        retry_count=0,
        retries_exhausted=False,
        n_raw=10,
        n_after_dedupe=8,
        total_matches=25,
    )
    brief = assemble_market_brief(
        narrative=BriefNarrative(
            summary="Employer postings exist in Bangalore. Disclosed salaries cover only a subset of listings.",
            insight_texts=[
                {"id": "demand", "statement": "Multiple employers are hiring."},
                {"id": "compensation", "statement": "Annual pay disclosures cover multiple firms."},
                {"id": "skills", "statement": "Structured query tooling is named in snippets."},
            ],
            recommended_job_title="Analyst",
            outlook_reason="Multi-employer hiring activity.",
        ),
        stats=stats,
        clarification_qa=[],
        retries=0,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=[],
        prompt_versions={"write_brief": "v3"},
        request={"role": "Analyst", "location": "Bangalore"},
        used_llm=True,
    )
    allowed = allowed_numbers_from_stats(stats)
    all_prose = " ".join([brief.summary, brief.demand_level.reason, *(i.statement for i in brief.insights)])
    assert find_ungrounded_numbers(all_prose, allowed) == []
    assert brief_full.insights[0].n_postings == 12


def test_banned_trend_and_value_words_detected():
    for w in BANNED_PROSE_WORDS:
        hits = find_banned_interpretation_words(f"The market shows {w} across sectors.")
        assert w in hits
    assert find_banned_interpretation_words("Postings list Python and SQL across distinct employers.") == []


def test_alias_table_and_avg_snippet_rendered_in_markdown():
    long_desc = "Seeking Data Analyst proficient in PostgreSQL, Python, and SQL dashboards."
    postings = [
        {"id": f"p{i}", "title": "Analyst", "company": f"Co{i}", "description": long_desc, "salary_is_predicted": False, "created": "2026-12-10T00:00:00Z"}
        for i in range(2)
    ]
    stats = compute_all_stats(
        postings=postings,
        batch_results=[{"batch_index": 0, "skills_by_id": {"p0": ["postgres", "py"], "p1": ["sql"]}}],
        country="in",
        retry_count=0,
        retries_exhausted=False,
        n_raw=2,
        n_after_dedupe=2,
        total_matches=2,
    )
    brief = assemble_market_brief(
        narrative=build_deterministic_narrative({"role": "Data Analyst", "location": "Bangalore"}, stats),
        stats=stats,
        clarification_qa=[],
        retries=0,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=[],
        prompt_versions={"write_brief": "v3"},
    )
    md = to_markdown(brief)
    assert f"Avg snippet length:** {len(long_desc)} chars" in md
    assert "postgres -> PostgreSQL" in md
    assert "Skill alias / normalisation table" in md


def test_excluded_postings_drawer_rendered_in_markdown_and_nodes():
    stats = compute_all_stats(
        postings=[], batch_results=[], country="in",
        retry_count=0, retries_exhausted=False, n_raw=2, n_after_dedupe=1, total_matches=2,
    )
    stats["excluded"] = {
        "count": 2,
        "items": [
            {"id": "x1", "title": "Delivery Driver", "company": "Fleet", "reason": "unrelated title/snippet prefilter", "redirect_url": "https://example.com/x1"},
            {"id": "x2", "title": "Data Analyst", "company": "DupCo", "reason": "duplicate id", "redirect_url": None},
        ],
    }
    brief = assemble_market_brief(
        narrative=build_deterministic_narrative({"role": "Data Analyst", "location": "Bangalore"}, stats),
        stats=stats,
        clarification_qa=[],
        retries=0,
        cache_hits=0,
        errors=[],
        assumptions=[],
        limitations=["None"],
        prompt_versions={"write_brief": "v3"},
    )
    assert brief.run_notes.excluded_count == 2
    assert len(brief.run_notes.excluded_postings) == 2
    md = to_markdown(brief)
    assert "<details><summary>Excluded postings (2)</summary>" in md
    assert "Delivery Driver — Fleet: unrelated title/snippet prefilter" in md
