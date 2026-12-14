from app.analysis import compute_all_stats, compute_compensation_stats
from app.render import assemble_market_brief, build_deterministic_narrative, to_markdown
from app.schemas import MarketBrief


def test_explicit_hourly_and_monthly_normalised_while_predicted_kept_separate():
    postings = [
        {"id": "1", "title": "Analyst", "salary_min": 50, "salary_max": 50, "salary_period": "hourly", "salary_is_predicted": False},
        {"id": "2", "title": "Analyst", "salary_min": 8000, "salary_max": 8000, "salary_period": "monthly", "salary_is_predicted": False},
        {"id": "3", "title": "Analyst", "salary_min": 95000, "salary_max": 95000, "salary_is_predicted": True},
    ]
    comp = compute_compensation_stats(postings, "us")
    assert comp["n_hourly_normalised"] == 1
    assert comp["n_monthly_normalised"] == 1
    assert comp["n_disclosed"] == 2
    assert sorted([50 * 2080.0, 8000 * 12.0]) == [96000.0, 104000.0]
    assert comp["median"] == 100000.0
    assert comp["n_predicted_excluded"] == 1
    assert comp["predicted_reference_median"] == 95000.0


def test_evidence_links_and_market_snapshot_rendered():
    postings = [
        {
            "id": "p1", "title": "Senior Data Analyst", "company": "Acme", "description": "Remote SQL",
            "salary_min": 90000, "salary_max": 110000, "salary_is_predicted": False,
            "created": "2026-12-12T00:00:00Z", "redirect_url": "https://example.com/job/1",
        },
        {
            "id": "p2", "title": "Junior Analyst", "company": "Beta", "description": "Hybrid Python",
            "salary_min": None, "salary_max": None, "salary_is_predicted": False,
            "created": "2026-11-25T00:00:00Z", "redirect_url": "https://example.com/job/2",
        },
    ]
    stats = compute_all_stats(
        postings=postings,
        batch_results=[{"batch_index": 0, "skills_by_id": {"p1": ["SQL"], "p2": ["Python"]}}],
        country="us", retry_count=0, retries_exhausted=False, n_raw=2, n_after_dedupe=2,
    )
    brief = assemble_market_brief(
        narrative=build_deterministic_narrative({"role": "Data Analyst", "location": "Austin"}, stats),
        stats=stats, clarification_qa=[], retries=0, cache_hits=0, errors=[], assumptions=[], limitations=[], prompt_versions={},
    )
    MarketBrief.model_validate(brief.model_dump())
    assert len(brief.insights[0].evidence) == 2
    assert len(brief.insights[1].evidence) == 1
    assert brief.market_snapshot.remote_mix["remote"] == 1
    assert brief.market_snapshot.remote_mix["hybrid"] == 1
    md = to_markdown(brief)
    assert "## Market snapshot" in md
    assert "https://example.com/job/1" in md
    assert "<details><summary>Evidence" in md
