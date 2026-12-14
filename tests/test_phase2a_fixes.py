from langgraph.types import Command
from app.analysis import compute_demand_stats
from app.graph import build_graph
from app.render import assemble_market_brief, build_deterministic_narrative, to_markdown
from app.schemas import BriefNarrative, ClarityAssessment, HiringRequest, MarketBrief, MergedRequest


class _Stub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, p):
        return self._fn(p) if callable(self._fn) else self._fn


class _LLM:
    def __init__(self, handlers):
        self._h = handlers

    def with_structured_output(self, schema):
        return _Stub(self._h[schema])

    def bind_tools(self, _tools):
        raise AssertionError("Should not reach bind_tools when market is unmapped")


class _FailIfCalledJobs:
    def search(self, **_kw):
        raise AssertionError("Jobs API must not be called for unmapped market")


def test_unmapped_market_after_clarification_skips_fetch_and_reports_limitation():
    handlers = {
        HiringRequest: HiringRequest(role="asdfgh", location="nowhere", country=None),
        ClarityAssessment: ClarityAssessment(is_clear=False, reasons=["unclear"], questions=["Which city and country?"]),
        MergedRequest: MergedRequest(
            request=HiringRequest(role="asdfgh", location="anywhere", country=None),
            assumptions=["User answered 'anywhere'; no supported country resolved."],
        ),
        BriefNarrative: lambda _p: BriefNarrative(
            summary="No supported country was resolved for this search. Please specify a supported market.",
            insight_texts=[
                {"id": "demand", "statement": "0 relevant postings retrieved."},
                {"id": "compensation", "statement": "0 disclosed salaries."},
                {"id": "skills", "statement": "0 analysed postings."},
            ],
            recommended_job_title="asdfgh",
            outlook_reason="Unmapped market; 0 postings analysed.",
        ),
    }
    app = build_graph(llm_factory=lambda _r: _LLM(handlers), jobs_client=_FailIfCalledJobs(), enable_plan_approval=False)
    cfg = {"configurable": {"thread_id": "t-unmapped"}}
    paused = app.invoke({"raw_request": "asdfgh, nowhere"}, cfg)
    assert "__interrupt__" in paused

    out = app.invoke(Command(resume=["anywhere"]), cfg)
    brief = MarketBrief.model_validate(out["brief"])
    assert brief.recommendations.salary_band.currency is None
    assert any("supported Adzuna country" in lim for lim in brief.run_notes.limitations)


def test_markdown_uses_per_year_and_rounded_ratios():
    stats = {
        "counts": {"raw": 10, "after_dedupe": 10, "relevant": 7, "analysed": 7, "with_description": 7},
        "demand": compute_demand_stats([{"id": f"p{i}", "company": f"Co{i}", "created": "2026-12-10T00:00:00Z"} for i in range(7)]),
        "compensation": {"currency": "USD", "period": "annual", "n_relevant": 7, "n_disclosed": 7, "disclosure_share": 1.0,
                         "n_predicted_excluded": 0, "n_hourly_excluded": 0, "n_mixed_currency_excluded": 0, "n_missing": 0,
                         "min": 80000.0, "max": 120000.0, "median": 100000.0, "q1": 90000.0, "q3": 110000.0, "iqr": 20000.0},
        "skills": {"n_analysed": 7, "failed_batches": 0, "total_batches": 1, "top_skills": [{"skill": "SQL", "count": 7, "share": 1.0}]},
        "confidence": {"demand": "Low", "compensation": "Low", "skills": "Low", "outlook": "Low"},
        "demand_level": {"label": "Moderate", "reason": "1 relevant posting.", "score": 1, "signals": []},
    }
    assert stats["demand"]["employer_diversity"] == 1.0
    brief = assemble_market_brief(
        narrative=build_deterministic_narrative({"role": "Analyst", "location": "Austin"}, stats),
        stats=stats, clarification_qa=[], retries=0, cache_hits=0, errors=[], assumptions=[], limitations=[], prompt_versions={},
    )
    md = to_markdown(brief)
    assert "USD per year" in md
    assert "per annual" not in md
