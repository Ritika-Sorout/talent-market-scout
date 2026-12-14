import httpx
import pytest
from langchain_core.messages import AIMessage
from pydantic import ValidationError

from app.config import MAX_PAGE
from app.nodes import make_nodes
from app.schemas import SearchJobsArgs
from app.tools import AdzunaClient, validate_search_args


class _FixedToolLLM:
    def bind_tools(self, _tools):
        class _Runner:
            def invoke(self, _msgs):
                return AIMessage(
                    content="",
                    tool_calls=[
                        {
                            "name": "search_jobs",
                            "args": {"what": "Data Analyst", "where": "Bangalore", "country": "in", "page": 1, "results_per_page": 50},
                            "id": "call-1",
                        }
                    ],
                )
        return _Runner()

    def with_structured_output(self, _schema):
        raise AssertionError("Not expected in fetch_postings test")


def _mk_page_rows(page: int, count: int) -> list[dict]:
    return [
        {
            "id": f"p-{page}-{i}",
            "title": "Data Analyst",
            "company": {"display_name": f"Co{page}-{i}"},
            "location": {"display_name": "Bangalore"},
            "description": "SQL and Python",
            "salary_is_predicted": "0",
            "created": "2026-12-10T00:00:00Z",
        }
        for i in range(count)
    ]


def test_fetch_postings_paginates_up_to_3_pages():
    pages_seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        page = int(req.url.path.rstrip("/").split("/")[-1])
        pages_seen.append(page)
        n = 50 if page in (1, 2) else 25
        return httpx.Response(200, json={"count": 180, "results": _mk_page_rows(page, n)})

    client = AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    nodes = make_nodes(lambda _r: _FixedToolLLM(), client)
    out = nodes["fetch_postings"]({"search_plan": {"title_variants": ["Data Analyst"], "where": "Bangalore", "country": "in", "max_days_old": 30}, "request": {"role": "Data Analyst"}})

    assert pages_seen == [1, 2, 3]
    assert len(out["raw_postings"]) == 125
    assert [e["total_matches"] for e in out["fetch_log"]] == [180, 180, 180]


def test_fetch_postings_stops_early_when_page_under_rpp():
    pages_seen = []

    def handler(req: httpx.Request) -> httpx.Response:
        page = int(req.url.path.rstrip("/").split("/")[-1])
        pages_seen.append(page)
        n = 50 if page == 1 else 12
        return httpx.Response(200, json={"count": 180, "results": _mk_page_rows(page, n)})

    client = AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    nodes = make_nodes(lambda _r: _FixedToolLLM(), client)
    out = nodes["fetch_postings"]({"search_plan": {"title_variants": ["Data Analyst"], "where": "Bangalore", "country": "in", "max_days_old": 30}, "request": {"role": "Data Analyst"}})

    assert pages_seen == [1, 2]
    assert len(out["raw_postings"]) == 62


def test_page_validation_limit_matches_max_3():
    assert MAX_PAGE == 3
    with pytest.raises(ValidationError):
        SearchJobsArgs(what="Data Analyst", country="in", page=4)
    clean, err, _notes = validate_search_args({"what": "Data Analyst", "country": "in", "page": 3}, forced_country="in")
    assert err is None and clean is not None and clean.page == 3


def test_compute_stats_uses_final_query_total_matches():
    nodes = make_nodes(lambda _r: _FixedToolLLM(), AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0))
    state = {
        "request": {"role": "Data Analyst", "country": "in"},
        "raw_postings": _mk_page_rows(1, 5),
        "postings": _mk_page_rows(1, 5),
        "batch_results": [{"batch_index": 0, "skills_by_id": {f"p-1-{i}": ["SQL"] for i in range(5)}}],
        "fetch_log": [
            {"country": "in", "what": "Old Broad Query", "where": "Bangalore", "page": 1, "status": 200, "count": 2, "total_matches": 500},
            {"country": "in", "what": "Final Specific Query", "where": "Bangalore", "page": 1, "status": 200, "count": 5, "total_matches": 45},
            {"country": "in", "what": "Final Specific Query", "where": "Bangalore", "page": 2, "status": 200, "count": 0, "total_matches": 45},
        ],
        "retry_count": 1,
    }
    res = nodes["compute_stats"](state)
    assert res["stats"]["counts"]["total_matches"] == 45


def test_failure_paths_record_assumptions_and_limitations():
    class _FailingLLM:
        def bind_tools(self, _tools):
            class _Runner:
                def invoke(self, _msgs):
                    raise RuntimeError("tool LLM down")
            return _Runner()

        def with_structured_output(self, _schema):
            class _Runner:
                def invoke(self, _prompt):
                    raise RuntimeError("structured LLM down")
            return _Runner()

    def failing_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(500, json={"error": "server error"})

    client = AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0, client=httpx.Client(transport=httpx.MockTransport(failing_handler)))
    nodes = make_nodes(lambda _r: _FailingLLM(), client)

    intake_out = nodes["intake"]({"raw_request": "Data Analyst, Bangalore"})
    assert intake_out["errors"] and intake_out["assumptions"]

    clarity_out = nodes["assess_clarity"]({"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst"}})
    assert clarity_out["assumptions"]

    plan_out = nodes["plan_search"]({"raw_request": "Data Analyst, Bangalore", "request": {"role": "Data Analyst", "country": "in"}})
    assert plan_out["errors"] and plan_out["assumptions"]

    fetch_out = nodes["fetch_postings"]({"search_plan": plan_out["search_plan"], "request": {"role": "Data Analyst"}})
    assert fetch_out["errors"] and fetch_out["assumptions"] and fetch_out["limitations"]

    rel_out = nodes["dedupe_and_validate"](
        {
            "raw_postings": [
                {"id": "1", "title": "Data Analyst", "company": "Co", "location": "Bangalore", "created": "2026-12-10T00:00:00Z"},
                {"id": "", "title": ""},
            ],
            "search_plan": plan_out["search_plan"],
            "request": {"role": "Data Analyst"},
            "retry_count": 0,
        }
    )
    assert rel_out["errors"] and rel_out["assumptions"]

    stats_out = nodes["compute_stats"]({"raw_postings": [], "postings": [], "request": {"role": "Data Analyst", "country": "in"}, "retry_count": 0})
    assert any("No relevant postings remained" in l for l in stats_out["limitations"])

    stats_rel = nodes["compute_stats"]({
        "raw_postings": _mk_page_rows(1, 2),
        "postings": _mk_page_rows(1, 2),
        "batch_results": [{"batch_index": 0, "skills_by_id": {"p-1-0": ["SQL"]}}],
        "request": {"role": "Data Analyst", "country": "in"},
        "retry_count": 0,
    })
    assert any("selection bias" in l.lower() for l in stats_rel["limitations"])


def test_structural_and_unintelligible_gibberish_routing():
    from langgraph.types import Command
    from app.graph import build_graph, route_after_merge
    from app.schemas import ClarityAssessment, HiringRequest, MergedRequest

    assert route_after_merge({"request": {"unusable": True}, "needs_more_clarification": True, "clarification_rounds": 1}) == "unmapped"
    assert route_after_merge({"request": {"unusable": False, "unmapped_market": False}, "needs_more_clarification": False}) == "plan_search"

    clarity_calls = []

    class _GibberishLLM:
        def bind_tools(self, _t):
            raise AssertionError("Tools must not run on unusable requests")

        def with_structured_output(self, schema):
            class _R:
                def invoke(self, _p):
                    if schema is HiringRequest:
                        return HiringRequest(role="asdfgh", location="nowhere", country=None)
                    if schema is ClarityAssessment:
                        clarity_calls.append(1)
                        return ClarityAssessment(is_clear=False, unintelligible=True, reasons=["gibberish"], questions=["Enter a valid role and location."])
                    if schema is MergedRequest:
                        return MergedRequest(request=HiringRequest(role="asdfgh", location="anywhere", country=None), assumptions=["User did not clarify."])
                    raise AssertionError(f"Unexpected schema {schema}")
            return _R()

    class _NeverJobs:
        def search(self, **_kw):
            raise AssertionError("Adzuna must not be called on unusable requests")

    # 1) Structural failure ("!!!") skips clarity LLM call cleanly
    app = build_graph(llm_factory=lambda _r: _GibberishLLM(), jobs_client=_NeverJobs(), enable_plan_approval=False)
    paused1 = app.invoke({"raw_request": "!!!"}, {"configurable": {"thread_id": "t-bang"}})
    assert "__interrupt__" in paused1
    assert len(clarity_calls) == 0
    res1 = app.invoke(Command(resume=["!!!"]), {"configurable": {"thread_id": "t-bang"}})
    assert res1["request"]["unusable"] is True
    assert res1.get("retry_count", 0) == 0  # retry_count is NOT overloaded
    assert res1["brief"]["demand_level"]["label"] == "Low"
    assert res1["brief"]["demand_level"]["reason"].startswith("Insufficient evidence")

    # 2) LLM unintelligible flag ("asdfgh, nowhere") -> unmapped path without overloading retry_count or slow write_brief LLM
    paused2 = app.invoke({"raw_request": "asdfgh, nowhere"}, {"configurable": {"thread_id": "t-gib"}})
    assert "__interrupt__" in paused2
    assert len(clarity_calls) == 1
    res2 = app.invoke(Command(resume=["anywhere"]), {"configurable": {"thread_id": "t-gib"}})
    assert res2["request"]["unusable"] is True
    assert res2.get("retry_count", 0) == 0
    assert any("unintelligible" in l.lower() for l in res2["limitations"])
    assert res2["brief"]["demand_level"]["label"] == "Low"
    assert res2["brief"]["demand_level"]["reason"].startswith("Insufficient evidence")


def test_node_metrics_track_duration_ms_and_llm_calls():
    from app.graph import build_graph
    from app.schemas import BatchSkillsOutput, BriefNarrative, ClarityAssessment, HiringRequest, PostingRelevance, PostingSkills, RelevanceBatch, SearchPlan

    class _CountingStub:
        def bind_tools(self, _t):
            class _R:
                def invoke(self, _m):
                    from langchain_core.messages import AIMessage
                    return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "country": "in", "page": 1}, "id": "c1"}])
            return _R()

        def with_structured_output(self, schema):
            class _R:
                def invoke(self, prompt):
                    import json, re
                    if schema is HiringRequest:
                        return HiringRequest(role="Data Analyst", location="Bangalore", country="in")
                    if schema is ClarityAssessment:
                        return ClarityAssessment(is_clear=True, reasons=["clear"], questions=[])
                    if schema is SearchPlan:
                        return SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in")
                    if schema is RelevanceBatch:
                        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
                        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])
                    if schema is BatchSkillsOutput:
                        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
                        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["SQL"]) for x in items])
                    if schema is BriefNarrative:
                        return BriefNarrative(
                            summary="Employers posted listings in Bangalore. Disclosed pay covers only part of postings.",
                            insight_texts=[
                                {"id": "demand", "statement": "Multiple employers posted openings."},
                                {"id": "compensation", "statement": "Disclosed annual pay is available."},
                                {"id": "skills", "statement": "Querying skills appear in snippets."},
                            ],
                            recommended_job_title="Data Analyst",
                            outlook_reason="Postings span multiple hiring teams.",
                        )
                    raise AssertionError(schema)
            return _R()

    class _Jobs:
        def search(self, **_kw):
            rows = _mk_page_rows(1, 5)
            return {"status": "ok", "count": 5, "postings": rows, "log": {"status": 200, "count": 5, "total_matches": 5}}

    app = build_graph(llm_factory=lambda _r: _CountingStub(), jobs_client=_Jobs(), enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-metrics"}})
    by_node = {m["node"]: m for m in out["node_metrics"]}
    assert by_node["intake"]["llm_calls"] == 1
    assert by_node["assess_clarity"]["llm_calls"] == 1
    assert by_node["fetch_postings"]["llm_calls"] == 1
    assert by_node["compute_stats"]["llm_calls"] == 0
    assert by_node["render_outputs"]["llm_calls"] == 0
    assert by_node["write_brief"]["llm_calls"] == 1
    assert all("duration_ms" in m and "llm_calls" in m for m in out["node_metrics"])
