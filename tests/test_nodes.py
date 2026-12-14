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
