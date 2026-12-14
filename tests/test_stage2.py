import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command
from app.graph import build_graph
from app.schemas import (
    BatchSkillsOutput,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    MergedRequest,
    PostingRelevance,
    RelevanceBatch,
    SearchPlan,
)
from app.tools import AdzunaClient


class _StructuredStub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, prompt):
        return self._fn(prompt) if callable(self._fn) else self._fn


class _ToolsStub:
    def __init__(self, tool_calls):
        self._tool_calls = tool_calls

    def invoke(self, _messages):
        return AIMessage(content="", tool_calls=self._tool_calls)


class _LLMStub:
    def __init__(self, responses: dict, tool_calls: list[dict] | None = None):
        self._responses = responses
        self._tool_calls = tool_calls if tool_calls is not None else [
            {"name": "search_jobs", "args": {"what": "Data Analyst", "country": "in", "page": 1}, "id": "c1"}
        ]

    def with_structured_output(self, schema):
        if schema in self._responses:
            return _StructuredStub(self._responses[schema])
        if schema is BatchSkillsOutput:
            return _StructuredStub(BatchSkillsOutput(items=[]))
        if schema is BriefNarrative:
            return _StructuredStub(BriefNarrative(
                summary="Stub market summary sentence one. Stub market summary sentence two.",
                insight_texts=[
                    {"id": "demand", "statement": "Demand stub."},
                    {"id": "compensation", "statement": "Pay stub."},
                    {"id": "skills", "statement": "Skills stub."},
                ],
                recommended_job_title="Analyst",
                outlook_reason="Competitive stub.",
            ))
        raise KeyError(schema)

    def bind_tools(self, _tools):
        return _ToolsStub(self._tool_calls)


class _SequenceJobsStub:
    def __init__(self, counts_per_call: list[int]):
        self.counts = counts_per_call
        self.calls = []
        self._offset = 0

    def search(self, **kwargs):
        idx = min(len(self.calls), len(self.counts) - 1)
        n = self.counts[idx]
        self.calls.append(kwargs)
        postings = [
            {
                "id": f"p{self._offset + i}",
                "title": kwargs["what"],
                "company": f"Co{self._offset + i}",
                "location": "Bangalore",
                "description": kwargs["what"],
                "salary_is_predicted": False,
            }
            for i in range(n)
        ]
        self._offset += n
        return {"status": "ok", "count": n, "postings": postings, "log": {"status": 200, "count": n}}


def _base_responses(n_ids: int = 40):
    return {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=True, reasons=["clear"], questions=[]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in"),
        RelevanceBatch: lambda _p: RelevanceBatch(
            verdicts=[PostingRelevance(id=f"p{i}", verdict="relevant", reason="match") for i in range(n_ids)]
        ),
    }


def test_insufficient_results_trigger_broadening():
    jobs = _SequenceJobsStub([5, 18])
    app = build_graph(llm_factory=lambda _r: _LLMStub(_base_responses()), jobs_client=jobs, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-broaden-1"}})
    assert out["retry_count"] == 1
    assert len(jobs.calls) == 2
    assert out["relevant_count"] >= 15


def test_broadening_stops_after_2_retries():
    jobs = _SequenceJobsStub([2, 2, 2, 2])
    app = build_graph(llm_factory=lambda _r: _LLMStub(_base_responses()), jobs_client=jobs, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Niche Analyst, SmallTown"}, {"configurable": {"thread_id": "t-cap"}})
    assert out["retry_count"] == 2
    assert len(jobs.calls) == 3  # 1 initial + 2 retries
    assert any("2 broadening retries" in lim for lim in out["limitations"])


def test_malformed_response_handled_gracefully():
    def handler(_req):
        return httpx.Response(200, content=b"{not-valid-json")

    client = AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    app = build_graph(llm_factory=lambda _r: _LLMStub(_base_responses()), jobs_client=client, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-malformed"}})
    assert out["relevant_count"] == 0
    assert len(out["errors"]) >= 1
    assert len(out["fetch_log"]) == 3


def test_empty_response_routes_to_broaden_and_records_limitation():
    def handler(_req):
        return httpx.Response(200, json={"count": 0, "results": []})

    client = AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    app = build_graph(llm_factory=lambda _r: _LLMStub(_base_responses()), jobs_client=client, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-empty"}})
    assert out["retry_count"] == 2
    assert out["relevant_count"] == 0
    assert len(out["fetch_log"]) == 3
    assert len(out["limitations"]) >= 1


def test_invalid_tool_args_rejected_and_logged():
    bad_calls = [
        {"name": "search_jobs", "args": {"what": "Data Analyst", "country": "xx", "page": 99, "results_per_page": 500}, "id": "bad1"}
    ]
    jobs = _SequenceJobsStub([20])
    app = build_graph(llm_factory=lambda _r: _LLMStub(_base_responses(), tool_calls=bad_calls), jobs_client=jobs, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-bad-args"}})
    assert any("Invalid search_jobs arguments" in e for e in out["errors"])
    assert any("deterministic default search" in a for a in out["assumptions"])
    assert len(jobs.calls) == 1
    assert jobs.calls[0]["country"] == "in"  # fallback enforced market country


def test_interrupt_rerun_safety_zero_fetch_during_clarify():
    responses = {
        HiringRequest: HiringRequest(role="Engineer", location="Texas", country="us"),
        ClarityAssessment: ClarityAssessment(is_clear=False, reasons=["broad"], questions=["Which discipline?"]),
        MergedRequest: MergedRequest(
            request=HiringRequest(role="Software Engineer", location="Austin, Texas", country="us"), assumptions=[]
        ),
        SearchPlan: SearchPlan(title_variants=["Software Engineer"], where="Austin, Texas", country="us"),
        RelevanceBatch: lambda _p: RelevanceBatch(
            verdicts=[PostingRelevance(id=f"p{i}", verdict="relevant", reason="match") for i in range(20)]
        ),
    }
    jobs = _SequenceJobsStub([20])
    llm = _LLMStub(responses, tool_calls=[{"name": "search_jobs", "args": {"what": "Software Engineer", "country": "us", "page": 1}, "id": "c1"}])
    app = build_graph(llm_factory=lambda _r: llm, jobs_client=jobs, enable_plan_approval=False)

    cfg = {"configurable": {"thread_id": "t-safe"}}
    paused = app.invoke({"raw_request": "Engineer, Texas"}, cfg)
    assert "__interrupt__" in paused
    assert len(jobs.calls) == 0

    resumed = app.invoke(Command(resume=["Software Engineer"]), cfg)
    assert "__interrupt__" not in resumed
    assert len(jobs.calls) == 1
