import json
import re
import httpx
from langchain_core.messages import AIMessage
from langgraph.types import Command
from pydantic import ValidationError

from app.graph import build_graph
from app.schemas import (
    BatchSkillsOutput,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    MarketBrief,
    MergedRequest,
    PostingRelevance,
    PostingSkills,
    RelevanceBatch,
    SearchPlan,
)
from app.tools import AdzunaClient


class _FnStub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, prompt):
        return self._fn(prompt) if callable(self._fn) else self._fn


class _ToolsStub:
    def invoke(self, _messages):
        return AIMessage(
            content="",
            tool_calls=[{"name": "search_jobs", "args": {"what": "Software Engineer", "country": "us", "page": 1}, "id": "c1"}],
        )


class _LLMStub:
    def __init__(self, handlers: dict):
        self._handlers = handlers

    def with_structured_output(self, schema):
        return _FnStub(self._handlers[schema])

    def bind_tools(self, _tools):
        return _ToolsStub()


class _FixedJobsStub:
    def __init__(self, postings):
        self._postings = postings

    def search(self, **_kwargs):
        return {"status": "ok", "count": len(self._postings), "postings": self._postings, "log": {"status": 200, "count": len(self._postings)}}


def _make_postings(n: int = 16, *, all_predicted: bool = False):
    return [
        {
            "id": f"p{i}",
            "title": "Software Engineer",
            "company": f"Co{i}",
            "location": "Austin",
            "description": "Python SQL",
            "salary_min": 100000,
            "salary_max": 120000,
            "salary_is_predicted": all_predicted,
            "created": "2026-12-10T00:00:00Z",
        }
        for i in range(n)
    ]


def _default_handlers(brief_handler):
    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["Python", "SQL"]) for x in items])

    return {
        HiringRequest: HiringRequest(role="Engineer", location="Texas", country="us"),
        ClarityAssessment: ClarityAssessment(is_clear=False, reasons=["broad"], questions=["Which engineering role?", "Which city?"]),
        MergedRequest: MergedRequest(
            request=HiringRequest(role="Software Engineer", location="Texas", country="us"),
            assumptions=["Assumed Software Engineer and whole state of Texas after vague reply."],
        ),
        SearchPlan: SearchPlan(title_variants=["Software Engineer"], where="Texas", country="us"),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: brief_handler,
    }


def test_vague_clarification_answer_completes_without_infinite_pause():
    valid_brief = BriefNarrative(
        summary="Retrieved 16 Software Engineer postings across Texas. Disclosed salaries are available.",
        insight_texts=[
            {"id": "demand", "statement": "Found 16 postings across 16 employers."},
            {"id": "compensation", "statement": "Disclosed annual USD median is 110,000."},
            {"id": "skills", "statement": "Python appears in 16 postings."},
        ],
        recommended_job_title="Software Engineer",
        outlook_reason="16 postings indicate Favourable conditions.",
    )
    app = build_graph(
        llm_factory=lambda _r: _LLMStub(_default_handlers(valid_brief)),
        jobs_client=_FixedJobsStub(_make_postings(16)), enable_plan_approval=False,
    )
    cfg = {"configurable": {"thread_id": "t-vague"}}
    paused = app.invoke({"raw_request": "Engineer, Texas"}, cfg)
    assert "__interrupt__" in paused

    out = app.invoke(Command(resume=["idk", ""]), cfg)
    assert "__interrupt__" not in out
    assert any("Assumed Software Engineer" in a for a in out["assumptions"])
    MarketBrief.model_validate(out["brief"])


def test_invalid_brief_retries_then_succeeds_and_always_invalid_falls_back():
    attempts = {"n": 0}

    def _flaky_brief(_prompt):
        attempts["n"] += 1
        if attempts["n"] <= 2:
            raise ValidationError.from_exception_data("BriefNarrative", [])
        return BriefNarrative(
            summary="Retrieved 16 postings for Data Analyst. Evidence is directional.",
            insight_texts=[
                {"id": "demand", "statement": "Found 16 relevant postings."},
                {"id": "compensation", "statement": "Disclosed annual USD median is 110,000."},
                {"id": "skills", "statement": "Python appears in 16 postings."},
            ],
            recommended_job_title="Data Analyst",
            outlook_reason="16 postings found.",
        )

    handlers = _default_handlers(_flaky_brief)
    handlers[ClarityAssessment] = ClarityAssessment(is_clear=True, reasons=["clear"], questions=[])
    app = build_graph(llm_factory=lambda _r: _LLMStub(handlers), jobs_client=_FixedJobsStub(_make_postings(16)), enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Austin"}, {"configurable": {"thread_id": "t-retry-ok"}})
    assert attempts["n"] == 3
    MarketBrief.model_validate(out["brief"])

    def _always_bad(_prompt):
        raise ValidationError.from_exception_data("BriefNarrative", [])

    handlers[BriefNarrative] = _always_bad
    app2 = build_graph(llm_factory=lambda _r: _LLMStub(handlers), jobs_client=_FixedJobsStub(_make_postings(16, all_predicted=True)), enable_plan_approval=False)
    out2 = app2.invoke({"raw_request": "Data Analyst, Austin"}, {"configurable": {"thread_id": "t-always-bad"}})
    brief = MarketBrief.model_validate(out2["brief"])
    assert brief.recommendations.salary_band.low is None
    assert brief.insights[1].n_postings == 0
    assert any("deterministic fallback" in e for e in out2["errors"])


def test_api_timeout_produces_valid_fallback_brief():
    def handler(_req):
        raise httpx.ReadTimeout("timed out")

    client = AdzunaClient(app_id="x", app_key="y", cache_ttl_s=0, client=httpx.Client(transport=httpx.MockTransport(handler)))
    handlers = _default_handlers(lambda _p: None)
    handlers[ClarityAssessment] = ClarityAssessment(is_clear=True, reasons=["clear"], questions=[])
    app = build_graph(llm_factory=lambda _r: _LLMStub(handlers), jobs_client=client, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Austin"}, {"configurable": {"thread_id": "t-timeout"}})
    brief = MarketBrief.model_validate(out["brief"])
    assert brief.hiring_outlook.label in ("Favourable", "Competitive", "Hard to fill")
    assert len(out["errors"]) >= 1
    assert "## Run notes" in out["markdown"]


def test_rate_limit_429_honours_retry_after_and_auth_does_not_retry():
    sleeps = []
    calls = {"n": 0}

    def handler_429_then_ok(_req):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(429, headers={"Retry-After": "3"})
        if calls["n"] == 2:
            return httpx.Response(429)  # no Retry-After -> exponential backoff
        return httpx.Response(200, json={"count": 1, "results": [{"id": "1", "title": "Data Analyst", "salary_is_predicted": "0"}]})

    c1 = AdzunaClient(
        app_id="x", app_key="y", cache_ttl_s=0, max_http_retries=2, sleep_fn=sleeps.append,
        client=httpx.Client(transport=httpx.MockTransport(handler_429_then_ok)),
    )
    out = c1.search(country="in", what="Data Analyst")
    assert out["status"] == "ok"
    assert sleeps == [3.0, 2.0]

    sleeps_401 = []
    calls_401 = {"n": 0}

    def handler_401(_req):
        calls_401["n"] += 1
        return httpx.Response(401)

    c2 = AdzunaClient(
        app_id="x", app_key="y", cache_ttl_s=0, max_http_retries=2, sleep_fn=sleeps_401.append,
        client=httpx.Client(transport=httpx.MockTransport(handler_401)),
    )
    out2 = c2.search(country="in", what="Data Analyst")
    assert out2["status"] == "error" and out2["kind"] == "auth"
    assert calls_401["n"] == 1 and sleeps_401 == []
