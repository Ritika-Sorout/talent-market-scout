import re
import json
from langchain_core.messages import AIMessage
from app.graph import build_graph
from app.schemas import (
    BatchSkillsOutput,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    PostingRelevance,
    PostingSkills,
    RelevanceBatch,
    SearchPlan,
)


class _StructuredStub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, prompt):
        return self._fn(prompt) if callable(self._fn) else self._fn


class _ToolsStub:
    def invoke(self, _messages):
        return AIMessage(
            content="",
            tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "country": "in", "page": 1}, "id": "c1"}],
        )


class _LLMStub:
    def __init__(self, handlers: dict):
        self._handlers = handlers

    def with_structured_output(self, schema):
        return _StructuredStub(self._handlers[schema])

    def bind_tools(self, _tools):
        return _ToolsStub()


class _LargeJobsStub:
    def __init__(self, n: int):
        self.n = n

    def search(self, **kwargs):
        postings = [
            {
                "id": f"p{i}",
                "title": "Data Analyst",
                "company": f"Co{i}",
                "location": "Bangalore",
                "description": "Requires strong SQL and Postgres database engineering experience across cloud systems.",
                "salary_min": 800000 + (i % 10) * 50000,
                "salary_max": 1000000 + (i % 10) * 50000,
                "salary_is_predicted": False,
                "created": "2026-12-10T00:00:00Z",
            }
            for i in range(self.n)
        ]
        return {"status": "ok", "count": self.n, "postings": postings, "log": {"status": 200, "count": self.n}}


def test_over_200_postings_batched_via_send_and_produces_brief():
    batch_calls = []

    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        batch_calls.append(len(items))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["SQL", "Postgres"]) for x in items])

    handlers = {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=True, reasons=["clear"], questions=[]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in"),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: BriefNarrative(
            summary="Demand for Data Analysts in Bangalore spans numerous hiring employers. Disclosed pay bands provide directional salary clarity across snippets.",
            insight_texts=[
                {"id": "demand", "statement": "Posting volume reflects broad employer activity."},
                {"id": "compensation", "statement": "Disclosed annual salaries cover multiple employers."},
                {"id": "skills", "statement": "SQL and PostgreSQL lead snippet skill requirements."},
            ],
            recommended_job_title="Data Analyst",
            outlook_reason="Broad posting volume indicates competitive hiring demand.",
        ),
    }

    app = build_graph(llm_factory=lambda _r: _LLMStub(handlers), jobs_client=_LargeJobsStub(230), enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-230"}})
    assert len(batch_calls) == 5  # ceil(230 / 50) == 5 parallel Send workers
    assert out["stats"]["counts"]["analysed"] == 230
    assert out["brief"]["recommendations"]["top_skills"][:2] == ["PostgreSQL", "SQL"]
    assert "Interpreted" in out["brief"]["insights"][0]["evidence_tags"]
    assert "## Demand level" in out["markdown"]


def test_ungrounded_brief_triggers_retry_and_fallback():
    brief_attempts = []

    def _bad_brief(_prompt):
        brief_attempts.append(1)
        return BriefNarrative(
            summary="Fake 999999 postings found. Salary is 77777777 INR.",
            insight_texts=[
                {"id": "demand", "statement": "999999 postings"},
                {"id": "compensation", "statement": "77777777 INR"},
                {"id": "skills", "statement": "SQL"},
            ],
            recommended_job_title="Data Analyst",
            outlook_reason="999999 openings.",
        )

    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["SQL"]) for x in items])

    handlers = {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=True, reasons=["clear"], questions=[]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in"),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: _bad_brief,
    }
    app = build_graph(llm_factory=lambda _r: _LLMStub(handlers), jobs_client=_LargeJobsStub(20), enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-guard"}})
    assert len(brief_attempts) == 3  # 1 + 2 retries, then deterministic fallback
    assert "999999" not in out["markdown"]
    assert out["brief"]["insights"][0]["n_postings"] == 20


def test_banned_trend_words_rejected_and_fall_back_to_deterministic():
    brief_attempts = []

    def _trendy_brief(_prompt):
        brief_attempts.append(1)
        return BriefNarrative(
            summary="Hiring momentum shows healthy growth. A robust surge and trend continue.",
            insight_texts=[
                {"id": "demand", "statement": "Strong momentum across employers."},
                {"id": "compensation", "statement": "Healthy growth in pay transparency."},
                {"id": "skills", "statement": "Robust trend in Python."},
            ],
            recommended_job_title="Data Analyst",
            outlook_reason="Hiring surge continues.",
        )

    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["SQL"]) for x in items])

    handlers = {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=True, reasons=["clear"], questions=[]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in"),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: _trendy_brief,
    }
    app = build_graph(llm_factory=lambda _r: _LLMStub(handlers), jobs_client=_LargeJobsStub(20), enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-banned"}})
    assert len(brief_attempts) == 3  # 1 + 2 retries rejected, then deterministic fallback
    for banned in ("momentum", "growth", "surge", "trend", "healthy", "robust"):
        assert banned not in out["markdown"].lower()
    assert out["brief"]["insights"][0]["interpretation_line"] is None
