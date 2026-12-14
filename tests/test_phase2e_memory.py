import json
import re
from langchain_core.messages import AIMessage
from app.graph import build_graph
from app.memory import clear_preferences, load_preferences, make_memory_store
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


class _Stub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, p):
        return self._fn(p) if callable(self._fn) else self._fn


class _ToolsStub:
    def invoke(self, _msgs):
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "country": "in", "page": 1}, "id": "c1"}])


class _LLM:
    def __init__(self, h):
        self._h = h

    def with_structured_output(self, s):
        return _Stub(self._h[s])

    def bind_tools(self, _t):
        return _ToolsStub()


class _JobsStub:
    def search(self, **kw):
        postings = [
            {"id": f"p{i}", "title": kw["what"], "company": f"Co{i}", "location": "City",
             "description": "Python SQL", "salary_min": 800000, "salary_max": 1000000,
             "salary_is_predicted": False, "created": "2026-12-10T00:00:00Z"}
            for i in range(16)
        ]
        return {"status": "ok", "count": 16, "postings": postings, "log": {"status": 200, "count": 16}}


def test_langgraph_store_saves_reuses_and_clears_preferences():
    store = make_memory_store()

    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["Python"]) for x in items])

    h1 = {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=True, reasons=["clear"], questions=[]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in"),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: lambda _p: BriefNarrative(
            summary="16 postings in Bangalore. Disclosed pay available.",
            insight_texts=[{"id": "demand", "statement": "16 postings."}, {"id": "compensation", "statement": "16 salaries."}, {"id": "skills", "statement": "Python."}],
            recommended_job_title="Data Analyst",
            outlook_reason="16 postings.",
        ),
    }
    app1 = build_graph(llm_factory=lambda _r: _LLM(h1), jobs_client=_JobsStub(), enable_plan_approval=False, store=store)
    app1.invoke({"raw_request": "Data Analyst, Bangalore", "user_id": "u1", "use_memory": True}, {"configurable": {"thread_id": "m1"}})

    prefs = load_preferences(store, "u1")
    assert prefs["default_country"] == "in"
    assert prefs["default_currency"] == "INR"

    h2 = dict(h1)
    h2[HiringRequest] = HiringRequest(role="Data Analyst", location="Remote", country=None)
    app2 = build_graph(llm_factory=lambda _r: _LLM(h2), jobs_client=_JobsStub(), enable_plan_approval=False, store=store)
    out2 = app2.invoke({"raw_request": "Data Analyst, Remote", "user_id": "u1", "use_memory": True}, {"configurable": {"thread_id": "m2"}})
    assert out2["request"]["country"] == "in"
    assert any("LangGraph Store" in a for a in out2["assumptions"])

    clear_preferences(store, "u1")
    assert load_preferences(store, "u1") == {}
