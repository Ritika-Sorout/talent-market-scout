from langchain_core.messages import AIMessage
from langgraph.types import Command
from app.graph import build_graph
from app.schemas import (
    ClarityAssessment,
    HiringRequest,
    MergedRequest,
    PostingRelevance,
    RelevanceBatch,
    SearchPlan,
)


class _StructuredStub:
    def __init__(self, schema, responses):
        self._schema = schema
        self._responses = responses

    def invoke(self, _prompt):
        val = self._responses[self._schema]
        return val(_prompt) if callable(val) else val


class _ToolsStub:
    def __init__(self, what: str):
        self._what = what

    def invoke(self, _messages):
        return AIMessage(
            content="",
            tool_calls=[{"name": "search_jobs", "args": {"what": self._what, "country": "in", "page": 1}, "id": "c1"}],
        )


class _LLMStub:
    def __init__(self, responses: dict, tool_what: str = "Data Analyst"):
        self._responses = responses
        self._tool_what = tool_what

    def with_structured_output(self, schema):
        return _StructuredStub(schema, self._responses)

    def bind_tools(self, _tools):
        return _ToolsStub(self._tool_what)


class _JobsStub:
    def __init__(self, n_postings: int = 20):
        self.calls = []
        self.n_postings = n_postings

    def search(self, **kwargs):
        self.calls.append(kwargs)
        postings = [
            {"id": f"p{i}", "title": kwargs["what"], "company": f"Co{i}", "location": "City", "description": kwargs["what"], "salary_is_predicted": False}
            for i in range(self.n_postings)
        ]
        return {"status": "ok", "count": self.n_postings, "postings": postings, "log": {"status": 200, "count": self.n_postings, **kwargs}}


def _rel_verdicts(_prompt):
    return RelevanceBatch(verdicts=[PostingRelevance(id=f"p{i}", verdict="relevant", reason="match") for i in range(20)])


def test_clear_request_skips_clarification():
    responses = {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=True, reasons=["clear"], questions=[]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in"),
        RelevanceBatch: _rel_verdicts,
    }
    jobs = _JobsStub()
    app = build_graph(llm_factory=lambda _r: _LLMStub(responses, "Data Analyst"), jobs_client=jobs, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Data Analyst, Bangalore"}, {"configurable": {"thread_id": "t-clear"}})
    assert "__interrupt__" not in out
    assert out["clarification_qa"] == []
    assert len(jobs.calls) == 1
    assert out["relevant_count"] == 20


def test_ambiguous_request_triggers_interrupt():
    responses = {
        HiringRequest: HiringRequest(role="Engineer", location="Texas", country="us"),
        ClarityAssessment: ClarityAssessment(
            is_clear=False, reasons=["broad"], questions=["Which engineering discipline?", "Which city in Texas?"]
        ),
    }
    jobs = _JobsStub()
    app = build_graph(llm_factory=lambda _r: _LLMStub(responses, "Engineer"), jobs_client=jobs, enable_plan_approval=False)
    out = app.invoke({"raw_request": "Engineer, Texas"}, {"configurable": {"thread_id": "t-ambig"}})
    assert "__interrupt__" in out
    assert 1 <= len(out["__interrupt__"][0].value["questions"]) <= 3
    assert len(jobs.calls) == 0


def test_resume_continues_same_thread_and_different_thread_does_not():
    responses = {
        HiringRequest: HiringRequest(role="Engineer", location="Texas", country="us"),
        ClarityAssessment: ClarityAssessment(
            is_clear=False, reasons=["broad"], questions=["Which engineering discipline?", "Which city in Texas?"]
        ),
        MergedRequest: MergedRequest(
            request=HiringRequest(role="Software Engineer", location="Austin, Texas", country="us"), assumptions=[]
        ),
        SearchPlan: SearchPlan(title_variants=["Software Engineer"], where="Austin, Texas", country="us"),
        RelevanceBatch: _rel_verdicts,
    }
    jobs = _JobsStub()
    app = build_graph(llm_factory=lambda _r: _LLMStub(responses, "Software Engineer"), jobs_client=jobs, enable_plan_approval=False)

    cfg_a = {"configurable": {"thread_id": "thread-A"}}
    paused = app.invoke({"raw_request": "Engineer, Texas"}, cfg_a)
    assert "__interrupt__" in paused

    other = app.invoke(Command(resume=["Software Engineer", "Austin"]), {"configurable": {"thread_id": "thread-B"}})
    assert other.get("raw_postings", []) == []

    resumed = app.invoke(Command(resume=["Software Engineer", "Austin"]), cfg_a)
    assert "__interrupt__" not in resumed
    assert len(resumed["clarification_qa"]) == 2
    assert len(jobs.calls) == 1
