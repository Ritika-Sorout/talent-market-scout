import json
import re
from langchain_core.messages import AIMessage
from langgraph.types import Command
from app.graph import build_graph, make_sqlite_checkpointer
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


class _Stub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, p):
        return self._fn(p) if callable(self._fn) else self._fn


class _ToolsStub:
    def invoke(self, _msgs):
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Data Analyst", "country": "in", "page": 1}, "id": "c1"}])


class _LLM:
    def __init__(self, handlers):
        self._h = handlers

    def with_structured_output(self, schema):
        return _Stub(self._h[schema])

    def bind_tools(self, _tools):
        return _ToolsStub()


class _JobsStub:
    def __init__(self):
        self.calls = []

    def search(self, **kw):
        self.calls.append(kw)
        postings = [
            {"id": f"p{i}", "title": kw["what"], "company": f"Co{i}", "location": kw.get("where") or "City",
             "description": "Python SQL", "salary_min": 800000, "salary_max": 1000000, "salary_is_predicted": False,
             "created": "2026-12-10T00:00:00Z"}
            for i in range(16)
        ]
        return {"status": "ok", "count": 16, "postings": postings, "log": {"status": 200, "count": 16}}


def _handlers(clear=True):
    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["Python", "SQL"]) for x in items])

    return {
        HiringRequest: HiringRequest(role="Data Analyst", location="Bangalore", country="in"),
        ClarityAssessment: ClarityAssessment(is_clear=clear, reasons=["r"], questions=[] if clear else ["Role?"]),
        MergedRequest: MergedRequest(request=HiringRequest(role="", location="", country=None), assumptions=["blank"]),
        SearchPlan: SearchPlan(title_variants=["Data Analyst"], where="Bangalore", country="in", max_days_old=30),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: lambda _p: BriefNarrative(
            summary="Retrieved 16 postings in Bangalore. Evidence is directional.",
            insight_texts=[
                {"id": "demand", "statement": "16 postings found."},
                {"id": "compensation", "statement": "16 disclosed salaries."},
                {"id": "skills", "statement": "Python and SQL."},
            ],
            recommended_job_title="Data Analyst",
            outlook_reason="16 postings analysed.",
        ),
    }


def test_plan_approval_edit_and_cancel_paths():
    jobs = _JobsStub()
    app = build_graph(llm_factory=lambda _r: _LLM(_handlers(clear=True)), jobs_client=jobs)

    cfg = {"configurable": {"thread_id": "t-edit"}}
    p = app.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    assert p["__interrupt__"][0].value["type"] == "plan_approval"

    out = app.invoke(Command(resume={"action": "edit", "title_variants": ["BI Analyst"], "where": "Pune", "max_days_old": 60}), cfg)
    assert "__interrupt__" not in out
    assert out["search_plan"]["title_variants"] == ["BI Analyst"]
    assert out["search_plan"]["where"] == "Pune"
    assert out["search_plan"]["max_days_old"] == 60
    assert any("edited search plan" in a for a in out["assumptions"])

    jobs_cancel = _JobsStub()
    app_c = build_graph(llm_factory=lambda _r: _LLM(_handlers(clear=True)), jobs_client=jobs_cancel)
    cfg_c = {"configurable": {"thread_id": "t-cancel"}}
    p_c = app_c.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg_c)
    assert p_c["__interrupt__"][0].value["type"] == "plan_approval"
    out_c = app_c.invoke(Command(resume={"action": "cancel"}), cfg_c)
    assert len(jobs_cancel.calls) == 0
    assert any("cancelled by user" in lim for lim in out_c["limitations"])


def test_clarification_capped_at_2_rounds():
    jobs = _JobsStub()
    app = build_graph(llm_factory=lambda _r: _LLM(_handlers(clear=False)), jobs_client=jobs, enable_plan_approval=False)
    cfg = {"configurable": {"thread_id": "t-cap2"}}
    p1 = app.invoke({"raw_request": "???"}, cfg)
    assert p1["__interrupt__"][0].value["round"] == 1
    p2 = app.invoke(Command(resume=[""]), cfg)
    assert p2["__interrupt__"][0].value["round"] == 2
    out = app.invoke(Command(resume=[""]), cfg)
    assert "__interrupt__" not in out
    assert out["clarification_rounds"] == 2
    assert any("max 2 clarification rounds" in a for a in out["assumptions"])


def test_sqlite_checkpointer_survives_restart(tmp_path):
    db_file = tmp_path / "cp.sqlite"
    jobs = _JobsStub()

    app1 = build_graph(llm_factory=lambda _r: _LLM(_handlers(clear=True)), jobs_client=jobs, checkpointer=make_sqlite_checkpointer(db_file))
    cfg = {"configurable": {"thread_id": "persist-1"}}
    paused = app1.invoke({"raw_request": "Data Analyst, Bangalore"}, cfg)
    assert paused["__interrupt__"][0].value["type"] == "plan_approval"

    app2 = build_graph(llm_factory=lambda _r: _LLM(_handlers(clear=True)), jobs_client=jobs, checkpointer=make_sqlite_checkpointer(db_file))
    resumed = app2.invoke(Command(resume={"action": "approve"}), cfg)
    assert "__interrupt__" not in resumed
    MarketBrief.model_validate(resumed["brief"])
