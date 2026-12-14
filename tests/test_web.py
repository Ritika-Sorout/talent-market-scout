import json
import re
from fastapi.testclient import TestClient
from langchain_core.messages import AIMessage
from langgraph.checkpoint.memory import MemorySaver

from app.memory import make_memory_store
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
from app.web import create_app


class _Stub:
    def __init__(self, fn):
        self._fn = fn

    def invoke(self, p):
        return self._fn(p) if callable(self._fn) else self._fn


class _ToolsStub:
    def invoke(self, _msgs):
        return AIMessage(content="", tool_calls=[{"name": "search_jobs", "args": {"what": "Software Engineer", "country": "us", "page": 1}, "id": "c1"}])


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
            {
                "id": f"p{i}",
                "title": kw["what"],
                "company": f"Co{i}",
                "location": "Austin",
                "description": "Seeking Software Engineer experienced in Python, SQL, and remote cloud systems.",
                "salary_min": 110000 if i < 4 else (150000 if i >= 12 else 130000),
                "salary_max": 110000 if i < 4 else (150000 if i >= 12 else 130000),
                "salary_is_predicted": False,
                "created": "2026-12-10T00:00:00Z",
                "redirect_url": f"https://example.com/{i}",
            }
            for i in range(16)
        ]
        return {"status": "ok", "count": 16, "postings": postings, "log": {"status": 200, "count": 16}}


def _parse_sse(text: str):
    events = []
    for frame in text.strip().split("\n\n"):
        ev = None
        data = None
        for line in frame.split("\n"):
            if line.startswith("event:"):
                ev = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data = json.loads(line.split(":", 1)[1].strip())
        if ev:
            events.append((ev, data))
    return events


def test_web_sse_two_pauses_memory_and_brief():
    def _rel(prompt):
        ids = [x["id"] for x in json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))]
        return RelevanceBatch(verdicts=[PostingRelevance(id=pid, verdict="relevant", reason="ok") for pid in ids])

    def _skills(prompt):
        items = json.loads(re.search(r"<postings>(.*?)</postings>", prompt, re.S).group(1))
        return BatchSkillsOutput(items=[PostingSkills(id=x["id"], skills=["Python", "SQL"]) for x in items])

    handlers = {
        HiringRequest: HiringRequest(role="Engineer", location="Texas", country="us"),
        ClarityAssessment: ClarityAssessment(is_clear=False, reasons=["broad"], questions=["Discipline?", "City?"]),
        MergedRequest: MergedRequest(request=HiringRequest(role="Software Engineer", location="Austin, Texas", country="us"), assumptions=[]),
        SearchPlan: SearchPlan(title_variants=["Software Engineer"], where="Austin, Texas", country="us"),
        RelevanceBatch: _rel,
        BatchSkillsOutput: _skills,
        BriefNarrative: lambda _p: BriefNarrative(
            summary="16 Software Engineer postings in Austin. Median pay is 130,000 USD.",
            insight_texts=[
                {"id": "demand", "statement": "16 postings found."},
                {"id": "compensation", "statement": "Median is 130,000 USD across 16 disclosed postings."},
                {"id": "skills", "statement": "Python and SQL."},
            ],
            recommended_job_title="Software Engineer",
            outlook_reason="16 postings analysed.",
        ),
    }
    api = create_app(llm_factory=lambda _r: _LLM(handlers), jobs_client=_JobsStub(), checkpointer=MemorySaver(), store=make_memory_store())
    client = TestClient(api)

    assert client.get("/").status_code == 200
    assert "Talent Market Scout" in client.get("/").text
    assert client.get("/api/health").json() == {"status": "ok"}

    r1 = client.post("/api/run", json={"role": "Engineer", "location": "Texas"})
    ev1 = _parse_sse(r1.text)
    intr1 = [d for e, d in ev1 if e == "interrupt"][0]
    assert intr1["payload"]["type"] == "clarification"
    tid = intr1["thread_id"]

    r2 = client.post("/api/resume", json={"thread_id": tid, "resume": ["Software Engineer", "Austin"]})
    ev2 = _parse_sse(r2.text)
    intr2 = [d for e, d in ev2 if e == "interrupt"][0]
    assert intr2["payload"]["type"] == "plan_approval"

    r3 = client.post("/api/resume", json={"thread_id": tid, "resume": {"action": "approve"}})
    ev3 = _parse_sse(r3.text)
    comp = [d for e, d in ev3 if e == "complete"][0]
    brief = MarketBrief.model_validate(comp["brief"])
    assert brief.recommendations.salary_band.has_band is True
    assert brief.recommendations.salary_band.p25 is not None
    assert brief.recommendations.salary_band.p75 is not None
    assert brief.recommendations.salary_band.bar_pct is not None
    assert len(brief.recommendations.top_skill_stats) >= 1
    assert brief.recommendations.top_skill_stats[0]["bar_width_pct"] == 100.0
    assert comp["stats"] is not None

    html = client.get("/").text
    assert "bar_width_pct" in html
    assert "band.has_band" in html
    assert "left:15%; width:70%;" not in html
    assert "ins.computed_line" in html
    assert "ins.interpretation_line" in html
    assert "ins.drawer_tag" in html
    assert "b.demand_level" in html
    assert "avg_snippet_chars" in html
    assert "skill_alias_table" in html
    assert "LPA" in html
    assert "excluded_postings" in html
    assert "step-label" in html
    assert "185px" in html
    assert "LLM" in html
    step_events = [d for e, d in ev3 if e == "step"]
    assert any(m.get("llm_calls") is not None and m.get("duration_ms") is not None for m in step_events[-1]["node_metrics"])

    mem = client.get("/api/memory").json()
    assert mem["preferences"]["default_country"] == "us"
    client.delete("/api/memory")
    assert client.get("/api/memory").json()["preferences"] == {}
