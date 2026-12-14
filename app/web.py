import json
from pathlib import Path
from typing import Any, Callable
import uuid
from fastapi import FastAPI
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from langgraph.types import Command
from pydantic import BaseModel

from app.config import require_env
from app.graph import build_graph, make_sqlite_checkpointer
from app.llm import get_llm
from app.memory import clear_preferences, load_preferences, make_memory_store
from app.tools import AdzunaClient

STATIC_DIR = Path(__file__).parent / "static"


class RunRequest(BaseModel):
    raw_request: str = ""
    role: str | None = None
    location: str | None = None
    seniority: str | None = None
    remote: str | None = None
    currency: str | None = None
    user_id: str = "default"
    use_memory: bool = True
    enable_plan_approval: bool = True


class ResumeRequest(BaseModel):
    thread_id: str
    resume: Any


def _sse(event: str, data: dict[str, Any]) -> str:
    return f"event: {event}\ndata: {json.dumps(data, default=str)}\n\n"


def _compose_raw_request(req: RunRequest) -> str:
    if req.raw_request.strip():
        return req.raw_request.strip()
    parts = [p.strip() for p in (req.role, req.location) if p and p.strip()]
    extras = []
    if req.seniority and req.seniority.strip():
        extras.append(f"seniority: {req.seniority.strip()}")
    if req.remote and req.remote.strip() and req.remote != "unspecified":
        extras.append(req.remote.strip())
    if req.currency and req.currency.strip():
        extras.append(f"currency: {req.currency.strip()}")
    base = ", ".join(parts)
    return f"{base} ({', '.join(extras)})" if extras else base


def create_app(
    llm_factory: Callable[[str], Any] | None = None,
    jobs_client: Any = None,
    checkpointer: Any = None,
    store: Any = None,
) -> FastAPI:
    api = FastAPI(title="Talent Market Scout")
    mem_store = store if store is not None else make_memory_store()
    cp = checkpointer if checkpointer is not None else make_sqlite_checkpointer()

    def _get_graph(enable_plan_approval: bool = True):
        return build_graph(
            llm_factory=llm_factory or get_llm,
            jobs_client=jobs_client if jobs_client is not None else AdzunaClient(),
            checkpointer=cp,
            enable_plan_approval=enable_plan_approval,
            store=mem_store,
        )

    def _stream_graph(graph: Any, payload: Any, thread_id: str):
        config = {"configurable": {"thread_id": thread_id}}
        interrupt_payload = None
        try:
            for chunk in graph.stream(payload, config, stream_mode="updates"):
                if "__interrupt__" in chunk:
                    intr = chunk["__interrupt__"][0]
                    interrupt_payload = getattr(intr, "value", intr)
                    continue
                for node_name, upd in chunk.items():
                    upd_dict = upd if isinstance(upd, dict) else {}
                    snap = graph.get_state(config)
                    vals = snap.values if snap else {}
                    yield _sse(
                        "step",
                        {
                            "thread_id": thread_id,
                            "node": node_name,
                            "updated_keys": list(upd_dict.keys()),
                            "retry_count": vals.get("retry_count", 0),
                            "relevant_count": vals.get("relevant_count", 0),
                            "node_metrics": vals.get("node_metrics", []),
                        },
                    )
            if interrupt_payload is not None:
                yield _sse("interrupt", {"thread_id": thread_id, "payload": interrupt_payload})
            else:
                snap = graph.get_state(config)
                vals = snap.values if snap else {}
                yield _sse(
                    "complete",
                    {
                        "thread_id": thread_id,
                        "brief": vals.get("brief"),
                        "stats": vals.get("stats"),
                        "markdown": vals.get("markdown", ""),
                        "errors": vals.get("errors", []),
                        "limitations": vals.get("limitations", []),
                    },
                )
        except Exception as exc:
            yield _sse("error", {"thread_id": thread_id, "detail": str(exc)})

    @api.get("/", response_class=HTMLResponse)
    def index():
        html_path = STATIC_DIR / "index.html"
        if html_path.exists():
            return HTMLResponse(html_path.read_text())
        return HTMLResponse("<h1>Talent Market Scout UI pending</h1>")

    @api.get("/api/health")
    def health():
        return {"status": "ok"}

    @api.get("/api/memory")
    def get_memory(user_id: str = "default"):
        return {"user_id": user_id, "preferences": load_preferences(mem_store, user_id)}

    @api.delete("/api/memory")
    def delete_memory(user_id: str = "default"):
        clear_preferences(mem_store, user_id)
        return {"user_id": user_id, "preferences": {}}

    @api.post("/api/run")
    def run_scout(req: RunRequest):
        if llm_factory is None:
            try:
                require_env()
            except RuntimeError as exc:
                return JSONResponse({"detail": str(exc)}, status_code=400)
        raw = _compose_raw_request(req)
        tid = uuid.uuid4().hex[:8]
        graph = _get_graph(enable_plan_approval=req.enable_plan_approval)
        api.state.last_plan_approval = req.enable_plan_approval
        initial = {"raw_request": raw, "user_id": req.user_id, "use_memory": req.use_memory}
        return StreamingResponse(_stream_graph(graph, initial, tid), media_type="text/event-stream")

    @api.post("/api/resume")
    def resume_scout(req: ResumeRequest):
        enable_pa = getattr(api.state, "last_plan_approval", True)
        graph = _get_graph(enable_plan_approval=enable_pa)
        return StreamingResponse(
            _stream_graph(graph, Command(resume=req.resume), req.thread_id),
            media_type="text/event-stream",
        )

    return api


app = create_app()
