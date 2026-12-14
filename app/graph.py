from pathlib import Path
import sqlite3
from typing import Any, Callable
from langgraph.checkpoint.memory import MemorySaver
from langgraph.checkpoint.sqlite import SqliteSaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Send

from app.analysis import make_batches
from app.config import BATCH_SIZE, MAX_RETRIES, MIN_RELEVANT
from app.llm import get_llm
from app.nodes import make_nodes
from app.state import AgentState
from app.tools import AdzunaClient


def make_sqlite_checkpointer(db_path: str | Path = ".cache/checkpoints.sqlite") -> SqliteSaver:
    path = Path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(path), check_same_thread=False)
    saver = SqliteSaver(conn)
    saver.setup()
    return saver


def route_after_clarity(state: AgentState) -> str:
    return "plan_search" if (state.get("clarity") or {}).get("is_clear") else "clarify"


def route_after_merge(state: AgentState) -> str:
    req = state.get("request") or {}
    if req.get("unusable"):
        return "unmapped"
    if state.get("needs_more_clarification") and int(state.get("clarification_rounds", 0)) < 2:
        return "clarify"
    if req.get("unmapped_market"):
        return "unmapped"
    return "plan_search"


def route_after_plan_approval(state: AgentState) -> str:
    return "fetch_postings" if state.get("plan_approved", True) else "cancel"


def route_after_validate(state: AgentState) -> str:
    if state.get("relevant_count", 0) >= MIN_RELEVANT:
        return "analyse"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "broaden"
    return "analyse"


def fan_out_batches(state: AgentState) -> list[Send] | str:
    postings = state.get("postings") or []
    if not postings:
        return "compute_stats"
    batches = make_batches(postings, batch_size=BATCH_SIZE)
    return [Send("analyse_batch", {"batch_index": i, "batch": b}) for i, b in enumerate(batches)]


def build_graph(
    llm_factory: Callable[[str], Any] = get_llm,
    jobs_client: Any = None,
    checkpointer: Any = None,
    enable_plan_approval: bool = True,
    store: Any = None,
):
    client = jobs_client if jobs_client is not None else AdzunaClient()
    nodes = make_nodes(llm_factory, client, store=store)

    graph = StateGraph(AgentState)
    for name, fn in nodes.items():
        if name == "approve_plan" and not enable_plan_approval:
            continue
        graph.add_node(name, fn)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    graph.add_edge("clarify", "merge_answers")
    graph.add_conditional_edges(
        "merge_answers",
        route_after_merge,
        {"clarify": "clarify", "plan_search": "plan_search", "unmapped": "compute_stats"},
    )
    if enable_plan_approval:
        graph.add_edge("plan_search", "approve_plan")
        graph.add_conditional_edges(
            "approve_plan",
            route_after_plan_approval,
            {"fetch_postings": "fetch_postings", "cancel": "compute_stats"},
        )
    else:
        graph.add_edge("plan_search", "fetch_postings")

    graph.add_edge("fetch_postings", "dedupe_and_validate")
    graph.add_conditional_edges(
        "dedupe_and_validate",
        route_after_validate,
        {"broaden": "broaden_search", "analyse": "dispatch_batches"},
    )
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_conditional_edges(
        "dispatch_batches",
        fan_out_batches,
        ["analyse_batch", "compute_stats"],
    )
    graph.add_edge("analyse_batch", "compute_stats")
    graph.add_edge("compute_stats", "write_brief")
    graph.add_edge("write_brief", "render_outputs")
    graph.add_edge("render_outputs", END)

    return graph.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver(), store=store)
