from typing import Any, Callable
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from app.config import MAX_RETRIES, MIN_RELEVANT
from app.llm import get_llm
from app.nodes import make_nodes
from app.state import AgentState
from app.tools import AdzunaClient


def route_after_clarity(state: AgentState) -> str:
    return "plan_search" if (state.get("clarity") or {}).get("is_clear") else "clarify"


def route_after_validate(state: AgentState) -> str:
    if state.get("relevant_count", 0) >= MIN_RELEVANT:
        return "done"
    if state.get("retry_count", 0) < MAX_RETRIES:
        return "broaden"
    return "done"


def build_graph(
    llm_factory: Callable[[str], Any] = get_llm,
    jobs_client: Any = None,
    checkpointer: Any = None,
):
    client = jobs_client if jobs_client is not None else AdzunaClient()
    nodes = make_nodes(llm_factory, client)

    graph = StateGraph(AgentState)
    for name, fn in nodes.items():
        graph.add_node(name, fn)

    graph.add_edge(START, "intake")
    graph.add_edge("intake", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    graph.add_edge("clarify", "merge_answers")
    graph.add_edge("merge_answers", "plan_search")
    graph.add_edge("plan_search", "fetch_postings")
    graph.add_edge("fetch_postings", "dedupe_and_validate")
    graph.add_conditional_edges(
        "dedupe_and_validate",
        route_after_validate,
        {"broaden": "broaden_search", "done": END},
    )
    graph.add_edge("broaden_search", "fetch_postings")

    return graph.compile(checkpointer=checkpointer if checkpointer is not None else MemorySaver())
