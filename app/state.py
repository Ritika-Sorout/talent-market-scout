import operator
from typing import Annotated, Any, TypedDict


class AgentState(TypedDict, total=False):
    # --- input & understanding (overwrite) ---
    raw_request: str
    user_id: str
    use_memory: bool
    request: dict[str, Any]
    clarity: dict[str, Any]
    clarification_rounds: int
    needs_more_clarification: bool

    # --- audit trail (accumulate via operator.add) ---
    clarification_qa: Annotated[list[dict[str, str]], operator.add]
    fetch_log: Annotated[list[dict[str, Any]], operator.add]
    errors: Annotated[list[str], operator.add]
    assumptions: Annotated[list[str], operator.add]
    limitations: Annotated[list[str], operator.add]
    node_metrics: Annotated[list[dict[str, Any]], operator.add]

    # --- search & data ---
    search_plan: dict[str, Any]
    plan_approved: bool
    raw_postings: Annotated[list[dict[str, Any]], operator.add]
    postings: list[dict[str, Any]]
    relevant_count: int
    retry_count: int

    # --- analysis fan-in (accumulate from parallel workers) ---
    batch_results: Annotated[list[dict[str, Any]], operator.add]

    # --- outputs (overwrite) ---
    stats: dict[str, Any]
    brief: dict[str, Any]
    markdown: str
