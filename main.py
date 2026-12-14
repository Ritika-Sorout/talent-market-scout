import argparse
import uuid
from langgraph.types import Command
from app.config import require_env
from app.graph import build_graph


def run_cli(raw_request: str, thread_id: str | None = None) -> None:
    require_env()
    app = build_graph()
    tid = thread_id or uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": tid}}

    result = app.invoke({"raw_request": raw_request}, config)
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        questions = payload.get("questions", [])
        print("\nClarification needed:")
        answers = []
        for q in questions:
            print(f"  ? {q}")
            answers.append(input("  > "))
        result = app.invoke(Command(resume=answers), config)

    print(f"\n=== Run complete (thread_id={tid}) ===")
    print("Request:", result.get("request"))
    print("Clarification Q&A:", result.get("clarification_qa"))
    print("Search plan:", result.get("search_plan"))
    print("Retries:", result.get("retry_count", 0))
    print("Raw fetched:", len(result.get("raw_postings") or []), "| Relevant deduped:", result.get("relevant_count", 0))
    print("Assumptions:", result.get("assumptions"))
    print("Limitations:", result.get("limitations"))
    print("Errors:", result.get("errors"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--thread-id", help="Optional thread_id")
    args = parser.parse_args()
    req = args.request or input("Hiring request: ")
    run_cli(req, args.thread_id)
