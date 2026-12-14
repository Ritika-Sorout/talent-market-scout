import argparse
import json
from pathlib import Path
import uuid
from langgraph.types import Command
from app.config import require_env
from app.graph import build_graph


def run_cli(raw_request: str, thread_id: str | None = None, out_prefix: str | None = None) -> None:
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

    print(f"\n=== Run complete (thread_id={tid}) ===\n")
    print(result.get("markdown", ""))

    if out_prefix:
        prefix = Path(out_prefix)
        prefix.parent.mkdir(parents=True, exist_ok=True)
        prefix.with_suffix(".json").write_text(json.dumps(result["brief"], indent=2))
        md_text = result["markdown"]
        qa = result.get("clarification_qa") or []
        if qa:
            q_lines = ["## Clarification (before the brief)", "Questions asked by the agent:"]
            q_lines += [f"{i}. {item['q']}" for i, item in enumerate(qa, 1)]
            q_lines.append("Answers given:")
            q_lines += [f"{i}. {item['a']}" for i, item in enumerate(qa, 1)]
            md_text = "\n".join(q_lines) + "\n\n" + md_text
        prefix.with_suffix(".md").write_text(md_text)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Talent Market Scout Agent")
    parser.add_argument("--request", help="Hiring request, e.g. 'Data Analyst, Bangalore'")
    parser.add_argument("--thread-id", help="Optional thread_id")
    parser.add_argument("--out-prefix", help="Optional output path prefix (writes .json and .md)")
    args = parser.parse_args()
    req = args.request or input("Hiring request: ")
    run_cli(req, args.thread_id, args.out_prefix)
