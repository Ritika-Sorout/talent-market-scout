import argparse
import json
from pathlib import Path
import uuid
from langgraph.types import Command
from app.config import require_env
from app.graph import build_graph, make_sqlite_checkpointer


def _prompt_interrupt(payload: dict) -> object:
    if payload.get("type") == "plan_approval":
        plan = payload.get("plan") or {}
        print("\nSearch plan approval:")
        print(f"  Titles: {plan.get('title_variants')}")
        print(f"  Where:  {plan.get('where')} | Country: {plan.get('country')} | Max days: {plan.get('max_days_old')}")
        choice = input("  Action [a]pprove / [e]dit / [c]ancel (default a): ").strip().lower()
        if choice in ("c", "cancel"):
            return {"action": "cancel"}
        if choice in ("e", "edit"):
            titles_raw = input("  New comma-separated titles (blank keeps current): ").strip()
            where_raw = input("  New where location (blank keeps current): ").strip()
            days_raw = input("  New max_days_old (blank keeps current): ").strip()
            edit_payload: dict = {"action": "edit"}
            if titles_raw:
                edit_payload["title_variants"] = [t.strip() for t in titles_raw.split(",") if t.strip()]
            if where_raw:
                edit_payload["where"] = where_raw
            if days_raw:
                edit_payload["max_days_old"] = days_raw
            return edit_payload
        return {"action": "approve"}

    questions = payload.get("questions", [])
    print("\nClarification needed:")
    answers = []
    for q in questions:
        print(f"  ? {q}")
        answers.append(input("  > "))
    return answers


def run_cli(
    raw_request: str | None = None,
    thread_id: str | None = None,
    out_prefix: str | None = None,
    checkpoint_db: str = ".cache/checkpoints.sqlite",
    skip_plan_approval: bool = False,
) -> None:
    require_env()
    saver = make_sqlite_checkpointer(checkpoint_db)
    app = build_graph(checkpointer=saver, enable_plan_approval=not skip_plan_approval)
    tid = thread_id or uuid.uuid4().hex[:8]
    config = {"configurable": {"thread_id": tid}}

    snap = app.get_state(config)
    if snap and snap.next and not raw_request:
        print(f"Resuming paused thread_id={tid} from {snap.next}...")
        tasks = getattr(snap, "tasks", ()) or ()
        interrupts = [intr for t in tasks for intr in (getattr(t, "interrupts", ()) or ())]
        if interrupts:
            resume_val = _prompt_interrupt(interrupts[0].value)
            result = app.invoke(Command(resume=resume_val), config)
        else:
            result = app.invoke(None, config)
    else:
        req = raw_request or input("Hiring request: ")
        result = app.invoke({"raw_request": req}, config)

    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        resume_val = _prompt_interrupt(payload)
        result = app.invoke(Command(resume=resume_val), config)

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
    parser.add_argument("--thread-id", help="Thread ID (pass existing ID without --request to resume across restarts)")
    parser.add_argument("--out-prefix", help="Optional output path prefix (writes .json and .md)")
    parser.add_argument("--checkpoint-db", default=".cache/checkpoints.sqlite", help="SQLite checkpoint path")
    parser.add_argument("--no-plan-approval", action="store_true", help="Skip second interrupt")
    args = parser.parse_args()
    run_cli(args.request, args.thread_id, args.out_prefix, args.checkpoint_db, args.no_plan_approval)
