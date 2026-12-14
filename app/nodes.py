import json
import re
from typing import Any, Callable
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from app.analysis import dedupe_and_clean_postings, prefilter_by_title
from app.config import (
    ALLOWED_COUNTRIES,
    COUNTRY_CURRENCY,
    MAX_DAYS_OLD_LIMIT,
    MAX_PAGE,
    MAX_RESULTS_PER_PAGE,
    MAX_RETRIES,
    MAX_TOOL_CALLS_PER_NODE,
    MIN_RELEVANT,
)
from app.prompts import (
    CLARITY_V1,
    FETCH_TOOL_V1,
    INTAKE_V1,
    MERGE_ANSWERS_V1,
    PLAN_SEARCH_V1,
    RELEVANCE_V1,
)
from app.schemas import (
    ClarityAssessment,
    HiringRequest,
    MergedRequest,
    RelevanceBatch,
    SearchPlan,
)
from app.state import AgentState
from app.tools import make_search_jobs_tool, validate_search_args

_SENIORITY_RE = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|intern|entry[- ]level)\b", re.I)


def _pair_qa(questions: list[str], answers: Any) -> list[dict[str, str]]:
    if isinstance(answers, dict) and "answers" in answers:
        answers = answers["answers"]
    if isinstance(answers, list):
        return [{"q": q, "a": str(answers[i]) if i < len(answers) else ""} for i, q in enumerate(questions)]
    return [{"q": " / ".join(questions), "a": str(answers)}]


def _judge_relevance(
    llm_factory: Callable[[str], Any],
    target_role: str,
    candidates: list[dict[str, Any]],
) -> tuple[dict[str, str], list[str], list[str]]:
    """Classify candidate postings in chunks of 40. Returns (verdict_by_id, assumptions, errors)."""
    verdicts: dict[str, str] = {}
    assumptions: list[str] = []
    errors: list[str] = []
    if not candidates:
        return verdicts, assumptions, errors

    structured = llm_factory("relevance").with_structured_output(RelevanceBatch)
    for start in range(0, len(candidates), 40):
        chunk = [
            {
                "id": p["id"],
                "title": p.get("title", ""),
                "company": p.get("company", ""),
                "snippet": (p.get("description") or "")[:240],
            }
            for p in candidates[start : start + 40]
        ]
        prompt = RELEVANCE_V1.format(target_role=target_role, postings_json=json.dumps(chunk))
        try:
            batch = structured.invoke(prompt)
            for item in batch.verdicts:
                verdicts[item.id] = item.verdict
        except (ValidationError, Exception) as exc:
            errors.append(f"relevance fallback for chunk {start}: {exc}")
            for c in chunk:
                verdicts[c["id"]] = "relevant"  # fallback to title prefilter when LLM output fails

    n_unsure = sum(1 for v in verdicts.values() if v == "unsure")
    if n_unsure:
        assumptions.append(f"Treated {n_unsure} 'unsure' postings conservatively as not relevant.")
    return verdicts, assumptions, errors


def make_nodes(llm_factory: Callable[[str], Any], jobs_client: Any) -> dict[str, Callable[[AgentState], dict[str, Any]]]:
    search_tool = make_search_jobs_tool(jobs_client)

    def intake(state: AgentState) -> dict[str, Any]:
        raw = state.get("raw_request", "")
        prompt = INTAKE_V1.format(raw_request=raw, country_currency=COUNTRY_CURRENCY)
        try:
            req = llm_factory("intake").with_structured_output(HiringRequest).invoke(prompt)
            data = req.model_dump()
            if data.get("country"):
                c = data["country"].strip().lower()
                data["country"] = c if c in ALLOWED_COUNTRIES else None
            return {"request": data}
        except (ValidationError, Exception) as exc:
            return {"request": HiringRequest(role=raw).model_dump(), "errors": [f"intake fallback: {exc}"]}

    def assess_clarity(state: AgentState) -> dict[str, Any]:
        req = state.get("request") or {}
        prompt = CLARITY_V1.format(
            raw_request=state.get("raw_request", ""),
            parsed_json=json.dumps(req),
            allowed_countries=ALLOWED_COUNTRIES,
        )
        try:
            res = llm_factory("clarity").with_structured_output(ClarityAssessment).invoke(prompt)
            data = res.model_dump()
        except (ValidationError, Exception) as exc:
            data = ClarityAssessment(
                is_clear=False,
                reasons=[f"clarity parse fallback: {exc}"],
                questions=["What specific job role and city/country should I research?"],
            ).model_dump()

        if data["is_clear"] and req.get("country") not in ALLOWED_COUNTRIES:
            data["is_clear"] = False
            data["reasons"].append("Location did not resolve to a supported Adzuna country.")
            data["questions"] = [f"Which supported country and city is this role in? ({', '.join(ALLOWED_COUNTRIES)})"]
        if not data["is_clear"] and not data["questions"]:
            data["questions"] = ["What specific job role and city/country should I research?"]
        return {"clarity": data}

    def clarify(state: AgentState) -> dict[str, Any]:
        questions = list((state.get("clarity") or {}).get("questions") or ["Please specify the role and location."])
        answers = interrupt({"questions": questions})
        return {"clarification_qa": _pair_qa(questions, answers)}

    def merge_answers(state: AgentState) -> dict[str, Any]:
        req = state.get("request") or {}
        qa = state.get("clarification_qa") or []
        prompt = MERGE_ANSWERS_V1.format(
            parsed_json=json.dumps(req), qa_json=json.dumps(qa), allowed_countries=ALLOWED_COUNTRIES
        )
        try:
            merged = llm_factory("merge_answers").with_structured_output(MergedRequest).invoke(prompt)
            data = merged.request.model_dump()
            assumptions = list(merged.assumptions)
        except (ValidationError, Exception) as exc:
            data = dict(req)
            assumptions = [f"merge_answers fallback used: {exc}"]

        if not data.get("country") or data["country"].strip().lower() not in ALLOWED_COUNTRIES:
            data["country"] = "us"
            assumptions.append("Defaulted country to 'us' because location remained unmapped after clarification.")
        else:
            data["country"] = data["country"].strip().lower()
        return {"request": data, "assumptions": assumptions}

    def plan_search(state: AgentState) -> dict[str, Any]:
        req = state.get("request") or {}
        forced_country = req.get("country") if req.get("country") in ALLOWED_COUNTRIES else "gb"
        prompt = PLAN_SEARCH_V1.format(request_json=json.dumps(req), allowed_countries=ALLOWED_COUNTRIES)
        try:
            plan = llm_factory("plan_search").with_structured_output(SearchPlan).invoke(prompt)
            data = plan.model_dump()
        except (ValidationError, Exception) as exc:
            data = {
                "title_variants": [req.get("role") or state.get("raw_request", "analyst")],
                "where": req.get("location"),
                "country": forced_country,
                "max_days_old": 30,
                "target_n": 60,
            }
            return {"search_plan": data, "retry_count": 0, "errors": [f"plan_search fallback: {exc}"]}

        data["country"] = forced_country
        data["title_variants"] = [t.strip() for t in data["title_variants"][:5] if t.strip()] or [req.get("role") or "analyst"]
        data["max_days_old"] = min(max(int(data.get("max_days_old") or 30), 1), MAX_DAYS_OLD_LIMIT)
        return {"search_plan": data, "retry_count": 0}

    def fetch_postings(state: AgentState) -> dict[str, Any]:
        plan = state.get("search_plan") or {}
        country = plan.get("country") if plan.get("country") in ALLOWED_COUNTRIES else "gb"
        llm_tools = llm_factory("fetch").bind_tools([search_tool])
        sys_msg = SystemMessage(
            content=FETCH_TOOL_V1.format(
                plan_json=json.dumps(plan),
                max_calls=MAX_TOOL_CALLS_PER_NODE,
                country=country,
                max_page=MAX_PAGE,
                max_rpp=MAX_RESULTS_PER_PAGE,
                max_days=MAX_DAYS_OLD_LIMIT,
            )
        )
        human_msg = HumanMessage(content="Execute the search_jobs calls for this search plan now.")

        new_postings: list[dict[str, Any]] = []
        logs: list[dict[str, Any]] = []
        errors: list[str] = []
        assumptions: list[str] = []
        tool_messages: list[ToolMessage] = []
        executed_valid = 0

        try:
            ai = llm_tools.invoke([sys_msg, human_msg])
            tool_calls = getattr(ai, "tool_calls", None) or []
        except Exception as exc:
            tool_calls = []
            errors.append(f"fetch tool-planning error: {exc}")

        for tc in tool_calls[:MAX_TOOL_CALLS_PER_NODE]:
            tc_id = str(tc.get("id") or "call_0")
            if tc.get("name") != "search_jobs":
                msg = f"Ignored unknown tool '{tc.get('name')}'."
                errors.append(msg)
                tool_messages.append(ToolMessage(content=json.dumps({"status": "error", "detail": msg}), tool_call_id=tc_id))
                continue

            clean_args, err, notes = validate_search_args(tc.get("args", {}), forced_country=country)
            assumptions.extend(notes)
            if err or clean_args is None:
                errors.append(err or "Invalid tool arguments.")
                tool_messages.append(ToolMessage(content=json.dumps({"status": "error", "detail": err}), tool_call_id=tc_id))
                continue

            res = jobs_client.search(**clean_args.model_dump())
            executed_valid += 1
            logs.append(res["log"])
            if res["status"] == "ok":
                new_postings.extend(res["postings"])
            else:
                errors.append(f"Adzuna error ({res.get('kind')}): {res.get('http_status', res.get('detail', ''))}")
            tool_messages.append(
                ToolMessage(
                    content=json.dumps({"status": res["status"], "count": res.get("count", 0), "fetched": len(res.get("postings", []))}),
                    tool_call_id=tc_id,
                )
            )

        # Deterministic fallback if model returned no valid tool calls
        if executed_valid == 0:
            variants = plan.get("title_variants") or [(state.get("request") or {}).get("role") or state.get("raw_request", "")]
            res = jobs_client.search(
                country=country,
                what=variants[0],
                where=plan.get("where"),
                page=1,
                results_per_page=MAX_RESULTS_PER_PAGE,
                max_days_old=plan.get("max_days_old", 30),
            )
            logs.append(res["log"])
            assumptions.append("Executed deterministic default search because model issued no valid tool calls.")
            if res["status"] == "ok":
                new_postings.extend(res["postings"])
            else:
                errors.append(f"Adzuna fallback error ({res.get('kind')}): {res.get('http_status', res.get('detail', ''))}")

        return {
            "raw_postings": new_postings,
            "fetch_log": logs,
            "errors": errors,
            "assumptions": assumptions,
        }

    def dedupe_and_validate(state: AgentState) -> dict[str, Any]:
        plan = state.get("search_plan") or {}
        req = state.get("request") or {}
        target_role = req.get("role") or state.get("raw_request", "")
        terms = list({target_role, *(plan.get("title_variants") or [])})

        cleaned = dedupe_and_clean_postings(state.get("raw_postings") or [])
        candidates, dropped_prefilter = prefilter_by_title(cleaned["postings"], terms)
        verdicts, rel_assumptions, rel_errors = _judge_relevance(llm_factory, target_role, candidates)

        relevant_postings: list[dict[str, Any]] = []
        for p in candidates:
            verdict = verdicts.get(p["id"], "unsure")
            p_copy = dict(p)
            p_copy["relevance"] = verdict
            if verdict == "relevant":
                relevant_postings.append(p_copy)

        relevant_count = len(relevant_postings)
        limitations: list[str] = []
        assumptions = list(rel_assumptions)
        if dropped_prefilter:
            assumptions.append(f"Title/snippet prefilter excluded {dropped_prefilter} unrelated postings.")
        if cleaned["n_outdated_dropped"]:
            limitations.append(f"Excluded {cleaned['n_outdated_dropped']} postings older than 60 days.")
        if relevant_count < MIN_RELEVANT and state.get("retry_count", 0) >= MAX_RETRIES:
            limitations.append(
                f"Only {relevant_count} relevant postings found after {MAX_RETRIES} broadening retries (minimum target: {MIN_RELEVANT})."
            )

        return {
            "postings": relevant_postings,
            "relevant_count": relevant_count,
            "assumptions": assumptions,
            "limitations": limitations,
            "errors": rel_errors,
        }

    def broaden_search(state: AgentState) -> dict[str, Any]:
        plan = dict(state.get("search_plan") or {})
        new_retry = state.get("retry_count", 0) + 1
        variants = list(plan.get("title_variants") or [])
        assumptions: list[str] = []

        if new_retry == 1:
            stripped = [_SENIORITY_RE.sub("", v).strip() for v in variants]
            merged_variants = list(dict.fromkeys([v for v in (variants + stripped) if len(v) >= 2]))[:5]
            plan["title_variants"] = merged_variants or variants
            plan["max_days_old"] = min(max(int(plan.get("max_days_old") or 30), 60), MAX_DAYS_OLD_LIMIT)
            assumptions.append("Retry 1: broadened title variants (dropped seniority modifiers) and max_days_old to 60.")
        else:
            where = plan.get("where") or ""
            if "," in where:
                plan["where"] = where.split(",")[-1].strip()
                assumptions.append(f"Retry {new_retry}: widened location from '{where}' to '{plan['where']}' and max_days_old to 90.")
            else:
                plan["where"] = None
                assumptions.append(f"Retry {new_retry}: widened location to whole market country ('{plan.get('country')}') and max_days_old to 90.")
            plan["max_days_old"] = MAX_DAYS_OLD_LIMIT

        return {"search_plan": plan, "retry_count": new_retry, "assumptions": assumptions}

    return {
        "intake": intake,
        "assess_clarity": assess_clarity,
        "clarify": clarify,
        "merge_answers": merge_answers,
        "plan_search": plan_search,
        "fetch_postings": fetch_postings,
        "dedupe_and_validate": dedupe_and_validate,
        "broaden_search": broaden_search,
    }
