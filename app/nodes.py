import time
import json
import re
import threading
from typing import Any, Callable
from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import interrupt
from pydantic import ValidationError

from app.analysis import (
    compute_all_stats,
    dedupe_and_clean_postings,
    prefilter_by_title,
    prefilter_with_reasons,
)
from app.config import (
    ALLOWED_COUNTRIES,
    COUNTRY_CURRENCY,
    MAX_DAYS_OLD_LIMIT,
    MAX_PAGE,
    MAX_PAGES_PER_FETCH,
    MAX_RESULTS_PER_PAGE,
    MAX_RETRIES,
    MAX_TOOL_CALLS_PER_NODE,
    MIN_RELEVANT,
)
from app.prompts import (
    BRIEF_V3,
    CLARITY_V2,
    FETCH_TOOL_V2,
    INTAKE_V1,
    MERGE_ANSWERS_V1,
    PLAN_SEARCH_V1,
    PROMPT_VERSIONS,
    RELEVANCE_V1,
    SKILLS_BATCH_V1,
)
from app.render import (
    assemble_market_brief,
    build_deterministic_narrative,
    find_banned_interpretation_words,
    find_digits_in_prose,
    to_markdown,
)
from app.schemas import (
    BatchSkillsOutput,
    BriefNarrative,
    ClarityAssessment,
    HiringRequest,
    MarketBrief,
    MergedRequest,
    RelevanceBatch,
    SearchPlan,
)
from app.state import AgentState
from app.memory import load_preferences, save_preferences
from app.tools import make_search_jobs_tool, validate_search_args

_SENIORITY_RE = re.compile(r"\b(senior|sr\.?|junior|jr\.?|lead|principal|staff|intern|entry[- ]level)\b", re.I)



def _invoke_with_repair(
    llm_factory: Callable[[str], Any],
    role: str,
    schema: Any,
    base_prompt: str,
    validate_fn: Any = None,
) -> tuple[Any | None, int, bool, str | None]:
    """Try primary model (2 attempts with repair), then fallback model once. Returns (obj, est_tokens, used_fallback, err)."""
    prompt = base_prompt
    est_tokens = 0
    last_err: str | None = None
    roles = (role, role, f"{role}_fallback")
    for idx, r in enumerate(roles):
        est_tokens += max(1, len(prompt) // 4)
        try:
            obj = llm_factory(r).with_structured_output(schema).invoke(prompt)
            if validate_fn is not None:
                bad = validate_fn(obj)
                if bad:
                    last_err = f"Validation feedback: {bad}"
                    prompt = f"{base_prompt}\nCORRECTION: {bad}. Fix and retry."
                    continue
            est_tokens += max(1, len(str(obj)) // 4)
            return obj, est_tokens, (idx == 2), None
        except (ValidationError, Exception) as exc:
            last_err = str(exc)
            prompt = f"{base_prompt}\nCORRECTION: Previous output failed validation ({exc}). Fix and retry."
    return None, est_tokens, False, last_err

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
            assumptions.append(f"Relevance classifier failed on {len(chunk)} postings; treated batch conservatively as relevant.")
            for c in chunk:
                verdicts[c["id"]] = "relevant"

    n_unsure = sum(1 for v in verdicts.values() if v == "unsure")
    if n_unsure:
        assumptions.append(f"Treated {n_unsure} 'unsure' postings conservatively as not relevant.")
    return verdicts, assumptions, errors


_STOP_WORDS_CHECK_ONLY = None  # structural checks only; no vowel or word-blacklist heuristics


def _is_structurally_usable(text: str | None) -> bool:
    """Pure structural check: length 2..200, contains letters, >=2 distinct letters, no token >25 chars."""
    cleaned = (text or "").strip()
    if not 2 <= len(cleaned) <= 200:
        return False
    letters = [ch.lower() for ch in cleaned if ch.isalpha()]
    if len(letters) < 2 or len(set(letters)) < 2:
        return False
    if any(len(tok) > 25 for tok in cleaned.split()):
        return False
    return True


def make_nodes(llm_factory: Callable[[str], Any], jobs_client: Any, store: Any = None) -> dict[str, Callable[[Any], dict[str, Any]]]:
    _call_ctx = threading.local()

    class _CountingRunnable:
        def __init__(self, inner: Any):
            self._inner = inner

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            _call_ctx.count = getattr(_call_ctx, "count", 0) + 1
            return self._inner.invoke(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    class _CountingLLM:
        def __init__(self, inner: Any):
            self._inner = inner

        def with_structured_output(self, *args: Any, **kwargs: Any) -> Any:
            return _CountingRunnable(self._inner.with_structured_output(*args, **kwargs))

        def bind_tools(self, *args: Any, **kwargs: Any) -> Any:
            return _CountingRunnable(self._inner.bind_tools(*args, **kwargs))

        def invoke(self, *args: Any, **kwargs: Any) -> Any:
            _call_ctx.count = getattr(_call_ctx, "count", 0) + 1
            return self._inner.invoke(*args, **kwargs)

        def __getattr__(self, name: str) -> Any:
            return getattr(self._inner, name)

    raw_llm_factory = llm_factory

    def counting_llm_factory(role: str) -> Any:
        return _CountingLLM(raw_llm_factory(role))

    llm_factory = counting_llm_factory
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
            assumptions: list[str] = []
            if store is not None and state.get("use_memory", True):
                prefs = load_preferences(store, state.get("user_id", "default"))
                if not data.get("country") and prefs.get("default_country") in ALLOWED_COUNTRIES:
                    data["country"] = prefs["default_country"]
                    if not data.get("currency") and prefs.get("default_currency"):
                        data["currency"] = prefs["default_currency"]
                    assumptions.append(
                        f"Applied saved user preferences from LangGraph Store (country={data['country']}, currency={data.get('currency')})."
                    )
            return {"request": data, "assumptions": assumptions}
        except (ValidationError, Exception) as exc:
            return {
                "request": HiringRequest(role=raw).model_dump(),
                "errors": [f"intake fallback: {exc}"],
                "assumptions": ["Used raw request text as role fallback after intake parsing failed."],
            }

    def assess_clarity(state: AgentState) -> dict[str, Any]:
        raw_req = state.get("raw_request", "")
        req = state.get("request") or {}
        assumptions: list[str] = []
        if not _is_structurally_usable(raw_req):
            data = ClarityAssessment(
                is_clear=False,
                unintelligible=True,
                reasons=["Input failed structural usability checks (length, alphabetic diversity, or token length)."],
                questions=["Please enter a valid job role and city/country (e.g., 'Data Analyst, Bangalore')."],
            ).model_dump()
            assumptions.append("Skipped clarity LLM call because input failed structural usability checks.")
            return {"clarity": data, "assumptions": assumptions}

        prompt = CLARITY_V2.format(
            raw_request=raw_req,
            parsed_json=json.dumps(req),
            allowed_countries=ALLOWED_COUNTRIES,
        )
        try:
            res = llm_factory("clarity").with_structured_output(ClarityAssessment).invoke(prompt)
            data = res.model_dump()
        except (ValidationError, Exception) as exc:
            assumptions.append("Fell back to clarifying questions after clarity check failed.")
            data = ClarityAssessment(
                is_clear=False,
                unintelligible=False,
                reasons=[f"clarity parse fallback: {exc}"],
                questions=["What specific job role and city/country should I research?"],
            ).model_dump()

        if data.get("unintelligible"):
            data["is_clear"] = False
        if data["is_clear"] and req.get("country") not in ALLOWED_COUNTRIES:
            data["is_clear"] = False
            data["reasons"].append("Location did not resolve to a supported Adzuna country.")
            data["questions"] = [f"Which supported country and city is this role in? ({', '.join(ALLOWED_COUNTRIES)})"]
        if not data["is_clear"] and not data["questions"]:
            data["questions"] = ["What specific job role and city/country should I research?"]
        return {"clarity": data, "assumptions": assumptions}

    def clarify(state: AgentState) -> dict[str, Any]:
        questions = list((state.get("clarity") or {}).get("questions") or ["Please specify the role and location."])
        cur_round = int(state.get("clarification_rounds", 0)) + 1
        answers = interrupt({"type": "clarification", "round": cur_round, "questions": questions})
        return {"clarification_qa": _pair_qa(questions, answers), "clarification_rounds": cur_round}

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

        limitations: list[str] = []
        clarity = state.get("clarity") or {}
        rounds = int(state.get("clarification_rounds", 1))
        answers_text = " ".join(str(x.get("a") or "") for x in qa).strip()
        raw_c = (data.get("country") or "").strip().lower()
        role_val = (data.get("role") or "").strip()
        role_missing = not role_val

        # If flagged unintelligible and the user answered with non-empty unusable/unmapped input,
        # short-circuit via request['unusable']=True without a 2nd LLM round or overloading retry_count.
        if clarity.get("unintelligible") and answers_text and (
            not _is_structurally_usable(answers_text) or not _is_structurally_usable(role_val) or raw_c not in ALLOWED_COUNTRIES
        ):
            data["country"] = raw_c if raw_c in ALLOWED_COUNTRIES else None
            data["unmapped_market"] = raw_c not in ALLOWED_COUNTRIES
            data["unusable"] = True
            limitations.append("Request remained unintelligible or structurally unusable after clarification; skipped search.")
            return {"request": data, "needs_more_clarification": False, "assumptions": assumptions, "limitations": limitations}

        data["unusable"] = False
        if role_missing and rounds < 2:
            c_upd = dict(clarity)
            c_upd["questions"] = ["Please enter a specific job role (e.g., Data Analyst) and city/country."]
            return {"request": data, "clarity": c_upd, "needs_more_clarification": True, "assumptions": assumptions}

        if role_missing and rounds >= 2:
            data["role"] = state.get("raw_request") or "target role"
            assumptions.append("Reached max 2 clarification rounds; proceeded with stated assumptions.")
            if clarity.get("unintelligible") or not _is_structurally_usable(data["role"]):
                data["country"] = raw_c if raw_c in ALLOWED_COUNTRIES else None
                data["unmapped_market"] = raw_c not in ALLOWED_COUNTRIES
                data["unusable"] = True
                limitations.append("Request remained unintelligible or structurally unusable after clarification; skipped search.")
                return {"request": data, "needs_more_clarification": False, "assumptions": assumptions, "limitations": limitations}

        if raw_c not in ALLOWED_COUNTRIES:
            data["country"] = None
            data["unmapped_market"] = True
            limitations.append(
                f"Location did not resolve to a supported Adzuna country ({ ', '.join(ALLOWED_COUNTRIES) }); skipped search rather than guessing a market."
            )
        else:
            data["country"] = raw_c
            data["unmapped_market"] = False
        return {"request": data, "needs_more_clarification": False, "assumptions": assumptions, "limitations": limitations}

    def plan_search(state: AgentState) -> dict[str, Any]:
        req = state.get("request") or {}
        forced_country = None if req.get("unmapped_market") else (req.get("country") if req.get("country") in ALLOWED_COUNTRIES else "gb")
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
            return {
                "search_plan": data,
                "retry_count": 0,
                "errors": [f"plan_search fallback: {exc}"],
                "assumptions": ["Used default single-title search plan after planner parsing failed."],
            }

        data["country"] = forced_country
        data["title_variants"] = [t.strip() for t in data["title_variants"][:5] if t.strip()] or [req.get("role") or "analyst"]
        data["max_days_old"] = min(max(int(data.get("max_days_old") or 30), 1), MAX_DAYS_OLD_LIMIT)
        return {"search_plan": data, "retry_count": 0}

    def approve_plan(state: AgentState) -> dict[str, Any]:
        plan = dict(state.get("search_plan") or {})
        decision = interrupt({"type": "plan_approval", "plan": plan})

        if decision in ("cancel", False) or (isinstance(decision, dict) and decision.get("action") == "cancel"):
            return {"plan_approved": False, "limitations": ["Search cancelled by user at plan approval."]}

        if isinstance(decision, dict) and (decision.get("action") == "edit" or any(k in decision for k in ("title_variants", "where", "max_days_old"))):
            if "title_variants" in decision and isinstance(decision["title_variants"], list):
                cleaned_v = [str(v).strip() for v in decision["title_variants"] if str(v).strip()][:5]
                if cleaned_v:
                    plan["title_variants"] = cleaned_v
            if "where" in decision:
                w = decision["where"]
                plan["where"] = str(w).strip() if w and str(w).strip() else None
            if "max_days_old" in decision and decision["max_days_old"] is not None:
                try:
                    plan["max_days_old"] = min(max(int(decision["max_days_old"]), 1), MAX_DAYS_OLD_LIMIT)
                except (TypeError, ValueError):
                    pass
            return {
                "search_plan": plan,
                "plan_approved": True,
                "assumptions": ["User edited search plan prior to fetching postings."],
            }

        return {"plan_approved": True}

    def fetch_postings(state: AgentState) -> dict[str, Any]:
        plan = state.get("search_plan") or {}
        country = plan.get("country") if plan.get("country") in ALLOWED_COUNTRIES else "gb"
        llm_tools = llm_factory("fetch").bind_tools([search_tool])
        sys_msg = SystemMessage(
            content=FETCH_TOOL_V2.format(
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
        limitations: list[str] = []
        executed_valid = 0
        stopped_on_rate_or_auth = False
        primary_query_args: dict[str, Any] | None = None
        primary_result: dict[str, Any] | None = None

        def _record_result(res: dict[str, Any], q_args: dict[str, Any]) -> None:
            log_entry = dict(res.get("log") or {})
            log_entry.setdefault("country", q_args.get("country"))
            log_entry.setdefault("what", q_args.get("what"))
            log_entry.setdefault("where", q_args.get("where"))
            log_entry.setdefault("page", q_args.get("page", 1))
            if "total_matches" not in log_entry:
                log_entry["total_matches"] = int(res.get("count") or log_entry.get("count") or 0)
            logs.append(log_entry)
            if res["status"] == "ok":
                new_postings.extend(res["postings"])
            else:
                errors.append(f"Adzuna error ({res.get('kind')}): {res.get('http_status', res.get('detail', ''))}")
                limitations.append(
                    f"Job search call failed ({res.get('kind', 'error')}); retrieved sample may be incomplete."
                )

        try:
            ai = llm_tools.invoke([sys_msg, human_msg])
            tool_calls = getattr(ai, "tool_calls", None) or []
        except Exception as exc:
            tool_calls = []
            errors.append(f"fetch tool-planning error: {exc}")
            assumptions.append("Tool-planning call failed; falling back to deterministic search.")

        for tc in tool_calls[:MAX_TOOL_CALLS_PER_NODE]:
            if tc.get("name") != "search_jobs":
                errors.append(f"Ignored unknown tool '{tc.get('name')}'.")
                assumptions.append(f"Ignored unknown tool call '{tc.get('name')}'.")
                continue

            clean_args, err, notes = validate_search_args(tc.get("args", {}), forced_country=country)
            assumptions.extend(notes)
            if err or clean_args is None:
                errors.append(err or "Invalid tool arguments.")
                assumptions.append(f"Rejected invalid search_jobs arguments ({err or 'validation error'}).")
                continue

            q_args = clean_args.model_dump()
            res = jobs_client.search(**q_args)
            executed_valid += 1
            _record_result(res, q_args)
            if res["status"] == "ok":
                if primary_query_args is None:
                    primary_query_args = q_args
                    primary_result = res
            else:
                if res.get("kind") in ("rate_limit", "auth"):
                    stopped_on_rate_or_auth = True
                    break

        if executed_valid == 0:
            variants = plan.get("title_variants") or [(state.get("request") or {}).get("role") or state.get("raw_request", "")]
            q_args = {
                "country": country,
                "what": variants[0],
                "where": plan.get("where"),
                "page": 1,
                "results_per_page": MAX_RESULTS_PER_PAGE,
                "max_days_old": plan.get("max_days_old", 30),
            }
            res = jobs_client.search(**q_args)
            executed_valid += 1
            assumptions.append("Executed deterministic default search because model issued no valid tool calls.")
            _record_result(res, q_args)
            if res["status"] == "ok":
                primary_query_args = q_args
                primary_result = res
            elif res.get("kind") in ("rate_limit", "auth"):
                stopped_on_rate_or_auth = True

        # Deterministically fetch pages 2..MAX_PAGES_PER_FETCH when page 1 is full and more matches exist.
        if (
            not stopped_on_rate_or_auth
            and primary_query_args is not None
            and primary_result is not None
            and primary_query_args.get("page", 1) == 1
        ):
            rpp = int(primary_query_args.get("results_per_page") or MAX_RESULTS_PER_PAGE)
            total_avail = int(
                primary_result.get("count")
                or (primary_result.get("log") or {}).get("total_matches")
                or 0
            )
            page1_count = len(primary_result.get("postings") or [])
            if page1_count >= rpp and total_avail > len(new_postings):
                for next_page in range(2, MAX_PAGES_PER_FETCH + 1):
                    if executed_valid >= MAX_TOOL_CALLS_PER_NODE:
                        break
                    page_args = {**primary_query_args, "page": next_page}
                    page_res = jobs_client.search(**page_args)
                    executed_valid += 1
                    _record_result(page_res, page_args)
                    if page_res["status"] != "ok":
                        break
                    if len(page_res.get("postings") or []) < rpp or len(new_postings) >= total_avail:
                        break

        return {
            "raw_postings": new_postings,
            "fetch_log": logs,
            "errors": errors,
            "assumptions": assumptions,
            "limitations": limitations,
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
        if cleaned["n_malformed_skipped"]:
            assumptions.append(f"Skipped {cleaned['n_malformed_skipped']} malformed postings during deduplication.")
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

    def dispatch_batches(_state: AgentState) -> dict[str, Any]:
        return {}

    def analyse_batch(batch_input: dict[str, Any]) -> dict[str, Any]:
        idx = int(batch_input.get("batch_index", 0))
        batch = batch_input.get("batch") or []
        skills_by_id: dict[str, list[str]] = {str(p["id"]): [] for p in batch if p.get("id")}
        compact = [
            {"id": str(p["id"]), "title": p.get("title", ""), "snippet": (p.get("description") or "")[:300]}
            for p in batch
            if p.get("id")
        ]
        if not compact:
            return {"batch_results": [{"batch_index": idx, "skills_by_id": {}}]}

        base_prompt = SKILLS_BATCH_V1.format(postings_json=json.dumps(compact))
        structured = llm_factory("skills_batch").with_structured_output(BatchSkillsOutput)
        last_err: Exception | None = None
        prompt = base_prompt
        for attempt in range(3):
            try:
                out = structured.invoke(prompt)
                for item in out.items:
                    pid = item.id.strip()
                    if pid in skills_by_id:
                        skills_by_id[pid] = list(item.skills)
                return {"batch_results": [{"batch_index": idx, "skills_by_id": skills_by_id}]}
            except (ValidationError, Exception) as exc:
                last_err = exc
                prompt = f"{base_prompt}\nPrevious output failed validation ({exc}). Return valid BatchSkillsOutput."

        return {
            "batch_results": [{"batch_index": idx, "skills_by_id": {}, "error": f"batch {idx} failed: {last_err}"}],
            "errors": [f"skills batch {idx} failed after retries: {last_err}"],
        }

    def compute_stats(state: AgentState) -> dict[str, Any]:
        raw_postings = state.get("raw_postings") or []
        postings = state.get("postings") or []
        req = state.get("request") or {}
        country = None if req.get("unmapped_market") else (req.get("country") if req.get("country") in ALLOWED_COUNTRIES else "gb")
        retry_count = int(state.get("retry_count", 0))
        relevant_count = len(postings)
        retries_exhausted = relevant_count < MIN_RELEVANT and retry_count >= MAX_RETRIES
        cleaned = dedupe_and_clean_postings(raw_postings)
        plan = state.get("search_plan") or {}
        target_role = req.get("role") or state.get("raw_request", "")
        terms = list({target_role, *(plan.get("title_variants") or [])})
        candidates, dropped_prefilter_items = prefilter_with_reasons(cleaned["postings"], terms)
        relevant_ids = {str(p.get("id") or "") for p in postings if p.get("id")}
        relevance_excluded = [
            {
                "id": str(p.get("id") or ""),
                "title": str(p.get("title") or "(untitled)"),
                "company": str(p.get("company") or ""),
                "reason": "relevance filter (not relevant or unsure)",
                "redirect_url": p.get("redirect_url"),
            }
            for p in candidates
            if str(p.get("id") or "") not in relevant_ids
        ]
        all_excluded = list(cleaned.get("excluded") or []) + dropped_prefilter_items + relevance_excluded

        fetch_log = state.get("fetch_log") or []
        total_matches = 0
        ok_logs = [e for e in fetch_log if isinstance(e, dict) and e.get("status") == 200]
        if ok_logs:
            final_key = (ok_logs[-1].get("country"), ok_logs[-1].get("what"), ok_logs[-1].get("where"))
            trailing_same = []
            for entry in reversed(ok_logs):
                if (entry.get("country"), entry.get("what"), entry.get("where")) == final_key:
                    trailing_same.append(int(entry.get("total_matches") or entry.get("count") or 0))
                else:
                    break
            total_matches = max(trailing_same) if trailing_same else 0

        stats = compute_all_stats(
            postings=postings,
            batch_results=state.get("batch_results") or [],
            country=country,
            retry_count=retry_count,
            retries_exhausted=retries_exhausted,
            n_raw=len(raw_postings),
            n_after_dedupe=len(cleaned["postings"]),
            total_matches=total_matches,
        )
        stats["excluded"] = {"count": len(all_excluded), "items": all_excluded[:50]}
        limitations: list[str] = []
        assumptions: list[str] = []
        failed_b = stats["skills"]["failed_batches"]
        total_b = stats["skills"]["total_batches"]
        if failed_b:
            limitations.append(f"{failed_b} of {total_b} skill-analysis batches failed and were excluded.")
        if relevant_count > 0:
            limitations.append("Adzuna descriptions are often snippets; skill counts reflect snippet-visible skills only.")
            limitations.append("Employer-disclosed pay covers a self-selected subset of listings and carries selection bias.")
        elif not req.get("unmapped_market") and not retries_exhausted:
            limitations.append("No relevant postings remained to benchmark demand, pay, or skills.")
        comp = stats["compensation"]
        if comp["n_predicted_excluded"]:
            assumptions.append(f"Excluded {comp['n_predicted_excluded']} Adzuna-predicted salaries from disclosed pay stats.")
        if comp.get("n_hourly_normalised"):
            assumptions.append(f"Normalised {comp['n_hourly_normalised']} explicit hourly salaries to annual (x2080).")
        if comp.get("n_monthly_normalised"):
            assumptions.append(f"Normalised {comp['n_monthly_normalised']} explicit monthly salaries to annual (x12).")
        if comp["n_hourly_excluded"]:
            assumptions.append(f"Excluded {comp['n_hourly_excluded']} ambiguous sub-annual salaries to keep period annual.")
        if comp.get("predicted_reference_count"):
            ref_med = (
                f"{round(comp['predicted_reference_median'] / 100_000.0, 1):g} LPA"
                if comp.get("currency") == "INR" and comp.get("predicted_reference_median") is not None
                else f"{comp['predicted_reference_median']:,.0f} {comp['currency']}"
            )
            assumptions.append(f"Adzuna-estimated salary reference (not disclosed): {comp['predicted_reference_count']} postings, median {ref_med}.")
        if comp["n_mixed_currency_excluded"]:
            assumptions.append(f"Excluded {comp['n_mixed_currency_excluded']} non-{comp['currency']} postings to preserve single currency.")
        return {"stats": stats, "limitations": limitations, "assumptions": assumptions}

    def write_brief(state: AgentState) -> dict[str, Any]:
        stats = state.get("stats") or {}
        req = state.get("request") or {}
        limitations = list(state.get("limitations") or [])
        assumptions = list(state.get("assumptions") or [])
        errors = list(state.get("errors") or [])
        fetch_log = state.get("fetch_log") or []
        cache_hits = sum(1 for entry in fetch_log if entry.get("cache_hit"))
        demand_label = ((stats.get("demand_level") or stats.get("outlook")) or {}).get("label", "Low")

        base_prompt = BRIEF_V3.format(
            request_json=json.dumps(req),
            stats_json=json.dumps(stats),
            outlook_label=demand_label,
            limitations_json=json.dumps(limitations),
            assumptions_json=json.dumps(assumptions),
        )

        def _check_llm_prose(cand: BriefNarrative) -> str | None:
            combined = " ".join([cand.summary, cand.outlook_reason, *(t.statement for t in cand.insight_texts)])
            bad_digits = find_digits_in_prose(combined)
            if bad_digits:
                return f"Remove all digits/numbers {bad_digits}; Python injects exact numbers from stats"
            bad_words = find_banned_interpretation_words(combined)
            if bad_words:
                return f"Remove banned trend/value words {bad_words}; restate only facts present in <stats>"
            return None

        new_errors: list[str] = []
        new_assumptions: list[str] = []
        if (stats.get("counts") or {}).get("relevant", 0) == 0 or req.get("unusable") or req.get("unmapped_market"):
            narrative = build_deterministic_narrative(req, stats)
            used_llm = False
            est_tok = 0
            new_assumptions.append("Used deterministic template directly because 0 relevant postings were available.")
        else:
            narrative, est_tok, used_fb, _err = _invoke_with_repair(
                llm_factory, "write_brief", BriefNarrative, base_prompt, validate_fn=_check_llm_prose
            )
            used_llm = narrative is not None
            if used_fb:
                new_assumptions.append("Used fallback model for write_brief after primary retries failed.")
            if narrative is None:
                narrative = build_deterministic_narrative(req, stats)
                new_errors.append("write_brief failed LLM validation/grounding after retries; used deterministic fallback.")
                new_assumptions.append("Brief narrative generated from deterministic stats template.")

        brief_calls = int(getattr(_call_ctx, "count", 0))
        brief = assemble_market_brief(
            narrative=narrative,
            stats=stats,
            clarification_qa=state.get("clarification_qa") or [],
            retries=int(state.get("retry_count", 0)),
            cache_hits=cache_hits,
            errors=errors + new_errors,
            assumptions=assumptions + new_assumptions,
            limitations=limitations,
            prompt_versions=PROMPT_VERSIONS,
            node_metrics=list(state.get("node_metrics") or []) + [{"node": "write_brief", "est_tokens": est_tok, "llm_calls": brief_calls}],
            request=req,
            used_llm=used_llm,
        )
        return {"brief": brief.model_dump(), "errors": new_errors, "assumptions": new_assumptions, "node_metrics": [{"node": "write_brief", "est_tokens": est_tok, "llm_calls": brief_calls}]}

    def render_outputs(state: AgentState) -> dict[str, Any]:
        brief = MarketBrief.model_validate(state["brief"])
        if store is not None and state.get("use_memory", True):
            req = state.get("request") or {}
            c = req.get("country")
            if c in ALLOWED_COUNTRIES:
                save_preferences(
                    store,
                    state.get("user_id", "default"),
                    default_country=c,
                    default_currency=COUNTRY_CURRENCY.get(c),
                    salary_period="annual",
                )
        return {"markdown": to_markdown(brief)}

    def _timed(name: str, fn: Callable[[Any], dict[str, Any]]) -> Callable[[Any], dict[str, Any]]:
        def wrapper(st: Any) -> dict[str, Any]:
            _call_ctx.count = 0
            t0 = time.perf_counter()
            upd = fn(st)
            ms = round((time.perf_counter() - t0) * 1000.0, 2)
            calls = int(getattr(_call_ctx, "count", 0))
            if "node_metrics" not in upd:
                upd = dict(upd)
                upd["node_metrics"] = [{"node": name, "duration_ms": ms, "llm_calls": calls}]
            else:
                metrics = [dict(m) for m in upd["node_metrics"]]
                if metrics:
                    metrics[-1].setdefault("duration_ms", ms)
                    metrics[-1].setdefault("llm_calls", calls)
                upd["node_metrics"] = metrics
            return upd
        return wrapper

    return {
        "intake": _timed("intake", intake),
        "assess_clarity": _timed("assess_clarity", assess_clarity),
        "clarify": clarify,
        "merge_answers": _timed("merge_answers", merge_answers),
        "plan_search": _timed("plan_search", plan_search),
        "approve_plan": approve_plan,
        "fetch_postings": _timed("fetch_postings", fetch_postings),
        "dedupe_and_validate": _timed("dedupe_and_validate", dedupe_and_validate),
        "broaden_search": _timed("broaden_search", broaden_search),
        "dispatch_batches": dispatch_batches,
        "analyse_batch": _timed("analyse_batch", analyse_batch),
        "compute_stats": _timed("compute_stats", compute_stats),
        "write_brief": _timed("write_brief", write_brief),
        "render_outputs": _timed("render_outputs", render_outputs),
    }
