# Talent Market Scout — Technical Write-Up

## 1. Architecture
Talent Market Scout is built as a bounded LangGraph `StateGraph` rather than a free-roaming ReAct loop so control flow, termination, and quantitative accuracy remain auditable and testable. Plain JSON-serialisable state (`AgentState`, `TypedDict(total=False)`) flows through explicit nodes: `intake` -> `assess_clarity` -> (`clarify` -> `merge_answers`) -> `plan_search` -> `fetch_postings` -> `dedupe_and_validate` -> (`broaden_search` loop) -> `dispatch_batches` -> `analyse_batch` (`Send`) -> `compute_stats` -> `write_brief` -> `render_outputs`. Audit trails (`errors`, `assumptions`, `limitations`, `fetch_log`, `clarification_qa`), `raw_postings`, and parallel `batch_results` use `operator.add` reducers so sequential retries and `Send` workers merge safely without overwriting.

The boundary between LLM and code is strict: Gemini handles ambiguity judgement, search planning, bounded `@tool search_jobs` proposals, per-posting relevance and snippet skill extraction, and narrative text (`BriefNarrative`). Deterministic Python owns arg validation/clamping (enforcing market `country`), deduplication, retry limits (`MAX_RETRIES=2`), salary statistics (median, inclusive IQR, excluding missing/predicted/hourly/foreign-currency values), once-per-posting skill counts, confidence denominators, outlook labels, and post-hoc verification that LLM narrative numbers exist in `stats`.

## 2. Human-in-the-Loop
Ambiguous requests route via `route_after_clarity` to `clarify`, which invokes `interrupt({"questions": [...]})` as its very first operation and pauses on a `MemorySaver` checkpoint keyed by `thread_id`. The CLI collects answers and resumes via `Command(resume=answers)` with the same `thread_id`. Because LangGraph re-runs an interrupted node from line 1 upon resume, `clarify` performs zero side effects before `interrupt()`—question generation lives in the preceding checkpointed `assess_clarity` node so questions cannot drift or double-execute. If a user gives vague answers (e.g., `"idk"` or blank), `merge_answers` selects a standard interpretation, logs it under `assumptions`, and proceeds once rather than trapping the user in an infinite clarification loop.

## 3. Honest Failure Modes
- **Snippet-bounded skills:** Adzuna descriptions are truncated; rare or late-listed skills are systematically undercounted (capped at `Medium` confidence).
- **Predicted vs disclosed salaries:** In our Austin run, 43 of 49 postings carried Adzuna-predicted salaries (`salary_is_predicted="1"`). Excluding them preserves honesty but leaves small disclosed denominators (`n=4` in Bangalore, `n=6` in Austin) vulnerable to outliers.
- **Demand != supply:** Low posting count can reflect aggregator coverage or title conventions rather than talent scarcity.
- **Deduplication and relevance limits:** Normalised `(company, title, location)` keys can miss near-duplicates across staffing agencies, while title/snippet relevance can misclassify borderline postings.
- **Formatting and runtime limits:** LLM narrative must copy exact stats, occasionally surfacing raw floats (e.g., `0.8913...` diversity) before display rounding; `MemorySaver` does not survive process restarts; and `require_env()` assumes Gemini and Adzuna keys are present at startup.

## 4. What's Next
With more time I would add: (1) a persistent `SqliteSaver`/`PostgresSaver` checkpointer and optional second `interrupt()` for search-plan approval; (2) a minimal web UI supporting pause/resume; (3) multi-source job connectors (with explicit currency/period normalisation); and (4) an automated golden evaluation suite tracking prompt accuracy across versions.
