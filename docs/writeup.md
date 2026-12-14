# Talent Market Scout — Technical Write-Up

## 1. Architecture
Talent Market Scout is built as a bounded LangGraph `StateGraph` rather than a free-roaming ReAct loop so control flow, termination, and quantitative accuracy remain auditable and testable. Plain JSON-serialisable state (`AgentState`, `TypedDict(total=False)`) flows through explicit nodes: `intake` -> `assess_clarity` -> (`clarify` -> `merge_answers`) -> `plan_search` -> `approve_plan` -> `fetch_postings` -> `dedupe_and_validate` -> (`broaden_search` loop) -> `dispatch_batches` -> `analyse_batch` (`Send`) -> `compute_stats` -> `write_brief` -> `render_outputs`. Audit trails (`errors`, `assumptions`, `limitations`, `node_metrics`, `fetch_log`, `clarification_qa`), `raw_postings`, and parallel `batch_results` use `operator.add` reducers so retries and `Send` workers merge safely.

The boundary between LLM and code is strict: Gemini handles ambiguity judgement, search planning, bounded `@tool search_jobs` proposals, per-posting relevance and snippet skill extraction, and narrative text (`BriefNarrative`). Deterministic Python owns arg validation/clamping (enforcing market `country`), deduplication, retry limits (`MAX_RETRIES=2`), salary statistics (median, inclusive IQR, explicit hourly/monthly normalisation, excluding missing/predicted/foreign-currency values), once-per-posting skill counts, confidence denominators, outlook labels, market snapshots, clickable posting evidence, and post-hoc verification that narrative numbers exist in `stats` (retrying with `GEMINI_FALLBACK_MODEL` before deterministic fallback).

## 2. Human-in-the-Loop & Memory
The graph supports two `interrupt()` pauses: `clarify` (1–3 targeted questions when ambiguous, capped at 2 rounds) and `approve_plan` (approve, edit `title_variants`/`where`/`max_days_old`, or cancel before fetching). Both place `interrupt()` before any side effects so `Command(resume=...)` re-runs safely. Runtime CLI and FastAPI SSE UI use `SqliteSaver` (`.cache/checkpoints.sqlite`) so paused `thread_id`s survive process restarts, while LangGraph `InMemoryStore` persists user market preferences across runs with UI toggle and clear controls. Unmapped locations fail fast into a `Low`-confidence brief instead of silently guessing a country.

## 3. Honest Failure Modes
- **Snippet-bounded skills:** Adzuna descriptions are truncated; rare or late-listed skills are systematically undercounted (capped at `Medium` confidence).
- **Predicted vs disclosed salaries:** In our Austin run, 43 of 49 postings carried Adzuna-predicted salaries (`salary_is_predicted="1"`). Excluding them preserves honesty but leaves small disclosed denominators (`n=4` in Bangalore, `n=6` in Austin) vulnerable to outliers.
- **Demand != supply:** Low posting count can reflect aggregator coverage or title conventions rather than talent scarcity.
- **Deduplication and relevance limits:** Normalised `(company, title, location)` keys can miss near-duplicates across agencies, while title/snippet relevance can misclassify borderline postings.
- **Store & deployment scope:** `InMemoryStore` resets on server restart (unlike `SqliteSaver` checkpoints), and the FastAPI app is verified locally rather than hosted publicly.

## 4. What's Next
With more time I would add: (1) SQLite/Postgres-backed `Store` persistence alongside `SqliteSaver`; (2) public cloud deployment (Render/Fly) of the FastAPI SSE app; (3) multi-source job connectors with explicit currency normalisation; and (4) an automated golden evaluation suite tracking prompt accuracy across model releases.
