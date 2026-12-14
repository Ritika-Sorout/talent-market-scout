# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief (demand & recency, employer-disclosed compensation, snippet-derived skills, market snapshot, hiring outlook, clickable posting evidence, and audit run notes) using Gemini (`langchain-google-genai`) and the Adzuna Jobs API.

**Core engineering rule:** deterministic Python computes every statistic, limit, and confidence tag; the LLM handles language judgement, tool-call proposals within validated bounds, per-posting extraction, and constrained narrative.

## Architecture

- `intake` (loads optional LangGraph `Store` preferences) -> `assess_clarity`
- `assess_clarity` -> (`clarify [interrupt #1]` -> `merge_answers`, capped at 2 rounds; unmapped markets fail fast without guessing `'us'`) -> `plan_search`
- `plan_search` -> `approve_plan [interrupt #2]` (approve / edit / cancel) -> `fetch_postings` (`@tool search_jobs`, `SearchJobsArgs` validation + 24h cache) -> `dedupe_and_validate`
- `dedupe_and_validate` -> `broaden_search` -> `fetch_postings` (if `relevant < 15` and `retries < 2`)
- `dispatch_batches` -> `analyse_batch` (`Send`, `BATCH_SIZE=50`) -> `compute_stats` -> `write_brief` (primary x2 + `GEMINI_FALLBACK_MODEL` + deterministic fallback) -> `render_outputs` -> `END`

## State, Checkpointing & Memory

- **State (`app/state.py`):** JSON-serialisable `AgentState(TypedDict, total=False)` with `operator.add` reducers on `clarification_qa`, `fetch_log`, `errors`, `assumptions`, `limitations`, `node_metrics`, `raw_postings`, and `batch_results`.
- **Checkpointer (`app/graph.py`):** `SqliteSaver` (`.cache/checkpoints.sqlite`) for CLI and web UI persistence across process restarts; `MemorySaver` default for isolated tests.
- **Long-term Store (`app/memory.py`):** LangGraph `InMemoryStore` saves `default_country`, `default_currency`, and `salary_period` across runs (toggleable and clearable in the web UI).

## Setup & Running

~~~zsh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
~~~

Fill `.env` locally with `GOOGLE_API_KEY`, `GEMINI_MODEL` (`gemini-3.5-flash-lite`), `GEMINI_FALLBACK_MODEL` (`gemini-3.5-flash`), `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`.

**CLI:**

~~~zsh
python main.py --request "Data Analyst, Bangalore" --out-prefix samples/clear_request
python main.py --request "Engineer, Texas" --out-prefix samples/ambiguous_request
python main.py --thread-id <paused-thread-id>
~~~

**Minimalist Web UI (FastAPI SSE + single-page HTML/JS — zero Node build step):**

~~~zsh
uvicorn app.web:app --reload
~~~

Open `http://127.0.0.1:8000` for live SSE node streaming, collapsible State inspector, Clarification & Plan Approval pause cards, salary range bar, skills bars, clickable Evidence drawers, Memory toggle/clear, and JSON/Markdown downloads.

## Design Decisions & Policies

- **One currency, one pay period:** Country fixes market currency (`COUNTRY_CURRENCY`); annual only. Explicit hourly (`x2080`) and monthly (`x12`) salaries are normalised with logged assumptions; unlabelled sub-annual or foreign-currency postings are excluded and logged.
- **Predicted salaries, LPA & indicative bands (`MIN_DISCLOSED = 5`, `MIN_SOLID_DISCLOSED = 10`):** `salary_is_predicted` values are excluded from disclosed salary median/IQR and disclosure share. INR compensation displays consistently in **LPA**. Below `MIN_DISCLOSED` no band is recommended (`Insufficient disclosure`); bands built from `5–9` disclosed postings (`n < 10`) are marked **indicative**, and disclosed-pay selection bias is logged in limitations. Missing salary is `None`, never `0`.
- **Multi-page fetch & `total_matches`:** `fetch_postings` paginates up to `MAX_PAGE = 3` (`50` results/page), tracks Adzuna's `total_matches` for the final query separately from sampled/relevant counts, and logs an **Excluded postings** drawer with exclusion reasons (`malformed`, `duplicate`, `outdated`, `prefilter`, `relevance`).
- **Skills (`>= 50` chars) & alias table:** Aliases (`postgres` -> `PostgreSQL`, `py` -> `Python`, `k8s` -> `Kubernetes`) are deduplicated per posting (`set`) over postings with descriptions `>= MIN_SKILL_DESC_CHARS` (`50`), reporting `avg_snippet_chars`, an alias/normalisation table, Python-scaled `bar_width_pct`, and **Low** snippet confidence cap.
- **Demand level (config-driven rubric: High / Moderate / Low):** Thresholds live in `app/config.py` (`OUTLOOK_VOL_THRESHOLD = 30`, `OUTLOOK_FRESH_7D_THRESHOLD = 0.35`, `OUTLOOK_TOP1_CONC_MAX = 0.25`, `DEMAND_HIGH_SCORE = 2`, `DEMAND_MODERATE_SCORE = 1`). Uses 7-day freshness share (not circular 30-day filter), excludes `disclosure_share`, and maps `score >= 2 -> High`, `score == 1 -> Moderate`, `score == 0` or `n=0 -> Low` (`"Insufficient evidence"`, `Low` confidence).
- **Split insight lines & factual `BRIEF_V3` guard:** Each insight renders a code-generated `[Computed]` line separately from the LLM `[Interpreted]` restatement line, with `[Observed]` placed inside evidence drawers. `BRIEF_V3` rejects digits and banned trend/value words (`momentum`, `growth`, `surge`, `trend`, `healthy`, `robust`). Execution progress shows a fixed-width label column with ms and per-node LLM call counts.

## Testing, Samples & Limitations

~~~zsh
pytest -q
~~~

- **Samples:** `samples/clear_request.{json,md}` and `samples/ambiguous_request.{json,md}` (regenerated from real Gemini + Adzuna runs).
- **CI & Python versions:** `.github/workflows/ci.yml` configures GitHub Actions on Python `3.12`, `3.13`, and `3.15`; local test verification ran on Python `3.15.2`.
- **Limitations:** Snippet-bounded skills; posting volume != talent supply; low disclosed-salary shares suppress bands when `< 5` disclosed postings exist; single-market currency per brief.
- **Write-up & License:** `docs/writeup.md` and `LICENSE` (MIT).

_Job data: Adzuna_
