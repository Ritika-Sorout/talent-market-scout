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
- **Predicted salaries & minimum disclosure (`MIN_DISCLOSED = 5`):** `salary_is_predicted` values are excluded from disclosed salary median/IQR and disclosure share. When disclosed postings `< MIN_DISCLOSED`, no band is recommended (`low=None`, `high=None`) and the brief displays `"Insufficient disclosure (n of N postings, x%)"`. Missing salary is `None`, never `0`.
- **Multi-page fetch & `total_matches`:** `fetch_postings` paginates up to `MAX_PAGE = 3` (`50` results/page), tracks Adzuna's `total_matches` for the final query separately from sampled/relevant counts, and displays `"N total matches, M sampled, K relevant"`.
- **Once-per-posting skills & Python-scaled UI:** Aliases (`postgres` -> `PostgreSQL`, `py` -> `Python`, `k8s` -> `Kubernetes`) are deduplicated per posting (`set`) before counting. `bar_width_pct` (`count / max_count * 100`), `share_pct`, `p25`/`p75`, `has_band`, and `bar_pct` are computed in Python and passed to the UI.
- **Demand level (config-driven rubric: High / Moderate / Low):** Thresholds live in `app/config.py` (`OUTLOOK_VOL_THRESHOLD = 30`, `OUTLOOK_FRESH_7D_THRESHOLD = 0.35`, `OUTLOOK_TOP1_CONC_MAX = 0.25`, `DEMAND_HIGH_SCORE = 2`, `DEMAND_MODERATE_SCORE = 1`). Uses 7-day freshness share (not circular 30-day filter), excludes `disclosure_share` (confounded by regional pay-transparency rules), and maps `score >= 2 -> High`, `score == 1 -> Moderate`, `score == 0` or `n=0 -> Low` (`"Insufficient evidence"`, `Low` confidence).
- **Structured brief invariants (`V2` prompts):** `BRIEF_V2` requires digit-free qualitative prose (`find_digits_in_prose` guard rejects digits); Python injects pre-formatted quantitative facts (`format_stats_facts`) and derives per-insight `evidence_tags` (`Observed`, `Computed`, `Interpreted`) from actual data presence. Unusable/gibberish inputs (`_is_structurally_usable` + `ClarityAssessment.unintelligible`) short-circuit via `request["unusable"]` without overloading `retry_count`.

## Testing, Samples & Limitations

~~~zsh
pytest -q
~~~

- **Samples:** `samples/clear_request.{json,md}` and `samples/ambiguous_request.{json,md}` (regenerated from real Gemini + Adzuna runs).
- **CI & Python versions:** `.github/workflows/ci.yml` configures GitHub Actions on Python `3.12`, `3.13`, and `3.15`; local test verification ran on Python `3.15.2`.
- **Limitations:** Snippet-bounded skills; posting volume != talent supply; low disclosed-salary shares suppress bands when `< 5` disclosed postings exist; single-market currency per brief.
- **Write-up & License:** `docs/writeup.md` and `LICENSE` (MIT).

_Job data: Adzuna_
