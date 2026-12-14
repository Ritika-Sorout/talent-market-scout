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
- **Predicted salaries excluded:** `salary_is_predicted` values are excluded from disclosed salary median/IQR and disclosure share (reported separately as a non-disclosed reference). Missing salary is `None`, never `0`.
- **Once-per-posting skills:** Aliases (`postgres` -> `PostgreSQL`, `py` -> `Python`, `k8s` -> `Kubernetes`) are deduplicated per posting (`set`) before counting.
- **Confidence thresholds:** Demand (`n_relevant`: High >= 30, Medium 10-29, Low < 10); Compensation (`n_disclosed`: High >= 20 with IQR, Medium 8-19, Low < 8); Skills (`n_with_description`: capped at **Medium** for Adzuna snippets).
- **Hiring outlook:** Scored 0-5 across volume (`n>=50`), employer diversity (`>=0.6`), 30d recency (`>=0.6`), IQR/median (`>=0.4`), and top-3 skill concentration (`>=0.5`) -> `Favourable` / `Competitive` / `Hard to fill`.

## Testing, Samples & Limitations

~~~zsh
pytest -q
~~~

- **Samples:** `samples/clear_request.{json,md}` and `samples/ambiguous_request.{json,md}` (real live runs).
- **Limitations:** Snippet-bounded skills; posting volume != talent supply; disclosed salaries are a minority of postings (4/46 Bangalore, 6/49 Austin); single-market currency per brief.
- **Write-up & License:** `docs/writeup.md` and `LICENSE` (MIT). CI runs `pytest -q` on push/PR via `.github/workflows/ci.yml`.

_Job data: Adzuna_
