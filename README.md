# Talent Market Scout Agent

A human-in-the-loop LangGraph agent that turns a hiring request into an evidence-backed talent market brief (demand & recency, employer-disclosed compensation, snippet-derived skills, hiring outlook, and audit run notes) using Gemini (`langchain-google-genai`) and the Adzuna Jobs API.

**Core engineering rule:** deterministic Python computes every statistic, limit, and confidence tag; the LLM handles language judgement, tool-call proposals within validated bounds, per-posting extraction, and constrained narrative.

## Architecture

- `intake` -> `assess_clarity` -> (`clarify [interrupt()]` -> `merge_answers`) -> `plan_search`
- `plan_search` -> `fetch_postings` (`@tool search_jobs`, arg validation + 24h cache) -> `dedupe_and_validate`
- `dedupe_and_validate` -> `broaden_search` -> `fetch_postings` (if `relevant < 15` and `retries < 2`)
- `dispatch_batches` -> `analyse_batch` (`Send`, `BATCH_SIZE=50`) -> `compute_stats` -> `write_brief` -> `render_outputs` -> `END`

## State Schema (`app/state.py`)

| Field | Type | Reducer | Written by |
|---|---|---|---|
| `raw_request` | `str` | overwrite | caller |
| `request`, `clarity`, `search_plan` | `dict` | overwrite | `intake`/`merge_answers`, `assess_clarity`, `plan_search`/`broaden_search` |
| `clarification_qa`, `fetch_log`, `errors`, `assumptions`, `limitations` | `list` | `operator.add` | `clarify`, tool/graph nodes |
| `raw_postings`, `batch_results` | `list[dict]` | `operator.add` | `fetch_postings`, `analyse_batch` (`Send`) |
| `postings`, `relevant_count`, `retry_count` | `list`/`int` | overwrite | `dedupe_and_validate`, `plan_search`/`broaden_search` |
| `stats`, `brief`, `markdown` | `dict`/`str` | overwrite | `compute_stats`, `write_brief`, `render_outputs` |

## Setup & Running

~~~zsh
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
~~~

Fill `.env` locally with `GOOGLE_API_KEY`, `GEMINI_MODEL` (e.g. `gemini-3.5-flash-lite`), `ADZUNA_APP_ID`, and `ADZUNA_APP_KEY`.

~~~zsh
# Clear request (skips clarification)
python main.py --request "Data Analyst, Bangalore" --out-prefix samples/clear_request

# Ambiguous request (pauses via interrupt, resumes with Command on same thread_id)
python main.py --request "Engineer, Texas" --out-prefix samples/ambiguous_request
~~~

## Design Decisions & Policies

- **One currency, one pay period:** Country fixes market currency (`COUNTRY_CURRENCY`); annual only. Hourly/foreign-currency entries are excluded and logged.
- **Predicted salaries excluded:** `salary_is_predicted` values are excluded from disclosed salary median/IQR and disclosure share. Missing salary is `None`, never `0`.
- **Once-per-posting skills:** Aliases (`postgres` -> `PostgreSQL`, `py` -> `Python`, `k8s` -> `Kubernetes`) are deduplicated per posting (`set`) before counting.
- **Confidence thresholds:** Demand (`n_relevant`: High >= 30, Medium 10-29, Low < 10); Compensation (`n_disclosed`: High >= 20 with IQR, Medium 8-19, Low < 8); Skills (`n_with_description`: capped at **Medium** for Adzuna snippets).
- **Hiring outlook:** Scored 0-5 across volume (`n>=50`), employer diversity (`>=0.6`), 30d recency (`>=0.6`), IQR/median (`>=0.4`), and top-3 skill concentration (`>=0.5`) -> `Favourable` / `Competitive` / `Hard to fill`.

## Testing, Samples & Limitations

~~~zsh
pytest -q
~~~

- **Samples:** `samples/clear_request.{json,md}` and `samples/ambiguous_request.{json,md}` (real live runs).
- **Limitations:** Snippet-bounded skills; posting volume != talent supply; `MemorySaver` is in-memory; disclosed salaries are a minority of postings (4/46 Bangalore, 6/49 Austin).
- **Write-up:** `docs/writeup.md`.

_Job data: Adzuna_
