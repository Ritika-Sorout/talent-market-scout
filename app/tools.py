import hashlib
import json
import json as _json
import os
import time
from pathlib import Path
from typing import Any
import httpx
from langchain_core.tools import tool
from pydantic import ValidationError
from app.config import (
    ADZUNA_CACHE_DIR,
    ADZUNA_CACHE_TTL_S,
    ALLOWED_COUNTRIES,
    MAX_DAYS_OLD_LIMIT,
    MAX_PAGE,
    MAX_RESULTS_PER_PAGE,
    REQUEST_TIMEOUT_S,
)
from app.schemas import SearchJobsArgs


def normalise_posting(raw: dict[str, Any]) -> dict[str, Any]:
    """Convert one raw Adzuna result dict into a compact, flat posting dict."""
    pred = str(raw.get("salary_is_predicted", "0")).strip().lower() in ("1", "true")
    company = raw.get("company") if isinstance(raw.get("company"), dict) else {}
    location = raw.get("location") if isinstance(raw.get("location"), dict) else {}
    return {
        "id": str(raw.get("id", "")).strip(),
        "title": str(raw.get("title", "")).strip(),
        "company": str(company.get("display_name", "")).strip(),
        "location": str(location.get("display_name", "")).strip(),
        "description": str(raw.get("description", "")).strip(),
        "created": raw.get("created"),
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        "salary_is_predicted": pred,
        "contract_type": raw.get("contract_type"),
        "redirect_url": raw.get("redirect_url"),
    }


class AdzunaClient:
    BASE_URL = "https://api.adzuna.com/v1/api/jobs"

    def __init__(
        self,
        app_id: str | None = None,
        app_key: str | None = None,
        client: httpx.Client | None = None,
        cache_dir: str | Path | None = None,
        cache_ttl_s: float = ADZUNA_CACHE_TTL_S,
        max_http_retries: int = 2,
        sleep_fn: Any = None,
    ) -> None:
        self.app_id = app_id if app_id is not None else os.getenv("ADZUNA_APP_ID", "")
        self.app_key = app_key if app_key is not None else os.getenv("ADZUNA_APP_KEY", "")
        self._client = client
        self.cache_dir = Path(cache_dir) if cache_dir is not None else Path(ADZUNA_CACHE_DIR)
        self.cache_ttl_s = cache_ttl_s
        self.max_http_retries = max_http_retries
        self._sleep = sleep_fn or time.sleep


    def _cache_path(self, *, country, what, where, page, results_per_page, max_days_old) -> Path:
        key = {"country": country, "what": what.strip().lower(), "where": (where or "").strip().lower(),
               "page": page, "results_per_page": results_per_page, "max_days_old": max_days_old}
        digest = hashlib.sha256(_json.dumps(key, sort_keys=True).encode()).hexdigest()
        return self.cache_dir / f"{digest}.json"

    def _read_cache(self, path: Path) -> dict[str, Any] | None:
        try:
            if self.cache_ttl_s <= 0 or not path.exists():
                return None
            if time.time() - path.stat().st_mtime > self.cache_ttl_s:
                return None
            data = _json.loads(path.read_text())
        except (OSError, ValueError):
            return None
        return data if isinstance(data, dict) and isinstance(data.get("results"), list) else None

    def _write_cache(self, path: Path, data: dict[str, Any]) -> None:
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(_json.dumps(data))
        except OSError:
            pass  # cache failure must never fail the search

    def _result_from_data(self, data, *, country, what, where, page, cache_hit):
        postings = [normalise_posting(r) for r in data["results"] if isinstance(r, dict)]
        return {
            "status": "ok",
            "count": int(data.get("count") or 0),
            "postings": postings,
            "log": {"country": country, "what": what, "where": where, "page": page,
                    "status": 200, "count": len(postings), "total_matches": int(data.get("count") or 0),
                    "cache_hit": cache_hit},
        }

    def search(
        self,
        *,
        country: str,
        what: str,
        where: str | None = None,
        page: int = 1,
        results_per_page: int = 20,
        max_days_old: int | None = None,
    ) -> dict[str, Any]:
        cache_path = self._cache_path(country=country, what=what, where=where, page=page,
                                      results_per_page=results_per_page, max_days_old=max_days_old)
        cached = self._read_cache(cache_path)
        if cached is not None:
            return self._result_from_data(cached, country=country, what=what, where=where, page=page, cache_hit=True)
        params: dict[str, Any] = {
            "app_id": self.app_id,
            "app_key": self.app_key,
            "what": what,
            "results_per_page": results_per_page,
            "content-type": "application/json",
        }
        if where:
            params["where"] = where
        if max_days_old is not None:
            params["max_days_old"] = max_days_old

        url = f"{self.BASE_URL}/{country}/search/{page}"
        for attempt in range(self.max_http_retries + 1):
            try:
                if self._client is not None:
                    resp = self._client.get(url, params=params)
                else:
                    with httpx.Client(timeout=REQUEST_TIMEOUT_S) as c:
                        resp = c.get(url, params=params)
                if resp.status_code == 429:
                    if attempt < self.max_http_retries:
                        ra = resp.headers.get("Retry-After")
                        try:
                            delay = min(max(float(ra), 0.0), 10.0) if ra is not None else float(2**attempt)
                        except ValueError:
                            delay = float(2**attempt)
                        self._sleep(delay)
                        continue
                    return {
                        "status": "error", "kind": "rate_limit", "http_status": 429,
                        "postings": [], "log": {"country": country, "what": what, "where": where, "page": page, "status": 429, "count": 0},
                    }
                if resp.status_code >= 500 and attempt < self.max_http_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                if resp.status_code != 200:
                    kind = "auth" if resp.status_code in (401, 403) else "http"
                    return {
                        "status": "error", "kind": kind, "http_status": resp.status_code,
                        "postings": [], "log": {"country": country, "what": what, "where": where, "page": page, "status": resp.status_code, "count": 0},
                    }
                data = resp.json()
                results = data.get("results")
                if not isinstance(results, list):
                    return {
                        "status": "error", "kind": "malformed", "http_status": 200,
                        "postings": [], "log": {"country": country, "what": what, "where": where, "page": page, "status": "malformed", "count": 0},
                    }
                if self.cache_ttl_s > 0:
                    self._write_cache(cache_path, data)
                return self._result_from_data(data, country=country, what=what, where=where, page=page, cache_hit=False)
            except httpx.TimeoutException as exc:
                if attempt < self.max_http_retries:
                    self._sleep(0.5 * (2**attempt))
                    continue
                return {
                    "status": "error", "kind": "timeout", "detail": str(exc),
                    "postings": [], "log": {"country": country, "what": what, "where": where, "page": page, "status": "timeout", "count": 0},
                }
            except (httpx.HTTPError, ValueError) as exc:
                return {
                    "status": "error", "kind": "malformed", "detail": str(exc),
                    "postings": [], "log": {"country": country, "what": what, "where": where, "page": page, "status": "error", "count": 0},
                }




def validate_search_args(
    raw_args: dict[str, Any],
    forced_country: str,
) -> tuple[SearchJobsArgs | None, str | None, list[str]]:
    """Validate model-proposed tool args against SearchJobsArgs and enforce market country.

    Returns (validated_args, error_message, notes).
    """
    notes: list[str] = []
    if not isinstance(raw_args, dict):
        return None, "Tool arguments must be a JSON object.", notes
    try:
        parsed = SearchJobsArgs.model_validate(raw_args)
    except ValidationError as exc:
        return None, f"Invalid search_jobs arguments: {exc.errors()[0]['msg']}", notes

    # Enforce hard config bounds even if schema limits change later
    clamped_page = min(max(parsed.page, 1), MAX_PAGE)
    clamped_rpp = min(max(parsed.results_per_page, 1), MAX_RESULTS_PER_PAGE)
    clamped_days = (
        min(max(parsed.max_days_old, 1), MAX_DAYS_OLD_LIMIT)
        if parsed.max_days_old is not None
        else None
    )
    if clamped_page != parsed.page or clamped_rpp != parsed.results_per_page or clamped_days != parsed.max_days_old:
        notes.append("Clamped search_jobs pagination/age bounds to config limits.")

    target_country = forced_country if forced_country in ALLOWED_COUNTRIES else parsed.country
    if parsed.country != target_country:
        notes.append(f"Overrode model country '{parsed.country}' with market country '{target_country}'.")

    clean = SearchJobsArgs(
        what=parsed.what.strip(),
        where=parsed.where.strip() if parsed.where else None,
        country=target_country,  # type: ignore[arg-type]
        page=clamped_page,
        results_per_page=clamped_rpp,
        max_days_old=clamped_days,
    )
    return clean, None, notes


def make_search_jobs_tool(client: AdzunaClient):
    """Build a LangChain @tool bound to an injectable AdzunaClient."""

    @tool(args_schema=SearchJobsArgs)
    def search_jobs(
        what: str,
        country: str,
        where: str | None = None,
        page: int = 1,
        results_per_page: int = 50,
        max_days_old: int | None = 30,
    ) -> str:
        """Fetch job postings from Adzuna for a title query, market country, and optional location."""
        res = client.search(
            country=country,
            what=what,
            where=where,
            page=page,
            results_per_page=results_per_page,
            max_days_old=max_days_old,
        )
        # Return compact summary to the LLM; full postings are captured separately by the node
        return json.dumps({
            "status": res["status"],
            "kind": res.get("kind"),
            "count": res.get("count", 0),
            "fetched": len(res.get("postings", [])),
        })

    return search_jobs
