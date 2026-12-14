from datetime import datetime, timezone
from typing import Any

from app.config import MAX_AGE_DAYS
from app.utils import normalise_company, normalise_text, parse_utc_datetime

_STOPWORDS = {"and", "or", "the", "of", "for", "in", "at", "to", "a", "an", "with"}


def _is_newer(candidate: datetime | None, existing: datetime | None) -> bool:
    if candidate is None:
        return False
    if existing is None:
        return True
    return candidate > existing


def dedupe_and_clean_postings(
    raw_postings: list[dict[str, Any]],
    *,
    max_age_days: int = MAX_AGE_DAYS,
    now: datetime | None = None,
) -> dict[str, Any]:
    """Validate, drop outdated rows, and dedupe postings keeping the newest copy."""
    ref_now = now or datetime.now(timezone.utc)
    n_malformed = 0
    n_outdated = 0
    n_dupes = 0

    by_id: dict[str, tuple[dict[str, Any], datetime | None]] = {}
    no_id_items: list[tuple[dict[str, Any], datetime | None]] = []

    for row in raw_postings:
        if not isinstance(row, dict):
            n_malformed += 1
            continue
        title = str(row.get("title") or "").strip()
        pid = str(row.get("id") or "").strip()
        url = str(row.get("redirect_url") or "").strip()
        if not title or (not pid and not url):
            n_malformed += 1
            continue

        dt = parse_utc_datetime(row.get("created"))
        if dt is not None and (ref_now - dt).days > max_age_days:
            n_outdated += 1
            continue

        enriched = dict(row)
        enriched["date_unknown"] = dt is None
        enriched["_created_ts"] = dt.isoformat() if dt else None

        if pid:
            if pid in by_id:
                n_dupes += 1
                if _is_newer(dt, by_id[pid][1]):
                    by_id[pid] = (enriched, dt)
            else:
                by_id[pid] = (enriched, dt)
        else:
            no_id_items.append((enriched, dt))

    by_composite: dict[tuple[str, str, str], tuple[dict[str, Any], datetime | None]] = {}
    unique_postings: list[dict[str, Any]] = []

    for item, dt in list(by_id.values()) + no_id_items:
        comp_key = (
            normalise_company(item.get("company")),
            normalise_text(item.get("title")),
            normalise_text(item.get("location")),
        )
        if comp_key == ("", "", ""):
            unique_postings.append(item)
            continue
        if comp_key in by_composite:
            n_dupes += 1
            if _is_newer(dt, by_composite[comp_key][1]):
                by_composite[comp_key] = (item, dt)
        else:
            by_composite[comp_key] = (item, dt)

    unique_postings.extend(item for item, _ in by_composite.values())
    return {
        "postings": unique_postings,
        "n_raw": len(raw_postings),
        "n_malformed_skipped": n_malformed,
        "n_outdated_dropped": n_outdated,
        "n_dupes_removed": n_dupes,
        "n_date_unknown": sum(1 for p in unique_postings if p.get("date_unknown")),
    }


def prefilter_by_title(postings: list[dict[str, Any]], query_terms: list[str]) -> tuple[list[dict[str, Any]], int]:
    """Cheap deterministic prefilter keeping postings that share >=1 role token in title or description."""
    tokens = {
        t
        for term in query_terms
        for t in normalise_text(term).replace("/", " ").replace("-", " ").split()
        if len(t) >= 2 and t not in _STOPWORDS
    }
    if not tokens:
        return postings, 0
    kept: list[dict[str, Any]] = []
    for p in postings:
        haystack = f"{normalise_text(p.get('title'))} {normalise_text(p.get('description'))}"
        if any(tok in haystack for tok in tokens):
            kept.append(p)
    return kept, len(postings) - len(kept)
