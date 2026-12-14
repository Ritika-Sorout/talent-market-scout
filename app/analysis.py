from datetime import datetime, timezone
from typing import Any

from app.config import (
    DEMAND_HIGH_SCORE,
    DEMAND_MODERATE_SCORE,
    MAX_AGE_DAYS,
    MIN_DISCLOSED,
    MIN_SKILL_DESC_CHARS,
    MIN_SOLID_DISCLOSED,
    OUTLOOK_FRESH_7D_THRESHOLD,
    OUTLOOK_MIN_SAMPLE_FOR_CONC,
    OUTLOOK_TOP1_CONC_MAX,
    OUTLOOK_VOL_THRESHOLD,
)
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
    excluded: list[dict[str, Any]] = []

    def _mk_excluded(row: dict[str, Any], reason: str) -> dict[str, Any]:
        return {
            "id": str(row.get("id") or ""),
            "title": str(row.get("title") or "(untitled)"),
            "company": str(row.get("company") or ""),
            "reason": reason,
            "redirect_url": row.get("redirect_url"),
        }

    by_id: dict[str, tuple[dict[str, Any], datetime | None]] = {}
    no_id_items: list[tuple[dict[str, Any], datetime | None]] = []

    for row in raw_postings:
        if not isinstance(row, dict):
            n_malformed += 1
            excluded.append({"id": "", "title": "(non-dict entry)", "company": "", "reason": "malformed entry", "redirect_url": None})
            continue
        title = str(row.get("title") or "").strip()
        pid = str(row.get("id") or "").strip()
        url = str(row.get("redirect_url") or "").strip()
        if not title or (not pid and not url):
            n_malformed += 1
            excluded.append(_mk_excluded(row, "malformed (missing id or title)"))
            continue

        dt = parse_utc_datetime(row.get("created"))
        if dt is not None and (ref_now - dt).days > max_age_days:
            n_outdated += 1
            excluded.append(_mk_excluded(row, f"outdated (> {max_age_days} days)"))
            continue

        enriched = dict(row)
        enriched["date_unknown"] = dt is None
        enriched["_created_ts"] = dt.isoformat() if dt else None

        if pid:
            if pid in by_id:
                n_dupes += 1
                if _is_newer(dt, by_id[pid][1]):
                    excluded.append(_mk_excluded(by_id[pid][0], "duplicate id (superseded)"))
                    by_id[pid] = (enriched, dt)
                else:
                    excluded.append(_mk_excluded(enriched, "duplicate id"))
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
                excluded.append(_mk_excluded(by_composite[comp_key][0], "duplicate (company, title, location)"))
                by_composite[comp_key] = (item, dt)
            else:
                excluded.append(_mk_excluded(item, "duplicate (company, title, location)"))
        else:
            by_composite[comp_key] = (item, dt)

    unique_postings.extend(item for item, _ in by_composite.values())
    return {
        "postings": unique_postings,
        "excluded": excluded,
        "n_raw": len(raw_postings),
        "n_malformed_skipped": n_malformed,
        "n_outdated_dropped": n_outdated,
        "n_dupes_removed": n_dupes,
        "n_date_unknown": sum(1 for p in unique_postings if p.get("date_unknown")),
    }


def prefilter_with_reasons(
    postings: list[dict[str, Any]], query_terms: list[str]
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return (kept, excluded_with_reasons) for postings sharing >=1 role token."""
    tokens = {
        t
        for term in query_terms
        for t in normalise_text(term).replace("/", " ").replace("-", " ").split()
        if len(t) >= 2 and t not in _STOPWORDS
    }
    if not tokens:
        return postings, []
    kept: list[dict[str, Any]] = []
    excluded: list[dict[str, Any]] = []
    for p in postings:
        haystack = f"{normalise_text(p.get('title'))} {normalise_text(p.get('description'))}"
        if any(tok in haystack for tok in tokens):
            kept.append(p)
        else:
            excluded.append(
                {
                    "id": str(p.get("id") or ""),
                    "title": str(p.get("title") or "(untitled)"),
                    "company": str(p.get("company") or ""),
                    "reason": "unrelated title/snippet prefilter",
                    "redirect_url": p.get("redirect_url"),
                }
            )
    return kept, excluded


def prefilter_by_title(postings: list[dict[str, Any]], query_terms: list[str]) -> tuple[list[dict[str, Any]], int]:
    """Cheap deterministic prefilter keeping postings that share >=1 role token in title or description."""
    kept, excluded = prefilter_with_reasons(postings, query_terms)
    return kept, len(excluded)

from collections import Counter
import math
import statistics
from app.config import BATCH_SIZE, COUNTRY_CURRENCY

SKILL_ALIASES: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "ms excel": "Excel",
    "microsoft excel": "Excel",
    "excel": "Excel",
    "sql": "SQL",
    "python": "Python",
    "py": "Python",
    "aws": "AWS",
    "gcp": "GCP",
    "azure": "Azure",
    "tableau": "Tableau",
    "r": "R",
    "dbt": "dbt",
    "snowflake": "Snowflake",
    "spark": "Spark",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "Scikit-learn",
    "sklearn": "Scikit-learn",
    "docker": "Docker",
    "git": "Git",
}

HOURLY_FLOOR_BY_CURRENCY: dict[str, float] = {
    "INR": 5000.0,
    "USD": 1000.0,
    "GBP": 1000.0,
    "EUR": 1000.0,
    "CAD": 1000.0,
    "AUD": 1000.0,
    "SGD": 1000.0,
}


def canonicalise_skill(raw: str) -> str:
    cleaned = " ".join(str(raw).strip().split())
    if not cleaned:
        return ""
    low = cleaned.lower()
    if low in SKILL_ALIASES:
        return SKILL_ALIASES[low]
    if cleaned.isupper() and len(cleaned) <= 5:
        return cleaned
    return cleaned.title()


def make_batches(postings: list[dict[str, Any]], batch_size: int = BATCH_SIZE) -> list[list[dict[str, Any]]]:
    if not postings:
        return []
    size = max(1, batch_size)
    return [postings[i : i + size] for i in range(0, len(postings), size)]


def merge_batch_skills(
    batch_results: list[dict[str, Any]],
    *,
    eligible_ids: set[str] | None = None,
) -> dict[str, Any]:
    """Deterministically merge per-posting skills across batches (order & batch-size invariant)."""
    ordered = sorted(batch_results, key=lambda b: int(b.get("batch_index", 0)))
    skills_by_posting: dict[str, set[str]] = {}
    aliases_applied: dict[str, str] = {}
    failed_batches = 0

    for batch in ordered:
        if batch.get("error"):
            failed_batches += 1
        for pid, raw_skills in (batch.get("skills_by_id") or {}).items():
            key = str(pid)
            if eligible_ids is not None and key not in eligible_ids:
                continue
            bucket = skills_by_posting.setdefault(key, set())
            for s in raw_skills or []:
                raw_clean = " ".join(str(s).strip().split())
                canon = canonicalise_skill(s)
                if canon:
                    if raw_clean and raw_clean != canon:
                        aliases_applied[raw_clean] = canon
                    bucket.add(canon)

    counter: Counter[str] = Counter()
    for skill_set in skills_by_posting.values():
        for s in skill_set:
            counter[s] += 1

    n_analysed = len(skills_by_posting)
    denom = len(eligible_ids) if eligible_ids is not None else n_analysed
    max_count = max(counter.values(), default=0)
    top_skills = [
        {
            "skill": skill,
            "count": count,
            "share": (count / denom) if denom else 0.0,
            "share_pct": round(count / denom * 100, 1) if denom else 0.0,
            "bar_width_pct": round(count / max_count * 100, 1) if max_count else 0.0,
        }
        for skill, count in sorted(counter.items(), key=lambda kv: (-kv[1], kv[0]))
    ]
    return {
        "n_analysed": n_analysed,
        "n_desc_qualified": denom,
        "failed_batches": failed_batches,
        "total_batches": len(ordered),
        "aliases_applied": dict(sorted(aliases_applied.items())),
        "top_skills": top_skills,
    }


def compute_demand_stats(
    postings: list[dict[str, Any]],
    *,
    now: datetime | None = None,
) -> dict[str, Any]:
    ref_now = now or datetime.now(timezone.utc)
    ages: list[float] = []
    n_unknown = 0
    n_7d = 0
    n_30d = 0
    employers: Counter[str] = Counter()
    display_name_for: dict[str, str] = {}

    for p in postings:
        dt = parse_utc_datetime(p.get("_created_ts") or p.get("created"))
        if dt is None:
            n_unknown += 1
        else:
            age_days = max(0.0, (ref_now - dt).total_seconds() / 86400.0)
            ages.append(age_days)
            if age_days <= 7.0:
                n_7d += 1
            if age_days <= 30.0:
                n_30d += 1

        raw_co = str(p.get("company") or "").strip()
        norm_co = normalise_company(raw_co)
        if norm_co:
            employers[norm_co] += 1
            display_name_for.setdefault(norm_co, raw_co)

    n_known = len(ages)
    n_rel = len(postings)
    top1_count = max(employers.values(), default=0)
    top1_employer_share = round(top1_count / n_rel, 3) if n_rel else 0.0
    top_employers = [
        {"company": display_name_for[k], "count": c}
        for k, c in sorted(employers.items(), key=lambda kv: (-kv[1], display_name_for[kv[0]]))[:10]
    ]
    return {
        "n_relevant": n_rel,
        "n_known_dates": n_known,
        "n_unknown_dates": n_unknown,
        "n_within_7d": n_7d,
        "n_within_30d": n_30d,
        "share_7d": round(n_7d / n_known, 3) if n_known else None,
        "share_30d": round(n_30d / n_known, 3) if n_known else None,
        "median_age_days": round(statistics.median(ages), 1) if ages else None,
        "distinct_employers": len(employers),
        "employer_diversity": round(len(employers) / n_rel, 3) if n_rel else 0.0,
        "top1_employer_share": top1_employer_share,
        "top_employers": top_employers,
    }


def compute_compensation_stats(postings: list[dict[str, Any]], country: str | None) -> dict[str, Any]:
    currency = COUNTRY_CURRENCY.get(country) if country else None
    hourly_floor = HOURLY_FLOOR_BY_CURRENCY.get(currency, 1000.0)

    disclosed_values: list[float] = []
    predicted_values: list[float] = []
    disclosed_posting_ids: set[str] = set()
    n_predicted_excluded = 0
    n_hourly_excluded = 0
    n_hourly_normalised = 0
    n_monthly_normalised = 0
    n_mixed_currency_excluded = 0
    n_missing = 0

    for p in postings:
        p_curr = p.get("currency")
        if p_curr and currency and str(p_curr).strip().upper() != currency:
            n_mixed_currency_excluded += 1
            continue

        smin = p.get("salary_min")
        smax = p.get("salary_max")
        nums = [float(x) for x in (smin, smax) if isinstance(x, (int, float)) and float(x) > 0]

        if str(p.get("salary_is_predicted", False)).strip().lower() in ("1", "true"):
            n_predicted_excluded += 1
            if nums:
                pv = sum(nums) / len(nums)
                if pv >= hourly_floor:
                    predicted_values.append(pv)
            continue

        if not nums:
            n_missing += 1
            continue
        val = sum(nums) / len(nums)

        period_hint = " ".join(
            str(p.get(k) or "") for k in ("salary_period", "contract_type", "contract_time", "title", "description")
        ).lower()
        explicit_hourly = (str(p.get("salary_period") or "").lower() == "hourly") or any(
            tok in period_hint for tok in ("/hr", "per hour", "hourly rate")
        )
        explicit_monthly = (str(p.get("salary_period") or "").lower() == "monthly") or any(
            tok in period_hint for tok in ("/month", "per month", "monthly", " pcm")
        )

        if explicit_hourly and val < hourly_floor * 5:
            val = val * 2080.0
            n_hourly_normalised += 1
        elif explicit_monthly and val < hourly_floor * 20:
            val = val * 12.0
            n_monthly_normalised += 1
        elif "hourly" in str(p.get("contract_type") or p.get("contract_time") or "").lower() or val < hourly_floor:
            n_hourly_excluded += 1
            continue

        disclosed_values.append(val)
        if p.get("id"):
            disclosed_posting_ids.add(str(p["id"]))

    disclosed_values.sort()
    n_disc = len(disclosed_values)
    n_rel = len(postings)
    q1 = q3 = iqr = median = s_min = s_max = None
    if n_disc >= 1:
        median = statistics.median(disclosed_values)
        s_min = disclosed_values[0]
        s_max = disclosed_values[-1]
    if n_disc >= MIN_DISCLOSED:
        q1, _m, q3 = statistics.quantiles(disclosed_values, n=4, method="inclusive")
        iqr = q3 - q1

    has_band = n_disc >= MIN_DISCLOSED
    is_indicative = 0 < n_disc < MIN_SOLID_DISCLOSED
    p25 = q1
    p75 = q3
    bar_pct = None
    if (
        has_band
        and s_min is not None
        and s_max is not None
        and s_max > s_min
        and p25 is not None
        and p75 is not None
        and median is not None
    ):
        span = s_max - s_min
        bar_pct = {
            "iqr_left": round((p25 - s_min) / span * 100, 1),
            "iqr_width": round((p75 - p25) / span * 100, 1),
            "med_left": round((median - s_min) / span * 100, 1),
        }

    def _to_lpa(v: float | None) -> float | None:
        return round(v / 100_000.0, 1) if (v is not None and currency == "INR") else None

    return {
        "currency": currency,
        "display_unit": "LPA" if currency == "INR" else (f"{currency} per year" if currency else None),
        "period": "annual" if currency else None,
        "n_relevant": n_rel,
        "n_disclosed": n_disc,
        "disclosure_share": round(n_disc / n_rel, 3) if n_rel else 0.0,
        "n_predicted_excluded": n_predicted_excluded,
        "predicted_reference_count": len(predicted_values),
        "predicted_reference_median": round(statistics.median(predicted_values), 2) if predicted_values else None,
        "predicted_reference_median_lpa": _to_lpa(statistics.median(predicted_values)) if predicted_values else None,
        "n_hourly_excluded": n_hourly_excluded,
        "n_hourly_normalised": n_hourly_normalised,
        "n_monthly_normalised": n_monthly_normalised,
        "n_mixed_currency_excluded": n_mixed_currency_excluded,
        "n_missing": n_missing,
        "disclosed_ids": sorted(disclosed_posting_ids),
        "min": s_min,
        "max": s_max,
        "median": median,
        "q1": q1,
        "q3": q3,
        "p25": p25,
        "p75": p75,
        "iqr": iqr,
        "median_lpa": _to_lpa(median),
        "p25_lpa": _to_lpa(p25),
        "p75_lpa": _to_lpa(p75),
        "has_band": has_band,
        "is_indicative": is_indicative,
        "bar_pct": bar_pct,
    }


def assign_confidence(
    *,
    n_relevant: int,
    n_disclosed: int,
    has_iqr: bool,
    n_with_description: int,
    retry_count: int,
    retries_exhausted: bool,
    snippets_only: bool = True,
) -> dict[str, str]:
    if n_relevant >= 30:
        demand = "Medium" if retries_exhausted else "High"
    elif n_relevant >= 10:
        demand = "Medium"
    else:
        demand = "Low"

    if n_disclosed >= 20 and has_iqr:
        comp = "High"
    elif n_disclosed >= 8:
        comp = "Medium"
    else:
        comp = "Low"

    if snippets_only:
        skills = "Low"
    elif n_with_description >= 30:
        skills = "High"
    elif n_with_description >= 10:
        skills = "Medium"
    else:
        skills = "Low"

    if n_relevant < 10 or retries_exhausted:
        outlook = "Low"
    elif n_relevant >= 30 and retry_count == 0:
        outlook = "High"
    else:
        outlook = "Medium"

    return {"demand": demand, "compensation": comp, "skills": skills, "outlook": outlook}


def choose_demand_level(
    *,
    n_relevant: int,
    share_7d: float | None = None,
    top1_employer_share: float = 1.0,
) -> tuple[str, int, list[str]]:
    """Deterministic demand-only level rubric (High / Moderate / Low).

    Signal directions (each adds +1 toward higher demand):
      1. n_relevant >= OUTLOOK_VOL_THRESHOLD (30): higher posting volume -> more active demand.
      2. share_7d >= OUTLOOK_FRESH_7D_THRESHOLD (0.35): higher 7-day share -> fresher hiring velocity.
      3. top1_employer_share <= OUTLOOK_TOP1_CONC_MAX (0.25) when n_relevant >= 5: lower single-employer
         concentration -> broader multi-employer demand.

    disclosure_share is intentionally excluded (regional/company transparency rules confound demand).
    For n_relevant == 0, returns "Low" with ["insufficient_evidence"].
    """
    if n_relevant <= 0:
        return "Low", 0, ["insufficient_evidence"]

    score = 0
    signals: list[str] = []

    if n_relevant >= OUTLOOK_VOL_THRESHOLD:
        score += 1
        signals.append(f"volume(n>={OUTLOOK_VOL_THRESHOLD})")
    if share_7d is not None and share_7d >= OUTLOOK_FRESH_7D_THRESHOLD:
        score += 1
        signals.append(f"fresh_7d(>={OUTLOOK_FRESH_7D_THRESHOLD:.0%})")
    if n_relevant >= OUTLOOK_MIN_SAMPLE_FOR_CONC and top1_employer_share <= OUTLOOK_TOP1_CONC_MAX:
        score += 1
        signals.append(f"low_top1_concentration(<={OUTLOOK_TOP1_CONC_MAX:.0%})")

    if score >= DEMAND_HIGH_SCORE:
        label = "High"
    elif score >= DEMAND_MODERATE_SCORE:
        label = "Moderate"
    else:
        label = "Low"
    return label, score, signals


choose_hiring_outlook = choose_demand_level


def compute_all_stats(
    *,
    postings: list[dict[str, Any]],
    batch_results: list[dict[str, Any]],
    country: str,
    retry_count: int,
    retries_exhausted: bool,
    n_raw: int,
    n_after_dedupe: int,
    total_matches: int | None = None,
    min_desc_chars: int = MIN_SKILL_DESC_CHARS,
    now: datetime | None = None,
) -> dict[str, Any]:
    demand = compute_demand_stats(postings, now=now)
    comp = compute_compensation_stats(postings, country=country)
    desc_lengths = [len(str(p.get("description") or "").strip()) for p in postings]
    avg_snippet_chars = round(sum(desc_lengths) / len(desc_lengths)) if desc_lengths else 0
    eligible_ids = {
        str(p["id"])
        for p in postings
        if p.get("id") and len(str(p.get("description") or "").strip()) >= min_desc_chars
    }
    skills = merge_batch_skills(batch_results, eligible_ids=eligible_ids)
    skills["min_desc_chars"] = min_desc_chars
    skills["avg_snippet_chars"] = avg_snippet_chars
    skills["alias_table"] = [{"alias": k, "canonical": v} for k, v in sorted(SKILL_ALIASES.items())]
    n_with_desc = len(eligible_ids)

    confidence = assign_confidence(
        n_relevant=demand["n_relevant"],
        n_disclosed=comp["n_disclosed"],
        has_iqr=comp["iqr"] is not None,
        n_with_description=n_with_desc,
        retry_count=retry_count,
        retries_exhausted=retries_exhausted,
        snippets_only=True,
    )
    demand_label, demand_score, demand_signals = choose_demand_level(
        n_relevant=demand["n_relevant"],
        share_7d=demand["share_7d"],
        top1_employer_share=demand["top1_employer_share"],
    )
    snapshot = compute_market_snapshot(postings, demand)
    disclosed_ids = set(comp.pop("disclosed_ids", []))
    evidence = collect_insight_evidence(postings, disclosed_ids)
    return {
        "counts": {
            "total_matches": n_raw if total_matches is None else int(total_matches),
            "raw": n_raw,
            "after_dedupe": n_after_dedupe,
            "relevant": demand["n_relevant"],
            "analysed": skills["n_analysed"],
            "with_description": n_with_desc,
        },
        "demand": demand,
        "compensation": comp,
        "skills": skills,
        "confidence": confidence,
        "demand_level": {
            "label": demand_label,
            "score": demand_score,
            "signals": demand_signals,
        },
        "market_snapshot": snapshot,
        "evidence": evidence,
    }


import re as _re

_REMOTE_RE = _re.compile(r"\b(remote|work from home|wfh|telecommute)\b", _re.I)
_HYBRID_RE = _re.compile(r"\b(hybrid)\b", _re.I)
_ONSITE_RE = _re.compile(r"\b(on[- ]?site|in[- ]?office)\b", _re.I)
_ENTRY_RE = _re.compile(r"\b(intern|junior|jr\.?|entry[- ]level|graduate|fresher|associate)\b", _re.I)
_SENIOR_RE = _re.compile(r"\b(senior|sr\.?|lead|principal|staff|architect|head|director|manager)\b", _re.I)
_MID_RE = _re.compile(r"\b(mid[- ]level|intermediate|ii|iii)\b", _re.I)


def compute_market_snapshot(
    postings: list[dict[str, Any]],
    demand: dict[str, Any],
) -> dict[str, Any]:
    n_7 = int(demand.get("n_within_7d", 0))
    n_30 = int(demand.get("n_within_30d", 0))
    n_known = int(demand.get("n_known_dates", 0))
    n_unk = int(demand.get("n_unknown_dates", 0))
    recency_hist = {
        "within_7d": n_7,
        "days_8_to_30": max(0, n_30 - n_7),
        "over_30d": max(0, n_known - n_30),
        "unknown": n_unk,
    }
    remote_mix = {"remote": 0, "hybrid": 0, "onsite": 0, "unspecified": 0}
    seniority_mix = {"entry_junior": 0, "mid": 0, "senior_lead": 0, "unspecified": 0}
    for p in postings:
        blob = f"{p.get('title', '')} {p.get('description', '')} {p.get('contract_type', '')}"
        if _HYBRID_RE.search(blob):
            remote_mix["hybrid"] += 1
        elif _REMOTE_RE.search(blob):
            remote_mix["remote"] += 1
        elif _ONSITE_RE.search(blob):
            remote_mix["onsite"] += 1
        else:
            remote_mix["unspecified"] += 1

        title = str(p.get("title") or "")
        if _SENIOR_RE.search(title):
            seniority_mix["senior_lead"] += 1
        elif _ENTRY_RE.search(title):
            seniority_mix["entry_junior"] += 1
        elif _MID_RE.search(title):
            seniority_mix["mid"] += 1
        else:
            seniority_mix["unspecified"] += 1

    return {
        "top_employers": (demand.get("top_employers") or [])[:5],
        "recency_histogram": recency_hist,
        "remote_mix": remote_mix,
        "seniority_mix": seniority_mix,
    }


def collect_insight_evidence(
    postings: list[dict[str, Any]],
    disclosed_ids: set[str],
    limit: int = 5,
) -> dict[str, list[dict[str, Any]]]:
    def _ev(p: dict[str, Any]) -> dict[str, Any]:
        return {
            "id": str(p.get("id") or ""),
            "title": str(p.get("title") or ""),
            "company": str(p.get("company") or ""),
            "redirect_url": p.get("redirect_url"),
        }

    demand_ev = [_ev(p) for p in postings[:limit]]
    comp_ev = [_ev(p) for p in postings if str(p.get("id") or "") in disclosed_ids][:limit]
    skills_ev = [_ev(p) for p in postings if str(p.get("description") or "").strip()][:limit]
    return {"demand": demand_ev, "compensation": comp_ev, "skills": skills_ev}
