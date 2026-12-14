from datetime import datetime, timezone
from app.analysis import (
    assign_confidence,
    choose_hiring_outlook,
    compute_compensation_stats,
    compute_demand_stats,
    make_batches,
    merge_batch_skills,
)


def test_missing_salary_excluded_not_zero():
    postings = [
        {"id": "1", "salary_min": 80000, "salary_max": 100000, "salary_is_predicted": False},
        {"id": "2", "salary_min": None, "salary_max": None, "salary_is_predicted": False},
        {"id": "3", "salary_min": 0, "salary_max": 0, "salary_is_predicted": False},
    ]
    comp = compute_compensation_stats(postings, "us")
    assert comp["n_disclosed"] == 1
    assert comp["median"] == 90000.0
    assert comp["min"] == 90000.0


def test_predicted_salary_not_disclosed():
    postings = [
        {"id": "1", "salary_min": 80000, "salary_max": 100000, "salary_is_predicted": True},
        {"id": "2", "salary_min": 90000, "salary_max": 110000, "salary_is_predicted": "1"},
    ]
    comp = compute_compensation_stats(postings, "us")
    assert comp["n_disclosed"] == 0
    assert comp["disclosure_share"] == 0.0
    assert comp["median"] is None
    assert comp["n_predicted_excluded"] == 2


def test_hourly_and_mixed_currency_excluded():
    postings = [
        {"id": "1", "salary_min": 800000, "salary_max": 1000000, "salary_is_predicted": False},
        {"id": "2", "salary_min": 500, "salary_max": 700, "salary_is_predicted": False},  # hourly-looking in INR
        {"id": "3", "salary_min": 90000, "salary_max": 100000, "salary_is_predicted": False, "currency": "USD"},
    ]
    comp = compute_compensation_stats(postings, "in")
    assert comp["currency"] == "INR"
    assert comp["period"] == "annual"
    assert comp["n_disclosed"] == 1
    assert comp["n_hourly_excluded"] == 1
    assert comp["n_mixed_currency_excluded"] == 1


def test_skills_once_per_posting_and_aliases_merged():
    merged = merge_batch_skills([
        {"batch_index": 0, "skills_by_id": {"p1": ["Postgres", "PostgreSQL", "postgres", "k8s"], "p2": ["SQL", "sql"]}},
    ])
    counts = {s["skill"]: s["count"] for s in merged["top_skills"]}
    assert counts["PostgreSQL"] == 1
    assert counts["Kubernetes"] == 1
    assert counts["SQL"] == 1


def test_batch_size_invariance_over_450_postings():
    postings = [{"id": f"p{i}", "title": "Data Analyst"} for i in range(450)]
    batches_50 = make_batches(postings, batch_size=50)
    batches_120 = make_batches(postings, batch_size=120)
    assert len(batches_50) == 9
    assert len(batches_120) == 4

    res_50 = [
        {"batch_index": i, "skills_by_id": {p["id"]: ["SQL", "postgres"] if int(p["id"][1:]) % 2 == 0 else ["Python"] for p in b}}
        for i, b in enumerate(batches_50)
    ]
    res_120 = [
        {"batch_index": i, "skills_by_id": {p["id"]: ["SQL", "postgres"] if int(p["id"][1:]) % 2 == 0 else ["Python"] for p in b}}
        for i, b in enumerate(batches_120)
    ]
    m50, m120 = merge_batch_skills(res_50), merge_batch_skills(res_120)
    assert m50["n_analysed"] == m120["n_analysed"] == 450
    assert m50["top_skills"] == m120["top_skills"]


def test_confidence_thresholds_and_denominators():
    c9 = assign_confidence(n_relevant=9, n_disclosed=7, has_iqr=True, n_with_description=9, retry_count=0, retries_exhausted=False, snippets_only=False)
    c10 = assign_confidence(n_relevant=10, n_disclosed=8, has_iqr=True, n_with_description=10, retry_count=0, retries_exhausted=False, snippets_only=False)
    c29 = assign_confidence(n_relevant=29, n_disclosed=19, has_iqr=True, n_with_description=29, retry_count=0, retries_exhausted=False, snippets_only=False)
    c30 = assign_confidence(n_relevant=30, n_disclosed=20, has_iqr=True, n_with_description=30, retry_count=0, retries_exhausted=False, snippets_only=False)
    assert c9 == {"demand": "Low", "compensation": "Low", "skills": "Low", "outlook": "Low"}
    assert c10 == {"demand": "Medium", "compensation": "Medium", "skills": "Medium", "outlook": "Medium"}
    assert c29 == {"demand": "Medium", "compensation": "Medium", "skills": "Medium", "outlook": "Medium"}
    assert c30 == {"demand": "High", "compensation": "High", "skills": "High", "outlook": "High"}

    c_snip = assign_confidence(n_relevant=30, n_disclosed=20, has_iqr=True, n_with_description=30, retry_count=0, retries_exhausted=True, snippets_only=True)
    assert c_snip["skills"] == "Medium"
    assert c_snip["demand"] == "Medium"
    assert c_snip["outlook"] == "Low"


def test_outlook_all_branches_and_recency_stats():
    assert choose_hiring_outlook(n_relevant=5, employer_diversity=0.2, share_30d=0.1, median=100, iqr=10, top_skills=[])[0] == "Favourable"
    assert choose_hiring_outlook(n_relevant=60, employer_diversity=0.7, share_30d=0.4, median=100, iqr=10, top_skills=[])[0] == "Competitive"
    skills = [{"skill": "SQL", "share": 0.7}, {"skill": "Python", "share": 0.6}, {"skill": "Tableau", "share": 0.5}]
    assert choose_hiring_outlook(n_relevant=60, employer_diversity=0.7, share_30d=0.8, median=100, iqr=50, top_skills=skills)[0] == "Hard to fill"

    now = datetime(2026, 12, 14, tzinfo=timezone.utc)
    d = compute_demand_stats(
        [
            {"id": "1", "company": "A", "created": "2026-12-12T00:00:00Z"},
            {"id": "2", "company": "B", "created": "2026-12-01T00:00:00Z"},
            {"id": "3", "company": "C", "created": "bad-date"},
        ],
        now=now,
    )
    assert d["n_known_dates"] == 2
    assert d["n_unknown_dates"] == 1
    assert d["share_7d"] == 0.5
    assert d["share_30d"] == 1.0
