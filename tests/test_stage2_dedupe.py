from datetime import datetime, timezone
from app.analysis import dedupe_and_clean_postings, prefilter_by_title


def test_duplicates_removed_and_newest_kept():
    now = datetime(2026, 12, 13, tzinfo=timezone.utc)
    raw = [
        {"id": "1", "title": "Data Analyst", "company": "Acme Pvt Ltd", "location": "Bangalore", "created": "2026-12-01T10:00:00Z"},
        {"id": "1", "title": "Data Analyst", "company": "Acme Pvt Ltd", "location": "Bangalore", "created": "2026-12-05T10:00:00Z"},
        {"id": "2", "title": "data analyst", "company": "Acme Ltd.", "location": "bangalore", "created": "2026-12-10T10:00:00Z"},
        {"id": "3", "title": "BI Analyst", "company": "Beta Inc", "location": "Bangalore", "created": "bad-date"},
        {"id": "4", "title": "Old Role", "company": "Old Co", "location": "Bangalore", "created": "2026-01-01T00:00:00Z"},
        {"id": "", "title": ""},
    ]
    res = dedupe_and_clean_postings(raw, max_age_days=60, now=now)
    assert res["n_dupes_removed"] == 2
    assert res["n_outdated_dropped"] == 1
    assert res["n_malformed_skipped"] == 1
    assert res["n_date_unknown"] == 1
    assert len(res["postings"]) == 2
    acme = next(p for p in res["postings"] if p["title"].lower() == "data analyst")
    assert acme["id"] == "2"


def test_prefilter_drops_unrelated_postings():
    postings = [
        {"id": "1", "title": "Senior Data Analyst", "description": "SQL and Python"},
        {"id": "2", "title": "Delivery Driver", "description": "Must hold valid licence"},
    ]
    kept, dropped = prefilter_by_title(postings, ["Data Analyst"])
    assert [p["id"] for p in kept] == ["1"]
    assert dropped == 1
