from app.analysis import choose_hiring_outlook, compute_compensation_stats, merge_batch_skills


def _disclosed_postings(salaries: list[float]) -> list[dict]:
    return [
        {
            "id": f"d-{i}",
            "title": "Data Analyst",
            "company": f"Co{i}",
            "location": "Bangalore",
            "salary_min": s,
            "salary_max": s,
            "salary_is_predicted": False,
            "created": "2026-12-10T00:00:00Z",
        }
        for i, s in enumerate(salaries, start=1)
    ]


def test_skill_bar_widths_proportional_to_max_count():
    merged = merge_batch_skills(
        [
            {
                "batch_index": 0,
                "skills_by_id": {
                    "1": ["SQL", "Python"],
                    "2": ["SQL", "Python"],
                    "3": ["SQL"],
                    "4": ["SQL", "Tableau"],
                },
            }
        ]
    )
    by_name = {s["skill"]: s for s in merged["top_skills"]}
    assert by_name["SQL"]["bar_width_pct"] == 100.0
    assert by_name["SQL"]["share_pct"] == 100.0
    assert by_name["Python"]["bar_width_pct"] == 50.0
    assert by_name["Python"]["share_pct"] == 50.0
    assert by_name["Tableau"]["bar_width_pct"] == 25.0
    assert by_name["Tableau"]["share_pct"] == 25.0


def test_compensation_has_band_and_bar_pct_thresholds():
    one = compute_compensation_stats(_disclosed_postings([100000.0]), country="us")
    assert one["has_band"] is False
    assert one["p25"] is None and one["p75"] is None
    assert one["bar_pct"] is None

    four = compute_compensation_stats(_disclosed_postings([80000, 90000, 100000, 110000]), country="us")
    assert four["has_band"] is False
    assert four["p25"] is None and four["p75"] is None
    assert four["bar_pct"] is None

    five = compute_compensation_stats(_disclosed_postings([60000, 80000, 100000, 120000, 140000]), country="us")
    assert five["has_band"] is True
    assert five["p25"] == 80000.0
    assert five["p75"] == 120000.0
    assert five["median"] == 100000.0
    assert five["bar_pct"] == {"iqr_left": 25.0, "iqr_width": 50.0, "med_left": 50.0}


def test_outlook_uses_7d_share_not_circular_30d():
    _label, _score, signals = choose_hiring_outlook(
        n_relevant=10,
        share_7d=0.40,
        top1_employer_share=0.5,
    )
    assert any("7d" in s for s in signals)
    assert not any("30d" in s for s in signals)


def test_outlook_demand_rubric_boundaries_and_zero_guard():
    # n=0 -> never Favourable, never Hard to fill
    assert choose_hiring_outlook(n_relevant=0, share_7d=1.0, top1_employer_share=0.0) == (
        "Competitive",
        0,
        ["insufficient_evidence"],
    )
    # Volume boundary: 29 vs 30 (with other signals off)
    assert choose_hiring_outlook(n_relevant=29, share_7d=0.1, top1_employer_share=0.5)[1] == 0
    assert choose_hiring_outlook(n_relevant=30, share_7d=0.1, top1_employer_share=0.5)[1] == 1
    # 7-day freshness boundary: 0.349 vs 0.35 (with volume on -> pushes score 1->2 Favourable->Competitive)
    assert choose_hiring_outlook(n_relevant=30, share_7d=0.349, top1_employer_share=0.5)[0] == "Favourable"
    assert choose_hiring_outlook(n_relevant=30, share_7d=0.35, top1_employer_share=0.5)[0] == "Competitive"
    # Top-1 employer concentration boundary: 0.251 vs 0.25 (at n=5 minimum)
    assert choose_hiring_outlook(n_relevant=5, share_7d=0.35, top1_employer_share=0.251)[0] == "Favourable"
    assert choose_hiring_outlook(n_relevant=5, share_7d=0.35, top1_employer_share=0.25)[0] == "Competitive"
    # Below minimum concentration sample (n=4), low top1 share does not trigger
    assert choose_hiring_outlook(n_relevant=4, share_7d=0.35, top1_employer_share=0.25)[1] == 1
    # Max demand score (3/3) never maps to "Hard to fill"
    label, score, _signals = choose_hiring_outlook(n_relevant=100, share_7d=0.9, top1_employer_share=0.1)
    assert score == 3
    assert label == "Competitive"
