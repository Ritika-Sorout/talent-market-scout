import re
from typing import Any
from app.config import MIN_DISCLOSED, MIN_SKILL_DESC_CHARS, MIN_SOLID_DISCLOSED
from app.schemas import (
    BriefNarrative,
    DemandLevel,
    EvidenceItem,
    ExcludedPosting,
    Insight,
    MarketBrief,
    MarketSnapshot,
    QA,
    Recommendations,
    RunNotes,
    SalaryBand,
)

_NUMBER_RE = re.compile(r"(?<![A-Za-z0-9_.])\d[\d,]*(?:\.\d+)?%?")
_DIGIT_RE = re.compile(r"\d")
BANNED_PROSE_WORDS = ("momentum", "growth", "surge", "trend", "healthy", "robust")
_BANNED_PROSE_RE = re.compile(
    r"\b(momentum|growth|surge[sd]?|surging|trend[s]?|trending|healthy|robust)\b",
    re.I,
)


def find_digits_in_prose(text: str) -> list[str]:
    """Return any digit runs present in LLM-written prose (must be empty for BRIEF_V2/V3)."""
    return _NUMBER_RE.findall(text or "") or _DIGIT_RE.findall(text or "")


def find_banned_interpretation_words(text: str) -> list[str]:
    """Return any banned trend or value-judgement words present in LLM-written prose."""
    seen: list[str] = []
    for m in _BANNED_PROSE_RE.finditer(text or ""):
        word = m.group(0).lower()
        if word not in seen:
            seen.append(word)
    return seen


def derive_evidence_tags(insight_id: str, stats: dict[str, Any], *, used_llm: bool) -> list[str]:
    """Derive top-level Computed / Interpreted tags (Observed lives on evidence drawers)."""
    counts = stats.get("counts") or {}
    comp = stats.get("compensation") or {}
    tags: list[str] = []

    if insight_id == "demand":
        if counts.get("after_dedupe", 0) > 0 or counts.get("relevant", 0) > 0:
            tags.append("Computed")
    elif insight_id == "compensation":
        if counts.get("relevant", 0) > 0 or comp.get("n_disclosed", 0) > 0 or comp.get("n_predicted_excluded", 0) > 0:
            tags.append("Computed")
    elif insight_id == "skills":
        if counts.get("analysed", 0) > 0:
            tags.append("Computed")

    if used_llm:
        tags.append("Interpreted")
    return tags


def format_stats_facts(stats: dict[str, Any], request: dict[str, Any] | None = None) -> dict[str, str]:
    """Pre-format exact quantitative lead sentences from Python stats (never LLM-generated)."""
    req = request or {}
    role = req.get("role") or "target role"
    loc = req.get("location") or req.get("country") or "target market"
    counts = stats.get("counts") or {}
    demand = stats.get("demand") or {}
    comp = stats.get("compensation") or {}
    skills = stats.get("skills") or {}
    outlook = stats.get("demand_level") or stats.get("outlook") or {}

    n_rel = counts.get("relevant", 0)
    n_disc = comp.get("n_disclosed", 0)
    top_names = [s["skill"] for s in (skills.get("top_skills") or [])[:5]]
    skills_str = ", ".join(top_names) if top_names else "none consistently identified in snippets"

    if n_rel == 0:
        summary_lead = f"0 relevant postings were retrieved for {role} in {loc}."
    else:
        summary_lead = (
            f"{counts.get('total_matches', n_rel)} total matches, {counts.get('raw', n_rel)} sampled, {n_rel} relevant "
            f"for {role} in {loc} across {demand.get('distinct_employers', 0)} distinct {_plural(demand.get('distinct_employers', 0), 'employer')} "
            f"({n_disc} of {n_rel} {_plural(n_rel, 'posting')}, {_fmt_pct(n_disc, n_rel)} disclose pay)."
        )

    n_known = demand.get("n_known_dates", 0)
    n_7d = demand.get("n_within_7d", 0)
    freshness_str = (
        f"{n_7d} of {n_known} dated {_plural(n_known, 'posting')} ({_fmt_pct(n_7d, n_known)}) appeared in the past 7 days"
        if n_known
        else "posting dates were unavailable"
    )
    demand_lead = (
        f"Found {n_rel} relevant {_plural(n_rel, 'posting')} from {demand.get('distinct_employers', 0)} {_plural(demand.get('distinct_employers', 0), 'employer')}; "
        f"{freshness_str}."
    )

    curr = comp.get("currency") or "local currency"
    is_ind = 0 < n_disc < MIN_SOLID_DISCLOSED
    ind_note = " (indicative, n < 10)" if is_ind else ""
    if comp.get("median") is not None and comp.get("has_band"):
        if curr == "INR":
            band_str = f"median {_fmt_salary(comp['median'], curr)}, IQR {_fmt_lpa_num(comp['p25'])}-{_fmt_lpa_num(comp['p75'])} LPA"
        else:
            band_str = f"median {comp['median']:,.0f} {curr}, IQR {comp['p25']:,.0f}-{comp['p75']:,.0f}"
        compensation_lead = (
            f"{n_disc} of {n_rel} {_plural(n_rel, 'posting')} ({_fmt_pct(n_disc, n_rel)}) disclose annual salary "
            f"({band_str}){ind_note}."
        )
    elif comp.get("median") is not None:
        med_str = _fmt_salary(comp["median"], curr) if curr == "INR" else f"{comp['median']:,.0f} {curr}"
        compensation_lead = (
            f"Insufficient disclosure ({n_disc} of {n_rel} {_plural(n_rel, 'posting')}, {_fmt_pct(n_disc, n_rel)}) to recommend a salary band; "
            f"predicted salaries are excluded and the limited disclosed median is {med_str}{ind_note}."
        )
    else:
        compensation_lead = (
            f"Insufficient disclosure (0 of {n_rel} {_plural(n_rel, 'posting')}, 0%) for {curr} annual salary "
            f"(predicted values excluded)."
        )

    n_qual = skills.get("n_desc_qualified", counts.get("with_description", 0))
    min_chars = skills.get("min_desc_chars", MIN_SKILL_DESC_CHARS)
    avg_chars = skills.get("avg_snippet_chars", 0)
    if n_qual > 0:
        skills_lead = (
            f"Top skills in {n_qual} {_plural(n_qual, 'posting')} with description >= {min_chars} chars "
            f"(avg snippet length: {avg_chars} chars): {skills_str}."
        )
    else:
        skills_lead = (
            f"No postings met the >= {min_chars}-char description threshold (avg snippet length: {avg_chars} chars) for skill extraction."
        )

    distinct_emp = demand.get("distinct_employers", 0)
    demand_level_lead = (
        ""
        if n_rel == 0
        else f"{n_rel} relevant {_plural(n_rel, 'posting')} across {distinct_emp} distinct {_plural(distinct_emp, 'employer')} ({freshness_str})."
    )
    return {
        "summary_lead": summary_lead,
        "demand_lead": demand_lead,
        "compensation_lead": compensation_lead,
        "skills_lead": skills_lead,
        "demand_level_lead": demand_level_lead,
    }


def allowed_numbers_from_stats(stats: dict[str, Any]) -> set[float]:
    """Collect every numeric literal present in stats (plus rounded % equivalents and window constants)."""
    allowed: set[float] = {0.0, 1.0, 2.0, 3.0, 7.0, 30.0, 50.0, 60.0, 90.0}

    def _walk(obj: Any) -> None:
        if isinstance(obj, bool):
            return
        if isinstance(obj, (int, float)):
            val = float(obj)
            allowed.add(val)
            allowed.add(round(val, 1))
            allowed.add(float(round(val)))
            if 0.0 <= val <= 1.0:
                pct = val * 100.0
                allowed.add(round(pct, 1))
                allowed.add(float(round(pct)))
        elif isinstance(obj, dict):
            for v in obj.values():
                _walk(v)
        elif isinstance(obj, list):
            for v in obj:
                _walk(v)

    _walk(stats)
    return allowed


def find_ungrounded_numbers(text: str, allowed: set[float]) -> list[str]:
    """Return any numeric tokens in LLM text that cannot be traced back to stats."""
    bad: list[str] = []
    for raw in _NUMBER_RE.findall(text or ""):
        cleaned = raw.rstrip("%").replace(",", "")
        try:
            num = float(cleaned)
        except ValueError:
            continue
        if num not in allowed and round(num, 1) not in allowed:
            bad.append(raw)
    return bad


def _plural(n: int, word: str) -> str:
    return word if n == 1 else f"{word}s"


def _fmt_pct(num: int | float, den: int | float | None = None) -> str:
    pct = (float(num) / float(den) * 100.0) if den else float(num) * 100.0
    rounded = round(pct, 1)
    text = f"{rounded:.1f}".rstrip("0").rstrip(".")
    return f"{text}%"


def _fmt_lpa_num(val: float) -> str:
    lpa = round(float(val) / 100_000.0, 1)
    return f"{lpa:.1f}".rstrip("0").rstrip(".")


def _fmt_salary(val: float, currency: str | None) -> str:
    """Format INR values consistently as LPA (1 decimal stripped) and other currencies as annual integers."""
    if currency == "INR":
        return f"{_fmt_lpa_num(val)} LPA"
    return f"{float(val):,.0f}"


def _clean_prose_text(text: str) -> str:
    """Normalise raw float amounts (e.g. 2550000.0), decimal ratios (0.024), and '1 postings'."""
    def _fix_big_float(m: re.Match[str]) -> str:
        return f"{int(m.group(1)):,}"

    def _fix_ratio(m: re.Match[str]) -> str:
        val = float(m.group(0))
        return _fmt_pct(val)

    out = re.sub(r"\b(\d{3,})\.0\b", _fix_big_float, text or "")
    out = re.sub(r"\b0\.\d{1,3}\b", _fix_ratio, out)
    out = re.sub(r"\b1\s+postings\b", "1 posting", out)
    return out


_SUPPLY_CAVEAT = "Based on posting volume only; does not measure candidate supply."


def _format_demand_reason(raw_reason: str, n_relevant: int) -> str:
    """Keep demand level reason non-circular, one single line, and always append supply caveat."""
    if n_relevant <= 0:
        return f"Insufficient evidence (0 relevant postings, Low confidence). {_SUPPLY_CAVEAT}"
    cleaned = " ".join((raw_reason or "").split()).strip()
    cleaned = re.sub(r"\s*Based on posting volume only;?\s*does not measure candidate supply\.?", "", cleaned, flags=re.I).strip()
    if cleaned and not cleaned.endswith((".", "!", "?")):
        cleaned += "."
    return f"{cleaned} {_SUPPLY_CAVEAT}".strip()


def build_deterministic_narrative(request: dict[str, Any], stats: dict[str, Any]) -> BriefNarrative:
    """Safe fallback narrative built 100% from computed stats when LLM brief generation/grounding fails."""
    role = request.get("role") or "target role"
    loc = request.get("location") or request.get("country", "target market")
    counts = stats.get("counts", {})
    n_rel = counts.get("relevant", 0)
    facts = format_stats_facts(stats, request=request)

    if n_rel == 0:
        summary = (
            f"No relevant postings were retrieved for {role} in {loc}. "
            f"Evidence is insufficient to benchmark pay or demand reliably."
        )
    else:
        summary = (
            f"{facts['summary_lead']} "
            f"Posting volume reflects employer demand rather than candidate supply."
        )

    reason = _format_demand_reason(facts["demand_level_lead"], n_rel)
    return BriefNarrative(
        summary=summary,
        insight_texts=[
            {"id": "demand", "statement": facts["demand_lead"]},
            {"id": "compensation", "statement": facts["compensation_lead"]},
            {"id": "skills", "statement": facts["skills_lead"]},
        ],
        recommended_job_title=role,
        outlook_reason=reason,
    )


def assemble_market_brief(
    *,
    narrative: BriefNarrative,
    stats: dict[str, Any],
    clarification_qa: list[dict[str, str]],
    retries: int,
    cache_hits: int,
    errors: list[str],
    assumptions: list[str],
    limitations: list[str],
    prompt_versions: dict[str, str],
    node_metrics: list[dict[str, Any]] | None = None,
    request: dict[str, Any] | None = None,
    used_llm: bool = False,
) -> MarketBrief:
    counts = stats["counts"]
    comp = stats["compensation"]
    conf = stats["confidence"]
    skills = stats["skills"]
    text_by_id = {t.id: t.statement for t in narrative.insight_texts}
    ev_map = stats.get("evidence") or {}
    facts = format_stats_facts(stats, request=request)

    def _ev_items(key: str) -> list[EvidenceItem]:
        return [EvidenceItem.model_validate(x) for x in (ev_map.get(key) or [])]

    if used_llm:
        qual_sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", _clean_prose_text(narrative.summary).strip()) if s.strip()]
        summary_text = " ".join([facts["summary_lead"], *qual_sents[:2]]).strip()
    else:
        summary_text = _clean_prose_text(narrative.summary)

    def _build_insight(ins_id: str, dim: str, lead: str, conf_val: str, n_post: int) -> Insight:
        ev_items = _ev_items(ins_id)
        tags = derive_evidence_tags(ins_id, stats, used_llm=used_llm)
        computed_tag = "Computed" if "Computed" in tags else None
        computed_line = lead if used_llm else (_clean_prose_text(text_by_id.get(ins_id, "")).strip() or lead)
        interp_line = (_clean_prose_text(text_by_id.get(ins_id, "")).strip() if used_llm else None) or None
        interp_tag = "Interpreted" if (used_llm and interp_line) else None
        combined = f"{computed_line} {interp_line}".strip() if interp_line else computed_line
        drawer_tag = "Observed" if ev_items else None
        return Insight(
            id=ins_id,
            dimension=dim,
            statement=combined,
            computed_line=computed_line,
            computed_tag=computed_tag,
            interpretation_line=interp_line,
            interpretation_tag=interp_tag,
            drawer_tag=drawer_tag,
            confidence=conf_val,
            n_postings=n_post,
            evidence_tags=tags,
            evidence=ev_items,
        )

    insights = [
        _build_insight("demand", "demand", facts["demand_lead"], conf["demand"], counts["relevant"]),
        _build_insight("compensation", "compensation", facts["compensation_lead"], conf["compensation"], comp["n_disclosed"]),
        _build_insight("skills", "skills", facts["skills_lead"], conf["skills"], counts["with_description"]),
    ]

    n_disc = comp["n_disclosed"]
    n_rel = counts["relevant"]
    has_band = n_disc >= MIN_DISCLOSED and comp.get("q1") is not None and comp.get("q3") is not None
    is_indicative = 0 < n_disc < MIN_SOLID_DISCLOSED
    if has_band:
        low = comp["q1"]
        high = comp["q3"]
        basis = f"IQR of {n_disc} employer-disclosed {'salary' if n_disc == 1 else 'salaries'}"
        if is_indicative:
            basis = f"indicative (n < 10) — {basis}"
    else:
        low = None
        high = None
        disc_pct = _fmt_pct(n_disc, n_rel) if n_rel else "0%"
        basis = f"Insufficient disclosure ({n_disc} of {n_rel} {_plural(n_rel, 'posting')}, {disc_pct})"
    salary_band = SalaryBand(
        low=low,
        high=high,
        currency=comp["currency"],
        period=comp["period"],
        basis=basis,
        has_band=has_band,
        is_indicative=is_indicative,
        p25=comp.get("p25"),
        p75=comp.get("p75"),
        median=comp.get("median"),
        n_disclosed=comp["n_disclosed"],
        bar_pct=comp.get("bar_pct"),
    )
    top_skills = [s["skill"] for s in skills["top_skills"][:8]]
    top_skill_stats = [
        {
            "skill": s["skill"],
            "count": s["count"],
            "share_pct": s.get("share_pct", round(s.get("share", 0.0) * 100, 1)),
            "bar_width_pct": s.get("bar_width_pct", 0.0),
        }
        for s in skills["top_skills"][:8]
    ]

    return MarketBrief(
        summary=summary_text,
        insights=insights,
        recommendations=Recommendations(
            job_title=narrative.recommended_job_title,
            salary_band=salary_band,
            top_skills=top_skills,
            top_skill_stats=top_skill_stats,
            avg_snippet_chars=int(skills.get("avg_snippet_chars", 0)),
            min_skill_desc_chars=int(skills.get("min_desc_chars", MIN_SKILL_DESC_CHARS)),
            n_skill_desc_qualified=int(skills.get("n_desc_qualified", counts.get("with_description", 0))),
            skill_aliases_applied=dict(skills.get("aliases_applied") or {}),
            skill_alias_table=list(skills.get("alias_table") or []),
        ),
        demand_level=DemandLevel(
            label=(stats.get("demand_level") or stats.get("outlook") or {}).get("label", "Low"),
            reason=_format_demand_reason(
                f"{facts['demand_level_lead']} {_clean_prose_text(narrative.outlook_reason)}".strip()
                if used_llm and facts["demand_level_lead"]
                else _clean_prose_text(narrative.outlook_reason),
                counts["relevant"],
            ),
        ),
        market_snapshot=MarketSnapshot.model_validate(stats["market_snapshot"]) if stats.get("market_snapshot") else None,
        run_notes=RunNotes(
            clarification=[QA(question=x["q"], answer=x["a"]) for x in clarification_qa],
            total_matches=counts.get("total_matches", counts["raw"]),
            postings_retrieved=counts["raw"],
            postings_after_dedupe=counts["after_dedupe"],
            postings_relevant=counts["relevant"],
            postings_analysed=counts["analysed"],
            excluded_count=int((stats.get("excluded") or {}).get("count", 0)),
            excluded_postings=[ExcludedPosting.model_validate(x) for x in ((stats.get("excluded") or {}).get("items") or [])],
            retries=retries,
            cache_hits=cache_hits,
            errors=list(errors),
            assumptions=list(assumptions),
            limitations=list(limitations),
            prompt_versions=dict(prompt_versions),
            node_metrics=list(node_metrics or []),
        ),
    )


def to_json(brief: MarketBrief) -> str:
    return brief.model_dump_json(indent=2)


def to_markdown(b: MarketBrief) -> str:
    out = ["# Talent Market Brief", "", "## Summary", b.summary, "", "## Insights"]
    for i in b.insights:
        comp_line = i.computed_line or i.statement
        comp_tag = f"[{i.computed_tag}] " if i.computed_tag else ""
        out.append(f"- **[{i.confidence}]** {comp_tag}{comp_line} _(based on {i.n_postings} {_plural(i.n_postings, 'posting')})_")
        if i.interpretation_line:
            interp_tag = f"[{i.interpretation_tag}] " if i.interpretation_tag else ""
            out.append(f"  - {interp_tag}{i.interpretation_line}")
        if i.evidence:
            obs_tag = f" [{i.drawer_tag}]" if i.drawer_tag else " [Observed]"
            out.append(f"  <details><summary>Evidence ({len(i.evidence)} sample {_plural(len(i.evidence), 'posting')}){obs_tag}</summary>")
            for ev in i.evidence:
                co = f" — {ev.company}" if ev.company else ""
                link = f" ([link]({ev.redirect_url}))" if ev.redirect_url else ""
                out.append(f"  - {ev.title}{co}{link}")
            out.append("  </details>")
    r = b.recommendations
    band = r.salary_band
    out += ["", "## Recommendations", f"- **Suggested job title:** {r.job_title}"]
    if band.low is not None and band.high is not None:
        ind_prefix = "indicative " if band.is_indicative else ""
        if band.currency == "INR":
            out.append(f"- **Salary band:** {ind_prefix}{_fmt_lpa_num(band.low)}-{_fmt_lpa_num(band.high)} LPA ({band.basis})")
        else:
            out.append(f"- **Salary band:** {ind_prefix}{band.low:,.0f}-{band.high:,.0f} {band.currency} per year ({band.basis})")
    else:
        out.append(f"- **Salary band:** No band recommended — {band.basis}")
    out.append(f"- **Lead the job description with:** {', '.join(r.top_skills) or 'n/a'}")
    out.append(
        f"- **Avg snippet length:** {r.avg_snippet_chars} chars (skill shares over {r.n_skill_desc_qualified} {_plural(r.n_skill_desc_qualified, 'posting')} with description >= {r.min_skill_desc_chars} chars)"
    )
    if r.skill_aliases_applied:
        pairs = ", ".join(f"{k} -> {v}" for k, v in sorted(r.skill_aliases_applied.items()))
        out.append(f"- **Normalised skill aliases applied:** {pairs}")
    if r.skill_alias_table:
        out.append("  <details><summary>Skill alias / normalisation table</summary>")
        out.append("")
        out.append("  | Raw variant | Canonical |")
        out.append("  |---|---|")
        for row in r.skill_alias_table[:15]:
            out.append(f"  | {row['alias']} | {row['canonical']} |")
        out.append("  </details>")
    if b.market_snapshot:
        ms = b.market_snapshot
        emp = ", ".join(f"{e['company']} ({e['count']})" for e in ms.top_employers) or "n/a"
        rh = ms.recency_histogram
        rm = ms.remote_mix
        sm = ms.seniority_mix
        out += [
            "",
            "## Market snapshot",
            f"- **Top employers:** {emp}",
            f"- **Recency:** <=7d: {rh.get('within_7d', 0)}, 8-30d: {rh.get('days_8_to_30', 0)}, >30d: {rh.get('over_30d', 0)}, unknown: {rh.get('unknown', 0)}",
            f"- **Work mode:** remote {rm.get('remote', 0)}, hybrid {rm.get('hybrid', 0)}, onsite {rm.get('onsite', 0)}, unspecified {rm.get('unspecified', 0)}",
            f"- **Seniority:** entry/jr {sm.get('entry_junior', 0)}, mid {sm.get('mid', 0)}, senior/lead {sm.get('senior_lead', 0)}, unspecified {sm.get('unspecified', 0)}",
        ]
    out += ["", "## Demand level", f"**{b.demand_level.label}** - {b.demand_level.reason}", "", "## Run notes"]
    n = b.run_notes
    out.append(
        f"- {n.total_matches} total matches, {n.postings_retrieved} sampled, {n.postings_relevant} relevant "
        f"(after dedupe: {n.postings_after_dedupe}, analysed: {n.postings_analysed})"
    )
    out.append(f"- Search retries: {n.retries} | Cache hits: {n.cache_hits}")
    for qa in n.clarification:
        out.append(f"- Clarification Q: {qa.question} -> A: {qa.answer}")
    for label, items in (("Assumption", n.assumptions), ("Limitation", n.limitations), ("Error", n.errors)):
        out += [f"- {label}: {x}" for x in items]
    if n.excluded_postings:
        out.append(f"- <details><summary>Excluded postings ({n.excluded_count or len(n.excluded_postings)})</summary>")
        for ex in n.excluded_postings:
            co = f" — {ex.company}" if ex.company else ""
            link = f" ([link]({ex.redirect_url}))" if ex.redirect_url else ""
            out.append(f"  - {ex.title}{co}: {ex.reason}{link}")
        out.append("  </details>")
    out += ["", "_Job data: Adzuna_"]
    return "\n".join(out) + "\n"
