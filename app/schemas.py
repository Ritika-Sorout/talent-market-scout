from typing import Any, Literal
from pydantic import BaseModel, Field

from app.config import MAX_PAGE, MIN_SKILL_DESC_CHARS


class HiringRequest(BaseModel):
    role: str | None = Field(default=None, description="Specific job role or title")
    location: str | None = Field(default=None, description="City, region, or country")
    country: str | None = Field(
        default=None,
        description="Lowercase 2-letter Adzuna country code if inferable, e.g. 'in', 'gb', 'us'",
    )
    seniority: str | None = Field(default=None, description="Seniority level if stated")
    remote: Literal["remote", "onsite", "hybrid", "unspecified"] = "unspecified"
    currency: str | None = Field(default=None, description="Currency code if explicitly requested")


class ClarityAssessment(BaseModel):
    is_clear: bool = Field(
        description="True only if role is one specific occupation family AND location maps to one allowed country and city/well-defined region"
    )
    unintelligible: bool = Field(
        default=False,
        description="True if the request is gibberish, keyboard mash, or structurally unusable",
    )
    reasons: list[str] = Field(default_factory=list, description="Short reasons for the verdict")
    questions: list[str] = Field(
        default_factory=list,
        max_length=3,
        description="1-3 targeted clarifying questions when is_clear is False; empty list when True",
    )


class MergedRequest(BaseModel):
    request: HiringRequest
    assumptions: list[str] = Field(
        default_factory=list,
        description="Assumptions made if user clarification answers were vague or incomplete",
    )


CountryCode = Literal["gb", "us", "in", "ca", "au", "sg", "de", "fr", "nl"]


class SearchJobsArgs(BaseModel):
    what: str = Field(min_length=2, max_length=80, description="Job title search query")
    where: str | None = Field(default=None, max_length=80, description="City or region")
    country: CountryCode = Field(description="2-letter Adzuna country code")
    page: int = Field(default=1, ge=1, le=MAX_PAGE, description=f"1-indexed result page (1..{MAX_PAGE})")
    results_per_page: int = Field(default=50, ge=1, le=50, description="Results per page (1..50)")
    max_days_old: int | None = Field(default=30, ge=1, le=90, description="Max age in days (1..90)")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(min_length=1, max_length=5, description="1-5 real title variants for this role")
    where: str | None = Field(default=None, description="City or region for Adzuna 'where'")
    country: CountryCode = Field(description="2-letter Adzuna country code")
    max_days_old: int = Field(default=30, ge=1, le=90)
    target_n: int = Field(default=50, ge=10, le=250)


class PostingRelevance(BaseModel):
    id: str
    verdict: Literal["relevant", "not_relevant", "unsure"]
    reason: str = Field(max_length=120, description="Short reason <= 12 words")


class RelevanceBatch(BaseModel):
    verdicts: list[PostingRelevance] = Field(default_factory=list)

import re
from pydantic import field_validator

Confidence = Literal["High", "Medium", "Low"]
DemandLevelLabel = Literal["High", "Moderate", "Low"]
OutlookLabel = DemandLevelLabel


class PostingSkills(BaseModel):
    id: str
    skills: list[str] = Field(default_factory=list, max_length=15)


class BatchSkillsOutput(BaseModel):
    items: list[PostingSkills] = Field(default_factory=list)


class EvidenceItem(BaseModel):
    id: str
    title: str
    company: str = ""
    redirect_url: str | None = None


class MarketSnapshot(BaseModel):
    top_employers: list[dict[str, Any]] = Field(default_factory=list)
    recency_histogram: dict[str, int] = Field(default_factory=dict)
    remote_mix: dict[str, int] = Field(default_factory=dict)
    seniority_mix: dict[str, int] = Field(default_factory=dict)


EvidenceTag = Literal["Observed", "Computed", "Interpreted"]


class Insight(BaseModel):
    id: str
    dimension: Literal["demand", "compensation", "skills"]
    statement: str
    computed_line: str = ""
    computed_tag: Literal["Computed"] | None = None
    interpretation_line: str | None = None
    interpretation_tag: Literal["Interpreted"] | None = None
    drawer_tag: Literal["Observed"] | None = None
    confidence: Confidence
    n_postings: int = Field(ge=0)
    evidence_tags: list[EvidenceTag] = Field(default_factory=list)
    evidence: list[EvidenceItem] = Field(default_factory=list)


class SalaryBand(BaseModel):
    low: float | None = None
    high: float | None = None
    currency: str | None = None
    period: Literal["annual"] | None = None
    basis: str
    has_band: bool = False
    is_indicative: bool = False
    p25: float | None = None
    p75: float | None = None
    median: float | None = None
    n_disclosed: int = 0
    bar_pct: dict[str, float] | None = None


class Recommendations(BaseModel):
    job_title: str
    salary_band: SalaryBand
    top_skills: list[str] = Field(default_factory=list, max_length=8)
    top_skill_stats: list[dict[str, Any]] = Field(default_factory=list, max_length=8)
    avg_snippet_chars: int = 0
    min_skill_desc_chars: int = MIN_SKILL_DESC_CHARS
    n_skill_desc_qualified: int = 0
    skill_aliases_applied: dict[str, str] = Field(default_factory=dict)
    skill_alias_table: list[dict[str, str]] = Field(default_factory=list)


class DemandLevel(BaseModel):
    label: DemandLevelLabel
    reason: str


HiringOutlook = DemandLevel


class QA(BaseModel):
    question: str
    answer: str


class ExcludedPosting(BaseModel):
    id: str = ""
    title: str = ""
    company: str = ""
    reason: str
    redirect_url: str | None = None


class RunNotes(BaseModel):
    clarification: list[QA] = Field(default_factory=list)
    total_matches: int = 0
    postings_retrieved: int = 0
    postings_after_dedupe: int = 0
    postings_relevant: int = 0
    postings_analysed: int = 0
    excluded_count: int = 0
    excluded_postings: list[ExcludedPosting] = Field(default_factory=list)
    retries: int = 0
    cache_hits: int = 0
    errors: list[str] = Field(default_factory=list)
    assumptions: list[str] = Field(default_factory=list)
    limitations: list[str] = Field(default_factory=list)
    prompt_versions: dict[str, str] = Field(default_factory=dict)
    node_metrics: list[dict[str, Any]] = Field(default_factory=list)


def _count_sentences(text: str) -> int:
    return len([s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s])


class MarketBrief(BaseModel):
    summary: str
    insights: list[Insight] = Field(min_length=1)
    recommendations: Recommendations
    demand_level: DemandLevel
    market_snapshot: MarketSnapshot | None = None
    run_notes: RunNotes

    @field_validator("summary")
    @classmethod
    def two_or_three_sentences(cls, v: str) -> str:
        n = _count_sentences(v)
        if not 2 <= n <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {n}")
        return v


class InsightText(BaseModel):
    id: Literal["demand", "compensation", "skills"]
    statement: str


class BriefNarrative(BaseModel):
    summary: str = Field(description="Exactly 2-3 sentences summarising the market using only supplied stats")
    insight_texts: list[InsightText] = Field(min_length=3, max_length=3)
    recommended_job_title: str
    outlook_reason: str = Field(description="One-line reason matching the supplied outlook label and stats")

    @field_validator("summary")
    @classmethod
    def check_sentences(cls, v: str) -> str:
        n = _count_sentences(v)
        if not 2 <= n <= 3:
            raise ValueError(f"summary must be 2-3 sentences, got {n}")
        return v
