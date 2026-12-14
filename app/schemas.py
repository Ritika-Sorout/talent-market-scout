from typing import Literal
from pydantic import BaseModel, Field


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
    page: int = Field(default=1, ge=1, le=5, description="1-indexed result page (1..5)")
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
