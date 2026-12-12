"""Pydantic schemas: structured LLM outputs (inputs to the pipeline) and the final brief."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field

Confidence = Literal["High", "Medium", "Low"]
OutlookRating = Literal["Favourable", "Competitive", "Hard to fill"]


# ---------- structured outputs requested from the LLM ----------
class ClarityAssessment(BaseModel):
    is_clear: bool = Field(description="True if the request can be searched as-is.")
    questions: list[str] = Field(default_factory=list, description="1-3 targeted questions; empty if clear.")
    reason: str = ""


class RefinedRequest(BaseModel):
    role: str
    location: str
    seniority: Optional[str] = None
    remote: Optional[str] = Field(None, description="remote | hybrid | onsite | null")
    currency: Optional[str] = None
    assumptions: list[str] = Field(default_factory=list, description="Interpretations chosen for vague answers.")


class SearchPlan(BaseModel):
    title_variants: list[str] = Field(description="2-4 job title variants to search.")
    where: str = Field(description="City/region string for the API; empty string for country-wide.")
    country: str = Field(description="Adzuna 2-letter country code, e.g. us, gb, in.")
    max_days_old: int = 30
    target_postings: int = 100
    notes: str = ""


class PostingSkills(BaseModel):
    id: str
    skills: list[str] = Field(default_factory=list)


class BatchSkills(BaseModel):
    postings: list[PostingSkills]


class InsightDraft(BaseModel):
    fact_id: str = Field(description="id of the fact this insight is based on.")
    text: str = Field(description="One-sentence insight using only numbers from that fact.")


class BriefDraft(BaseModel):
    summary: str = Field(description="2-3 sentences on the market for this role and location.")
    insights: list[InsightDraft]
    suggested_title: str
    outlook_reason: str = Field(description="One sentence justifying the given outlook rating.")


# ---------- final brief (what we output) ----------
class Insight(BaseModel):
    text: str
    confidence: Confidence
    n_postings: int
    fact_id: str


class SalaryBand(BaseModel):
    min: float
    max: float
    currency: str
    period: str = "annual"


class Recommendations(BaseModel):
    suggested_title: str
    salary_band: Optional[SalaryBand] = None
    lead_skills: list[str] = Field(default_factory=list)


class HiringOutlook(BaseModel):
    rating: OutlookRating
    reason: str


class QA(BaseModel):
    question: str
    answer: str


class RunNotes(BaseModel):
    questions_and_answers: list[QA] = Field(default_factory=list)
    postings_analysed: int = 0
    postings_fetched: int = 0
    search_retries: int = 0
    assumptions: list[str] = Field(default_factory=list)
    warnings: list[str] = Field(default_factory=list)


class MarketBrief(BaseModel):
    role: str
    location: str
    summary: str
    insights: list[Insight]
    recommendations: Recommendations
    hiring_outlook: HiringOutlook
    run_notes: RunNotes
