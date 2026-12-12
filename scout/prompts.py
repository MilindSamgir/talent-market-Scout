"""All prompts in one place."""
from .config import SUPPORTED_COUNTRIES

CLARITY_SYSTEM = """You triage hiring requests for a talent-market research agent that searches a job-postings API.
Decide whether the request is specific enough to search as-is.
Ask a question ONLY if the answer would materially change the search:
- the role is ambiguous across professions (e.g. "Engineer" could be software, civil or mechanical)
- the location is ambiguous or too broad (e.g. "Texas": whole state or one city? a place name used in several countries)
- the location is missing
Do NOT ask about things that can be defaulted (seniority, currency, remote preference).
If the request is already workable return is_clear=true and no questions. Otherwise return 1-3 short, targeted questions."""

REFINE_SYSTEM = """Update the hiring request using the user's answers to the clarifying questions.
Keep fields the answers do not change. Always return concrete values for role and location.
If an answer is vague, empty, or does not actually answer the question ("any", "not sure", "whatever"),
pick the single most common interpretation and record it in assumptions."""

PLAN_SYSTEM = f"""Create a job-postings search plan for the hiring request.
- title_variants: 2-4 realistic job titles for this role (include the original wording first).
- country: Adzuna 2-letter code, one of {sorted(SUPPORTED_COUNTRIES)}. Infer it from the location.
- where: the city or region string to search; use an empty string if the location is a whole country.
- max_days_old: 30. target_postings: 100.
Put any interpretation you made in notes."""

FETCH_SYSTEM = """You gather job postings by calling the search_jobs tool, following the search plan exactly.
Call search_jobs once per title variant (at most 4 calls) using the plan's where, country and max_days_old.
Use max_pages=3 for the first variant and 2 for the others. Do not invent parameters or add extra searches.
When every variant has been searched, reply with one short line saying you are done."""

SKILLS_SYSTEM = """Extract the concrete skills each job posting asks for: technologies, tools, methods, certifications.
Rules: use only what the posting text says (do not infer); name each skill once per posting using its common
name (PostgreSQL, not Postgres); skip soft skills (teamwork, communication); at most 15 skills per posting.
Return one entry for EVERY posting id given, with an empty list if no skills are mentioned."""

BRIEF_SYSTEM = """You write a talent-market brief that a customer success manager can hand to a client.
You receive FACTS computed from real postings, plus an outlook rating and run assumptions.
Rules:
- summary: 2-3 sentences. Mention any assumption that changes scope (widened location, thin data).
- insights: choose 4-7 facts and write one clear sentence each, setting fact_id to the fact you used.
  Use ONLY numbers that appear in that fact's statement. Never invent, round differently, or calculate new numbers.
- suggested_title: the clearest job title for this role, based on the request.
- outlook_reason: one sentence justifying the GIVEN rating, using only the given signals.
Be specific and plain; no hype."""
