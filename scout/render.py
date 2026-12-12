"""Markdown rendering of the brief."""
from __future__ import annotations

from .schemas import MarketBrief


def render_markdown(b: MarketBrief) -> str:
    L = [f"# Talent Market Brief: {b.role}, {b.location or 'n/a'}", "", "## Summary", b.summary, "",
         f"## Hiring outlook: **{b.hiring_outlook.rating}**", b.hiring_outlook.reason, "", "## Insights"]
    L += [f"- **[{i.confidence} confidence · {i.n_postings} postings]** {i.text}" for i in b.insights]
    r = b.recommendations
    L += ["", "## Recommendations", f"- **Suggested job title:** {r.suggested_title}"]
    if r.salary_band:
        s = r.salary_band
        L.append(f"- **Salary band (middle 50% of disclosed pay):** {s.currency} {s.min:,.0f} to {s.max:,.0f} per year")
    else:
        L.append("- **Salary band:** not enough disclosed pay data to recommend one")
    L.append("- **Lead the job description with:** " + (", ".join(r.lead_skills) or "n/a"))
    n = b.run_notes
    L += ["", "## Run notes", f"- Postings fetched: {n.postings_fetched}; analysed (relevant): {n.postings_analysed}; "
          f"search retries: {n.search_retries}"]
    if n.questions_and_answers:
        L.append("- Clarifying questions and answers:")
        L += [f"  - Q: {q.question}  \n    A: {q.answer}" for q in n.questions_and_answers]
    L += [f"- Assumption: {a}" for a in n.assumptions]
    L += [f"- Warning: {w}" for w in n.warnings]
    return "\n".join(L) + "\n"
