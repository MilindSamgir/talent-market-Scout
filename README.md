# Talent Market Scout

A human-in-the-loop agent (LangGraph + LangChain) that turns a hiring request such as
*"Data Analyst, Bangalore"* into an evidence-backed market brief: how many jobs are open, what they
pay, which skills employers want, and how hard the role will be to hire. Output is JSON and Markdown.

## How it works

```
START → intake → assess_clarity ──clear──────────────┐
                      │ ambiguous                    │
                      ▼                              │
                  ask_user ⏸ interrupt()             │
                      ▼                              │
                 apply_answers ───────────────► plan_search → approve_plan (optional ⏸) → fetch_postings
                                                                                              │
                                      enough relevant postings? ◄─────────────────────────────┤
                                       │ no, retries < 2                                      │
                                       ▼                                                      │
                                 broaden_search ──────────────────────────────────────────────┘
                                       │ yes, or retries used up
                                       ▼
                                compute_stats ──Send per batch──► extract_skills (parallel) → merge_analysis → write_brief → END
```

Run `python -m scout.graph` to print the exact Mermaid diagram.

| State field | Purpose |
|---|---|
| `request` | role, location, seniority, remote, currency, `approve_plan` |
| `clarity` | `{is_clear, questions}`; drives routing decision 1 |
| `clarifications` | `[{question, answer}]` added after the pause |
| `search_plan` | title variants, location, country, date window |
| `postings`, `total_available` | deduped postings (each flagged `relevant`) and the API's market-size count |
| `retry_count` | broaden loops used; drives routing decision 2 |
| `stats` | demand, compensation and skills, **all computed in Python** |
| `batch_results` | reducer field (`operator.add`) that collects parallel batch outputs |
| `brief`, `brief_markdown` | final output |
| `assumptions`, `warnings` | append-only run notes (reducer) |

## Key design decisions

- **Numbers come from code, words come from the LLM.** Salary median/IQR, disclosure share, recency, employer counts and
  skill counts are computed in `scout/analysis.py`. The LLM only (a) extracts skills per posting and (b) phrases findings from
  a list of pre-computed *facts*. Each insight must cite a `fact_id`; code assigns its confidence and posting count, and any
  insight containing a number not present in its fact is replaced by the fact's own sentence.
- **Pay honesty.** Adzuna flags salaries it *estimated*; those are excluded from "disclosed pay". Hourly values are annualised
  (×2080) and IQR outliers are trimmed when there are ≥8 values.
- **Pause design.** `interrupt()` is the first thing `ask_user` does and nothing with side effects precedes it (the node
  re-executes on resume). The graph pauses at most once for clarification; a vague answer becomes a recorded assumption
  instead of another question, so it cannot loop.
- **Tool calling.** `search_jobs` is a `@tool` bound to the model; the model decides the calls. The node executes them, keeps
  full postings out of the model's context (it only sees a one-line summary per call), caps calls, and falls back to running
  the plan directly if the model makes no calls.
- **Broadening is a deterministic ladder** (retry 1: wider date window + drop seniority words; retry 2: country-wide). It is
  predictable and explainable, and every step is written to run notes.
- **Confidence thresholds** (`analysis.confidence`): *High* ≥30 supporting postings and agreement ≥0.4; *Medium* ≥10 and ≥0.15;
  else *Low*. "Agreement" is the share of postings mentioning a skill, or pay-band tightness (1 − IQR/median); 1.0 for plain counts.
  The 30/10 cut-offs are judgement calls: below ~10 a single employer can dominate a result.
- **Outlook** is a rule-based score over demand signals (listing volume, freshness, employer breadth, skills per posting); the
  LLM only words the one-line reason.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env     # add your LLM key and Adzuna app id/key (free: https://developer.adzuna.com)
```

`LLM_MODEL` uses LangChain's `provider:model` format (e.g. `openai:gpt-4o`, `google_genai:gemini-2.5-pro`); install the matching
`langchain-*` package. Set `FALLBACK_MODEL` to retry malformed output on a second model.

## Run

```bash
python run_cli.py --role "Data Analyst" --location "Bangalore"
python run_cli.py --role "Engineer" --location "Texas"          # triggers the clarifying pause
python run_cli.py --role "Data Analyst" --location "Bangalore" --approve-plan   # second pause
streamlit run app.py                                              # minimal web UI
pytest                                                            # 16 tests, no keys needed
```

Tests use a fake LLM and a fake jobs API, covering pause/resume on one thread, the two-retry loop, batching/merge,
API failure, malformed-LLM fallbacks and the number-grounding check.

## Known limitations

- **Skills are extracted from Adzuna description snippets (truncated),** so skill counts undercount what full postings say.
- **Adzuna only.** Coverage varies by country and it is one board; postings are not the whole market.
- **Outlook measures demand pressure, not talent supply.** There is no supply data, so "Hard to fill" is a proxy.
- **Monthly vs annual salary can't be inferred reliably** when a source gives no period; only hourly is inferred (<500).
- **No currency conversion.** Postings are in the country's currency; a different requested currency is flagged, not converted.
- **Relevance is title-token matching,** which can miss unusual titles and keep loosely related ones.
- **Remote/on-site preference is not filtered** (Adzuna has no such filter).
- **Country list and currencies should be verified** against Adzuna's current docs.
- `MemorySaver` is in-memory: a paused run is lost if the process restarts (use a persistent checkpointer in production).

## Project layout

```
scout/  config.py schemas.py state.py llm.py tools.py analysis.py skills.py prompts.py nodes.py render.py graph.py
tests/  test_units.py test_graph.py
run_cli.py  app.py  samples/
```
