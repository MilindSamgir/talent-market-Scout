# Talent Market Scout: write-up (DRAFT: replace bracketed parts with what you actually observed)

## Architecture
The agent is a LangGraph `StateGraph` over a typed `ScoutState`. Nodes: intake → assess_clarity → (ask_user → apply_answers) →
plan_search → approve_plan → fetch_postings ⇄ broaden_search → compute_stats → extract_skills (parallel via `Send`) →
merge_analysis → write_brief. Routing is done with conditional edges in the graph, not inside nodes: decision 1 (clear or ask)
and decision 2 (enough relevant postings, or broaden up to twice). I split the work so that **code computes every number and the
LLM only extracts skills and phrases findings**; that is how each figure in the brief traces to real postings. Reducer fields
(`batch_results`, `assumptions`, `warnings`) let parallel branches and many nodes append safely.

## Human-in-the-loop
`ask_user` calls `interrupt({"questions": ...})`; the `MemorySaver` checkpointer stores state under a `thread_id`, and the caller
resumes with `Command(resume=answers)` on the same thread. Because the node re-runs from its start on resume, nothing with side
effects comes before `interrupt()`. The graph pauses at most once for clarification (a vague answer becomes a recorded assumption,
never a second question). Optional second pause: the user can approve/edit the search plan before any API call.

## Failure modes (be honest, add what you saw in real runs)
- Skills come from truncated Adzuna snippets, so they undercount. [Add an example from your run.]
- "Hiring outlook" measures demand pressure only; I have no supply data, so it can mislabel a niche role with few postings.
- Title-token relevance filtering misses unusual titles. [Add an example.]
- Monthly salaries without a stated period would be misread as annual.
- Clarity check is an LLM judgement: it can under-ask on subtly ambiguous requests. [Note any case you found.]
- MemorySaver loses paused runs on restart.

## What's next
Full-description fetch for better skill extraction; a persistent checkpointer (SQLite/Postgres); a LangGraph `Store` for remembered
user preferences such as currency; a second data source to cross-check volume; evaluation of the clarity check on a labelled set of
requests; embedding-based relevance instead of token matching; deployed UI.
