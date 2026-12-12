"""Graph nodes and routing functions. Nodes return partial state updates."""
from __future__ import annotations

import json
import re
from typing import Any, Union

from langchain_core.messages import HumanMessage, SystemMessage, ToolMessage
from langgraph.types import Send, interrupt

from . import llm as llm_mod
from .analysis import (build_facts, comp_stats, dedupe, demand_stats, is_relevant, rate_outlook)
from .config import (BATCH_SIZE, COUNTRY_CURRENCY, DEFAULT_COUNTRY, DESC_CHARS, MAX_RETRIES, MAX_TOOL_CALLS,
                     MAX_TOOL_ROUNDS, MIN_POSTINGS, SUPPORTED_COUNTRIES)
from .llm import LLMError, structured_call
from .prompts import (BRIEF_SYSTEM, CLARITY_SYSTEM, FETCH_SYSTEM, PLAN_SYSTEM, REFINE_SYSTEM, SKILLS_SYSTEM)
from .render import render_markdown
from .schemas import (BatchSkills, BriefDraft, ClarityAssessment, HiringOutlook, Insight, MarketBrief, QA,
                      Recommendations, RefinedRequest, RunNotes, SalaryBand, SearchPlan)
from .skills import aggregate_skills
from .state import BatchInput, ScoutState
from .tools import search_jobs


def _msgs(system: str, payload: Any) -> list:
    return [SystemMessage(system), HumanMessage(payload if isinstance(payload, str) else json.dumps(payload, ensure_ascii=False))]


# ============ 1. intake ============
def intake(state: ScoutState) -> dict:
    req = dict(state.get("request") or {})
    req["role"] = (req.get("role") or "").strip()
    req["location"] = (req.get("location") or "").strip()
    if not req["role"]:
        raise ValueError("A hiring request needs at least a role.")
    return {"request": req, "retry_count": 0, "postings": [], "total_available": 0}


# ============ 2. clarify (decision #1) ============
def assess_clarity(state: ScoutState) -> dict:
    if state.get("clarifications"):  # we only ever pause once per run; vague answers become assumptions
        return {"clarity": {"is_clear": True, "questions": [], "reason": "already clarified"}}
    try:
        res = structured_call(ClarityAssessment, _msgs(CLARITY_SYSTEM, state["request"]))
    except LLMError as exc:
        return {"clarity": {"is_clear": True, "questions": [], "reason": "check failed"},
                "warnings": [f"Clarity check failed ({exc}); proceeded without asking."]}
    qs = [q.strip() for q in res.questions if q.strip()][:3]
    is_clear = res.is_clear or not qs
    return {"clarity": {"is_clear": is_clear, "questions": [] if is_clear else qs, "reason": res.reason}}


def route_clarity(state: ScoutState) -> str:
    return "plan_search" if state["clarity"]["is_clear"] else "ask_user"


def ask_user(state: ScoutState) -> dict:
    """Human-in-the-loop pause. interrupt() checkpoints state and halts the graph; when the caller
    resumes with Command(resume=answers) this node re-runs and interrupt() returns the answers.
    Nothing with side effects may run before interrupt() because of that re-execution."""
    questions = state["clarity"]["questions"]
    answers = interrupt({"type": "clarify", "questions": questions})
    if isinstance(answers, dict):
        answers = answers.get("answers", list(answers.values()))
    if isinstance(answers, str):
        answers = [answers]
    answers = [str(a).strip() for a in (answers or [])]
    answers += ["(no answer)"] * (len(questions) - len(answers))
    return {"clarifications": [{"question": q, "answer": a or "(no answer)"} for q, a in zip(questions, answers)]}


def apply_answers(state: ScoutState) -> dict:
    req = state["request"]
    try:
        r = structured_call(RefinedRequest, _msgs(REFINE_SYSTEM, {"request": req, "clarifications": state["clarifications"]}))
        merged = {**req, **{k: v for k, v in r.model_dump(exclude={"assumptions"}).items() if v}}
        return {"request": merged, "assumptions": r.assumptions}
    except LLMError as exc:
        return {"warnings": [f"Could not merge clarification answers into the request ({exc}); used original request."]}


# ============ 3. plan + (optional pause) + fetch ============
def plan_search(state: ScoutState) -> dict:
    req = state["request"]
    try:
        plan = structured_call(SearchPlan, _msgs(PLAN_SYSTEM, req)).model_dump()
    except LLMError as exc:
        plan = {"title_variants": [req["role"]], "where": req["location"], "country": DEFAULT_COUNTRY,
                "max_days_old": 30, "target_postings": 100, "notes": ""}
        return {"search_plan": plan, "warnings": [f"Search planning failed ({exc}); used the raw request and country '{DEFAULT_COUNTRY}'."]}
    plan["country"] = plan["country"].lower()
    plan["title_variants"] = list(dict.fromkeys(v.strip() for v in plan["title_variants"] if v.strip())) or [req["role"]]
    update: dict = {"search_plan": plan}
    if plan["country"] not in SUPPORTED_COUNTRIES:
        update["warnings"] = [f"Country '{plan['country']}' is not supported by the jobs API; no postings can be fetched."]
    if plan.get("notes"):
        update["assumptions"] = [plan["notes"]]
    return update


def approve_plan(state: ScoutState) -> dict:
    """Optional second pause: user approves or edits the plan. Enabled with request['approve_plan']=True."""
    if not state["request"].get("approve_plan"):
        return {}
    decision = interrupt({"type": "approve_plan", "plan": state["search_plan"]})
    if isinstance(decision, dict) and isinstance(decision.get("plan"), dict):
        return {"search_plan": {**state["search_plan"], **decision["plan"]},
                "assumptions": ["The user edited the search plan before fetching."]}
    return {}


def _safe_search(args: dict) -> dict:
    try:
        return search_jobs.invoke(args)
    except Exception as exc:  # bad tool args from the model, etc.
        return {"ok": False, "postings": [], "total_available": 0, "warnings": [],
                "error": f"tool call rejected: {type(exc).__name__}", "summary": f"tool call rejected: {type(exc).__name__}"}


def fetch_postings(state: ScoutState) -> dict:
    """Tool-calling node: the model decides which searches to run; we execute them, keep the full
    postings, and give the model only a one-line summary of each result (keeps its context small)."""
    plan = state["search_plan"]
    collected: list[dict] = []
    warnings: list[str] = []
    total = state.get("total_available", 0)
    calls = 0

    def run(args: dict) -> dict:
        nonlocal calls, total
        calls += 1
        out = _safe_search(args)
        collected.extend(out.get("postings", []))
        total = max(total, out.get("total_available", 0))
        warnings.extend(out.get("warnings", []))
        if not out.get("ok") and out.get("error"):
            warnings.append(out["error"])
        return out

    try:
        model = llm_mod.get_llm().bind_tools([search_jobs])
        messages: list = [SystemMessage(FETCH_SYSTEM),
                          HumanMessage("Search plan (JSON):\n" + json.dumps(plan) +
                                       f"\nPostings relevant so far: {sum(1 for p in state.get('postings', []) if p.get('relevant'))}")]
        for _ in range(MAX_TOOL_ROUNDS):
            ai = model.invoke(messages)
            messages.append(ai)
            if not ai.tool_calls:
                break
            for call in ai.tool_calls:
                if calls >= MAX_TOOL_CALLS:
                    messages.append(ToolMessage("Call limit reached; stop searching.", tool_call_id=call["id"]))
                    continue
                out = run(call["args"])
                messages.append(ToolMessage(out.get("summary", ""), tool_call_id=call["id"]))
    except Exception as exc:
        warnings.append(f"Fetch agent error ({type(exc).__name__}).")

    if calls == 0:  # model made no tool calls (or failed): deterministic fallback so the run still works
        warnings.append("Model made no search calls; ran the plan's searches directly.")
        for v in plan["title_variants"][:3]:
            run({"what": v, "where": plan["where"], "country": plan["country"],
                 "max_days_old": plan["max_days_old"], "max_pages": 3})

    merged = dedupe(state.get("postings", []) + collected)
    for p in merged:
        p["relevant"] = is_relevant(p, plan["title_variants"])
    return {"postings": merged, "total_available": total, "warnings": warnings}


def route_after_fetch(state: ScoutState) -> str:
    """Decision #2: enough relevant postings? If not, broaden and refetch (max 2), else continue."""
    n_rel = sum(1 for p in state["postings"] if p.get("relevant"))
    if n_rel >= MIN_POSTINGS:
        return "compute_stats"
    return "broaden_search" if state.get("retry_count", 0) < MAX_RETRIES else "compute_stats"


_SENIORITY = re.compile(r"\b(senior|sr|junior|jr|lead|principal|staff|entry level|associate|intern)\b\.?", re.I)


def broaden_search(state: ScoutState) -> dict:
    """Deterministic broadening ladder (predictable and explainable, unlike asking the LLM to 'broaden')."""
    n = state.get("retry_count", 0) + 1
    plan = dict(state["search_plan"])
    if n == 1:
        stripped = [re.sub(r"\s+", " ", _SENIORITY.sub("", v)).strip() for v in plan["title_variants"]]
        plan["title_variants"] = list(dict.fromkeys(plan["title_variants"] + [s for s in stripped if s]))
        plan["max_days_old"] = min(plan["max_days_old"] * 2, 90)
        note = f"Too few postings: widened date window to {plan['max_days_old']} days and dropped seniority words from titles."
    else:
        note = "Still too few postings: widened to the whole country and 90 days."
        if plan.get("where"):
            note = f"Still too few postings: widened location from '{plan['where']}' to country-wide and 90 days."
        plan["where"], plan["max_days_old"] = "", 90
    return {"search_plan": plan, "retry_count": n, "assumptions": [note]}


# ============ 4. analyse ============
def compute_stats(state: ScoutState) -> dict:
    rel = [p for p in state["postings"] if p.get("relevant")]
    country = state["search_plan"]["country"]
    currency = COUNTRY_CURRENCY.get(country, "?")
    out: dict = {}
    wanted = (state["request"].get("currency") or "").upper()
    if wanted and wanted != currency:
        out["warnings"] = [f"Requested currency {wanted}, but postings are in {currency}; no conversion applied."]
    if len(rel) < MIN_POSTINGS:
        out.setdefault("warnings", []).append(
            f"Only {len(rel)} relevant postings after {state.get('retry_count', 0)} broadening attempts; findings are thin.")
    out["stats"] = {"demand": demand_stats(rel, state.get("total_available", 0)),
                    "compensation": comp_stats(rel, currency),
                    "skills": {"n_analysed": 0, "top": [], "avg_skills_per_posting": None}}
    return out


def dispatch_batches(state: ScoutState) -> Union[str, list[Send]]:
    """Map step: fan out one parallel extract_skills task per batch using Send."""
    rel = [p for p in state["postings"] if p.get("relevant")]
    if not rel:
        return "merge_analysis"
    slim = [{"id": p["id"], "title": p["title"], "description": p["description"][:DESC_CHARS]} for p in rel]
    return [Send("extract_skills", {"batch": slim[i:i + BATCH_SIZE], "batch_id": i // BATCH_SIZE})
            for i in range(0, len(slim), BATCH_SIZE)]


def extract_skills(payload: BatchInput) -> dict:
    batch, bid = payload["batch"], payload["batch_id"]
    ids = {p["id"] for p in batch}
    lines = "\n".join(json.dumps(p, ensure_ascii=False) for p in batch)
    try:
        res = structured_call(BatchSkills, _msgs(SKILLS_SYSTEM, "Postings (one JSON object per line):\n" + lines))
    except LLMError as exc:
        return {"batch_results": [{"batch_id": bid, "ok": False, "size": len(batch), "postings": []}],
                "warnings": [f"Skill extraction failed for batch {bid} ({len(batch)} postings): {exc}."]}
    got = [{"id": p.id, "skills": p.skills} for p in res.postings if p.id in ids]
    return {"batch_results": [{"batch_id": bid, "ok": True, "size": len(batch), "postings": got}]}


def merge_analysis(state: ScoutState) -> dict:
    """Reduce step: merge batch results, normalise skill names, count once per posting."""
    per_posting: dict[str, list[str]] = {}
    for b in state.get("batch_results", []):
        for p in b["postings"]:
            per_posting.setdefault(p["id"], []).extend(p["skills"])
    top = aggregate_skills(per_posting)
    avg = round(sum(len(set(v)) for v in per_posting.values()) / len(per_posting), 1) if per_posting else None
    stats = {**state["stats"], "skills": {"n_analysed": len(per_posting), "top": top, "avg_skills_per_posting": avg}}
    return {"stats": stats}


# ============ 5. brief ============
def _numbers(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text.replace(",", "")))


def write_brief(state: ScoutState) -> dict:
    req, stats = state["request"], state["stats"]
    facts = build_facts(stats)
    by_id = {f["id"]: f for f in facts}
    outlook = rate_outlook(stats)
    n = stats["demand"]["n_relevant"]
    allowed = _numbers(" ".join(f["statement"] for f in facts) + " " + outlook["signals_text"] + f" {n}")
    warnings = list(state.get("warnings", []))

    draft = None
    if facts:
        try:
            draft = structured_call(BriefDraft, _msgs(BRIEF_SYSTEM, {
                "request": {k: req.get(k) for k in ("role", "location", "seniority", "remote")},
                "assumptions": state.get("assumptions", []), "warnings": warnings,
                "outlook": {"rating": outlook["rating"], "signals": outlook["signals_text"]},
                "FACTS": facts}))
        except LLMError as exc:
            warnings.append(f"Brief writing failed ({exc}); used templated text built directly from the computed facts.")

    insights: list[Insight] = []
    seen: set[str] = set()
    for ins in (draft.insights if draft else []):
        f = by_id.get(ins.fact_id)
        if not f or f["id"] in seen:
            continue
        seen.add(f["id"])
        text = ins.text.strip()
        if not text or not _numbers(text) <= _numbers(f["statement"]):  # grounding check
            text = f["statement"] + "."
        insights.append(Insight(text=text, confidence=f["confidence"], n_postings=f["n_postings"], fact_id=f["id"]))
    if not insights:
        insights = [Insight(text=f["statement"] + ".", confidence=f["confidence"], n_postings=f["n_postings"], fact_id=f["id"])
                    for f in facts[:7]]

    fallback_summary = (f"{n} relevant postings were analysed for {req['role']} in {req['location'] or 'the selected market'}."
                        if n else f"No relevant postings were found for {req['role']} in {req['location'] or 'the selected market'}.")
    summary = draft.summary.strip() if draft and _numbers(draft.summary) <= allowed and draft.summary.strip() else fallback_summary
    reason = draft.outlook_reason.strip() if draft and _numbers(draft.outlook_reason) <= allowed and draft.outlook_reason.strip() \
        else outlook["signals_text"].capitalize() + "."
    title = (draft.suggested_title.strip() if draft and draft.suggested_title.strip() else req["role"])

    c = stats["compensation"]
    band = (SalaryBand(min=c["p25"], max=c["p75"], currency=c["currency"], period=c["period"])
            if c["median"] is not None and c["n_used"] >= 5 else None)
    brief = MarketBrief(
        role=req["role"], location=req["location"], summary=summary, insights=insights,
        recommendations=Recommendations(suggested_title=title, salary_band=band,
                                        lead_skills=[s["skill"] for s in stats["skills"]["top"][:5]]),
        hiring_outlook=HiringOutlook(rating=outlook["rating"], reason=reason),
        run_notes=RunNotes(
            questions_and_answers=[QA(**qa) for qa in state.get("clarifications", [])],
            postings_analysed=n, postings_fetched=len(state["postings"]), search_retries=state.get("retry_count", 0),
            assumptions=state.get("assumptions", []), warnings=warnings))
    return {"brief": brief.model_dump(), "brief_markdown": render_markdown(brief)}
