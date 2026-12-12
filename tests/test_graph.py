"""End-to-end graph tests with a fake LLM and a fake jobs API (no keys, no network)."""
import json
import re
import uuid
from datetime import datetime, timedelta, timezone

import pytest
from langchain_core.messages import AIMessage, ToolMessage
from langgraph.types import Command

from scout import llm as llm_mod
from scout import tools
from scout.graph import build_graph
from scout.schemas import (BatchSkills, BriefDraft, ClarityAssessment, InsightDraft, PostingSkills,
                           RefinedRequest, SearchPlan)


def _text(messages):
    return "\n".join(m.content for m in messages if isinstance(m.content, str))


class _Structured:
    def __init__(self, schema, fail):
        self.schema, self.fail = schema, fail

    def invoke(self, messages):
        text, name = _text(messages), self.schema.__name__
        if name in self.fail:
            raise ValueError("malformed")
        if name == "ClarityAssessment":
            vague = '"role": "Engineer"' in text
            return ClarityAssessment(is_clear=not vague, questions=["Which kind of engineer?", "Which city in Texas?"] if vague else [])
        if name == "RefinedRequest":
            return RefinedRequest(role="Software Engineer", location="Austin, Texas", assumptions=["Assumed software engineering."])
        if name == "SearchPlan":
            req = json.loads(text[text.index("{"):])
            country = "in" if "Bangalore" in req["location"] else "us"
            return SearchPlan(title_variants=[req["role"]], where=req["location"], country=country)
        if name == "BatchSkills":
            rows = [json.loads(l) for l in text.splitlines() if l.startswith("{")]
            return BatchSkills(postings=[PostingSkills(id=r["id"], skills=["Postgres", "PostgreSQL", "SQL"] if int(r["id"][1:]) % 2 else ["Python", "SQL"]) for r in rows])
        if name == "BriefDraft":
            ids = re.findall(r'"id": "(f_[a-z0-9_]+)"', text)
            drafts = [InsightDraft(fact_id=i, text="A finding with an invented number 999.") if i == "f_demand" else InsightDraft(fact_id=i, text="A grounded finding.") for i in ids]
            return BriefDraft(summary="A short summary.", insights=drafts, suggested_title="Data Analyst", outlook_reason="Because of signals.")
        raise AssertionError(name)


class FakeLLM:
    def __init__(self, fail=()):
        self.fail = set(fail)

    def with_structured_output(self, schema):
        return _Structured(schema, self.fail)

    def bind_tools(self, tools_):
        class Bound:
            def invoke(_, messages):
                if any(isinstance(m, ToolMessage) for m in messages):
                    return AIMessage(content="done")
                plan = json.loads(_text(messages).split("Search plan (JSON):\n")[1].split("\n")[0])
                return AIMessage(content="", tool_calls=[{"name": "search_jobs", "id": "c1", "args": {
                    "what": plan["title_variants"][0], "where": plan["where"], "country": plan["country"],
                    "max_days_old": plan["max_days_old"], "max_pages": 1}}])
        return Bound()


def _adzuna(n):
    def fake_get(url, params):
        calls.append(params)
        now = datetime.now(timezone.utc)
        res = [{"id": f"p{i}", "title": f"{params['what']}" if i % 3 else f"Senior {params['what']}",
                "company": {"display_name": f"Company {i % 12}"}, "location": {"display_name": f"City {i}"},
                "created": (now - timedelta(days=i % 20)).isoformat(), "description": "desc",
                "salary_min": 80000 + i * 500 if i % 2 else None, "salary_max": 90000 + i * 500 if i % 2 else None,
                "salary_is_predicted": "1" if i % 7 == 0 else "0"} for i in range(n)]
        return {"count": 600, "results": res}
    calls = []
    fake_get.calls = calls
    return fake_get


@pytest.fixture(autouse=True)
def env(monkeypatch):
    monkeypatch.setenv("ADZUNA_APP_ID", "x")
    monkeypatch.setenv("ADZUNA_APP_KEY", "y")
    monkeypatch.setattr(llm_mod, "get_llm", lambda fallback=False: FakeLLM() if not fallback else None)


def _run(req, graph=None):
    graph = graph or build_graph()
    cfg = {"configurable": {"thread_id": str(uuid.uuid4())}}
    return graph, cfg, graph.invoke({"request": req}, cfg)


def test_clear_request_skips_pause(monkeypatch):
    monkeypatch.setattr(tools, "_get", _adzuna(50))
    _, _, res = _run({"role": "Data Analyst", "location": "Bangalore"})
    assert "__interrupt__" not in res
    b = res["brief"]
    assert b["run_notes"]["questions_and_answers"] == [] and b["run_notes"]["search_retries"] == 0
    assert b["recommendations"]["salary_band"]["currency"] == "INR"
    assert "PostgreSQL" in b["recommendations"]["lead_skills"] and "Postgres" not in b["recommendations"]["lead_skills"]
    # the fake LLM tried to slip an invented number into the demand insight; the grounding check must replace it
    assert not any("999" in i["text"] for i in b["insights"])
    assert b["hiring_outlook"]["rating"] in ("Favourable", "Competitive", "Hard to fill")


def test_ambiguous_request_pauses_and_resumes_on_same_thread(monkeypatch):
    monkeypatch.setattr(tools, "_get", _adzuna(50))
    graph, cfg, res = _run({"role": "Engineer", "location": "Texas"})
    payload = res["__interrupt__"][0].value
    assert payload["type"] == "clarify" and len(payload["questions"]) == 2
    res = graph.invoke(Command(resume=["Software", "Austin"]), cfg)
    assert "__interrupt__" not in res
    qa = res["brief"]["run_notes"]["questions_and_answers"]
    assert [x["answer"] for x in qa] == ["Software", "Austin"]
    assert "Assumed software engineering." in res["brief"]["run_notes"]["assumptions"]


def test_vague_answer_does_not_loop(monkeypatch):
    monkeypatch.setattr(tools, "_get", _adzuna(50))
    graph, cfg, _ = _run({"role": "Engineer", "location": "Texas"})
    res = graph.invoke(Command(resume=["any"]), cfg)       # one answer for two questions, and a vague one
    assert "__interrupt__" not in res
    assert res["brief"]["run_notes"]["questions_and_answers"][1]["answer"] == "(no answer)"


def test_optional_plan_approval_pause(monkeypatch):
    monkeypatch.setattr(tools, "_get", _adzuna(50))
    graph, cfg, res = _run({"role": "Data Analyst", "location": "Bangalore", "approve_plan": True})
    assert res["__interrupt__"][0].value["type"] == "approve_plan"
    res = graph.invoke(Command(resume={"plan": {"max_days_old": 7}}), cfg)
    assert any("edited the search plan" in a for a in res["brief"]["run_notes"]["assumptions"])


def test_thin_data_retries_twice_then_continues(monkeypatch):
    fake = _adzuna(3)
    monkeypatch.setattr(tools, "_get", fake)
    _, _, res = _run({"role": "Data Analyst", "location": "Bangalore"})
    assert res["retry_count"] == 2
    assert res["search_plan"]["where"] == ""             # widened country-wide on the 2nd retry
    notes = res["brief"]["run_notes"]
    assert notes["search_retries"] == 2 and any("thin" in w for w in notes["warnings"])


def test_api_failure_yields_graceful_brief(monkeypatch):
    def boom(url, params):
        raise RuntimeError("jobs API unavailable after retries (HTTP 429)")
    monkeypatch.setattr(tools, "_get", boom)
    _, _, res = _run({"role": "Data Analyst", "location": "Bangalore"})
    b = res["brief"]
    assert b["run_notes"]["postings_analysed"] == 0 and b["insights"] == []
    assert any("429" in w for w in b["run_notes"]["warnings"])
    assert "No relevant postings" in b["summary"]


def test_batches_split_and_merge(monkeypatch):
    monkeypatch.setattr("scout.nodes.BATCH_SIZE", 20)
    monkeypatch.setattr(tools, "_get", _adzuna(50))
    _, _, res = _run({"role": "Data Analyst", "location": "Bangalore"})
    assert len(res["batch_results"]) == 3                 # 50 postings / 20 per batch
    assert res["stats"]["skills"]["n_analysed"] == sum(1 for p in res["postings"] if p["relevant"])


def test_llm_failures_fall_back_to_templated_brief(monkeypatch):
    monkeypatch.setattr(llm_mod, "get_llm", lambda fallback=False: FakeLLM(fail={"BriefDraft", "BatchSkills"}) if not fallback else None)
    monkeypatch.setattr(tools, "_get", _adzuna(50))
    _, _, res = _run({"role": "Data Analyst", "location": "Bangalore"})
    b = res["brief"]
    assert b["insights"] and any("templated" in w for w in b["run_notes"]["warnings"])
    assert any("Skill extraction failed" in w for w in b["run_notes"]["warnings"])
