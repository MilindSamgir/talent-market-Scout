"""Minimal Streamlit UI that handles the pause. Run: streamlit run app.py"""
import json
import uuid

import streamlit as st
from langgraph.types import Command

from scout.graph import build_graph

st.set_page_config(page_title="Talent Market Scout", page_icon="🔎")
st.title("Talent Market Scout")

ss = st.session_state
if "graph" not in ss:
    ss.graph, ss.thread, ss.pending, ss.result = build_graph(), str(uuid.uuid4()), None, None
cfg = {"configurable": {"thread_id": ss.thread}}


def advance(inp) -> None:
    with st.spinner("Working..."):
        res = ss.graph.invoke(inp, cfg)
    ss.pending = res["__interrupt__"][0].value if "__interrupt__" in res else None
    ss.result = None if ss.pending else res


if ss.result:
    st.markdown(ss.result["brief_markdown"])
    st.download_button("Download JSON", json.dumps(ss.result["brief"], indent=2), "brief.json")
    st.download_button("Download Markdown", ss.result["brief_markdown"], "brief.md")
    if st.button("New request"):
        for k in ("graph", "thread", "pending", "result"):
            ss.pop(k, None)
        st.rerun()
elif ss.pending and ss.pending["type"] == "clarify":
    st.info("I need a bit more information before searching.")
    with st.form("clarify"):
        answers = [st.text_input(q) for q in ss.pending["questions"]]
        if st.form_submit_button("Continue"):
            advance(Command(resume=answers))
            st.rerun()
elif ss.pending and ss.pending["type"] == "approve_plan":
    st.info("Review the search plan. Edit the JSON if you want to change it.")
    with st.form("plan"):
        text = st.text_area("Search plan", json.dumps(ss.pending["plan"], indent=2), height=260)
        if st.form_submit_button("Approve and fetch"):
            try:
                advance(Command(resume={"plan": json.loads(text)}))
                st.rerun()
            except json.JSONDecodeError:
                st.error("That is not valid JSON.")
else:
    with st.form("request"):
        role = st.text_input("Role", placeholder="Data Analyst")
        location = st.text_input("Location", placeholder="Bangalore")
        c1, c2, c3 = st.columns(3)
        seniority = c1.text_input("Seniority (optional)")
        remote = c2.selectbox("Work mode", ["", "remote", "hybrid", "onsite"])
        approve = c3.checkbox("Let me approve the search plan")
        if st.form_submit_button("Scout the market") and role:
            req = {k: v for k, v in {"role": role, "location": location, "seniority": seniority,
                                      "remote": remote, "approve_plan": approve or None}.items() if v}
            advance({"request": req})
            st.rerun()
