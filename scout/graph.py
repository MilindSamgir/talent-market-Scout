"""Graph assembly. Run `python -m scout.graph` to print the Mermaid diagram."""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as n
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", n.intake), ("assess_clarity", n.assess_clarity), ("ask_user", n.ask_user),
                     ("apply_answers", n.apply_answers), ("plan_search", n.plan_search),
                     ("approve_plan", n.approve_plan), ("fetch_postings", n.fetch_postings),
                     ("broaden_search", n.broaden_search), ("compute_stats", n.compute_stats),
                     ("extract_skills", n.extract_skills), ("merge_analysis", n.merge_analysis),
                     ("write_brief", n.write_brief)]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_clarity")
    g.add_conditional_edges("assess_clarity", n.route_clarity, ["ask_user", "plan_search"])   # decision 1
    g.add_edge("ask_user", "apply_answers")
    g.add_edge("apply_answers", "plan_search")
    g.add_edge("plan_search", "approve_plan")
    g.add_edge("approve_plan", "fetch_postings")
    g.add_conditional_edges("fetch_postings", n.route_after_fetch, ["broaden_search", "compute_stats"])  # decision 2
    g.add_edge("broaden_search", "fetch_postings")
    g.add_conditional_edges("compute_stats", n.dispatch_batches, ["extract_skills", "merge_analysis"])   # Send fan-out
    g.add_edge("extract_skills", "merge_analysis")                                                       # fan-in
    g.add_edge("merge_analysis", "write_brief")
    g.add_edge("write_brief", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())


if __name__ == "__main__":
    print(build_graph().get_graph().draw_mermaid())


git remote add origin https://github.com/MilindSamgir/talent-market-scout.git
git push -u origin main