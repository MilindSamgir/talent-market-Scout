"""CLI runner that handles the human-in-the-loop pauses.

  python run_cli.py --role "Data Analyst" --location "Bangalore" --out samples/clear_data_analyst_bangalore
  python run_cli.py --role "Engineer" --location "Texas" --out samples/ambiguous_engineer_texas
  python run_cli.py --role "Data Analyst" --location "Bangalore" --approve-plan
"""
import argparse
import json
import uuid
from pathlib import Path

from langgraph.types import Command

from scout.graph import build_graph


def main() -> None:
    ap = argparse.ArgumentParser(description="Talent Market Scout agent")
    ap.add_argument("--role", required=True)
    ap.add_argument("--location", default="")
    ap.add_argument("--seniority")
    ap.add_argument("--remote", choices=["remote", "hybrid", "onsite"])
    ap.add_argument("--currency")
    ap.add_argument("--approve-plan", action="store_true", help="Pause so you can approve/edit the search plan")
    ap.add_argument("--out", help="Directory to save brief.json, brief.md and questions.json")
    a = ap.parse_args()

    request = {k: v for k, v in {"role": a.role, "location": a.location, "seniority": a.seniority,
                                  "remote": a.remote, "currency": a.currency,
                                  "approve_plan": a.approve_plan or None}.items() if v}
    graph = build_graph()                                   # MemorySaver checkpointer inside
    config = {"configurable": {"thread_id": str(uuid.uuid4())}}   # same thread_id = same paused run
    result = graph.invoke({"request": request}, config)

    asked = []
    while "__interrupt__" in result:
        payload = result["__interrupt__"][0].value
        if payload["type"] == "clarify":
            print("\nThe agent needs a bit more information:")
            answers = []
            for q in payload["questions"]:
                ans = input(f"  - {q}\n    > ").strip()
                answers.append(ans)
                asked.append({"question": q, "answer": ans})
            resume = answers
        else:  # approve_plan
            print("\nProposed search plan:\n" + json.dumps(payload["plan"], indent=2))
            raw = input("Press Enter to approve, or paste a JSON object of fields to change: ").strip()
            resume = {"plan": json.loads(raw)} if raw else "approved"
        result = graph.invoke(Command(resume=resume), config)   # resumes the same paused thread

    print("\n" + result["brief_markdown"])
    if a.out:
        out = Path(a.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "brief.json").write_text(json.dumps(result["brief"], indent=2, ensure_ascii=False))
        (out / "brief.md").write_text(result["brief_markdown"])
        (out / "questions.json").write_text(json.dumps(asked, indent=2, ensure_ascii=False))
        print(f"Saved to {out}/")


if __name__ == "__main__":
    main()
