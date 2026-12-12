"""Typed graph state. Fields with a reducer (Annotated[..., operator.add]) are *appended to*
by nodes; every other field is overwritten by whichever node returns it."""
from __future__ import annotations

import operator
from typing import Annotated, Any, TypedDict


class ScoutState(TypedDict, total=False):
    # --- request & clarification ---
    request: dict[str, Any]          # role, location, seniority, remote, currency, approve_plan
    clarity: dict[str, Any]          # {is_clear, questions, reason} from assess_clarity (drives routing)
    clarifications: list[dict]       # [{question, answer}] filled after the human pause

    # --- search & fetch ---
    search_plan: dict[str, Any]      # title_variants, where, country, max_days_old, target_postings
    postings: list[dict]             # deduped postings; each has a "relevant" flag
    total_available: int             # largest "count" the API reported (market-size signal)
    retry_count: int                 # number of broaden-and-refetch loops used (max 2)

    # --- analysis ---
    stats: dict[str, Any]            # demand / compensation / skills, all computed in Python
    batch_results: Annotated[list[dict], operator.add]   # fan-in of parallel skill-extraction batches

    # --- output ---
    brief: dict[str, Any]
    brief_markdown: str

    # --- run notes (append-only) ---
    assumptions: Annotated[list[str], operator.add]
    warnings: Annotated[list[str], operator.add]


class BatchInput(TypedDict):
    """Payload sent to each parallel extract_skills task via Send."""
    batch: list[dict]
    batch_id: int
