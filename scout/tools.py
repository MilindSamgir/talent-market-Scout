"""Adzuna jobs API exposed as a LangChain tool. Never raises: errors come back in the result
so the graph can degrade gracefully (rate limits, timeouts, bad credentials)."""
from __future__ import annotations

import os
import time
from datetime import datetime, timezone
from typing import Any

import requests
from langchain_core.tools import tool
from pydantic import BaseModel, Field

from .config import SUPPORTED_COUNTRIES

ADZUNA_BASE = "https://api.adzuna.com/v1/api/jobs"
PER_PAGE = 50


class SearchJobsInput(BaseModel):
    what: str = Field(description="Job title or keywords, e.g. 'data analyst'.")
    where: str = Field("", description="City or region. Empty string means country-wide.")
    country: str = Field("us", description="Adzuna 2-letter country code, e.g. us, gb, in, au, ca.")
    max_days_old: int = Field(30, ge=1, le=365, description="Only postings newer than this many days.")
    max_pages: int = Field(2, ge=1, le=6, description="Pages of 50 results to fetch.")


def _get(url: str, params: dict) -> dict:
    """GET with timeout and backoff on 429/5xx. Raises RuntimeError with a key-free message."""
    last = "unknown error"
    for attempt in range(4):
        try:
            resp = requests.get(url, params=params, timeout=15)
        except requests.Timeout:
            last = "timeout"
            time.sleep(min(2 ** attempt, 8))
            continue
        except requests.RequestException as exc:
            last = type(exc).__name__  # never include str(exc): it can contain the URL with the API key
            time.sleep(min(2 ** attempt, 8))
            continue
        if resp.status_code == 429 or resp.status_code >= 500:
            last = f"HTTP {resp.status_code}"
            try:
                wait = float(resp.headers.get("Retry-After", 2 ** attempt))
            except ValueError:
                wait = 2 ** attempt
            time.sleep(min(wait, 10))
            continue
        if resp.status_code >= 400:
            raise RuntimeError(f"HTTP {resp.status_code} from jobs API (check credentials/parameters)")
        return resp.json()
    raise RuntimeError(f"jobs API unavailable after retries ({last})")


def _normalise(raw: dict) -> dict[str, Any]:
    created = raw.get("created")
    age_days = None
    if created:
        try:
            dt = datetime.fromisoformat(created.replace("Z", "+00:00"))
            age_days = max(0, (datetime.now(timezone.utc) - dt).days)
        except ValueError:
            pass
    return {
        "id": str(raw.get("id", "")),
        "title": (raw.get("title") or "").strip(),
        "company": ((raw.get("company") or {}).get("display_name") or "").strip(),
        "location": ((raw.get("location") or {}).get("display_name") or "").strip(),
        "created": created,
        "age_days": age_days,
        "salary_min": raw.get("salary_min"),
        "salary_max": raw.get("salary_max"),
        # Adzuna flags salaries it *estimated*; we must not count those as employer-disclosed pay.
        "salary_predicted": str(raw.get("salary_is_predicted", "0")) == "1",
        "description": (raw.get("description") or "").strip(),
        "url": raw.get("redirect_url", ""),
    }


def fetch_adzuna(what: str, where: str, country: str, max_days_old: int, max_pages: int) -> dict[str, Any]:
    """Plain function behind the tool (easy to unit test / monkeypatch)."""
    out: dict[str, Any] = {"ok": False, "postings": [], "total_available": 0, "warnings": [], "error": None}
    country = (country or "").lower()
    if country not in SUPPORTED_COUNTRIES:
        out["error"] = f"Unsupported country code '{country}'."
        out["summary"] = out["error"]
        return out
    app_id, app_key = os.getenv("ADZUNA_APP_ID"), os.getenv("ADZUNA_APP_KEY")
    if not app_id or not app_key:
        out["error"] = "ADZUNA_APP_ID / ADZUNA_APP_KEY are not set."
        out["summary"] = out["error"]
        return out

    for page in range(1, max_pages + 1):
        params = {
            "app_id": app_id, "app_key": app_key, "results_per_page": PER_PAGE,
            "what": what, "max_days_old": max_days_old, "content-type": "application/json",
        }
        if where:
            params["where"] = where
        try:
            data = _get(f"{ADZUNA_BASE}/{country}/search/{page}", params)
        except RuntimeError as exc:
            if page == 1:
                out["error"] = str(exc)
            else:  # keep what we already have
                out["warnings"].append(f"Page {page} of '{what}' failed: {exc}")
            break
        results = data.get("results", [])
        out["total_available"] = max(out["total_available"], int(data.get("count", 0) or 0))
        out["postings"].extend(_normalise(r) for r in results)
        out["ok"] = True
        if len(results) < PER_PAGE:
            break

    out["summary"] = (
        f"Fetched {len(out['postings'])} postings for '{what}' in '{where or country}' "
        f"(~{out['total_available']} listings match on the board)."
        if out["ok"] else f"Search failed: {out['error']}"
    )
    if out["warnings"]:
        out["summary"] += " Warnings: " + "; ".join(out["warnings"])
    return out


@tool(args_schema=SearchJobsInput)
def search_jobs(what: str, where: str = "", country: str = "us", max_days_old: int = 30, max_pages: int = 2) -> dict:
    """Search real job postings on the Adzuna jobs board for a title/keyword in a location.
    Returns postings with title, company, location, salary fields, posting age and a description snippet."""
    return fetch_adzuna(what, where, country, max_days_old, max_pages)
