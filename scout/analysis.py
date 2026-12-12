"""Everything numeric lives here, in plain Python. The LLM never computes a statistic; it only
extracts skills per posting and phrases findings from the FACTS built below, so every number
in the brief traces back to real postings."""
from __future__ import annotations

import math
import re
import statistics
from collections import Counter
from typing import Optional


# ---------------- dedupe & relevance ----------------
def norm_key(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def dedupe(postings: list[dict]) -> list[dict]:
    """Drop duplicates by API id and by normalised (title, company, location)."""
    seen_ids, seen_keys, out = set(), set(), []
    for p in postings:
        pid = str(p.get("id") or "")
        key = (norm_key(p.get("title")), norm_key(p.get("company")), norm_key(p.get("location")))
        if (pid and pid in seen_ids) or key in seen_keys:
            continue
        if pid:
            seen_ids.add(pid)
        seen_keys.add(key)
        out.append(p)
    return out


_STOP = {"and", "the", "of", "for", "an", "in", "at", "to", "sr", "jr"}


def _tokens(s: str) -> set[str]:
    return {t for t in norm_key(s).split() if len(t) > 1 and t not in _STOP}


def is_relevant(posting: dict, title_variants: list[str]) -> bool:
    """A posting is relevant if its title contains (nearly) all words of some title variant.
    Short variants must match fully so 'Data Analyst' does not match 'Data Engineer'."""
    title = _tokens(posting.get("title", ""))
    for variant in title_variants:
        vt = _tokens(variant)
        if not vt:
            continue
        need = len(vt) if len(vt) <= 2 else math.ceil(len(vt) * 2 / 3)
        if len(vt & title) >= need:
            return True
    return False


# ---------------- salary ----------------
_PERIOD_MULT = {"hour": 2080, "hourly": 2080, "day": 260, "daily": 260, "week": 52, "weekly": 52,
                "month": 12, "monthly": 12, "year": 1, "yearly": 1, "annual": 1}


def annual_pay(p: dict) -> tuple[Optional[float], bool]:
    """Return (annualised midpoint or None, was_converted). Model-estimated salaries are excluded.
    If the source gives no period and the value is implausibly small for a yearly salary (<500),
    it is treated as hourly. Monthly-vs-annual cannot be inferred reliably; see README limitations."""
    if p.get("salary_predicted"):
        return None, False
    vals = [v for v in (p.get("salary_min"), p.get("salary_max")) if isinstance(v, (int, float)) and v > 0]
    if not vals:
        return None, False
    mid = sum(vals) / len(vals)
    period = (p.get("salary_period") or "").lower()
    if period in _PERIOD_MULT:
        return mid * _PERIOD_MULT[period], _PERIOD_MULT[period] != 1
    if mid < 500:
        return mid * 2080, True
    return mid, False


def _trim_outliers(values: list[float]) -> tuple[list[float], int]:
    if len(values) < 8:
        return values, 0
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    iqr = q3 - q1
    lo, hi = q1 - 1.5 * iqr, q3 + 1.5 * iqr
    kept = [v for v in values if lo <= v <= hi]
    return kept, len(values) - len(kept)


def comp_stats(postings: list[dict], currency: str) -> dict:
    n = len(postings)
    vals, converted, predicted = [], 0, 0
    for p in postings:
        if p.get("salary_predicted") and (p.get("salary_min") or p.get("salary_max")):
            predicted += 1
        v, conv = annual_pay(p)
        if v:
            vals.append(v)
            converted += int(conv)
    kept, dropped = _trim_outliers(vals)
    out = {"n_postings": n, "n_disclosed": len(vals), "disclosure_share": round(len(vals) / n, 3) if n else 0.0,
           "n_used": len(kept), "n_outliers_dropped": dropped, "n_converted_from_hourly": converted,
           "n_predicted_excluded": predicted, "currency": currency, "period": "annual",
           "median": None, "p25": None, "p75": None, "tightness": None}
    if len(kept) >= 2:
        q1, med, q3 = statistics.quantiles(kept, n=4, method="inclusive")
        out.update(median=round(med), p25=round(q1), p75=round(q3))
        out["tightness"] = round(max(0.0, min(1.0, 1 - (q3 - q1) / med)), 3) if med else None
    elif len(kept) == 1:
        out.update(median=round(kept[0]), p25=round(kept[0]), p75=round(kept[0]), tightness=None)
    return out


# ---------------- demand ----------------
def demand_stats(postings: list[dict], total_available: int) -> dict:
    ages = [p["age_days"] for p in postings if p.get("age_days") is not None]
    employers: Counter = Counter()
    display: dict[str, str] = {}
    for p in postings:
        name = (p.get("company") or "").strip()
        if name and norm_key(name) not in ("", "unknown", "confidential"):
            k = norm_key(name)
            employers[k] += 1
            display.setdefault(k, name)
    return {
        "n_relevant": len(postings),
        "total_available": total_available,
        "median_age_days": statistics.median(ages) if ages else None,
        "share_7d": round(sum(a <= 7 for a in ages) / len(ages), 3) if ages else None,
        "share_30d": round(sum(a <= 30 for a in ages) / len(ages), 3) if ages else None,
        "distinct_employers": len(employers),
        "top_employers": [{"employer": display[k], "n_postings": c} for k, c in employers.most_common(5)],
    }


# ---------------- confidence ----------------
def confidence(n: int, agreement: float = 1.0) -> str:
    """High: >=30 supporting postings AND agreement >=0.4. Medium: >=10 AND >=0.15. Otherwise Low.
    'agreement' means: for skills, share of postings mentioning it; for pay, how tight the
    middle-50% band is (1 - IQR/median); for plain counts, 1.0."""
    if n >= 30 and agreement >= 0.4:
        return "High"
    if n >= 10 and agreement >= 0.15:
        return "Medium"
    return "Low"


# ---------------- facts (the only things the LLM may phrase) ----------------
def build_facts(stats: dict) -> list[dict]:
    d, c, s = stats["demand"], stats["compensation"], stats["skills"]
    facts: list[dict] = []

    def add(fid: str, topic: str, statement: str, n: int, agreement: float) -> None:
        facts.append({"id": fid, "topic": topic, "statement": statement, "n_postings": n,
                      "confidence": confidence(n, agreement)})

    n = d["n_relevant"]
    if n:
        parts = [f"{n} relevant postings analysed"]
        if d.get("total_available"):
            parts.append(f"about {d['total_available']} listings match the search terms on the source board")
        if d.get("share_30d") is not None:
            parts.append(f"{d['share_30d']:.0%} were posted in the last 30 days (median age {d['median_age_days']:g} days)")
        add("f_demand", "demand", "; ".join(parts), n, 1.0)
    if d["top_employers"]:
        total = sum(e["n_postings"] for e in d["top_employers"])
        txt = ", ".join(f"{e['employer']} ({e['n_postings']})" for e in d["top_employers"][:3])
        add("f_employers", "demand", f"Top hiring employers by posting count: {txt}; {d['distinct_employers']} distinct employers overall", total, 1.0)

    if c["median"] is not None:
        cur = c["currency"]
        add("f_comp", "compensation",
            f"Median advertised pay is {cur} {c['median']:,} per year (middle 50%: {c['p25']:,} to {c['p75']:,}), "
            f"from {c['n_used']} postings that disclose pay ({c['disclosure_share']:.0%} of postings analysed; "
            f"model-estimated salaries excluded)",
            c["n_used"], c["tightness"] if c["tightness"] is not None else 0.0)
    elif n:
        add("f_comp_none", "compensation",
            f"None of the {n} postings analysed disclose employer pay, so salary guidance is unavailable", n, 1.0)

    base = s.get("n_analysed", 0)
    for i, sk in enumerate(s.get("top", [])[:6]):
        add(f"f_skill_{i}", "skills",
            f"{sk['skill']} is requested in {sk['n_postings']} of {base} postings ({sk['share']:.0%})",
            sk["n_postings"], sk["share"])
    return facts


# ---------------- outlook (rule-based; the LLM only words the reason) ----------------
def rate_outlook(stats: dict) -> dict:
    d, s = stats["demand"], stats["skills"]
    n = d["n_relevant"]
    if n < 10:
        return {"rating": "Competitive", "signals": [], "signals_text":
                f"only {n} relevant postings, too little data to call the market either way"}
    score, signals = 0, []
    if d.get("total_available", 0) >= 500:
        score += 1
        signals.append(f"about {d['total_available']} matching listings on the board")
    if (d.get("share_30d") or 0) >= 0.7:
        score += 1
        signals.append(f"{d['share_30d']:.0%} of postings are under 30 days old")
    if n >= 20 and d["distinct_employers"] / n >= 0.5:
        score += 1
        signals.append(f"{d['distinct_employers']} distinct employers across {n} postings")
    if (s.get("avg_skills_per_posting") or 0) >= 8:
        score += 1
        signals.append(f"postings list about {s['avg_skills_per_posting']:g} skills each")
    rating = "Favourable" if score <= 1 else "Competitive" if score == 2 else "Hard to fill"
    return {"rating": rating, "signals": signals,
            "signals_text": "; ".join(signals) or "few demand-pressure signals present"}
