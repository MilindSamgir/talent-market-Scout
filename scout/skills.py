"""Skill-name normalisation: merge spelling variants and count each skill once per posting."""
from __future__ import annotations

import re
from collections import Counter, defaultdict

# canonical display name -> aliases. Keys are compared after _key() (lowercase, punctuation/spaces stripped),
# so "Power BI", "PowerBI", "power-bi" already merge without being listed.
ALIASES: dict[str, list[str]] = {
    "PostgreSQL": ["postgres", "psql"],
    "JavaScript": ["js", "java script", "ecmascript"],
    "TypeScript": ["ts"],
    "Python": ["python3", "python 3"],
    "SQL": ["structured query language", "t-sql", "tsql"],
    "MySQL": ["my sql"],
    "Microsoft Excel": ["excel", "ms excel", "advanced excel"],
    "Power BI": ["microsoft power bi"],
    "AWS": ["amazon web services"],
    "GCP": ["google cloud", "google cloud platform"],
    "Azure": ["microsoft azure"],
    "Kubernetes": ["k8s"],
    "Machine Learning": ["ml"],
    "C#": ["c sharp", "csharp"],
    "C++": ["cpp"],
    "React": ["react.js", "reactjs"],
    "Node.js": ["node", "nodejs", "node js"],
    "REST APIs": ["rest", "restful", "rest api", "restful apis"],
    "Scikit-learn": ["sklearn", "scikit learn"],
    "Apache Spark": ["spark", "pyspark"],
    "TensorFlow": ["tensor flow"],
    "Git": ["github", "git hub"],
    "CI/CD": ["cicd", "ci cd"],
}


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9+#]", "", s.lower())


_CANON: dict[str, str] = {}
for display, aliases in ALIASES.items():
    _CANON[_key(display)] = display
    for a in aliases:
        _CANON[_key(a)] = display


def canonical_key(skill: str) -> str:
    k = _key(skill)
    return _key(_CANON[k]) if k in _CANON else k


def aggregate_skills(per_posting: dict[str, list[str]], top_n: int = 15) -> list[dict]:
    """per_posting maps posting id -> raw skills. Each skill counts once per posting."""
    counts: Counter = Counter()
    forms: dict[str, Counter] = defaultdict(Counter)
    n = len(per_posting)
    for skills in per_posting.values():
        keys = set()
        for raw in skills:
            raw = raw.strip()
            if not raw or len(raw) > 40:
                continue
            k = canonical_key(raw)
            if not k:
                continue
            keys.add(k)
            forms[k][raw] += 1
        counts.update(keys)
    out = []
    for k, c in counts.most_common(top_n):
        display = _CANON.get(k) or forms[k].most_common(1)[0][0]
        out.append({"skill": display, "n_postings": c, "share": round(c / n, 3) if n else 0.0})
    return out
