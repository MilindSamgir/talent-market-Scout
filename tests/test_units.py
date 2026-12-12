from scout.analysis import annual_pay, build_facts, comp_stats, confidence, dedupe, is_relevant, rate_outlook
from scout.skills import aggregate_skills


def test_dedupe_by_id_and_by_content():
    a = {"id": "1", "title": "Data Analyst", "company": "Acme", "location": "Bangalore"}
    b = {"id": "2", "title": "data analyst ", "company": "ACME", "location": "bangalore"}  # same content
    c = {"id": "1", "title": "Other", "company": "X", "location": "Y"}                      # same id
    d = {"id": "4", "title": "Data Analyst", "company": "Beta", "location": "Bangalore"}
    assert [p["id"] for p in dedupe([a, b, c, d])] == ["1", "4"]


def test_relevance_is_strict_for_short_titles():
    assert is_relevant({"title": "Senior Data Analyst"}, ["Data Analyst"])
    assert not is_relevant({"title": "Data Engineer"}, ["Data Analyst"])


def test_predicted_salaries_are_not_disclosed_pay():
    assert annual_pay({"salary_min": 100000, "salary_max": 120000, "salary_predicted": True}) == (None, False)
    assert annual_pay({"salary_min": 100000, "salary_max": 120000}) == (110000, False)


def test_hourly_is_annualised_and_outliers_trimmed():
    assert annual_pay({"salary_min": 40, "salary_max": 60}) == (50 * 2080, True)
    posts = [{"salary_min": 90000 + i * 1000, "salary_max": 90000 + i * 1000} for i in range(10)]
    posts.append({"salary_min": 9_000_000, "salary_max": 9_000_000})
    c = comp_stats(posts, "USD")
    assert c["n_outliers_dropped"] == 1 and c["median"] < 100000


def test_no_salary_data_does_not_crash():
    c = comp_stats([{"title": "x"}] * 5, "USD")
    assert c["median"] is None and c["n_disclosed"] == 0


def test_skill_variants_merge_and_count_once_per_posting():
    per = {"1": ["Postgres", "PostgreSQL", "Python"], "2": ["postgresql"], "3": ["Power BI", "PowerBI"], "4": ["python"]}
    top = {s["skill"]: s["n_postings"] for s in aggregate_skills(per)}
    assert top["PostgreSQL"] == 2 and top["Power BI"] == 1 and top["Python"] == 2


def test_confidence_thresholds():
    assert confidence(40, 0.5) == "High"
    assert confidence(40, 0.2) == "Medium"   # many postings but weak agreement
    assert confidence(12, 0.9) == "Medium"
    assert confidence(5, 1.0) == "Low"


def test_outlook_and_facts_handle_empty_market():
    stats = {"demand": {"n_relevant": 0, "total_available": 0, "median_age_days": None, "share_7d": None,
                        "share_30d": None, "distinct_employers": 0, "top_employers": []},
             "compensation": comp_stats([], "USD"), "skills": {"n_analysed": 0, "top": [], "avg_skills_per_posting": None}}
    assert build_facts(stats) == []
    assert rate_outlook(stats)["rating"] == "Competitive"
