"""Scoring contract for the local/global benchmark (ported from the benchmark runner).

Every scorer compares the live response with the question's source-validated gold values.
A case passes only on a full match: status ok, every gold value present, and — when the
server exposes structured `answer_values` — no extra values either. Global scorers check
the route, the asked-for section leading the answer, and the exact theme counts.
"""

from __future__ import annotations

import re
from typing import Any

FOCUS_HEADERS = {
    "themes": "Chủ đề chính",
    "trends": "Xu hướng theo năm",
    "communities": "Cộng đồng nghiên cứu",
}
NEGATIVE_WORDS = (
    "không có", "không tìm thấy", "chưa có", "không ghi nhận", "no shared", "not found", "không",
)


def norm(text: Any) -> str:
    return " ".join(str(text).casefold().split())


def searchable_text(response: dict) -> str:
    """Answer text plus cited titles: a listed value may only appear in a citation."""
    parts = [response.get("answer") or ""]
    for value in response.get("answer_values") or []:
        parts.append(str(value))
    for source in response.get("sources") or []:
        parts.append(str(source.get("title") or ""))
    return norm("\n".join(parts))


def score_set(question: dict, response: dict) -> dict:
    """Compare the listed values with the gold set.

    When the app returns structured `answer_values` we can measure precision too;
    otherwise only recall over the answer text is measurable.
    """
    gold = {norm(value) for value in question["gold"]}
    predicted = {norm(value) for value in response.get("answer_values") or []}
    text = searchable_text(response)

    found = {value for value in gold if value in text}
    recall = len(found) / len(gold) if gold else 0.0

    precision = None
    if predicted:
        precision = len(gold & predicted) / len(predicted)

    status_ok = response.get("status") in ("answered", "partial")
    passed = status_ok and recall == 1.0 and (precision is None or precision == 1.0)
    return {
        "passed": passed,
        "recall": round(recall, 3),
        "precision": precision,
        "missing": sorted(gold - found)[:5],
    }


def score_contains_text(question: dict, response: dict) -> dict:
    expected = norm(question["gold"][0])
    found = expected in norm(response.get("answer") or "")
    passed = response.get("status") == "answered" and found
    return {"passed": passed, "recall": 1.0 if found else 0.0}


def score_comparison_year(question: dict, response: dict) -> dict:
    """Earlier paper's title and its year must both be stated."""
    answer = norm(response.get("answer") or "")
    earlier = question["gold"][0]
    earlier_year = str(question["gold_detail"][earlier])
    passed = response.get("status") == "answered" and norm(earlier) in answer and earlier_year in answer
    return {"passed": passed}


def score_comparison_count(question: dict, response: dict) -> dict:
    """Winner's name and both paper counts must be stated."""
    answer = norm(response.get("answer") or "")
    winner = question["gold"][0]
    counts_present = all(re.search(rf"\b{count}\b", answer) for count in question["gold_detail"].values())
    passed = response.get("status") == "answered" and norm(winner) in answer and counts_present
    return {"passed": passed}


def score_yes_no_set(question: dict, response: dict) -> dict:
    """Shared papers exist -> list them all. None exist -> a clear 'no' (not a refusal or a wrong list)."""
    if question["gold"]:
        return score_set(question, response)
    status = response.get("status")
    answer = norm(response.get("answer") or "")
    says_no = any(word in answer for word in NEGATIVE_WORDS)
    passed = status == "not_found" or (status == "answered" and says_no)
    return {"passed": passed}


def first_focus(answer: str) -> str | None:
    """Which global section the answer leads with."""
    positions = {}
    for focus, header in FOCUS_HEADERS.items():
        index = answer.find(header)
        if index >= 0:
            positions[focus] = index
    if not positions:
        return None
    return min(positions, key=positions.get)


def score_global(question: dict, response: dict) -> dict:
    """Global route, the asked-for section first, and the top-3 theme counts equal to Cypher."""
    answer = response.get("answer") or ""
    is_global = response.get("retrieval_mode") == "graph_global" and response.get("status") == "answered"
    lead = first_focus(answer)
    focus_ok = lead == question["expected_focus"]

    numbers_ok = True
    if question["expected_focus"] == "themes":
        for name, count in question["gold"]:
            if f"{name}: {count} bài" not in answer:
                numbers_ok = False
    passed = is_global and focus_ok and numbers_ok
    return {"passed": passed, "lead_section": lead, "numbers_ok": numbers_ok}


def score_global_year(question: dict, response: dict) -> dict:
    """The top-3 themes of that year must be named with that year's count ("2024: 52")."""
    answer = response.get("answer") or ""
    year = str(question["year"])
    found = 0
    for name, count in question["gold"]:
        line = next((line for line in answer.splitlines() if name in line), "")
        if f"{year}: {count}" in line:
            found += 1
    passed = response.get("status") == "answered" and found == len(question["gold"])
    return {"passed": passed, "year_counts_found": found, "lead_section": first_focus(answer)}


def score_global_domain(question: dict, response: dict) -> dict:
    """A sub-field question needs a synthesis of that sub-field.

    - generic_overview: the whole-corpus overview, sub-field ignored -> fail.
    - list_only: on-topic, but only a list of papers, no themes/trends/communities -> fail,
      reported separately as partial credit.
    """
    answer = response.get("answer") or ""
    generic_overview = answer.startswith("Tổng quan toàn corpus")
    mentions_domain = norm(question["domain"]) in norm(answer)
    has_synthesis = first_focus(answer) is not None
    on_topic = response.get("status") == "answered" and mentions_domain and not generic_overview
    passed = on_topic and has_synthesis
    list_only = on_topic and not has_synthesis
    return {"passed": passed, "generic_overview": generic_overview, "list_only": list_only}


SCORERS = {
    "set": score_set,
    "contains_text": score_contains_text,
    "comparison_year": score_comparison_year,
    "comparison_count": score_comparison_count,
    "yes_no_set": score_yes_no_set,
    "global": score_global,
    "global_year": score_global_year,
    "global_domain": score_global_domain,
}