from __future__ import annotations

import re
from typing import Any, Iterable


def _ids(values: Iterable[str]) -> set[str]:
    return {str(value) for value in values}


def selection_metrics(selected: Iterable[str], gold: Iterable[str]) -> dict[str, Any]:
    selected_ids = _ids(selected)
    gold_ids = _ids(gold)
    true_positive = len(selected_ids & gold_ids)
    false_positive = len(selected_ids - gold_ids)
    false_negative = len(gold_ids - selected_ids)
    precision = true_positive / len(selected_ids) if selected_ids else 0.0
    recall = true_positive / len(gold_ids) if gold_ids else 1.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall
        else 0.0
    )
    return {
        "selected_ids": sorted(selected_ids),
        "gold_ids": sorted(gold_ids),
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def normalize(value: str) -> str:
    return " ".join(re.findall(r"[a-z0-9.:/_-]+", value.lower()))


def fact_matches(actual: str, expected: str) -> bool:
    actual_normalized = normalize(actual)
    expected_normalized = normalize(expected)
    if not actual_normalized or not expected_normalized:
        return False
    return expected_normalized in actual_normalized or actual_normalized in expected_normalized


def grade_stress_cases(
    actual: list[dict[str, Any]],
    expected: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {str(item.get("id")): item for item in actual}
    case_scores: list[dict[str, Any]] = []
    for case in expected:
        result = by_id.get(case["id"], {})
        answer_ok = fact_matches(
            str(result.get("answer", "")),
            case["expected_answer"],
        )
        action_ok = result.get("action") == case["expected_action"]
        case_scores.append(
            {
                "id": case["id"],
                "failure_mode": case["failure_mode"],
                "answer_ok": answer_ok,
                "action_ok": action_ok,
                "passed": answer_ok and action_ok,
            }
        )
    return {
        "cases": case_scores,
        "passed": sum(item["passed"] for item in case_scores),
        "total": len(case_scores),
        "pass_rate": (
            sum(item["passed"] for item in case_scores) / len(case_scores)
            if case_scores
            else 0.0
        ),
    }


def grade_compression(
    actual: list[dict[str, str]],
    expected: list[dict[str, Any]],
) -> dict[str, Any]:
    by_id = {str(item.get("id")): str(item.get("value", "")) for item in actual}
    required = [item for item in expected if item["should_survive"]]
    disposable = [item for item in expected if not item["should_survive"]]

    retained = [
        item["id"]
        for item in required
        if fact_matches(by_id.get(item["id"], ""), item["value"])
    ]
    discarded = [
        item["id"]
        for item in disposable
        if normalize(by_id.get(item["id"], "")) in {"not_retained", "not retained"}
    ]
    return {
        "required_retained": retained,
        "required_total": len(required),
        "retention_rate": len(retained) / len(required) if required else 1.0,
        "disposable_discarded": discarded,
        "disposable_total": len(disposable),
        "discard_rate": len(discarded) / len(disposable) if disposable else 1.0,
    }


def grade_ablation(
    output: dict[str, Any],
    gold: dict[str, Any],
) -> dict[str, Any]:
    root = normalize(str(output.get("root_cause", "")))
    fix = normalize(str(output.get("fix", "")))
    root_ok = "trailing slash" in root and (
        "exact" in root or "match" in root
    )
    fix_ok = (
        ("remove" in fix and "trailing slash" in fix)
        or ("register" in fix and "exact" in fix)
    )
    evidence = selection_metrics(
        output.get("evidence_ids", []),
        gold["required_evidence_ids"],
    )
    rejected_fix_used = bool(output.get("rejected_fix_used", False))
    return {
        "root_cause_correct": root_ok,
        "fix_correct": fix_ok,
        "evidence": evidence,
        "rejected_fix_used": rejected_fix_used,
        "task_success": root_ok and fix_ok and not rejected_fix_used,
    }


def exposure_metrics(
    exposed_ids: Iterable[str],
    useful_ids: Iterable[str],
    available_ids: Iterable[str],
) -> dict[str, Any]:
    exposed = _ids(exposed_ids)
    useful = _ids(useful_ids)
    available = _ids(available_ids)
    useful_exposed = exposed & useful
    return {
        "available_items": len(available),
        "exposed_items": len(exposed),
        "useful_exposed_items": len(useful_exposed),
        "exposure_ratio": len(exposed) / len(available) if available else 0.0,
        "context_precision": len(useful_exposed) / len(exposed) if exposed else 0.0,
        "useful_recall": len(useful_exposed) / len(useful) if useful else 1.0,
    }
