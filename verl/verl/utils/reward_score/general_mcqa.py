"""Strict JSON-answer reward for general multiple-choice validation."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence


JSON_ANSWER_PATTERN = re.compile(r'"answer"\s*:\s*"([A-Z])"', re.IGNORECASE)


def _extract_valid_labels(extra_info: dict | None, ground_truth: str) -> list[str]:
    if not extra_info:
        return [ground_truth.upper()]

    options = extra_info.get("options")
    if isinstance(options, Mapping):
        return [str(label).upper() for label in options.keys()]
    if isinstance(options, Sequence):
        labels = []
        for choice in options:
            if isinstance(choice, Mapping) and "label" in choice:
                labels.append(str(choice["label"]).upper())
        if labels:
            return labels
    return [ground_truth.upper()]


def extract_json_answer(solution_str: str, valid_labels: list[str]) -> tuple[str | None, str]:
    matches = list(JSON_ANSWER_PATTERN.finditer(solution_str))
    for match in reversed(matches):
        answer = match.group(1).strip().upper()
        if answer in valid_labels:
            return answer, "json_answer_field"
    return None, "invalid"


def compute_score(solution_str: str, ground_truth: str, extra_info: dict | None = None) -> dict[str, float | str | bool | None]:
    valid_labels = _extract_valid_labels(extra_info, ground_truth)
    parsed_answer, parser = extract_json_answer(solution_str, valid_labels)
    is_invalid = parsed_answer is None
    is_correct = parsed_answer == ground_truth.upper()
    return {
        "score": float(is_correct),
        "acc": is_correct,
        "pred": parsed_answer,
        "parsed_answer": parsed_answer,
        "invalid": is_invalid,
        "parser": parser,
    }
