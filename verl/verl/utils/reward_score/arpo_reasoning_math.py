from __future__ import annotations

from . import math_verify


def compute_score(solution_str: str, ground_truth) -> bool:
    if isinstance(ground_truth, dict):
        ground_truth = str(ground_truth.get("value", "")).strip()
    return math_verify.compute_score(solution_str, ground_truth)
