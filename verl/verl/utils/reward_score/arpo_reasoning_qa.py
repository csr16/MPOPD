from __future__ import annotations

from . import search_r1_like_qa_em


def compute_score(solution_str: str, ground_truth) -> float:
    if isinstance(ground_truth, dict):
        targets = [str(item).strip() for item in ground_truth.get("targets", []) if str(item).strip()]
    else:
        targets = [str(ground_truth).strip()] if str(ground_truth).strip() else []
    return search_r1_like_qa_em.compute_score(solution_str, {"target": targets})
