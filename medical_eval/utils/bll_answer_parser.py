"""Answer parsing aligned with Beyond-Log-Likelihood medical evaluation.

This module intentionally mirrors the active parser path in
Beyond-Log-Likelihood/evaluations/medical/utils/extract_answer.py:

extract_overall_answer -> match_choice
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping, Sequence


def str_similarity(str1: str, str2: str) -> float:
    seq = difflib.SequenceMatcher(None, str1, str2)
    return seq.ratio()


def find_most_similar_index(str_list: Sequence[str], target_str: str) -> int:
    """Return the index of the most similar string in ``str_list``."""

    most_similar_index = 0
    highest_similarity = 0.0

    for index, candidate in enumerate(str_list):
        similarity = str_similarity(candidate, target_str)
        if similarity >= highest_similarity:
            most_similar_index = index
            highest_similarity = similarity

    return most_similar_index


def _normalize_options(options: Mapping[str, str] | Sequence[Mapping[str, str]]) -> dict[str, str]:
    if isinstance(options, Mapping):
        return {str(label): str(text) for label, text in options.items()}

    normalized: dict[str, str] = {}
    for choice in options:
        label = str(choice["label"])
        normalized[label] = str(choice["text"])
    return normalized


def match_choice(text: str, options: Mapping[str, str] | Sequence[Mapping[str, str]]) -> tuple[list[str], int]:
    """Mirror Beyond's active MCQA answer extraction logic."""

    normalized_options = _normalize_options(options)

    if "## Final Response\n\n" in text:
        text = text.split("## Final Response\n\n")[-1]

    matches = list(re.finditer(r"(answer is\s*?)([A-N])", text, re.S))
    if matches:
        ans_first = matches[0].group(2)
        ans_last = matches[-1].group(2)
        return [ans_first, ans_last], 1

    match_options = "ABCDEFGHIJKLMN"[: len(normalized_options)]
    matches = list(
        re.finditer(
            r"([\u4e00-\u9fff]|is |是|项|\*|\W|\ |\(|为|^|'|\"|#)(?![aA] )(["
            + match_options
            + r"])(\W|[\u4e00-\u9fff]|$)",
            text,
            re.S,
        )
    )
    if matches:
        ans_first = matches[0].group(2)
        ans_last = matches[-1].group(2)
        return [ans_first, ans_last], 1

    lowered_text = text.lower()
    option_hits = [
        (label, lowered_text.rindex(option_text.lower()))
        for label, option_text in normalized_options.items()
        if option_text.lower() in lowered_text
    ]
    if option_hits:
        ans_last = sorted(option_hits, key=lambda item: item[1], reverse=True)[0][0]
        option_hits = [
            (label, lowered_text.index(option_text.lower()))
            for label, option_text in normalized_options.items()
            if option_text.lower() in lowered_text
        ]
        ans_first = sorted(option_hits, key=lambda item: item[1], reverse=True)[0][0]
        return [ans_first, ans_last], 2

    option_labels = list(normalized_options.keys())
    option_answers = [normalized_options[label].lower() for label in option_labels]
    ans_index = find_most_similar_index(option_answers, lowered_text)
    return [option_labels[ans_index], option_labels[ans_index]], 3


def extract_overall_answer(
    model_output: str,
    options: Mapping[str, str] | Sequence[Mapping[str, str]],
) -> tuple[str | None, int]:
    """Return the final extracted answer and the Beyond parser type code."""

    if not options:
        return None, 0

    answers, answer_type = match_choice(model_output, options)
    return answers[1], answer_type
