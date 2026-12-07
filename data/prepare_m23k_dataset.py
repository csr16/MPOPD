#!/usr/bin/env python3

from __future__ import annotations

import argparse
import ast
import json
import random
import re
from collections import defaultdict
from pathlib import Path


QWEN_JSON_INSTRUCTION = (
    "Think step by step.\n"
    'Please show your choice in the answer field with only the choice letter, e.g., {"answer": "C"}.'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare UCSC-VLAA/m23k-tokenized into MPOPD parquet files.")
    parser.add_argument("--dataset", default="UCSC-VLAA/m23k-tokenized")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--train-output", type=Path, default=None)
    parser.add_argument("--val-output", type=Path, default=None)
    parser.add_argument("--val-size", type=int, default=512)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def parse_metadata(raw_metadata: str | dict) -> dict:
    if isinstance(raw_metadata, dict):
        return raw_metadata
    metadata = ast.literal_eval(raw_metadata)
    if not isinstance(metadata, dict):
        raise ValueError(f"Expected metadata to decode to dict, got {type(metadata)!r}")
    return metadata


OPTION_LINE_RE = re.compile(r"^([A-N])\.\s+(.+?)\s*$")


def parse_prompt_question_and_choices(raw_prompt: str) -> tuple[str, list[dict[str, str]]]:
    lines = [line.rstrip() for line in str(raw_prompt).splitlines()]
    while lines and not lines[-1].strip():
        lines.pop()

    matched_options: list[tuple[int, str, str]] = []
    for index, raw_line in enumerate(lines):
        line = raw_line.strip()
        match = OPTION_LINE_RE.match(line)
        if match is None:
            continue
        matched_options.append((index, match.group(1), match.group(2).strip()))

    option_start = None
    parsed_options: list[dict[str, str]] = []
    for start_index, (_, label, _) in enumerate(matched_options):
        if label != "A":
            continue
        candidate = matched_options[start_index:]
        candidate_labels = [item[1] for item in candidate]
        expected_labels = [chr(ord("A") + offset) for offset in range(len(candidate_labels))]
        if candidate_labels != expected_labels:
            continue
        option_start = candidate[0][0]
        parsed_options = [{"label": item[1], "text": item[2]} for item in candidate]
        break

    if not parsed_options or option_start is None:
        raise ValueError("Could not parse a trailing MCQA option block from the m23k prompt.")

    question = "\n".join(lines[:option_start]).strip()
    if not question:
        raise ValueError("Parsed empty question body from the m23k prompt.")

    return question, parsed_options


def build_prompt(question: str, choices: list[dict[str, str]]) -> str:
    options_block = "\n".join(f'{choice["label"]}. {choice["text"]}' for choice in choices)
    return f"Question:\n{question}\n\nOptions:\n{options_block}\n\n{QWEN_JSON_INSTRUCTION}"


def allocate_validation_counts(group_sizes: dict[str, int], val_size: int) -> dict[str, int]:
    total_size = sum(group_sizes.values())
    if val_size > total_size:
        raise ValueError(f"Requested val_size={val_size} but dataset only has {total_size} rows.")

    raw_allocations = {source: (group_size * val_size) / total_size for source, group_size in group_sizes.items()}
    allocations = {source: int(value) for source, value in raw_allocations.items()}
    remainder = val_size - sum(allocations.values())

    ranked_sources = sorted(
        group_sizes,
        key=lambda source: (-(raw_allocations[source] - allocations[source]), source),
    )
    for source in ranked_sources:
        if remainder == 0:
            break
        if allocations[source] < group_sizes[source]:
            allocations[source] += 1
            remainder -= 1

    if remainder != 0:
        raise ValueError("Failed to allocate the requested number of validation examples.")
    return allocations


def split_records(records: list[dict], val_size: int, seed: int) -> tuple[list[dict], list[dict]]:
    grouped_indices: dict[str, list[int]] = defaultdict(list)
    for index, record in enumerate(records):
        grouped_indices[str(record["extra_info"]["source"])].append(index)

    allocations = allocate_validation_counts({source: len(indices) for source, indices in grouped_indices.items()}, val_size)
    selected_val_indices: set[int] = set()

    for source, indices in grouped_indices.items():
        shuffled_indices = list(indices)
        random.Random(f"{seed}:{source}").shuffle(shuffled_indices)
        selected_val_indices.update(shuffled_indices[: allocations[source]])

    train_records = []
    val_records = []
    for index, record in enumerate(records):
        if index in selected_val_indices:
            val_records.append(record)
        else:
            train_records.append(record)
    return train_records, val_records


def main() -> None:
    args = parse_args()
    from datasets import Dataset, load_dataset

    train_output = args.train_output or args.output_root / "training" / "m23k" / "train.parquet"
    val_output = args.val_output or args.output_root / "validation" / "m23k" / "val.parquet"

    dataset = load_dataset(args.dataset, split="train")

    records: list[dict] = []
    for index, example in enumerate(dataset):
        metadata = parse_metadata(example["metadata"])
        question, choices = parse_prompt_question_and_choices(example["prompt"])
        answer_letter = str(example["answer_letter"]).strip().upper()
        choice_text_by_label = {choice["label"]: choice["text"] for choice in choices}
        answer_string = choice_text_by_label.get(answer_letter, str(example["answer_string"]).strip())

        records.append(
            {
                "data_source": "medical_m23k",
                "prompt": [{"role": "user", "content": build_prompt(question, choices)}],
                "ability": "medical_mcqa",
                "reward_model": {"style": "rule", "ground_truth": answer_letter},
                "extra_info": {
                    "question": question,
                    "options": choices,
                    "source": str(example["source"]).strip(),
                    "answer_letter": answer_letter,
                    "answer_string": answer_string,
                    "raw_answer_string": str(example["answer_string"]).strip(),
                    "source_index": index,
                    "metadata": metadata,
                    "original_prompt": str(example["prompt"]),
                    "reasoning": str(example["reasoning"]),
                    "distilled_answer_string": str(example["distilled_answer_string"]),
                },
            }
        )

    train_records, val_records = split_records(records, val_size=args.val_size, seed=args.seed)

    train_output.parent.mkdir(parents=True, exist_ok=True)
    val_output.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(train_records).to_parquet(str(train_output))
    Dataset.from_list(val_records).to_parquet(str(val_output))

    summary = {
        "dataset": args.dataset,
        "train_output": str(train_output),
        "val_output": str(val_output),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "seed": args.seed,
        "val_size": args.val_size,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
