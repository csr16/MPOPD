#!/usr/bin/env python3

from __future__ import annotations

import argparse
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from datasets import Dataset, load_dataset


LETTER_CHOICES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DATASET_NAMES = ("gpqa_diamond", "arc_challenge_500", "mmlu_pro_500")
SUBSET_SEED = 42
ARC_CHALLENGE_500_ROWS = 500
MMLU_PRO_500_ROWS = 500


def parse_args():
    parser = argparse.ArgumentParser(description="Download and normalize MCQA benchmarks for MPOPD.")
    parser.add_argument(
        "--datasets",
        nargs="+",
        choices=DATASET_NAMES,
        default=list(DATASET_NAMES),
        help="Benchmarks to prepare.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "data" / "testing",
        help="Output root containing benchmark subdirectories.",
    )
    parser.add_argument(
        "--datasets-cache-root",
        type=Path,
        default=None,
        help="Optional Hugging Face datasets cache root for offline preparation from cached arrow files.",
    )
    return parser.parse_args()


def stable_shuffle_indices(key, size):
    seed = int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "big")
    rng = random.Random(seed)
    indices = list(range(size))
    rng.shuffle(indices)
    return indices


def stable_sample_records(records, sample_size, seed, tag):
    if sample_size > len(records):
        raise ValueError(f"Requested sample_size={sample_size} but only {len(records)} records are available.")
    shuffled = list(records)
    random.Random(f"{seed}:{tag}").shuffle(shuffled)
    return shuffled[:sample_size]


def proportional_allocations(group_sizes: dict[str, int], target_size: int) -> dict[str, int]:
    total_size = sum(group_sizes.values())
    if target_size > total_size:
        raise ValueError(f"Requested target_size={target_size} but dataset only has {total_size} rows.")

    raw_allocations = {group: (group_size * target_size) / total_size for group, group_size in group_sizes.items()}
    allocations = {group: int(value) for group, value in raw_allocations.items()}
    remainder = target_size - sum(allocations.values())

    ranked_groups = sorted(
        group_sizes,
        key=lambda group: (-(raw_allocations[group] - allocations[group]), group),
    )
    for group in ranked_groups:
        if remainder == 0:
            break
        if allocations[group] < group_sizes[group]:
            allocations[group] += 1
            remainder -= 1

    if remainder != 0:
        raise ValueError("Failed to allocate the requested number of subset examples.")
    return allocations


def write_jsonl(path, records):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as file:
        for record in records:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


def find_case_insensitive_child(root, expected_name):
    expected = expected_name.lower()
    for child in root.iterdir():
        if child.name.lower() == expected:
            return child
    return None


def load_split_from_cache_or_hub(dataset_name, config_name, split_name, cache_root, arrow_filename):
    if cache_root is not None:
        dataset_dir = find_case_insensitive_child(cache_root, dataset_name.replace("/", "___"))
        if dataset_dir is not None:
            config_dir = find_case_insensitive_child(dataset_dir, config_name)
            if config_dir is not None:
                arrow_paths = sorted(config_dir.rglob(arrow_filename))
                if arrow_paths:
                    return Dataset.from_file(str(arrow_paths[-1]))

    dataset = load_dataset(dataset_name, config_name)
    return dataset[split_name]


def normalize_arc_challenge_records(split):
    records = []
    for example in split:
        raw_texts = [str(text).strip() for text in example["choices"]["text"]]
        choices = [{"label": LETTER_CHOICES[index], "text": text} for index, text in enumerate(raw_texts)]
        raw_labels = [str(label).strip() for label in example["choices"]["label"]]
        answer_index = raw_labels.index(str(example["answerKey"]).strip())
        records.append(
            {
                "id": str(example["id"]).strip(),
                "dataset": "arc_challenge_500",
                "subject": None,
                "question": str(example["question"]).strip(),
                "choices": choices,
                "answer": LETTER_CHOICES[answer_index],
                "metadata": {
                    "source_dataset": "allenai/ai2_arc",
                    "source_config": "ARC-Challenge",
                    "source_split": "test",
                },
            }
        )
    return records


def normalize_arc_challenge_500(output_root, cache_root):
    test_split = load_split_from_cache_or_hub(
        "allenai/ai2_arc",
        "ARC-Challenge",
        "test",
        cache_root,
        "ai2_arc-test.arrow",
    )
    records = normalize_arc_challenge_records(test_split)
    subset_records = stable_sample_records(records, ARC_CHALLENGE_500_ROWS, SUBSET_SEED, "arc_challenge_500")
    write_jsonl(output_root / "arc_challenge_500" / "test.jsonl", subset_records)
    return {"rows": len(subset_records), "seed": SUBSET_SEED}


def normalize_gpqa_diamond(output_root, cache_root):
    dataset = load_split_from_cache_or_hub(
        "Idavidrein/gpqa",
        "gpqa_diamond",
        "train",
        cache_root,
        "gpqa-train.arrow",
    )
    records = []
    for example in dataset:
        record_id = str(example["Record ID"]).strip()
        raw_choices = [
            str(example["Correct Answer"]).strip(),
            str(example["Incorrect Answer 1"]).strip(),
            str(example["Incorrect Answer 2"]).strip(),
            str(example["Incorrect Answer 3"]).strip(),
        ]
        permutation = stable_shuffle_indices(record_id, len(raw_choices))
        shuffled_choices = [raw_choices[index] for index in permutation]
        correct_label = LETTER_CHOICES[shuffled_choices.index(raw_choices[0])]
        choices = [{"label": LETTER_CHOICES[index], "text": text} for index, text in enumerate(shuffled_choices)]

        records.append(
            {
                "id": record_id,
                "dataset": "gpqa_diamond",
                "subject": str(example["High-level domain"]).strip().lower(),
                "question": str(example["Question"]).strip(),
                "choices": choices,
                "answer": correct_label,
                "metadata": {
                    "source_dataset": "Idavidrein/gpqa",
                    "source_config": "gpqa_diamond",
                    "source_split": "train",
                    "subdomain": str(example["Subdomain"]).strip(),
                    "high_level_domain": str(example["High-level domain"]).strip(),
                    "choice_permutation": permutation,
                },
            }
        )

    benchmark_dir = output_root / "gpqa_diamond"
    write_jsonl(benchmark_dir / "test.jsonl", records)
    return {"rows": len(records)}


def normalize_mmlu_records(split, split_name):
    records = []
    for example in split:
        subject = str(example["category"]).strip().lower()
        options = [str(option).strip() for option in example["options"] if str(option).strip() != "N/A"]
        choices = [{"label": LETTER_CHOICES[index], "text": option} for index, option in enumerate(options)]
        answer_index = int(example["answer_index"])
        records.append(
            {
                "id": str(example["question_id"]).strip(),
                "dataset": "mmlu_pro_500",
                "subject": subject,
                "question": str(example["question"]).strip(),
                "choices": choices,
                "answer": LETTER_CHOICES[answer_index],
                "cot_content": str(example.get("cot_content", "")).strip(),
                "metadata": {
                    "source_dataset": "TIGER-Lab/MMLU-Pro",
                    "source_split": split_name,
                    "source": str(example["src"]).strip(),
                    "category": subject,
                },
            }
        )

    records.sort(key=lambda item: (item["subject"], item["id"]))
    return records


def sample_mmlu_subset(records, sample_size, seed):
    grouped_records: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        grouped_records[record["subject"]].append(record)

    allocations = proportional_allocations({subject: len(items) for subject, items in grouped_records.items()}, sample_size)
    subset_records = []
    for subject, items in grouped_records.items():
        sampled = stable_sample_records(items, allocations[subject], seed, f"mmlu_pro_500:{subject}")
        for record in sampled:
            subset_record = dict(record)
            subset_record["dataset"] = "mmlu_pro_500"
            subset_records.append(subset_record)

    subset_records.sort(key=lambda item: (item["subject"], item["id"]))
    return subset_records, allocations


def normalize_mmlu_pro_500(output_root, cache_root):
    test_split = load_split_from_cache_or_hub(
        "TIGER-Lab/MMLU-Pro",
        "default",
        "test",
        cache_root,
        "mmlu-pro-test.arrow",
    )
    validation_split = load_split_from_cache_or_hub(
        "TIGER-Lab/MMLU-Pro",
        "default",
        "validation",
        cache_root,
        "mmlu-pro-validation.arrow",
    )

    test_records = normalize_mmlu_records(test_split, "test")
    subset_records, subset_allocations = sample_mmlu_subset(test_records, MMLU_PRO_500_ROWS, SUBSET_SEED)
    validation_records = normalize_mmlu_records(validation_split, "validation")

    write_jsonl(output_root / "mmlu_pro_500" / "test.jsonl", subset_records)
    write_jsonl(output_root / "mmlu_pro_500" / "validation.jsonl", validation_records)
    return {
        "rows": len(subset_records),
        "validation_rows": len(validation_records),
        "seed": SUBSET_SEED,
        "category_counts": dict(sorted(subset_allocations.items())),
    }


def main():
    args = parse_args()
    normalizers = {
        "gpqa_diamond": normalize_gpqa_diamond,
        "arc_challenge_500": normalize_arc_challenge_500,
        "mmlu_pro_500": normalize_mmlu_pro_500,
    }
    summary = {
        name: normalizers[name](args.output_root, args.datasets_cache_root)
        for name in args.datasets
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
