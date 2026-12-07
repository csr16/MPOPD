#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
import random
from collections import defaultdict
from pathlib import Path


MATH_INSTRUCTION = "Please reason step by step, and put your final answer within \\boxed{}."
QA_INSTRUCTION = "Please reason step by step, and put your final answer inside <answer> and </answer>."
MCQA_JSON_INSTRUCTION = (
    "Think step by step.\n"
    'Please show your choice in the answer field with only the choice letter, e.g., {"answer": "C"}.'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare dongguanting/ARPO-RL-Reasoning-10K into MPOPD parquet files.")
    parser.add_argument("--dataset", default="dongguanting/ARPO-RL-Reasoning-10K")
    parser.add_argument("--input-arrow", type=Path, default=None, help="Optional local Hugging Face arrow file for offline preparation.")
    parser.add_argument("--output-root", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--train-output", type=Path, default=None)
    parser.add_argument("--val-output", type=Path, default=None)
    parser.add_argument(
        "--gpqa-input",
        type=Path,
        default=Path(__file__).resolve().parent / "testing" / "gpqa_diamond" / "test.jsonl",
        help="Normalized gpqa_diamond JSONL used to build the validation subset.",
    )
    parser.add_argument("--val-size", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def build_math_prompt(question: str) -> list[dict[str, str]]:
    return [{"role": "user", "content": f"{question.strip()}\n{MATH_INSTRUCTION}"}]


def build_qa_prompt(question: str) -> list[dict[str, str]]:
    prompt = (
        "Please answer the following question.\n"
        "Think step by step.\n"
        "End your response with the final answer enclosed in <answer> and </answer>.\n\n"
        f"Question:\n{question.strip()}"
    )
    return [{"role": "user", "content": prompt}]


def build_mcqa_prompt(question: str, choices: list[dict[str, str]]) -> list[dict[str, str]]:
    choice_lines = [f"{choice['label']}. {choice['text']}" for choice in choices]
    prompt = (
        "Please answer the following multiple-choice question.\n"
        f"{MCQA_JSON_INSTRUCTION}\n\n"
        f"Question:\n{question.strip()}\n\n"
        "Options:\n"
        + "\n".join(choice_lines)
    )
    return [{"role": "user", "content": prompt}]


def build_math_ground_truth(answer: str) -> dict[str, str | list[str]]:
    return {"kind": "math", "value": answer, "targets": []}


def build_qa_ground_truth(answer: str) -> dict[str, str | list[str]]:
    return {"kind": "qa", "value": "", "targets": [answer]}


def load_gpqa_validation_records(path: Path, val_size: int, seed: int) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"GPQA validation source not found: {path}")

    gpqa_records = []
    with path.open("r", encoding="utf-8") as file:
        for line in file:
            record = json.loads(line)
            gpqa_records.append(record)

    if val_size > len(gpqa_records):
        raise ValueError(f"Requested val_size={val_size} but GPQA only has {len(gpqa_records)} rows.")

    shuffled_records = list(gpqa_records)
    random.Random(f"{seed}:gpqa_diamond").shuffle(shuffled_records)
    sampled_records = shuffled_records[:val_size]

    val_records = []
    for index, record in enumerate(sampled_records):
        question = str(record["question"]).strip()
        choices = [{"label": str(choice["label"]).strip(), "text": str(choice["text"]).strip()} for choice in record["choices"]]
        answer = str(record["answer"]).strip().upper()
        val_records.append(
            {
                "data_source": "general_mcqa_validation",
                "prompt": build_mcqa_prompt(question, choices),
                "ability": "mcqa",
                "reward_model": {"style": "rule", "ground_truth": answer},
                "extra_info": {
                    "question": question,
                    "options": choices,
                    "answer_letter": answer,
                    "dataset": str(record.get("dataset", "gpqa_diamond")).strip(),
                    "subject": record.get("subject"),
                    "source_index": index,
                    "source_id": str(record["id"]).strip(),
                    "split": "validation",
                    "seed": seed,
                },
            }
        )
    return val_records


def main() -> None:
    args = parse_args()
    from datasets import Dataset, load_dataset

    train_output = args.train_output or args.output_root / "training" / "arpo_reasoning_mix" / "train.parquet"
    val_output = args.val_output or args.output_root / "validation" / "arpo_reasoning_mix" / "val.parquet"

    if args.input_arrow is not None:
        dataset = Dataset.from_file(str(args.input_arrow))
    else:
        dataset = load_dataset(args.dataset, split="train")

    records: list[dict] = []
    ability_counts: dict[str, int] = defaultdict(int)

    for index, example in enumerate(dataset):
        ability = str(example["ability"]).strip().lower()
        extra_info = dict(example["extra_info"])
        reward_model = dict(example["reward_model"])
        question = str(extra_info.get("question", "")).strip()
        if not question:
            raise ValueError(f"Missing `extra_info.question` for ARPO example at index {index}.")

        ground_truth = str(reward_model["ground_truth"]).strip()
        if ability == "math":
            data_source = "arpo_reasoning_math"
            prompt = build_math_prompt(question)
            output_ability = "MATH"
            output_reward_model = {"style": "rule", "ground_truth": build_math_ground_truth(ground_truth)}
        elif ability == "qa":
            data_source = "arpo_reasoning_qa"
            prompt = build_qa_prompt(question)
            output_ability = "qa"
            output_reward_model = {"style": "rule", "ground_truth": build_qa_ground_truth(ground_truth)}
        else:
            raise ValueError(f"Unsupported ARPO ability `{ability}` at index {index}.")

        ability_counts[ability] += 1
        records.append(
            {
                "data_source": data_source,
                "prompt": prompt,
                "ability": output_ability,
                "reward_model": output_reward_model,
                "extra_info": {
                    "question": question,
                    "source_index": int(extra_info.get("index", index)),
                    "split": str(extra_info.get("split", "train")).strip(),
                    "need_tools_kwargs": False,
                    "original_need_tools_kwargs": bool(extra_info.get("need_tools_kwargs", False)),
                    "original_prompt": example["prompt"],
                    "original_data_source": str(example["data_source"]).strip(),
                    "original_ability": ability,
                },
            }
        )

    train_records = records
    val_records = load_gpqa_validation_records(args.gpqa_input, val_size=args.val_size, seed=args.seed)

    train_output.parent.mkdir(parents=True, exist_ok=True)
    val_output.parent.mkdir(parents=True, exist_ok=True)
    Dataset.from_list(train_records).to_parquet(str(train_output))
    Dataset.from_list(val_records).to_parquet(str(val_output))

    summary = {
        "dataset": args.dataset,
        "gpqa_input": str(args.gpqa_input),
        "train_output": str(train_output),
        "val_output": str(val_output),
        "train_rows": len(train_records),
        "val_rows": len(val_records),
        "ability_counts": dict(sorted(ability_counts.items())),
        "seed": args.seed,
        "val_size": args.val_size,
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
