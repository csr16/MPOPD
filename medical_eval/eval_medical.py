#!/usr/bin/env python3

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
MPOPD_ROOT = SCRIPT_DIR.parent
if str(MPOPD_ROOT) not in sys.path:
    sys.path.insert(0, str(MPOPD_ROOT))

from medical_eval.utils.bll_answer_parser import extract_overall_answer


JSON_ANSWER_INSTRUCTION = (
    "Think step by step.\n"
    'Please show your choice in the answer field with only the choice letter, e.g., {"answer": "C"}.'
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_name", type=str, required=True)
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=8192)
    parser.add_argument("--temperature", type=float, default=0.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--n", type=int, default=1)
    parser.add_argument("--begin_idx", type=int, default=-1)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable_thinking", action="store_true")
    return parser.parse_args()


def load_jsonl(path: str) -> list[dict]:
    with open(path, "r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle]


def format_options(choices: list[dict]) -> str:
    return "\n".join(f'{choice["label"]}. {choice["text"]}' for choice in choices)


def build_prompt(record: dict) -> str:
    return (
        f'Question:\n{record["question"]}\n\n'
        f"Options:\n{format_options(record['choices'])}\n\n"
        f"{JSON_ANSWER_INSTRUCTION}"
    )


def compute_majority_answer(predictions: list[str | None], valid_labels: list[str]) -> str | None:
    counts = Counter(prediction for prediction in predictions if prediction in valid_labels)
    if not counts:
        return None
    return max(valid_labels, key=lambda label: (counts[label], -valid_labels.index(label)))


def main() -> None:
    args = parse_args()

    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if not hasattr(tokenizer, "apply_chat_template"):
        raise ValueError("The tokenizer does not expose apply_chat_template; Qwen-style chat prompting is required.")

    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        gpu_memory_utilization=0.95,
        tensor_parallel_size=torch.cuda.device_count(),
        max_num_seqs=args.max_num_seqs,
        trust_remote_code=True,
    )
    sampling_params = SamplingParams(
        temperature=args.temperature,
        top_p=args.top_p,
        max_tokens=args.max_tokens,
        n=args.n,
        seed=args.seed,
    )

    input_data = load_jsonl(args.input_file)
    if args.begin_idx >= 0 and args.end_idx >= 0:
        input_data = input_data[args.begin_idx : args.end_idx]

    prompts = [build_prompt(record) for record in input_data]
    rendered_prompts = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=args.enable_thinking,
        )
        for prompt in prompts
    ]

    generations = llm.generate(rendered_prompts, sampling_params=sampling_params)

    results = []
    total_predictions = 0
    correct_predictions = 0
    invalid_predictions = 0
    avg_length = 0.0
    pass_at_k = 0
    majority_correct = 0
    examples_with_any_valid = 0
    examples_with_all_invalid = 0
    ans_type_counts = Counter()

    for record, prompt, generation in zip(input_data, prompts, generations, strict=True):
        valid_labels = [choice["label"] for choice in record["choices"]]
        outputs = []
        extracted_options = []
        answer_types = []
        score_list = []
        invalid_list = []

        for output in generation.outputs:
            response = output.text.strip()
            extracted_option, answer_type = extract_overall_answer(response, record["choices"])
            is_invalid = extracted_option is None
            is_correct = extracted_option == record["answer"]

            outputs.append(response)
            extracted_options.append(extracted_option)
            answer_types.append(answer_type)
            score_list.append(is_correct)
            invalid_list.append(is_invalid)

            total_predictions += 1
            correct_predictions += int(is_correct)
            invalid_predictions += int(is_invalid)
            ans_type_key = "invalid" if is_invalid else str(answer_type)
            ans_type_counts[ans_type_key] += 1
            avg_length += len(tokenizer.encode(response, add_special_tokens=False)) / len(generation.outputs)

        majority_answer = compute_majority_answer(extracted_options, valid_labels)
        majority_acc = majority_answer == record["answer"]
        if any(score_list):
            pass_at_k += 1
        if majority_acc:
            majority_correct += 1
        if any(not invalid for invalid in invalid_list):
            examples_with_any_valid += 1
        else:
            examples_with_all_invalid += 1

        enriched = copy.deepcopy(record)
        enriched["benchmark"] = args.benchmark_name
        enriched["prompt"] = prompt
        enriched["output"] = outputs[0] if outputs else ""
        enriched["outputs"] = outputs
        enriched["extracted_output_option"] = extracted_options[0] if extracted_options else None
        enriched["extracted_output_options"] = extracted_options
        enriched["ans_type"] = answer_types[0] if answer_types else 0
        enriched["ans_types"] = answer_types
        enriched["score"] = bool(score_list[0]) if score_list else False
        enriched["score_list"] = score_list
        enriched["invalid_list"] = invalid_list
        enriched["majority_answer"] = majority_answer
        enriched["majority_acc"] = majority_acc
        results.append(enriched)

    num_examples = len(results)
    valid_predictions = total_predictions - invalid_predictions
    accuracy = correct_predictions / total_predictions if total_predictions else 0.0
    valid_accuracy = correct_predictions / valid_predictions if valid_predictions else 0.0
    pass_at_k = pass_at_k / num_examples if num_examples else 0.0
    majority_accuracy = majority_correct / num_examples if num_examples else 0.0
    invalid_rate = invalid_predictions / total_predictions if total_predictions else 0.0
    any_valid_rate = examples_with_any_valid / num_examples if num_examples else 0.0
    all_invalid_rate = examples_with_all_invalid / num_examples if num_examples else 0.0
    avg_length = avg_length / num_examples if num_examples else 0.0

    source_metrics = defaultdict(lambda: {"examples": 0, "correct": 0})
    for record in results:
        source_name = record.get("source", args.benchmark_name)
        source_metrics[source_name]["examples"] += 1
        source_metrics[source_name]["correct"] += int(record["score"])

    normalized_source_metrics = {}
    for source_name, counts in source_metrics.items():
        normalized_source_metrics[source_name] = {
            "examples": counts["examples"],
            "accuracy": counts["correct"] / counts["examples"] if counts["examples"] else 0.0,
        }

    print(f"benchmark: {args.benchmark_name}")
    print(f"dataset: {args.input_file}")
    print(f"Total predictions: {total_predictions}")
    print(f"Accurate predictions: {correct_predictions}")
    print(f"Invalid predictions: {invalid_predictions}")
    print(f"Valid predictions: {valid_predictions}")
    print(f"Accuracy: {accuracy:.4f} ({accuracy * 100:.2f}%)")
    print(f"valid_accuracy: {valid_accuracy:.4f}")
    print(f"passs@k: {pass_at_k:.4f}")
    print(f"majority@k: {majority_accuracy:.4f}")
    print(f"invalid_rate: {invalid_rate:.4f}")
    print(f"any_valid_rate: {any_valid_rate:.4f}")
    print(f"all_invalid_rate: {all_invalid_rate:.4f}")
    print(f"avg_length: {avg_length:.4f}")
    print("ans_type_counts: " + json.dumps(dict(sorted(ans_type_counts.items())), ensure_ascii=False))
    print("source_metrics: " + json.dumps(normalized_source_metrics, ensure_ascii=False, sort_keys=True))

    with open(args.output_file, "w", encoding="utf-8") as handle:
        for record in results:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
