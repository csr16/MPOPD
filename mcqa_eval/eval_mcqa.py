import argparse
import copy
import json
import os
import re
from collections import Counter, defaultdict

LETTER_CHOICES = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
ZERO_SHOT_ANSWER_LINE_TEMPLATE = (
    "Please solve the following multiple-choice question.\n"
    "Think step by step.\n"
    "End your response with a single final answer line in one of these exact formats:\n"
    "Final answer: C\n"
    '{{"answer": "C"}}\n'
    "Use only the choice letter, and do not add any text after the final answer line.\n\n"
    "Question:\n{question}\n\n"
    "Options:\n{options}"
)
MMLU_PRO_PROMPT_TEMPLATE = (
    'The following are multiple choice questions (with answers) about {subject}. '
    'Think step by step and end your response with a final line exactly like "The answer is (X)".\n\n'
)
MMLU_PRO_PRIMARY_PATTERN = re.compile(r"answer is \(?([A-J])\)?", re.IGNORECASE)
MMLU_PRO_SECONDARY_PATTERN = re.compile(r"[aA]nswer:\s*([A-J])", re.IGNORECASE)
MMLU_PRO_FINAL_PATTERN = re.compile(r"\b([A-J])\b")
ANSWER_IS_CUE_PATTERN = re.compile(r"the answer is\s*[:：]?", re.IGNORECASE)
FINAL_ANSWER_CUE_PATTERN = re.compile(r"(?:final\s+answer|answer)\s*[:：]", re.IGNORECASE)
JSON_ANSWER_PATTERN = re.compile(r'"answer"\s*:\s*"([A-Z])"', re.IGNORECASE)
BOXED_ANSWER_PATTERN = re.compile(r"\\boxed\{\s*([A-J])\s*\}", re.IGNORECASE)
STANDALONE_CHOICE_PATTERN = re.compile(
    r"^[`*_ \t>-]*(?:\(?([A-J])\)?|\\boxed\{\s*([A-J])\s*\})(?:[`*_ \t<.,:;!?)\\-]*)$",
    re.IGNORECASE,
)
CHOICE_WITH_TEXT_LINE_PATTERN = re.compile(
    r"^[`*_ \t>-]*\(?([A-J])\)?\s*[.):\-]\s*.+$",
    re.IGNORECASE,
)
PREFIX_CHOICE_PATTERN = re.compile(r"\b([A-J])\b", re.IGNORECASE)


def apply_chat_template(tokenizer, messages, chat_template=None, enable_thinking=False):
    if chat_template is None:
        return tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            tokenize=False,
            enable_thinking=enable_thinking,
        )
    return chat_template.format(prompt=messages[0]["content"])


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--benchmark_name", type=str, required=True)
    parser.add_argument("--benchmark_family", type=str, default="")
    parser.add_argument("--input_file", type=str, required=True)
    parser.add_argument("--fewshot_file", type=str, default="")
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--output_file", type=str, required=True)
    parser.add_argument("--max_tokens", type=int, default=None)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--n", type=int, default=8)
    parser.add_argument("--begin_idx", type=int, default=-1)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable_thinking", action="store_true")
    args = parser.parse_args()
    if args.max_tokens is None:
        family = args.benchmark_family or args.benchmark_name
        args.max_tokens = 16392 if family == "gpqa_diamond" else 8196
    return args


def load_jsonl(path):
    with open(path, "r", encoding="utf-8") as file:
        return [json.loads(line) for line in file]


def format_options(choices):
    return "\n".join(f'{choice["label"]}. {choice["text"]}' for choice in choices)


def build_zero_shot_prompt(record):
    return ZERO_SHOT_ANSWER_LINE_TEMPLATE.format(
        question=record["question"],
        options=format_options(record["choices"]),
    )


def format_mmlu_pro_example(question, choices, cot_content=None):
    prompt = f"Question: {question}\nOptions:\n{format_options(choices)}\n"
    if cot_content is None:
        cot_content = "Let's think step by step."
    if cot_content.startswith("A: "):
        cot_content = cot_content[3:]
    prompt += f"Answer: {cot_content}\n\n"
    return prompt


def build_mmlu_pro_fewshot_map(fewshot_examples):
    grouped = defaultdict(list)
    for example in fewshot_examples:
        grouped[example["subject"]].append(example)
    for subject_examples in grouped.values():
        subject_examples.sort(key=lambda item: str(item["id"]))
    return dict(grouped)


def build_mmlu_pro_prompt(record, fewshot_map):
    subject = record["subject"]
    if subject not in fewshot_map:
        raise ValueError(f"No few-shot exemplars available for subject '{subject}'.")

    prompt_parts = [MMLU_PRO_PROMPT_TEMPLATE.format(subject=subject)]
    for example in fewshot_map[subject]:
        prompt_parts.append(
            format_mmlu_pro_example(
                question=example["question"],
                choices=example["choices"],
                cot_content=example["cot_content"],
            )
        )
    prompt_parts.append(format_mmlu_pro_example(record["question"], record["choices"]))
    return "".join(prompt_parts)


def extract_json_answer(text, valid_labels):
    stripped = text.strip()
    try:
        payload = json.loads(stripped)
        if isinstance(payload, dict):
            answer = str(payload.get("answer", "")).strip().upper()
            if answer in valid_labels:
                return answer, "json_object"
    except json.JSONDecodeError:
        pass

    matches = list(JSON_ANSWER_PATTERN.finditer(text))
    for match in reversed(matches):
        answer = match.group(1).upper()
        if answer in valid_labels:
            return answer, "json_field"
    return None, None


def nonempty_lines(text):
    return [line.strip() for line in text.splitlines() if line.strip()]


def sanitize_choice_token(token, valid_labels):
    token = token.strip().strip("`*_[](){}<>.:;,!?\"' ")
    token = token.upper()
    if token in valid_labels:
        return token
    return None


def extract_choice_from_payload(payload, valid_labels):
    answer = sanitize_choice_token(payload, valid_labels)
    if answer is not None:
        return answer

    boxed_match = BOXED_ANSWER_PATTERN.search(payload)
    if boxed_match is None:
        prefix_match = PREFIX_CHOICE_PATTERN.search(payload[:24])
        if prefix_match is None:
            return None
        return sanitize_choice_token(prefix_match.group(1), valid_labels)
    return sanitize_choice_token(boxed_match.group(1), valid_labels)


def extract_choice_after_last_cue(line, cue_pattern, valid_labels):
    matches = list(cue_pattern.finditer(line))
    for match in reversed(matches):
        answer = extract_choice_from_payload(line[match.end() :].strip(), valid_labels)
        if answer is not None:
            return answer
    return None


def extract_choice_from_final_answer_line(line, valid_labels):
    return extract_choice_after_last_cue(line, FINAL_ANSWER_CUE_PATTERN, valid_labels)


def extract_choice_from_answer_is_line(line, valid_labels):
    return extract_choice_after_last_cue(line, ANSWER_IS_CUE_PATTERN, valid_labels)


def extract_choice_from_boxed_line(line, valid_labels):
    matches = list(BOXED_ANSWER_PATTERN.finditer(line))
    for match in reversed(matches):
        answer = sanitize_choice_token(match.group(1), valid_labels)
        if answer is not None:
            return answer
    return None


def extract_choice_from_standalone_line(line, valid_labels):
    match = STANDALONE_CHOICE_PATTERN.match(line)
    if match is not None:
        token = match.group(1) or match.group(2)
        if token is not None:
            return sanitize_choice_token(token, valid_labels)

    match = CHOICE_WITH_TEXT_LINE_PATTERN.match(line)
    if match is not None:
        return sanitize_choice_token(match.group(1), valid_labels)
    return None


def extract_json_style_answer(text, valid_labels):
    answer, source = extract_json_answer(text, valid_labels)
    if answer is not None:
        return answer, source

    candidate_lines = nonempty_lines(text)[-50:]
    for line in reversed(candidate_lines):
        answer = extract_choice_from_final_answer_line(line, valid_labels)
        if answer is not None:
            return answer, "answer_line"

        answer = extract_choice_from_answer_is_line(line, valid_labels)
        if answer is not None:
            return answer, "answer_is"

        answer = extract_choice_from_boxed_line(line, valid_labels)
        if answer is not None:
            return answer, "boxed"

    if candidate_lines:
        answer = extract_choice_from_standalone_line(candidate_lines[-1], valid_labels)
        if answer is not None:
            return answer, "final_line_choice"

    return None, "invalid"


def extract_mmlu_pro_answer(text, valid_labels):
    match = MMLU_PRO_PRIMARY_PATTERN.search(text)
    if match is not None:
        answer = match.group(1).upper()
        if answer in valid_labels:
            return answer, "answer_is"

    secondary_matches = list(MMLU_PRO_SECONDARY_PATTERN.finditer(text))
    for match in reversed(secondary_matches):
        answer = match.group(1).upper()
        if answer in valid_labels:
            return answer, "answer_line"

    final_matches = list(MMLU_PRO_FINAL_PATTERN.finditer(text))
    for match in reversed(final_matches):
        answer = match.group(1).upper()
        if answer in valid_labels:
            return answer, "global_last_letter"
    return None, "invalid"


def extract_answer(benchmark_family, text, valid_labels):
    if benchmark_family == "mmlu_pro":
        return extract_mmlu_pro_answer(text, valid_labels)
    return extract_json_style_answer(text, valid_labels)


def compute_majority_answer(predictions, valid_labels):
    counts = Counter(pred for pred in predictions if pred in valid_labels)
    if not counts:
        return None
    return max(valid_labels, key=lambda label: (counts[label], -valid_labels.index(label)))


def compute_subject_metrics(records):
    grouped = defaultdict(lambda: {"examples": 0, "correct": 0, "majority_correct": 0})
    for record in records:
        subject = record.get("subject")
        if not subject:
            continue
        grouped[subject]["examples"] += 1
        if any(record["acc_list"]):
            grouped[subject]["correct"] += 1
        if record["majority_acc"]:
            grouped[subject]["majority_correct"] += 1

    metrics = {}
    for subject, counts in grouped.items():
        examples = counts["examples"]
        metrics[subject] = {
            "examples": examples,
            "pass_at_k": counts["correct"] / examples if examples else 0.0,
            "majority_accuracy": counts["majority_correct"] / examples if examples else 0.0,
        }
    return metrics


def main():
    args = parse_args()
    import torch
    from transformers import AutoTokenizer
    from vllm import LLM, SamplingParams

    tokenizer = AutoTokenizer.from_pretrained(args.model_path)
    args.model_name = os.path.basename(args.model_path.rstrip("/"))
    benchmark_family = args.benchmark_family or args.benchmark_name

    llm = LLM(
        model=args.model_path,
        tokenizer=args.model_path,
        gpu_memory_utilization=0.95,
        tensor_parallel_size=torch.cuda.device_count(),
        max_num_seqs=args.max_num_seqs,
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

    fewshot_map = {}
    if benchmark_family == "mmlu_pro":
        if not args.fewshot_file:
            raise ValueError("--fewshot_file is required for the mmlu_pro benchmark family.")
        fewshot_map = build_mmlu_pro_fewshot_map(load_jsonl(args.fewshot_file))

    prompts = []
    for record in input_data:
        if benchmark_family == "mmlu_pro":
            prompt = build_mmlu_pro_prompt(record, fewshot_map)
        else:
            prompt = build_zero_shot_prompt(record)
        prompts.append(prompt)

    chat_template = None
    rendered_prompts = [
        apply_chat_template(
            tokenizer,
            [{"role": "user", "content": prompt}],
            chat_template=chat_template,
            enable_thinking=args.enable_thinking,
        )
        for prompt in prompts
    ]
    generations = llm.generate(rendered_prompts, sampling_params=sampling_params)

    results = []
    total_predictions = 0
    correct_predictions = 0
    invalid_predictions = 0
    pass_at_k = 0
    majority_correct = 0
    avg_length = 0.0
    examples_with_any_valid = 0
    examples_with_all_invalid = 0
    parse_source_counts = Counter()

    for record, prompt, generation in zip(input_data, prompts, generations, strict=True):
        valid_labels = [choice["label"] for choice in record["choices"]]
        responses = []
        pred_answers = []
        parse_sources = []
        acc_list = []
        invalid_list = []
        for output in generation.outputs:
            response = output.text.strip()
            prediction, parse_source = extract_answer(benchmark_family, response, valid_labels)
            is_invalid = prediction is None
            is_correct = prediction == record["answer"]

            responses.append(response)
            pred_answers.append(prediction)
            parse_sources.append(parse_source)
            acc_list.append(is_correct)
            invalid_list.append(is_invalid)
            parse_source_counts[parse_source] += 1

            total_predictions += 1
            correct_predictions += int(is_correct)
            invalid_predictions += int(is_invalid)
            avg_length += len(tokenizer.encode(response, add_special_tokens=False)) / len(generation.outputs)

        majority_answer = compute_majority_answer(pred_answers, valid_labels)
        majority_acc = majority_answer == record["answer"]
        if any(acc_list):
            pass_at_k += 1
        if majority_acc:
            majority_correct += 1
        if any(not invalid for invalid in invalid_list):
            examples_with_any_valid += 1
        else:
            examples_with_all_invalid += 1

        enriched = copy.deepcopy(record)
        enriched["benchmark"] = args.benchmark_name
        enriched["benchmark_family"] = benchmark_family
        enriched["prompt"] = prompt
        enriched["responses"] = responses
        enriched["pred_answers"] = pred_answers
        enriched["parse_sources"] = parse_sources
        enriched["acc_list"] = acc_list
        enriched["invalid_list"] = invalid_list
        enriched["majority_answer"] = majority_answer
        enriched["majority_acc"] = majority_acc
        enriched["model"] = args.model_name
        results.append(enriched)

    num_examples = len(results)
    accuracy = correct_predictions / total_predictions if total_predictions else 0.0
    pass_at_k = pass_at_k / num_examples if num_examples else 0.0
    majority_accuracy = majority_correct / num_examples if num_examples else 0.0
    invalid_rate = invalid_predictions / total_predictions if total_predictions else 0.0
    valid_predictions = total_predictions - invalid_predictions
    valid_accuracy = correct_predictions / valid_predictions if valid_predictions else 0.0
    any_valid_rate = examples_with_any_valid / num_examples if num_examples else 0.0
    all_invalid_rate = examples_with_all_invalid / num_examples if num_examples else 0.0
    avg_length = avg_length / num_examples if num_examples else 0.0

    subject_metrics = compute_subject_metrics(results)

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
    print("parse_source_counts: " + json.dumps(dict(sorted(parse_source_counts.items())), ensure_ascii=False))
    if subject_metrics:
        print("subject_metrics: " + json.dumps(subject_metrics, ensure_ascii=False, sort_keys=True))

    with open(args.output_file, "w", encoding="utf-8") as file:
        for record in results:
            file.write(json.dumps(record, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
