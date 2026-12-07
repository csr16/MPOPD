#!/usr/bin/env python3

import argparse
import json
import os
import re
import statistics
import subprocess
import sys
from collections import OrderedDict
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
MCQA_EVAL_DIR = SCRIPT_PATH.parent
MPOPD_ROOT = MCQA_EVAL_DIR.parent

DATASETS = OrderedDict(
    [
        (
            "arc_challenge_500",
            {
                "path": MPOPD_ROOT / "data" / "testing" / "arc_challenge_500" / "test.jsonl",
                "fewshot_path": None,
                "family": "arc_challenge",
                "n": 8,
                "temperature": 0.8,
                "top_p": 0.9,
                "max_tokens": 8196,
            },
        ),
        (
            "gpqa_diamond",
            {
                "path": MPOPD_ROOT / "data" / "testing" / "gpqa_diamond" / "test.jsonl",
                "fewshot_path": None,
                "family": "gpqa_diamond",
                "n": 8,
                "temperature": 0.8,
                "top_p": 0.9,
                "max_tokens": 16392,
            },
        ),
        (
            "mmlu_pro_500",
            {
                "path": MPOPD_ROOT / "data" / "testing" / "mmlu_pro_500" / "test.jsonl",
                "fewshot_path": MPOPD_ROOT / "data" / "testing" / "mmlu_pro_500" / "validation.jsonl",
                "family": "mmlu_pro",
                "n": 8,
                "temperature": 0.8,
                "top_p": 0.9,
                "max_tokens": 8196,
            },
        ),
    ]
)
DEFAULT_DATASET_NAMES = ("gpqa_diamond", "arc_challenge_500", "mmlu_pro_500")

STEP_PATTERN = re.compile(r"global_step_(\d+)$")
METRIC_PATTERNS = {
    "total_predictions": re.compile(r"Total predictions:\s*(\d+)"),
    "correct_predictions": re.compile(r"Accurate predictions:\s*(\d+)"),
    "invalid_predictions": re.compile(r"Invalid predictions:\s*(\d+)"),
    "valid_predictions": re.compile(r"Valid predictions:\s*(\d+)"),
    "accuracy": re.compile(r"Accuracy:\s*([0-9.]+)"),
    "valid_accuracy": re.compile(r"valid_accuracy:\s*([0-9.]+)"),
    "pass_at_k": re.compile(r"passs?@k:\s*([0-9.]+)"),
    "majority_accuracy": re.compile(r"majority@k:\s*([0-9.]+)"),
    "invalid_rate": re.compile(r"invalid_rate:\s*([0-9.]+)"),
    "any_valid_rate": re.compile(r"any_valid_rate:\s*([0-9.]+)"),
    "all_invalid_rate": re.compile(r"all_invalid_rate:\s*([0-9.]+)"),
    "avg_length": re.compile(r"avg_length:\s*([0-9.]+)"),
    "parse_source_counts": re.compile(r"parse_source_counts:\s*(\{.*\})"),
    "subject_metrics": re.compile(r"subject_metrics:\s*(\{.*\})"),
}


def parse_args():
    parser = argparse.ArgumentParser(
        description=(
            "Run mcqa_eval/eval_mcqa.py for an experiment checkpoint, a local model path, or a HuggingFace "
            "model name and store raw outputs plus summary metrics under the specified results root."
        )
    )
    parser.add_argument("target", help="Experiment name, direct experiment path, local model path, or HuggingFace model name.")
    parser.add_argument("--step", default="latest")
    parser.add_argument(
        "--datasets",
        nargs="+",
        default=list(DEFAULT_DATASET_NAMES),
        choices=list(DATASETS.keys()),
        help="Benchmarks to evaluate.",
    )
    parser.add_argument("--checkpoints-root", type=Path, default=MPOPD_ROOT / "checkpoints")
    parser.add_argument("--results-root", type=Path, default=MPOPD_ROOT / "eval_results")
    parser.add_argument("--eval-script", type=Path, default=MCQA_EVAL_DIR / "eval_mcqa.py")
    parser.add_argument("--results-subdir", default="mcqa")
    parser.add_argument("--cuda-visible-devices", default=None)
    parser.add_argument("--max_tokens", type=int, default=-1)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top_p", type=float, default=0.9)
    parser.add_argument("--max_num_seqs", type=int, default=256)
    parser.add_argument("--n", type=int, default=-1)
    parser.add_argument("--begin_idx", type=int, default=-1)
    parser.add_argument("--end_idx", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--enable_thinking", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def has_step_dirs(candidate):
    if not candidate.is_dir():
        return False
    return any(child.is_dir() and STEP_PATTERN.fullmatch(child.name) for child in candidate.iterdir())


def resolve_experiment_dir(target, checkpoints_root):
    target_path = Path(target).expanduser()
    if has_step_dirs(target_path):
        return target_path.resolve()

    candidate = (checkpoints_root / target).expanduser()
    if has_step_dirs(candidate):
        return candidate.resolve()
    return None


def list_step_dirs(exp_dir):
    step_dirs = []
    for child in exp_dir.iterdir():
        if not child.is_dir():
            continue
        match = STEP_PATTERN.fullmatch(child.name)
        if match is None:
            continue
        step_dirs.append((int(match.group(1)), child))
    step_dirs.sort(key=lambda item: item[0])
    return step_dirs


def resolve_step_dir(exp_dir, step):
    if step == "latest":
        step_dirs = list_step_dirs(exp_dir)
        if not step_dirs:
            raise FileNotFoundError(f"No global_step_* directories found under '{exp_dir}'.")
        step_num, step_dir = step_dirs[-1]
        return f"global_step_{step_num}", step_dir

    if step.isdigit():
        step_dir = exp_dir / f"global_step_{step}"
        if not step_dir.is_dir():
            raise FileNotFoundError(f"Checkpoint step directory '{step_dir}' does not exist.")
        return step_dir.name, step_dir

    raise ValueError(f"Unsupported --step value '{step}'. Use 'latest' or a numeric step.")


def resolve_exported_model_path(step_dir):
    model_path = step_dir / "actor" / "huggingface"
    if not model_path.is_dir():
        raise FileNotFoundError(f"Could not find HuggingFace export at '{model_path}'.")
    return str(model_path)


def resolve_local_model_path(target):
    target_path = Path(target).expanduser()
    if target_path.is_dir():
        return str(target_path.resolve())
    return None


def sanitize_output_name(name):
    normalized = name.strip().strip("/").replace("\\", "/")
    if not normalized:
        return "model"
    normalized = normalized.replace("/", "__")
    normalized = re.sub(r"[^A-Za-z0-9._-]+", "_", normalized)
    return normalized or "model"


def resolve_target(args):
    exp_dir = resolve_experiment_dir(args.target, args.checkpoints_root)
    if exp_dir is not None:
        step_tag, step_dir = resolve_step_dir(exp_dir, args.step)
        return {
            "target_kind": "experiment",
            "target_name": exp_dir.name,
            "exp_dir": str(exp_dir),
            "step_tag": step_tag,
            "step_dir": str(step_dir),
            "model_path": resolve_exported_model_path(step_dir),
        }

    local_model_path = resolve_local_model_path(args.target)
    if local_model_path is not None:
        return {
            "target_kind": "model",
            "target_name": Path(local_model_path).name,
            "exp_dir": "",
            "step_tag": "model",
            "step_dir": "",
            "model_path": local_model_path,
        }

    return {
        "target_kind": "model",
        "target_name": sanitize_output_name(args.target),
        "exp_dir": "",
        "step_tag": "model",
        "step_dir": "",
        "model_path": args.target,
    }


def parse_eval_metrics(stdout):
    metrics = {}
    for key, pattern in METRIC_PATTERNS.items():
        match = pattern.search(stdout)
        if match is None:
            if key == "subject_metrics":
                metrics[key] = {}
                continue
            raise ValueError(f"Failed to parse metric '{key}' from eval output:\n{stdout}")
        value = match.group(1)
        if key in {"total_predictions", "correct_predictions", "invalid_predictions", "valid_predictions"}:
            metrics[key] = int(value)
        elif key in {"subject_metrics", "parse_source_counts"}:
            metrics[key] = json.loads(value)
        else:
            metrics[key] = float(value)
    return metrics


def resolve_dataset_arg(cli_value, dataset_value):
    return dataset_value if cli_value < 0 else cli_value


def resolve_float_arg(cli_value, dataset_value):
    return dataset_value if cli_value < 0 else cli_value


def build_eval_command(args, dataset_name, dataset_config, model_path, output_path):
    dataset_n = resolve_dataset_arg(args.n, dataset_config["n"])
    cmd = [
        sys.executable,
        str(args.eval_script),
        "--benchmark_name",
        dataset_name,
        "--input_file",
        str(dataset_config["path"]),
        "--model_path",
        str(model_path),
        "--output_file",
        str(output_path),
        "--max_tokens",
        str(resolve_dataset_arg(args.max_tokens, dataset_config["max_tokens"])),
        "--temperature",
        str(resolve_float_arg(args.temperature, dataset_config["temperature"])),
        "--top_p",
        str(resolve_float_arg(args.top_p, dataset_config["top_p"])),
        "--max_num_seqs",
        str(args.max_num_seqs),
        "--n",
        str(dataset_n),
        "--begin_idx",
        str(args.begin_idx),
        "--end_idx",
        str(args.end_idx),
        "--seed",
        str(args.seed),
    ]
    benchmark_family = dataset_config.get("family")
    if benchmark_family:
        cmd.extend(["--benchmark_family", benchmark_family])
    fewshot_path = dataset_config.get("fewshot_path")
    if fewshot_path:
        cmd.extend(["--fewshot_file", str(fewshot_path)])
    if args.enable_thinking:
        cmd.append("--enable_thinking")
    return cmd


def run_single_eval(args, dataset_name, dataset_config, model_path, output_dir):
    output_jsonl = output_dir / f"{dataset_name}.jsonl"
    log_path = output_dir / f"{dataset_name}.log"
    cmd = build_eval_command(args, dataset_name, dataset_config, model_path, output_jsonl)

    env = os.environ.copy()
    if args.cuda_visible_devices is not None:
        env["CUDA_VISIBLE_DEVICES"] = args.cuda_visible_devices

    print(f"[eval] {dataset_name}: {' '.join(cmd)}")
    result = subprocess.run(
        cmd,
        cwd=MCQA_EVAL_DIR,
        env=env,
        text=True,
        capture_output=True,
    )

    combined_log = result.stdout
    if result.stderr:
        combined_log += "\n[stderr]\n" + result.stderr
    log_path.write_text(combined_log, encoding="utf-8")

    if result.returncode != 0:
        raise RuntimeError(
            f"Evaluation failed for dataset '{dataset_name}'. "
            f"See log: {log_path}\n\n{combined_log}"
        )

    metrics = parse_eval_metrics(result.stdout)
    metrics["dataset"] = dataset_name
    metrics["n"] = resolve_dataset_arg(args.n, dataset_config["n"])
    return metrics


def summarize_metrics(per_dataset_metrics):
    summary = {
        "macro_accuracy": statistics.mean(item["accuracy"] for item in per_dataset_metrics),
        "macro_valid_accuracy": statistics.mean(item["valid_accuracy"] for item in per_dataset_metrics),
        "macro_pass_at_k": statistics.mean(item["pass_at_k"] for item in per_dataset_metrics),
        "macro_majority_accuracy": statistics.mean(item["majority_accuracy"] for item in per_dataset_metrics),
        "macro_invalid_rate": statistics.mean(item["invalid_rate"] for item in per_dataset_metrics),
        "macro_any_valid_rate": statistics.mean(item["any_valid_rate"] for item in per_dataset_metrics),
        "macro_all_invalid_rate": statistics.mean(item["all_invalid_rate"] for item in per_dataset_metrics),
        "macro_avg_length": statistics.mean(item["avg_length"] for item in per_dataset_metrics),
        "total_predictions": sum(item["total_predictions"] for item in per_dataset_metrics),
        "correct_predictions": sum(item["correct_predictions"] for item in per_dataset_metrics),
        "invalid_predictions": sum(item["invalid_predictions"] for item in per_dataset_metrics),
        "valid_predictions": sum(item["valid_predictions"] for item in per_dataset_metrics),
    }
    if summary["total_predictions"] > 0:
        summary["micro_accuracy"] = summary["correct_predictions"] / summary["total_predictions"]
        summary["micro_invalid_rate"] = summary["invalid_predictions"] / summary["total_predictions"]
    else:
        summary["micro_accuracy"] = 0.0
        summary["micro_invalid_rate"] = 0.0
    if summary["valid_predictions"] > 0:
        summary["micro_valid_accuracy"] = summary["correct_predictions"] / summary["valid_predictions"]
    else:
        summary["micro_valid_accuracy"] = 0.0
    return summary


def write_json(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")


def main():
    args = parse_args()
    args.checkpoints_root = args.checkpoints_root.expanduser().resolve()
    args.results_root = args.results_root.expanduser().resolve()
    args.eval_script = args.eval_script.expanduser().resolve()
    resolved_target = resolve_target(args)

    output_dir = args.results_root / resolved_target["target_name"]
    if resolved_target["target_kind"] == "experiment":
        output_dir = output_dir / resolved_target["step_tag"]
    if args.results_subdir:
        output_dir = output_dir / args.results_subdir
    output_dir.mkdir(parents=True, exist_ok=True)

    run_config = {
        "target": args.target,
        "target_kind": resolved_target["target_kind"],
        "target_name": resolved_target["target_name"],
        "exp_dir": resolved_target["exp_dir"] or None,
        "step_tag": resolved_target["step_tag"],
        "step_dir": resolved_target["step_dir"] or None,
        "model_path": resolved_target["model_path"],
        "results_dir": str(output_dir),
        "results_subdir": args.results_subdir or None,
        "checkpoints_root": str(args.checkpoints_root),
        "results_root": str(args.results_root),
        "eval_script": str(args.eval_script),
        "datasets": args.datasets,
        "dataset_families": {dataset_name: DATASETS[dataset_name].get("family", dataset_name) for dataset_name in args.datasets},
        "dataset_eval_n": {
            dataset_name: resolve_dataset_arg(args.n, DATASETS[dataset_name]["n"])
            for dataset_name in args.datasets
        },
        "cuda_visible_devices": args.cuda_visible_devices,
        "eval_args": {
            "max_tokens": args.max_tokens,
            "temperature": args.temperature,
            "top_p": args.top_p,
            "max_num_seqs": args.max_num_seqs,
            "n": args.n,
            "begin_idx": args.begin_idx,
            "end_idx": args.end_idx,
            "seed": args.seed,
            "enable_thinking": args.enable_thinking,
        },
    }
    write_json(output_dir / "run_config.json", run_config)

    print(f"[resolve] target_kind={resolved_target['target_kind']}")
    if resolved_target["exp_dir"]:
        print(f"[resolve] exp_dir={resolved_target['exp_dir']}")
    if resolved_target["step_dir"]:
        print(f"[resolve] step_dir={resolved_target['step_dir']}")
    print(f"[resolve] model_path={resolved_target['model_path']}")
    print(f"[resolve] output_dir={output_dir}")

    if args.dry_run:
        print("[dry-run] Path resolution complete. No evaluation launched.")
        return

    per_dataset_metrics = []
    for dataset_name in args.datasets:
        dataset_config = DATASETS[dataset_name]
        metrics = run_single_eval(
            args=args,
            dataset_name=dataset_name,
            dataset_config=dataset_config,
            model_path=resolved_target["model_path"],
            output_dir=output_dir,
        )
        per_dataset_metrics.append(metrics)
        print(
            f"[done] {dataset_name}: accuracy={metrics['accuracy']:.4f}, "
            f"pass@k={metrics['pass_at_k']:.4f}, majority@k={metrics['majority_accuracy']:.4f}, "
            f"invalid_rate={metrics['invalid_rate']:.4f}, avg_length={metrics['avg_length']:.2f}"
        )

    summary = {
        "target": args.target,
        "target_kind": resolved_target["target_kind"],
        "target_name": resolved_target["target_name"],
        "step_tag": resolved_target["step_tag"],
        "model_path": resolved_target["model_path"],
        "datasets": {
            item["dataset"]: {k: v for k, v in item.items() if k != "dataset"} for item in per_dataset_metrics
        },
        "overall": summarize_metrics(per_dataset_metrics),
    }
    write_json(output_dir / "summary.json", summary)

    print(f"[summary] wrote {output_dir / 'summary.json'}")
    print(json.dumps(summary["overall"], indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
