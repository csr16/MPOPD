#!/usr/bin/env python3

from __future__ import annotations

import argparse
import json
from collections import OrderedDict, defaultdict
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve()
MEDICAL_EVAL_DIR = SCRIPT_PATH.parent
MPOPD_ROOT = MEDICAL_EVAL_DIR.parent
DEFAULT_OUTPUT_ROOT = MPOPD_ROOT / "data" / "testing" / "medical"

SOURCE_TO_DATASET = OrderedDict(
    [
        ("MedQA_USLME_test", {"dataset": "medqa", "paper_alias": "MedQA"}),
        ("PubMedQA_test", {"dataset": "pubmed", "paper_alias": "PubMed"}),
        ("Lancet", {"dataset": "lancet", "paper_alias": "Lancet"}),
        ("MedXpertQA", {"dataset": "medx", "paper_alias": "MedX"}),
        ("NEJM", {"dataset": "nejm", "paper_alias": "NEJM"}),
    ]
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split Beyond medical evaluation data into MPOPD benchmark JSONL files.")
    parser.add_argument("--source-file", type=Path, required=True, help="Path to m1_eval_data_processed.json from Beyond-Log-Likelihood.")
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    return parser.parse_args()


def write_jsonl(path: Path, records: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, ensure_ascii=False) + "\n")


def main() -> None:
    args = parse_args()
    with args.source_file.open("r", encoding="utf-8") as handle:
        source_records = json.load(handle)

    grouped: dict[str, list[dict]] = defaultdict(list)
    for record in source_records:
        source_name = str(record["source"])
        if source_name in SOURCE_TO_DATASET:
            grouped[source_name].append(record)

    row_counts: dict[str, int] = {}
    for source_name, mapping in SOURCE_TO_DATASET.items():
        dataset_name = mapping["dataset"]
        paper_alias = mapping["paper_alias"]
        records: list[dict] = []
        for index, item in enumerate(grouped.get(source_name, [])):
            choices = [
                {"label": str(label).strip(), "text": str(text).strip()}
                for label, text in item["options"].items()
            ]
            records.append(
                {
                    "id": f"{dataset_name}_{index}",
                    "dataset": dataset_name,
                    "paper_alias": paper_alias,
                    "source": source_name,
                    "question": str(item["question"]).strip(),
                    "choices": choices,
                    "answer": str(item["answer_idx"]).strip().upper(),
                    "answer_text": str(item["answer"]).strip(),
                    "metadata": {
                        "source_index": index,
                        "source": source_name,
                        "paper_alias": paper_alias,
                    },
                }
            )

        output_path = args.output_root / dataset_name / "test.jsonl"
        write_jsonl(output_path, records)
        row_counts[dataset_name] = len(records)

    print(json.dumps(row_counts, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
