# Data

The repository includes the DAPO-Math-17K training parquet and the AIME2024,
AIME2025, and AMC2023 validation parquets used by the math configuration.
Math benchmark JSONLs, the ARC-Challenge-500 and MMLU-Pro-500 evaluation subsets,
and the PubMedQA, MedQA, Lancet, NEJM, and MedXpertQA evaluation sets are included.

Run the following commands from the repository root.

For knowledge QA, obtain access to `Idavidrein/gpqa` and authenticate your
Hugging Face environment, then prepare GPQA-Diamond and ARPO-10K:

```bash
python mcqa_eval/prepare_mcqa_datasets.py --datasets gpqa_diamond
python data/prepare_arpo_reasoning_mix_dataset.py
```

For medical training, prepare M23K:

```bash
python data/prepare_m23k_dataset.py
```

Prepared training files are written to `data/training/arpo_reasoning_mix/` and
`data/training/m23k/`, with validation files under the corresponding
`data/validation/` directories.
