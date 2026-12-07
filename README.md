<div align="center">

# Proposing Better Rollouts for On-Policy Distillation

**NeurIPS 2026**

</div>

<p align="center">
  <img src="assets/overview.png" width="95%" alt="Overview of MPOPD">
</p>

> **TL;DR:** MPOPD improves on-policy distillation by sampling rollouts from a learned proposal policy that approximates a geometric mixture of the student and the teacher, instead of from the student alone.

---

## Overview

On-policy distillation (OPD) lets a student model sample its own trajectories and learn from token-level teacher supervision on them, so training matches the student's inference-time behavior. But since rollouts always come from the student, the teacher must also supervise trajectories it would rarely generate itself. On these trajectories its supervision can be noisy or even misleading, which leads to undesirable student patterns such as repetition. Because the updated student defines the next round's rollouts, this **teacher–student mismatch compounds** over training.

To break this loop, we propose **Mixture Proposal On-Policy Distillation (MPOPD)**, which treats the rollout policy itself as an optimization target rather than fixing it to the current student. At each prefix, we shift probability toward tokens the teacher supports more strongly than the student, while staying within a local trust region around the current student so training remains on-policy. The resulting rollout distribution is a **geometric mixture of the student and teacher policies**, with a single scalar $\eta$ interpolating between on-policy and teacher-guided sampling. Sampling from this mixture directly would require running both models at every decoding step, so we train a **proposal policy** to approximate it and generate rollouts in a single forward pass.

---

## Installation

Use Python 3.10 and a CUDA-enabled GPU environment.

```bash
conda create -n mpopd python=3.10
conda activate mpopd
pip install -r requirements.txt
pip install flash-attn==2.8.3 --no-build-isolation
```

## Data

The math training and validation data are included. See [data/README.md](data/README.md)
for ARPO-10K, M23K, and GPQA-Diamond preparation. GPQA-Diamond is downloaded
separately with your Hugging Face access.

## Training

Run from the repository root:

```bash
# Qwen3-1.7B-Base on DAPO-Math-17K
bash verl/examples/mpopd/run_mpopd.sh

# Qwen3-4B-Base on DAPO-Math-17K
bash verl/examples/mpopd/run_mpopd.sh \
  actor_rollout_ref.model.path=Qwen/Qwen3-4B-Base \
  trainer.experiment_name=mpopd_math_4b

# Qwen3-4B-Base on knowledge QA or medical data
bash verl/examples/mpopd/run_mpopd.sh --config-name knowledge_qa
bash verl/examples/mpopd/run_mpopd.sh --config-name medical
```

## Evaluation

Evaluate the final checkpoint after training:

```bash
python math_eval/eval_math_benchmark.py mpopd_math
python mcqa_eval/eval_mcqa_benchmark.py mpopd_knowledge_qa
python medical_eval/eval_medical_benchmark.py mpopd_medical
```

## Implementation

The training implementation is in
[`ray_trainer.py`](verl/verl/trainer/ppo/ray_trainer.py), with loss functions in
[`core_algos.py`](verl/verl/trainer/ppo/core_algos.py) and
[`dp_actor.py`](verl/verl/workers/actor/dp_actor.py). Student and proposal state
management is in [`fsdp_workers.py`](verl/verl/workers/fsdp_workers.py).

This repository builds on [verl](https://github.com/volcengine/verl).
Project code is provided under the [MIT license](LICENSE); the vendored verl
framework retains its [Apache-2.0 license](verl/LICENSE).

---

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{chen2026proposing,
  title     = {Proposing Better Rollouts for On-Policy Distillation},
  author    = {Chen, Sirui and Qi, Yunzhe and Xu, Haobo and Zou, Jiaru and Ai, Mengting and Li, Zihao and He, Jingrui},
  booktitle = {Advances in Neural Information Processing Systems},
  year      = {2026}
}
```
