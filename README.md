# MR-ALIGN: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models

[![arXiv](https://img.shields.io/badge/arXiv-2510.24794-b31b1b.svg)](https://arxiv.org/abs/2510.24794)
[![GitHub Stars](https://img.shields.io/github/stars/einwangxm/MR-ALIGN?style=social)](https://github.com/einwangxm/MR-ALIGN/stargazers)
[![Dataset](https://img.shields.io/badge/%F0%9F%A4%97%20HuggingFace-Dataset-yellow)](https://huggingface.co/datasets/Eincasia/MR-ALIGN-data)


**[Findings of ACL 2026](https://aclanthology.org/2026.findings-acl.204/)** Official repository for *MR-ALIGN: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models*.

## Overview

![method](figures/method.png)

Large reasoning models (LRMs) excel at complex reasoning, yet gains on evidence-dependent factual questions remain limited. We attribute part of this gap to a **reasoning–answer hit** phenomenon: the model may surface correct facts during its thinking process but **fails to carry them into the final answer**, hurting factual fidelity.

**MR-ALIGN** is a **meta-reasoning informed alignment** framework that improves factuality **without external verifiers**. It tracks **state transition probabilities** along the reasoning trajectory and builds a **transition-aware implicit reward** that strengthens helpful thinking patterns and weakens harmful ones at the level of **atomic thinking segments**. This re-weighting turns token-level signals into **probability-aware segment scores**, encouraging reasoning trajectories that better support factual correctness.

## Repository Structure

```
MR-ALIGN/
├── mr_align/                  # Core library
│   ├── space.py               # Markov reasoning space & soft EM
│   ├── advantage.py           # Transition advantage computation
│   ├── construct.py           # Entry point: build spaces from data
│   └── visualization.py       # Heatmap & figure plotting
├── data_processing/           # Data preparation tools
│   ├── single_label_converter.py   # Multi-label → single-label
│   ├── relabel.py             # GPT/DeepSeek voting relabeler
│   └── relabel.sh             # Launch script
├── analysis/                  # Label quality analysis
│   ├── label_reliability.py   # Embedding-based reliability
│   ├── label_reasonableness.py
│   ├── individual_analysis.py
│   ├── simple_analysis.py
│   └── run_analysis.sh
├── training/                  # Training integration
│   ├── kto_trainer.py         # Patched KTO trainer for LLaMA-Factory
│   └── run_training.sh
└── scripts/
    └── upload_to_hf.py        # Upload data to HuggingFace
```

## Installation

```bash
git clone https://github.com/einwangxm/MR-ALIGN.git
cd MR-ALIGN
pip install -r requirements.txt
```

The core transition and reward code requires only NumPy. Training also needs a customized [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) installation as described below.

## Data preparation

Download [the inspected dataset revision](https://huggingface.co/datasets/Eincasia/MR-ALIGN-data/tree/e51dd4f374c75382f21bd562c4bf1245255ea7c7) from the repository root.

```bash
python -c 'from huggingface_hub import snapshot_download; snapshot_download("Eincasia/MR-ALIGN-data", repo_type="dataset", revision="e51dd4f374c75382f21bd562c4bf1245255ea7c7", local_dir="data", allow_patterns=["*train/*annotation_convert*.json", "all_training_data.json"])'
python -m scripts.check_release data
```

The default `ALL_NO_OOD` split uses the good, bad and false files in each of the two directories below. It excludes the two uncertain files.

| Source | Records | Thought segments | Label occurrences |
|---|---:|---:|---:|
| Six candidate files (Table 1) | 6,973 | 54,450 | 83,250 |
| `all_training_data.json` | 6,831 | 53,340 | Separate aggregate |

The six files contain 4,830 positive and 2,143 negative examples. The field `label` holds 10 or 0. Use `label > 7` to build the Boolean KTO mask. The numeric `kto_tag` field contains scores and cannot be cast directly to Boolean. Table 7 counts 83,249 canonical labels after lowercasing. One additional occurrence is spelled `explination`. The library maps it to `explanation` and retains that segment. The checker prints both counts and tests the reward with synthetic log probabilities.

**Data warning.** In the linked revision, the separate `all_training_data_refine.json` contains 53,340 empty vote lists and 53,340 `fallback` rationales, all labeled `framing`. Exclude it from training and label-quality analysis. The download command omits it. If present locally, the checker reports its vote counts. The release alone cannot establish which aggregate or checkpoints produced the paper's scores.

### Expected data layout

```
data/
├── nq_open_train/
│   ├── thinking_true_no_thinking_false_annotation_convert_good.json
│   ├── thinking_true_no_thinking_false_annotation_convert_bad.json
│   ├── thinking_false_no_thinking_true_annotation_convert.json
│   └── uncertain_annotation_convert.json
└── sciq_train/
    └── (same structure)
```

### Optional single-label ablation

If your data has multi-label annotations per step, convert to single-label:

```bash
python data_processing/single_label_converter.py \
  --input data/nq_open_train/*.json data/sciq_train/*.json
```

### Optional single-label voting

This separate experiment uses GPT-4o-mini and DeepSeek Chat, with the OpenAI vote breaking ties. The paper's multi-label annotation procedure in Section 3.1.2 uses different models and adjudication. The main training path skips this script.

The script sends segments to both providers and incurs API charges. Put paired keys in `data_processing/gpt5_keys.txt` and `data_processing/deepseek_keys.txt`, one per line. The script requires two valid, indexed votes for every segment and writes a new `data/all_training_data_votes.json`. It refuses incomplete checkpoints and existing output paths.

```bash
export OPENAI_BASE_URL=https://api.openai.com/v1
export DEEPSEEK_BASE_URL=https://api.deepseek.com/v1

cd data_processing
bash relabel.sh
```

## Quick Start

### Compute transition advantage

```python
from mr_align import construct_space

# Build advantage from annotated data
advantage = construct_space(
    log=False,          # clipped probability ratio
    em=True,            # use EM-estimated transitions
    reference_mode="global",   # fit to the pooled observations
    single_label=False,
    data_dir="data",
    data_flag="ALL_NO_OOD",
)
# Two thought segments followed by one answer, using illustrative log probabilities.
reward = advantage.segment_reward(
    [-1.0, -2.0, -0.8], [-1.1, -2.3, -1.0],
    [["framing"], ["retrieval", "evaluation"]], chosen=True,
)
```

### Segment reward

The default implementation uses soft EM (Algorithm 2). For a pair of label sets, Eq. 7 averages the transition probabilities over their Cartesian product **before** Eq. 10 divides the class probability by the pooled probability and clips to `[1/e, e]`. Eq. 9 multiplies each thought log-ratio by this weight and adds the unweighted answer log-ratio once. `chosen_transfer` and `rejected_transfer` describe singleton edges. Use `transition_weight` for sets. Older code at [8558456](https://github.com/einwangxm/MR-ALIGN/tree/8558456) averaged edge weights and used a `1 + weight` multiplier. This correction does not establish how historical runs were configured.

## Training

`training/kto_trainer.py` is a trainer integration. The external fine-grained LLaMA-Factory data loader, collator, stage registration, `trainer_utils.get_batch_logps_fine_grained` and complete experiment configurations are absent from this release. A stock installation with just this file copied in cannot run the full experiment.

Use the trainer in a compatible checkout under `src/llamafactory/train/kto/trainer.py`. The `kto_fine_grained` stage expects a Boolean `kto_tags` mask, `thinking_step` label sets in batch order and one summed log probability per thought followed by one for the final answer. The helper returns the segmented log probabilities, whole-response log probabilities and valid lengths. The trainer rejects misaligned lengths.

Table 12 uses batch size 2 per device, 8 gradient accumulation steps, learning rate 5e-6, 3 epochs, warmup ratio 0.1, bfloat16, LoRA rank 32 on all targets, beta 0.1, chosen weight 1.0 and rejected weight 1.5. With a compatible checkout and your configuration, run the following command.

```bash
bash training/run_training.sh /path/to/config.yaml
```

The launcher sets `PYTHONPATH` and defaults to `KTO_LOG_BOOL=False`, `KTO_EM=True`, `KTO_AVG=False` and `KTO_SINGLE_LABEL=False`. The log, average-reference and single-label settings are optional variants.

The environment variables control the advantage computation:

| Variable | Values | Description |
|---|---|---|
| `DATA_DIR` | path | Root directory of annotated data |
| `DATA_FLAG` | `ALL_NO_OOD`, `ALL`, `POSITIVE`, `POSITIVE_NO_OOD` | Which data splits to use |
| `KTO_LOG_BOOL` | `True`/`False` | Use log-ratio or ratio mode |
| `KTO_EM` | `True`/`False` | Use EM-estimated transitions |
| `KTO_AVG` | `True`/`False` | Use average reference (True) or global (False) |
| `KTO_SINGLE_LABEL` | `True`/`False` | Use single-label data files |

## Analysis

Run label reliability analysis (requires a sentence-transformers model):

```bash
cd analysis
export DATA_DIR=../data
export MODEL=BAAI/bge-m3
bash run_analysis.sh
```

## Offline tests

```bash
python -m pip install pytest numpy
python -m pytest -q
```

## Citation

If you find this work useful, please cite:

```bibtex
@inproceedings{wang-etal-2026-mr,
  title = {{MR-ALIGN}: Meta-Reasoning Informed Factuality Alignment for Large Reasoning Models},
  author = {Wang, Xinming and Xu, Jian and Yu, Bin and Lian, Sheng and Chen, Yi and Wang, Boran and Zhu, Yingjian and Yi, Hongzhu and Yang, Hong-Ming and Hu, Han and Liu, Cheng-Lin and Zhang, Xu-Yao},
  booktitle = {Findings of the Association for Computational Linguistics: ACL 2026},
  year = {2026},
  pages = {4191--4214},
  doi = {10.18653/2026.findings-acl.204},
  url = {https://aclanthology.org/2026.findings-acl.204/}
}
```

## Acknowledgements

This implementation builds upon [LLaMA-Factory](https://github.com/hiyouga/LLaMA-Factory) for training infrastructure. We thank the authors of open frameworks and datasets that make reproducible alignment research possible.
