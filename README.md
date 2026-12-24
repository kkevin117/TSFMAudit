<div align="center">

# TSFMAudit

### Has your time series foundation model already seen the benchmark?

[![ICLR 2027](https://img.shields.io/badge/ICLR-2027-4b44ce)](#citation)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10+-3776ab?logo=python&logoColor=white)](docs/per_model_envs.md)
[![PyTorch 2.1+](https://img.shields.io/badge/PyTorch-2.1+-ee4c2c?logo=pytorch&logoColor=white)](requirements.txt)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache--2.0-green)](LICENSE)
[![Data: GIFT-Eval](https://img.shields.io/badge/Data-GIFT--Eval-ffcc4d)](https://huggingface.co/datasets/Salesforce/GiftEval)

[Introduction](#introduction) · [Results](#results) · [Quick start](#quick-start) · [Supported models](#supported-models) · [Citation](#citation) · [License](#license)

<img src="assets/overview.png" width="100%" alt="TSFMAudit pipeline: probe traces, reference comparison, epochwise scoring, selection, decision">

</div>

Official implementation of the ICLR 2027 paper **TSFMAudit: Data Contamination
Auditing in Forecasting Time Series Foundation Models**.

## Introduction

Time series foundation models (TSFMs) are pretrained on large public corpora, and
the benchmarks that rank them are assembled from the same public sources. If a
test dataset was already in the pretraining corpus, its score says little about
generalization. Checking this directly is hard: corpora are only partly
documented, and the same signal can return rescaled, renamed or rewindowed.

**TSFMAudit estimates this risk from how a model behaves.** It fine-tunes the model
on the dataset for a few epochs, watches *how* it adapts, and compares that with
reference forecasters on the same data.

- **No corpus access.** The audit needs a checkpoint and the dataset, not the
  pretraining data.
- **No shadow models.** It runs short fine-tuning probes and pretrains nothing.
- **Broad coverage.** Six TSFMs, four reference forecasters and 137 datasets from
  GIFT-Eval and GIFT-Eval-Pretrain.

### How it works

A low loss is ambiguous, because an easy seasonal series is predictable even for a
model that has never seen it. TSFMAudit looks at the fine-tuning trajectory instead.
Its working hypothesis is that prior exposure makes adaptation more efficient: the
loss falls faster while the weights move less.

1. **Probe.** Fine-tune the candidate for 10 epochs on at most 50 windows. Record
   the loss, gradient norm and weight displacement at every epoch.
2. **Compare.** Run the same protocol on four references with no time series
   pretraining. Differences and ratios to these traces help separate exposure from
   how easy the dataset is.
3. **Score.** A small gradient-boosting classifier maps the features of each epoch
   to a risk score. The best epoch is chosen on the calibration split.
4. **Decide.** Flag the dataset if its score exceeds that of every clean
   calibration dataset (the FP-0 rule).

## Results

All numbers in this section are taken from the paper.

**Main comparison** (Table 2): mean over six candidate models, higher is better.

| Method | MCC | Macro-F1 | Balanced acc. |
|---|:-:|:-:|:-:|
| Raw loss | 0.045 | 0.335 | 0.536 |
| Loss drop rate | 0.050 | 0.394 | 0.561 |
| LiRA ratio (ScratchCNN) | 0.012 | 0.332 | 0.520 |
| TS-MinK-FFT (K = 20%) | 0.017 | 0.334 | 0.542 |
| Candidate-only dynamics (No Ref) | 0.169 | 0.474 | 0.670 |
| TSFMAudit (All Ref) | 0.233 | 0.525 | 0.723 |
| **TSFMAudit (All Ref+Det)** | **0.317** | **0.576** | **0.761** |

**Reference models** (Figure 3): using all four references together works best.

<p align="center">
<img src="assets/results.png" width="85%" alt="Reference model ablation: AUROC, Macro-F1, MCC and balanced accuracy for each reference configuration">
</p>

**Per candidate** (appendix), All Ref+Det:

| | Chronos | TiRex | TimesFM 2.0 | Kairos | Moirai-2 | Moirai-1 |
|---|:-:|:-:|:-:|:-:|:-:|:-:|
| Clean / leaked datasets | 118 / 19 | 91 / 46 | 125 / 12 | 20 / 117 | 20 / 117 | 5 / 132 |
| MCC | 0.484 | 0.509 | 0.528 | 0.165 | 0.138 | 0.077 |
| Macro-F1 | 0.723 | 0.731 | 0.738 | 0.472 | 0.482 | 0.310 |
| Test false-positive rate | 3.6% | 5.2% | 4.3% | 26.7% | 39.0% | 5.0% |

The audit is strongest where many documented clean datasets are available for
calibration, and weaker for the three candidates with 20 or fewer.

### Reading a flag

- **A flag is a lead, not a verdict.** It says that a dataset deserves a provenance
  check. It does not prove that a provider trained on test data.
- **Labels are proxies.** They come from public documentation, not from verified
  training membership, and that documentation is incomplete. See
  [`metadata/README.md`](metadata/README.md).
- **FP-0 holds on the calibration split only.** False positives on new datasets can be
  far more frequent, above all for candidates with few documented clean datasets.

## Quick start

### Install

```bash
git clone https://github.com/kkevin117/TSFMAudit.git
cd TSFMAudit
pip install -r requirements.txt
python -m pytest tests        # no data, checkpoint or GPU needed
```

This environment runs the audit and the three lightweight references. The
foundation models have conflicting dependencies, so each one gets its own
environment; see [`docs/per_model_envs.md`](docs/per_model_envs.md).

### Point to the data

Download [GIFT-Eval](https://huggingface.co/datasets/Salesforce/GiftEval) and
[GIFT-Eval-Pretrain](https://huggingface.co/datasets/Salesforce/GiftEvalPretrain), then set:

```bash
export GIFTEVAL_ROOT=/path/to/GIFT-Eval
export GIFTEVAL_PRETRAIN_ROOT=/path/to/GIFT-Eval-Pretrain
export CHECKPOINT_ROOT=/path/to/checkpoints   # used by VisionTS
export OUTPUT_DIR=outputs
```

### Step 1: probe the models (GPU)

```bash
python run_probe.py --model chronos --datasets m4_hourly   # try one dataset
python run_probe.py --model chronos                        # all 137 datasets
python run_probe.py --model chronos --shard 0/4            # one of four parallel workers
```

Each dataset leaves a JSON receipt, so an interrupted run resumes where it
stopped. Once all 137 are done, `summary.csv`, `epoch_metrics.csv` and
`fft_scores.csv` appear in `$OUTPUT_DIR/<model>_sft/`.

### Step 2: run the audit (CPU)

The audit needs the traces of the four references and of every candidate you want
to score.

```bash
python run_audit.py --workers 8                   # main comparison with baselines
python run_audit.py --candidates chronos tirex    # selected candidates only
python run_audit.py --suite representation        # how candidate and reference are combined
python run_audit.py --suite feature_family        # which trace features matter
python run_audit.py --probe-lengths 2 4 6 8 10    # shorter probes
python run_audit.py --fp-k 1 --group-split none   # threshold and grouping sensitivity
```

`summary.csv`, `per_candidate.csv` and `per_split.csv` are written to
`$OUTPUT_DIR/audit/<suite>/`. They hold audit metrics against the documented labels;
scores of individual datasets are not exported. To run everything in one go, create the environments
and use `bash scripts/run_all.sh`.

## Supported models

| Role | `--model` | Default checkpoint | Checkpoint license |
|---|---|---|---|
| Candidate | `chronos` | [`amazon/chronos-bolt-base`](https://huggingface.co/amazon/chronos-bolt-base) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Candidate | `kairos` | [`mldi-lab/Kairos_50m`](https://huggingface.co/mldi-lab/Kairos_50m) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Candidate | `moirai1` | [`Salesforce/moirai-1.0-R-small`](https://huggingface.co/Salesforce/moirai-1.0-R-small) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Candidate | `moirai2` | [`Salesforce/moirai-2.0-R-small`](https://huggingface.co/Salesforce/moirai-2.0-R-small) | [CC BY-NC 4.0](https://creativecommons.org/licenses/by-nc/4.0/) |
| Candidate | `timesfm` | [`google/timesfm-2.0-500m-pytorch`](https://huggingface.co/google/timesfm-2.0-500m-pytorch) | [Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) |
| Candidate | `tirex` | [`NX-AI/TiRex`](https://huggingface.co/NX-AI/TiRex) | [NXAI Community License](https://huggingface.co/NX-AI/TiRex/blob/main/LICENSE) |
| Reference | `scratch_cnn` | none, random initialization | – |
| Reference | `scratch_transformer` | none, random initialization | – |
| Reference | `stat` | none, ETS forecast | – |
| Reference | `visionts` | [MAE ViT-Base](https://github.com/facebookresearch/mae), pretrained on natural images | [CC BY-NC 4.0](https://github.com/facebookresearch/mae/blob/main/LICENSE) |

**Adding a model.** Subclass `ProbeModel` in `tsfmaudit/models/`, register it in
`tsfmaudit/models/__init__.py` and `tsfmaudit/config.py`, and add a label column to
`metadata/audit_labels.csv`. The base class raises an error if the backbone receives
no gradient or a prediction is not finite, so a disconnected wrapper fails instead of
producing a plausible-looking trace.

## Citation

If TSFMAudit is useful in your work, please cite:

```bibtex
@inproceedings{li2027tsfmaudit,
  title     = {{TSFMAudit}: Data Contamination Auditing in Forecasting Time Series Foundation Models},
  author    = {Li, Hongkai and Xie, Shifeng and Shen, Lefei and Li, Zhuo and Chen, Mouxiang and
               Zhang, Xiaobin and Fu, Han and Sun, Jianling and Ren, Xiaoxue and Liu, Chenghao},
  booktitle = {International Conference on Learning Representations (ICLR)},
  year      = {2027}
}
```

## Acknowledgements

This work builds on [GIFT-Eval](https://github.com/SalesforceAIResearch/gift-eval) and
on the open releases of Chronos, Kairos, Moirai, TimesFM, TiRex and VisionTS. Questions
and bug reports are welcome in the
[issue tracker](https://github.com/kkevin117/TSFMAudit/issues).

## License

The code is released under the [Apache License 2.0](LICENSE). Parts of
`tsfmaudit/models/kairos.py` are adapted from
[Kairos](https://github.com/foundation-model-research/Kairos), also under Apache-2.0; see
[`NOTICE`](NOTICE).

This license does not cover third-party checkpoints, packages or datasets, none of which
are included here. Each keeps its own terms. In particular, the Moirai and MAE checkpoints
are for non-commercial use only, and TiRex has additional terms for commercial use by large
companies. Check the terms of every dataset you audit as well.
