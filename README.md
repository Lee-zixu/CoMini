<a id="top"></a>

<div align="center">
  <h1>CoMini: Copula-Calibrated Density Dominance Adaptive Network for Text-based Person Anomaly Search</h1>

  <p>
    <a href="https://github.com/Lee-zixu/CoMini"><img alt="GitHub" src="https://img.shields.io/badge/Code-CoMini-181717?logo=github"></a>
    <a href="https://arxiv.org/abs/coming soon"><img alt="arXiv" src="https://img.shields.io/badge/arXiv-Coming.Soon-b31b1b.svg"></a>
    <a href=""><img alt="Paper" src="https://img.shields.io/badge/Paper-Coming.Soon-green.svg"></a>
    <a href="https://pytorch.org/get-started/locally/"><img alt="PyTorch" src="https://img.shields.io/badge/PyTorch-EE4C2C?&logo=pytorch&logoColor=white"></a>
    <img src="https://img.shields.io/badge/python-≥3.8-blue?style=flat-square" alt="Python">
    <img src="https://img.shields.io/badge/task-TPAS%20%7C%20TIPR-orange" alt="Task">
  </p>

  <p>
    <b>Official Repository:</b> A Copula-calibrated density dominance adaptive network for joint appearance-and-behavior retrieval in Text-based Person Anomaly Search (TPAS).
  </p>
</div>

---

## 📌 Introduction

**CoMini** (**CO**pula-calibrated density do**MI**nance adaptive **N**etwork) is a multimodal retrieval framework for **Text-based Person Anomaly Search (TPAS)**. TPAS asks a model to retrieve a target person while simultaneously understanding both **who the person is** (appearance) and **what the person is doing** (behavior/anomaly) from natural language instructions.

Different from conventional Text-to-Image Person Retrieval (TIPR), TPAS contains behavior-centric anomaly descriptions and many nearby distractors: people may share similar clothing and appearance, but differ in abnormal actions or poses. The paper identifies two central challenges:

- **Semantic asymmetry between appearance and behavior:** appearance attributes are relatively stable and cluster compactly, while behavior semantics are highly diverse and instance-specific.
- **Conflict between high-density clusters and homogeneous repulsion:** traditional contrastive learning tends to repel all negatives uniformly, which can distort the metric space when nearby distractors have correct appearance but mismatched behavior.

To address these challenges, CoMini separates appearance and behavior semantics, models cross-modal behavior association with Copula-based probabilistic dependency, and performs density-aware resilient alignment for robust retrieval.

[⬆ Back to top](#top)

## 📢 News
- **[2026-07-01]** Code release supports TPAS experiments on **PAB / UCC / Multi-Weather** and TIPR experiments on **CUHK-PEDES, ICFG-PEDES, RSTPReid, and UFineBench**.

[⬆ Back to top](#top)

## ✨ Key Features

- 🧩 **Collaborative Semantic Diverter (CSD):** Diverts mixed multimodal features into identity/appearance and behavior subspaces using shared refinement, gated routing, and query-based aggregation.
- 🔗 **Copula-Calibrated Probabilistic Association (C2PA):** Recasts cross-modal behavior matching as a probabilistic dependency problem and calibrates textual/visual behavior association with Copula families.
- 🛡️ **Distractor-Agnostic Resilient Alignment (DARA):** Replaces homogeneous negative repulsion with density-aware adaptive alignment, reducing metric-space distortion from nearby distractors.
- 🌦️ **Robust TPAS Evaluation:** Supports in-domain PAB, out-of-domain UCC, and ten multi-weather settings for testing anomaly retrieval robustness.
- 🔍 **TIPR Generalization:** Extends the same framework to standard text-to-image person retrieval benchmarks, including CUHK-PEDES, ICFG-PEDES, RSTPReid, and UFineBench.

[⬆ Back to top](#top)

## 🏗️ Architecture

<p align="center">
  <img src="assets/CoMini-Framework.png" alt="CoMini architecture" width="1000">
  <br>
  <b>Figure 1.</b> CoMini separates identity and behavior semantics, calibrates behavior association with Copula-based dependency modeling, and performs density-aware resilient cross-modal alignment.
</p>

The code implements CoMini on top of an X-VLM/BEiT-style vision-language backbone. The core model is implemented in `models/CoMini.py` and `models/xvlm.py`:

1. **CSD: Collaborative Semantic Diverter**
   - `SharedRefinementLayer` refines textual and visual token features.
   - `GatedRoutingModule` routes features into identity and behavior branches.
   - Query-based aggregators produce `text_identity`, `text_behavior`, `vision_identity`, and `vision_behavior` embeddings.

2. **C2PA: Copula-Calibrated Probabilistic Association**
   - Implemented by `C2PALoss` and `compute_C2PA_loss`.
   - Supports configurable Copula families: `Gaussian`, `Gumbel`, `Clayton`, and `Frank`.
   - Controlled by `--copula_family`, `--copula_K`, and `--copula_loss_scale`.

3. **DARA: Distractor-Agnostic Resilient Alignment**
   - Implemented by `Resilient_Alignment_Loss` and `compute_fused_ranking_loss`.
   - Uses fused identity-behavior features for robust retrieval under nearby distractors.

[⬆ Back to top](#top)



## Table of Contents

- [Introduction](#-introduction)
- [News](#-news)
- [Key Features](#-key-features)
- [Architecture](#️-architecture)
- [Install](#-install)
- [Data Preparation](#-data-preparation)
- [Quick Start](#-quick-start)
- [Important Arguments](#-important-arguments)
- [Project Structure](#-project-structure)
- [Acknowledgement](#-acknowledgement)
- [Contact](#️-contact)
- [Support & Contributing](#-support--contributing)

---

## 📦 Install

**1. Clone the repository**

```bash
git clone https://github.com/Lee-zixu/CoMini
cd CoMini
```

If you are using the local release package:

```bash
cd /path/to/CoMini-main
```

**2. Setup Python environment**

The project is based on PyTorch and Transformers. We recommend using an isolated Conda environment:

```bash
conda create -n comini python=3.8 -y
conda activate comini

# Install PyTorch according to your CUDA version.
# Example for CUDA 11.8:
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# Install project dependencies
pip install -r requirements.txt
```

Core dependencies listed by this release include:

```text
ruamel_yaml
prettytable
transformers
scipy
timm
opencv-python
nltk
```

> **Note:** The configs use a local BERT path such as `/root/bert-base-uncased`. Please update `text_encoder` in the YAML configs if your BERT checkpoint is stored elsewhere.

[⬆ Back to top](#top)

---

## 📂 Data Preparation

CoMini supports two task families:

- **TPAS:** PAB, UCC, and PAB Multi-Weather annotations.
- **TIPR:** CUHK-PEDES, ICFG-PEDES, RSTPReid, and UFineBench.

Please download each dataset from its official source and organize it according to the paths in `configs/*.yaml`.

### TPAS: PAB / UCC / Multi-Weather

The default TPAS config is `configs/tpas.yaml`:

```yaml
image_root: './data/PAB/'
test_file: './data/PAB/annotation/test/attr.json'
train_file:
  - './data/PAB/annotation/train/attr_0.json'
  - './data/PAB/annotation/train/attr_1.json'
  - ...
```

Recommended structure:

```text
CoMini-main/
├── data/
│   └── PAB/
│       ├── annotation/
│       │   ├── train/
│       │   │   ├── attr_0.json
│       │   │   ├── attr_1.json
│       │   │   └── ...
│       │   ├── test/
│       │   │   ├── attr.json          # PAB in-domain test set
│       │   │   └── ucc.json           # UCC OOD test set
│       │   └── multi-weather/
│       │       ├── multi-weather_wind.json
│       │       ├── multi-weather_rain.json
│       │       ├── multi-weather_snow.json
│       │       ├── multi-weather_rain_snow.json
│       │       ├── multi-weather_dark.json
│       │       ├── multi-weather_dark_wind.json
│       │       ├── multi-weather_dark_rain.json
│       │       ├── multi-weather_dark_snow.json
│       │       └── multi-weather_light.json
│       ├── train/
│       ├── test/
│       └── pose/                      # optional, if pose image branch is enabled
```

The TPAS training loader expects annotations with fields such as `image`, `image_id`, `caption`, and, when hard distractor training is enabled, `hard_i`, `hard_i_id`, and `hard_c`.

### TIPR Benchmarks

The default TIPR configs are:

| Dataset | Config | Image Root / Annotation Path |
|:--|:--|:--|
| CUHK-PEDES | `configs/itr_cuhk.yaml` | `./data/CUHK-PEDES/img/`, `cuhk_train/val/test.json` |
| ICFG-PEDES | `configs/itr_icfg.yaml` | `./data/ICFG-PEDES/imgs/`, `icfg_train/val/test.json` |
| RSTPReid | `configs/itr_rstp.yaml` | `./data/RSTPReid/imgs/`, `rstp_train/val/test.json` |
| UFineBench | `configs/itr_ufine.yaml` | `./data/UFineBench/UFine6926/`, `./data/UFineBench/UFine3C/` |

Example structure:

```text
CoMini-main/
├── data/
│   ├── CUHK-PEDES/
│   │   ├── img/
│   │   ├── cuhk_train.json
│   │   ├── cuhk_val.json
│   │   └── cuhk_test.json
│   ├── ICFG-PEDES/
│   │   ├── imgs/
│   │   ├── icfg_train.json
│   │   ├── icfg_val.json
│   │   └── icfg_test.json
│   ├── RSTPReid/
│   │   ├── imgs/
│   │   ├── rstp_train.json
│   │   ├── rstp_val.json
│   │   └── rstp_test.json
│   └── UFineBench/
│       ├── UFine6926/
│       │   ├── images/
│       │   └── UFine6926_Annotations.json
│       └── UFine3C/
│           ├── images/
│           └── UFine3C_Annotations.json
```

[⬆ Back to top](#top)

---

## 🚀 Quick Start

### 1. Prepare pretrained checkpoints

By default, `run.py` loads the X-VLM checkpoint from:

```text
checkpoint/x2vlm_base_1b.th
```

You can change this with `--checkpoint`:

```bash
python3 run.py \
  --task tpas \
  --dist gpu0 \
  --checkpoint /path/to/x2vlm_base_1b.th \
  --output_dir out/tpas
```

### 2. Training on TPAS

Single-GPU training:

```bash
python3 run.py \
  --task tpas \
  --dist gpu0 \
  --output_dir out/tpas \
  --checkpoint checkpoint/x2vlm_base_1b.th \
  --bs 22 \
  --epo 30 \
  --lr 2.5e-5 \
  --copula_family Gaussian \
  --copula_K 3 \
  --copula_loss_scale 0.01
```

Four-GPU distributed training:

```bash
python3 run.py \
  --task tpas \
  --dist f4 \
  --output_dir out/tpas_f4 \
  --checkpoint checkpoint/x2vlm_base_1b.th
```

`run.py` internally launches `Search.py` with `torch.distributed.run`.

### 3. Evaluation on TPAS / UCC / Multi-Weather

```bash
python3 run.py \
  --task tpas \
  --dist gpu0 \
  --evaluate \
  --output_dir out/tpas_eval \
  --checkpoint out/tpas/checkpoint_best.pth
```

In evaluation mode, `Search.py` iterates over the built-in TPAS test list, including original PAB, UCC OOD, and the multi-weather splits.

### 4. Training on TIPR benchmarks

CUHK-PEDES:

```bash
python3 run.py \
  --task itr_cuhk \
  --dist gpu0 \
  --output_dir out/itr_cuhk \
  --checkpoint checkpoint/x2vlm_base_1b.th
```

ICFG-PEDES:

```bash
python3 run.py \
  --task itr_icfg \
  --dist gpu0 \
  --output_dir out/itr_icfg \
  --checkpoint checkpoint/x2vlm_base_1b.th
```

RSTPReid:

```bash
python3 run.py \
  --task itr_rstp \
  --dist gpu0 \
  --output_dir out/itr_rstp \
  --checkpoint checkpoint/x2vlm_base_1b.th
```

UFineBench:

```bash
python3 run.py \
  --task itr_ufine \
  --dist gpu0 \
  --output_dir out/itr_ufine \
  --checkpoint checkpoint/x2vlm_base_1b.th
```

Training logs are written to `log.txt` in the selected `--output_dir`, and the best checkpoint is saved as:

```text
<output_dir>/checkpoint_best.pth
```

[⬆ Back to top](#top)

---

## ⚙️ Important Arguments

| Argument | Default | Description |
|:--|:--|:--|
| `--task` | `tpas` | Task/config name. Supported examples: `tpas`, `itr_cuhk`, `itr_icfg`, `itr_rstp`, `itr_ufine`. |
| `--dist` | `gpu1` | Launch mode in `run.py`: `gpu0`, `gpu1`, ... for single GPU, `f2` for two GPUs, `f4` for four GPUs. |
| `--output_dir` | `out/tpas_new` | Directory for logs, copied config, and checkpoints. |
| `--checkpoint` | `checkpoint/x2vlm_base_1b.th` | Pretrained or trained checkpoint path. |
| `--bs` | `0` | Override `batch_size_train` in the YAML config if > 0. |
| `--epo` | `0` | Override training epochs if > 0. |
| `--lr` | `0.0` | Override optimizer and scheduler learning rate if > 0. |
| `--seed` | `42` | Random seed. |
| `--evaluate` | `False` | Run evaluation directly. |
| `--copula_family` | `Gaussian` | Copula family: `Gaussian`, `Gumbel`, `Clayton`, or `Frank`. |
| `--copula_K` | `3` in `Search.py`, `16` in `run.py` | Number of mixture components for Copula behavior modeling. |
| `--copula_loss_scale` | `0.01` in `Search.py`, `0.05` in `run.py` | Weight/scale for C2PA loss. |

> **Tip:** `run.py` is a wrapper around `Search.py`. For exact low-level arguments, inspect the parser at the bottom of `Search.py`.

[⬆ Back to top](#top)

---

## 📁 Project Structure

```text
CoMini-main/
├── assets/
│   └── CoMini-Framework.png        # Framework figure exported from the TPAMI manuscript
├── configs/
│   ├── tpas.yaml                   # TPAS/PAB config
│   ├── itr_cuhk.yaml               # CUHK-PEDES config
│   ├── itr_icfg.yaml               # ICFG-PEDES config
│   ├── itr_rstp.yaml               # RSTPReid config
│   ├── itr_ufine.yaml              # UFineBench config
│   ├── config_beit2_base.json      # BEiT/X-VLM vision config
│   └── config_bert.json            # BERT text config
├── dataset/
│   ├── search_dataset.py           # TPAS dataset loader, hard distractor branch, text masking
│   ├── randaugment.py              # Data augmentation
│   └── random_erasing.py           # Random erasing augmentation
├── dataset_TIPR/
│   └── re_dataset.py               # TIPR dataset loaders for CUHK/ICFG/RSTP/UFine
├── models/
│   ├── CoMini.py                   # CoMini forward pass and training losses
│   ├── xvlm.py                     # X-VLM backbone, CSD, C2PA, DARA, fused retrieval features
│   ├── beit2.py                    # Vision backbone
│   ├── xbert.py / bert.py          # Text encoders
│   └── swin_transformer.py         # Alternative vision backbone components
├── eval.py                         # TPAS retrieval evaluation utilities
├── optim.py                        # Optimizer construction
├── scheduler.py                    # Learning-rate scheduler
├── utils.py                        # Distributed training, logging, and helpers
├── Search.py                       # Main training/evaluation program
├── run.py                          # Convenient distributed launch wrapper
├── requirements.txt
└── README.md
```

[⬆ Back to top](#top)

---

## 🤝 Acknowledgement

This repository builds on the X-VLM / BEiT / BERT vision-language modeling ecosystem and standard text-to-image person retrieval evaluation protocols. We sincerely thank the authors of the related open-source projects and datasets, including PAB, CUHK-PEDES, ICFG-PEDES, RSTPReid, and UFineBench.

[⬆ Back to top](#top)

## ✉️ Contact

For questions, issues, or feedback, please open an issue on the project repository or contact the authors listed in the paper.

[⬆ Back to top](#top)

## 🫡 Support & Contributing

We welcome issues, discussions, and pull requests. If you use this repository, please help improve reproducibility by reporting environment details, dataset paths, and command lines when opening issues.

<div align="center">
  <br>
  <a href="https://github.com/Lee-zixu/CoMini">
    <img src="https://img.shields.io/badge/⭐_Star_US-000000?style=for-the-badge&logo=github&logoColor=00D9FF" alt="Star">
  </a>
  <a href="https://github.com/Lee-zixu/CoMini/issues">
    <img src="https://img.shields.io/badge/🐛_Report_Issues-000000?style=for-the-badge&logo=github&logoColor=FF6B6B" alt="Issues">
  </a>
  <br><br>
  <a href="https://github.com/Lee-zixu/CoMini">
    <img src="https://readme-typing-svg.demolab.com?font=Fira+Code&weight=600&size=22&pause=1000&color=00D9FF&center=true&vCenter=true&width=560&lines=Thank+you+for+visiting+CoMini!" alt="Typing SVG">
  </a>
</div>
