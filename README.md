# DeLTA — Deep Learning for Image Dehazing (MCGA-Net)

**DeLTA Image Dehazing** is a modular, reproducible PyTorch research framework centered on **MCGA-Net (Multi-Cue Guided Global-Context U-Net)**, alongside fair **Standard U-Net** and **CA-U-Net** baselines and a 5-component ablation suite.

## Architecture Overview

```mermaid
flowchart LR
    X["Hazy RGB [B,3,H,W]"] --> CUE["HazeCueExtractor (4 maps)"] --> CE["CueEncoder (16 ch)"]
    X --> E1["Encoder E1..E4 (24,40,64,96)"]
    CE -->|"CueGuidedModulation"| E1
    E1 --> BOT["Bottleneck (128) + GlobalContextBlock"]
    CE -->|"CueGuidedModulation"| BOT
    BOT --> DEC["GatedDecoderBlock D4..D1 (96,64,40,24)"]
    E1 -->|"Skip + Sigmoid Gate"| DEC
    DEC --> OUT["3x3 Residual Head + Clamp [0,1]"]
    X -->|"+"| OUT
```

## Dataset Structure
- **RESIDE-6K** (`RESIDE-6K/`): `6,000` training pairs (`5,400` train / `600` val with `seed=42`) and `1,000` reserved test pairs.
- **Haze1k** (`data/raw/Haze1k/`): `Haze1k_thin`, `Haze1k_moderate`, `Haze1k_thick` (external evaluation only).

## Key Commands (Python 3.11)
- **Audit datasets**: `python scripts/audit_all_datasets.py`
- **List / dry-run / smoke-test experiments**:
  - `python scripts/run_experiment.py --list`
  - `python scripts/run_experiment.py --config configs/experiments/mcga_net.json --dry-run`
  - `python scripts/run_experiment.py --config configs/experiments/mcga_net.json --smoke-test`
- **Train (explicit `--train` required; GPU recommended)**:
  - `python scripts/train.py --config configs/default_config.json`
  - `python scripts/train.py --config configs/default_config.json --resume outputs/checkpoints/latest_checkpoint.pth`
- **Evaluate**:
  - `python scripts/evaluate.py --config configs/default_config.json --checkpoint outputs/checkpoints/best_model.pth --dataset reside`
  - `python scripts/evaluate.py --config configs/default_config.json --checkpoint outputs/checkpoints/best_model.pth --dataset haze1k`
- **Benchmark & Compare**: `python scripts/compare_models.py --generate-report`
- **Inference**: `python scripts/dehaze_image.py --input hazy.png --checkpoint best_model.pth --output restored.png`
- **Streamlit UI** *(requires `streamlit`)*: `streamlit run app/streamlit_app.py`
- **Cloud Readiness & Full System Tests**:
  - `python scripts/check_training_environment.py`
  - `python scripts/prepare_cloud_dataset.py`
  - `python scripts/test_cloud_readiness.py`
  - `python scripts/run_full_system_tests.py`

## Cloud GPU Guides
- [Google Colab Training Guide](docs/GOOGLE_COLAB_TRAINING_GUIDE.md) & [Colab Notebook](notebooks/DeLTA_Colab_Training.ipynb)
- [Kaggle Training Guide](docs/KAGGLE_TRAINING_GUIDE.md)
- [Research Experiment Protocol](docs/RESEARCH_EXPERIMENT_PROTOCOL.md)
- [Cloud Training Readiness Report](docs/CLOUD_TRAINING_READINESS_REPORT.md)

## Current Status & Limitations
- All unit, integration, smoke, complexity, inference, export (`state_dict`/`TorchScript`), robustness, interpretability, and statistical tests pass on CPU (`torch 2.12.0+cpu`).
- Full 100-epoch training has **not** been run on this CPU-only machine. Optional packages `streamlit`, `onnx`, `skimage`, and `lpips` are not installed.
