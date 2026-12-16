# Kaggle GPU Training Guide — DeLTA Image Dehazing

## 1. Attach Datasets & Select GPU Accelerator
1. Upload `RESIDE-6K` and `Haze1k` as Kaggle Datasets (e.g., `reside-6k` and `haze1k`), and attach them to your Notebook.
2. In **Settings -> Accelerator**, select **GPU T4 x2** or **GPU P100**.

## 2. Directory Conventions on Kaggle
- **Read-only inputs**: `/kaggle/input/reside-6k/RESIDE-6K` and `/kaggle/input/haze1k/Haze1k`.
- **Writable working directory**: `/kaggle/working/` (configured in `configs/cloud/kaggle.json` as `/kaggle/working/outputs/kaggle_mcga_net`).

## 3. Environment & Dataset Verification
```bash
!python scripts/check_training_environment.py
!python scripts/prepare_cloud_dataset.py --reside-root /kaggle/input/reside-6k/RESIDE-6K --haze1k-root /kaggle/input/haze1k/Haze1k
```

## 4. Smoke Test & Full Training
```bash
!python scripts/run_experiment.py --config configs/cloud/debug_smoke.json --smoke-test
!python scripts/run_experiment.py --config configs/cloud/kaggle.json --train
```

## 5. Session Interruption Recovery & Evaluation
Save `/kaggle/working/outputs/` as a Kaggle Output version before session timeout. To resume from a saved checkpoint:
```bash
!python scripts/run_experiment.py --config configs/cloud/kaggle.json --train --resume /kaggle/working/outputs/kaggle_mcga_net/checkpoints/latest_checkpoint.pth
```
Evaluate on RESIDE-6K and Haze1k:
```bash
!python scripts/evaluate.py --config configs/cloud/kaggle.json --checkpoint /kaggle/working/outputs/kaggle_mcga_net/checkpoints/best_model.pth --dataset all
```
