# Experiment Protocol — DeLTA Image Dehazing

## 1. Objective
Provide a fair, reproducible experimental framework to compare **MCGA-Net** against **Standard U-Net** and **CA-U-Net** baselines, and to evaluate MCGA-Net's individual components via controlled ablations.

## 2. Dataset Split Strategy
- **Primary training dataset**: Complete `RESIDE-6K/` (`6,000` training pairs, `1,000` test pairs).
- **Deterministic split**: `90%` training (`5,400` pairs) and `10%` validation (`600` pairs) generated with fixed random seed `42` and saved in `outputs/experiments/splits/reside6k_split_seed42.json`.
- **Leakage prevention**: `verify_split_manifest` checks zero overlap between train, validation, and test sets, and verifies every hazy/GT file exists on disk.
- **External evaluation**: `Haze1k` (`Haze1k_thin`, `Haze1k_moderate`, `Haze1k_thick` test splits) is reserved strictly for separate out-of-distribution evaluation and is never mixed into RESIDE-6K training.

## 3. Shared Training Hyperparameters
All comparison and ablation experiments use identical training settings:
- **Crop size**: `256 × 256` (synchronized random crop + horizontal flip `p=0.5` for training; uncropped full resolution for validation/test)
- **Batch size**: `4`
- **Optimizer**: `AdamW` (`lr=1e-4`, `weight_decay=1e-5`, `betas=(0.9, 0.999)`)
- **Scheduler**: `ReduceLROnPlateau` monitoring `val_psnr` (`mode="max"`, `factor=0.5`, `patience=5`, `min_lr=1e-6`)
- **Loss**: `CombinedDehazingLoss` (`1.0 * Charbonnier(eps=1e-3) + 0.2 * SSIM + 0.05 * Edge`)
- **Gradient clipping**: `max_norm = 1.0`
- **Epochs & Early Stopping**: `100` max epochs, early stopping patience `15`
- **Seed**: `42`

## 4. Evaluation & Complexity Methodology
- **Image metrics**: MSE, MAE, PSNR (dB, per-image then averaged; `inf` when MSE = 0), and Gaussian-window SSIM (`11×11`, `sigma=1.5`) computed in `[0, 1]` RGB space.
- **Complexity metrics**: Total/trainable parameters, model size (MiB), MACs and FLOPs (`FLOPs = 2 * MACs` over `Conv2d`/`Conv1d`/`Linear` layers via PyTorch forward hooks; elementwise ops excluded), and average inference latency on `[1, 3, 256, 256]` with warmup + timed runs (with CUDA synchronization when on GPU).

## 5. Pending Full GPU Training
Current hardware has CPU-only PyTorch (`2.12.0+cpu`). All models have passed synthetic CPU smoke tests and complexity profiling; full 100-epoch RESIDE-6K training and trained-model evaluation are pending GPU execution.

## 6. Reproducibility Commands
```powershell
python scripts/run_experiment.py --list
python scripts/run_experiment.py --config configs/experiments/mcga_net.json --dry-run
python scripts/run_experiment.py --config configs/experiments/mcga_net.json --smoke-test
python scripts/run_experiment.py --config configs/experiments/mcga_net.json --train
python scripts/compare_models.py --generate-report
```
