# Training Guide

## 1. Training Protocols (`paper_full` vs `shared_split`)

Two explicit, non-mixing training protocols are provided:

- **Mode A — Paper Training Mode (`"protocol": "paper_full"`):**
  - Config: `configs/amgn_runet_reside6k_paper.json`
  - Uses all **6,000** RESIDE-6K training pairs (`3,000` ITS + `3,000` OTS).
  - **SOTS** (1,000 pairs) is strictly held out for final evaluation only and is never used for training, validation, or checkpoint selection.
- **Mode B — Shared-Split Comparison Mode (`"protocol": "shared_split"`):**
  - Config: `configs/amgn_runet_reside6k.json`
  - Splits the 6,000 training pairs reproducibly (`seed = 42`, `val_split_ratio = 0.1`) into **5,400** training pairs and **600** validation pairs for fair comparison with MCGA-Net.
  - **SOTS** remains strictly separate for final test evaluation.

The active `protocol` and discovered pair counts are recorded in `logs/resolved_config.json` and every line of `logs/training_history.jsonl`.

## 2. Preparing RESIDE-6K

Organize the dataset into paired `hazy` and `clear` directories (or generate a CSV manifest with `scripts/create_manifest.py`):

```text
data/RESIDE-6K/
├── train/
│   ├── hazy/
│   └── clear/
└── SOTS/
    ├── hazy/
    └── clear/
```

If no separate validation folder is provided, `training.py` automatically creates a reproducible validation split (`val_split_ratio = 0.1`, `seed = 42`) from the training pairs. The SOTS test set is kept strictly separate.

## 2. Effective Batch Size 16 on T4 / Colab

`configs/amgn_runet_reside6k.json` sets:
- `micro_batch_size`: `4`
- `gradient_accumulation_steps`: `4`
- `effective_batch_size`: `16` (`4 × 4`)
- `amp`: `true` (automatically enabled on CUDA, disabled on CPU)

## 3. Running Training

```bash
# 1-batch synthetic smoke test
python scripts/train.py --config configs/amgn_runet_reside6k.json --smoke-test

# Full 300-epoch training
python scripts/train.py --config configs/amgn_runet_reside6k.json

# Resume from latest checkpoint
python scripts/train.py --config configs/amgn_runet_reside6k.json --resume checkpoints/latest.pt
```

## 4. Checkpoints & Logs

- `checkpoints/latest.pt`: Saved after every epoch (includes model, optimizer, scheduler, AMP scaler, RNG states, and config).
- `checkpoints/best_psnr.pt`: Saved whenever validation PSNR improves.
- `checkpoints/best_ssim.pt`: Saved whenever validation SSIM improves.
- `logs/training_history.jsonl`: Per-epoch JSON lines with `recon_loss`, `mask_loss`, `total_loss`, `psnr`, `ssim`, `mae`, `mse`, and `lr`.
