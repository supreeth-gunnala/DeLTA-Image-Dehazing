"""CLI entry point for training AMGN-RUNet and running forward/backward smoke tests."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from base_paper.amgn import compute_ground_truth_attention_map
from base_paper.losses import AMGNRUNetLoss
from base_paper.model import AMGNRUNet
from base_paper.training import train
from base_paper.utils import load_config, resolve_device, set_seed


def run_smoke_test(config: dict, device_override: str | None = None) -> None:
    """Run a single-batch synthetic forward/backward smoke test."""
    set_seed(config.get("seed", 42))
    device = resolve_device(device_override or config.get("device", "auto"))
    model = AMGNRUNet.from_config(config["model"]).to(device)
    loss_cfg = config["training"]["loss"]
    criterion = AMGNRUNetLoss(
        lambda_mask=loss_cfg.get("lambda_mask", 0.2),
        mask_warmup_epochs=loss_cfg.get("mask_warmup_epochs", 0),
        mask_warmup_start_weight=loss_cfg.get("mask_warmup_start_weight", 0.0),
        smooth_l1_beta=loss_cfg.get("smooth_l1_beta", 1.0),
    )
    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["training"]["optimizer"].get("lr", 1e-4),
    )

    hazy = torch.rand(2, 3, 128, 128, device=device)
    clear = torch.rand(2, 3, 128, 128, device=device)
    m_gt = compute_ground_truth_attention_map(hazy, clear, epsilon=config["model"].get("mgt_epsilon", 1e-6))

    model.train()
    optimizer.zero_grad(set_to_none=True)
    output = model(hazy, gt_attention_map=m_gt)
    losses = criterion(output.dehazed, clear, output.attention_map, m_gt, epoch=0)
    losses["total_loss"].backward()
    optimizer.step()

    print(
        f"[Smoke Test Passed] device={device} "
        f"total_loss={losses['total_loss'].item():.4f} "
        f"recon_loss={losses['recon_loss'].item():.4f} "
        f"mask_loss={losses['mask_loss'].item():.4f} "
        f"alpha={output.alpha.item():.4f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train AMGN-RUNet on paired dehazing datasets.")
    parser.add_argument(
        "--config",
        type=Path,
        default=PROJECT_ROOT / "configs" / "amgn_runet_reside6k.json",
        help="Path to JSON configuration file.",
    )
    parser.add_argument("--resume", type=Path, default=None, help="Path to checkpoint to resume from.")
    parser.add_argument("--epochs", type=int, default=None, help="Optional override for total epochs.")
    parser.add_argument("--device", type=str, default=None, help="Device override ('auto', 'cuda', 'cpu').")
    parser.add_argument(
        "--protocol",
        type=str,
        choices=["paper_full", "shared_split"],
        default=None,
        help="Training protocol override ('paper_full' or 'shared_split').",
    )
    parser.add_argument("--train-hazy-dir", type=str, default=None, help="Override training hazy directory.")
    parser.add_argument("--train-clear-dir", type=str, default=None, help="Override training clear directory.")
    parser.add_argument("--checkpoint-dir", type=str, default=None, help="Override checkpoint directory.")
    parser.add_argument("--log-dir", type=str, default=None, help="Override log directory.")
    parser.add_argument("--smoke-test", action="store_true", help="Run a 1-batch synthetic smoke test and exit.")
    args = parser.parse_args()

    config = load_config(args.config)
    if args.device is not None:
        config["device"] = args.device
    if args.protocol is not None:
        config["protocol"] = args.protocol
    if args.train_hazy_dir is not None:
        config["data"]["train_hazy_dir"] = args.train_hazy_dir
    if args.train_clear_dir is not None:
        config["data"]["train_clear_dir"] = args.train_clear_dir
    if args.checkpoint_dir is not None:
        config["training"]["checkpoint_dir"] = args.checkpoint_dir
    if args.log_dir is not None:
        config["training"]["log_dir"] = args.log_dir

    if args.smoke_test:
        run_smoke_test(config, device_override=args.device)
        return

    best = train(config, resume_path=args.resume, max_epochs_override=args.epochs)
    print(f"Training complete. Best PSNR={best['psnr']:.4f} dB, Best SSIM={best['ssim']:.4f}")


if __name__ == "__main__":
    main()
