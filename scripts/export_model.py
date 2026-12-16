"""Export a trained MCGA-Net/baseline checkpoint to state_dict, TorchScript, or ONNX."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any, Dict

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import build_model
from src.training.checkpoint import load_checkpoint


def export_model(
    checkpoint_path: Path,
    output_dir: Path,
    formats: tuple[str, ...] = ("state_dict", "torchscript", "onnx"),
    input_size: int = 256,
) -> Dict[str, Any]:
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"Trained checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model_cfg = ckpt.get("architecture_config") or ckpt.get("config", {}).get("model") or {}
    model_name = str(ckpt.get("architecture_name") or model_cfg.get("name", "mcga_net"))

    model = build_model(model_name, model_cfg)
    load_checkpoint(checkpoint_path, model, map_location="cpu")
    model.eval()

    output_dir.mkdir(parents=True, exist_ok=True)
    dummy = torch.rand(1, 3, input_size, input_size)
    with torch.no_grad():
        ref_out = model(dummy)

    report: Dict[str, Any] = {
        "source_checkpoint": str(checkpoint_path),
        "model_name": model_name,
        "epoch": ckpt.get("epoch", "unknown"),
        "formats": {},
    }

    if "state_dict" in formats:
        sd_path = output_dir / f"{model_name}_state_dict.pt"
        torch.save(model.state_dict(), sd_path)
        reloaded = build_model(model_name, model_cfg)
        reloaded.load_state_dict(torch.load(sd_path, map_location="cpu", weights_only=True))
        reloaded.eval()
        with torch.no_grad():
            diff = float((reloaded(dummy) - ref_out).abs().max().item())
        report["formats"]["state_dict"] = {"status": "exported", "path": str(sd_path), "max_diff": diff}

    if "torchscript" in formats:
        ts_path = output_dir / f"{model_name}_torchscript.pt"
        traced = torch.jit.trace(model, dummy)
        traced.save(str(ts_path))
        loaded_ts = torch.jit.load(str(ts_path), map_location="cpu")
        with torch.no_grad():
            diff = float((loaded_ts(dummy) - ref_out).abs().max().item())
        report["formats"]["torchscript"] = {"status": "exported", "path": str(ts_path), "max_diff": diff}

    if "onnx" in formats:
        try:
            import onnx  # type: ignore  # noqa: F401

            onnx_path = output_dir / f"{model_name}.onnx"
            torch.onnx.export(
                model,
                dummy,
                str(onnx_path),
                input_names=["hazy"],
                output_names=["restored"],
                opset_version=17,
            )
            report["formats"]["onnx"] = {"status": "exported", "path": str(onnx_path)}
        except ImportError:
            report["formats"]["onnx"] = {
                "status": "unavailable",
                "reason": "Python package 'onnx' is not installed.",
            }

    meta_path = output_dir / f"{model_name}_export_metadata.json"
    with meta_path.open("w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    report["metadata_path"] = str(meta_path)
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Export a trained dehazing checkpoint.")
    parser.add_argument("--checkpoint", type=Path, required=True, help="Trained checkpoint (.pth).")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/exported_models"))
    parser.add_argument("--formats", nargs="+", default=["state_dict", "torchscript", "onnx"])
    parser.add_argument("--input-size", type=int, default=256)
    args = parser.parse_args()

    rep = export_model(
        checkpoint_path=args.checkpoint,
        output_dir=args.output_dir,
        formats=tuple(args.formats),
        input_size=args.input_size,
    )
    print(json.dumps(rep, indent=2))


if __name__ == "__main__":
    main()
