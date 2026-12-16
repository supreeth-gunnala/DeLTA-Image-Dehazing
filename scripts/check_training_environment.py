"""Pre-flight GPU, memory, dependency, dataset, and model smoke-test checker."""

from __future__ import annotations

import argparse
import ctypes
import importlib
import os
from pathlib import Path
import platform
import sys

import torch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models import MCGA_Net, get_model_parameter_counts
from src.utils import resolve_dataset_root


def _get_system_ram_gb() -> str:
    if platform.system() == "Windows":
        class MEMORYSTATUSEX(ctypes.Structure):
            _fields_ = [
                ("dwLength", ctypes.c_ulong),
                ("dwMemoryLoad", ctypes.c_ulong),
                ("ullTotalPhys", ctypes.c_ulonglong),
                ("ullAvailPhys", ctypes.c_ulonglong),
                ("ullTotalPageFile", ctypes.c_ulonglong),
                ("ullAvailPageFile", ctypes.c_ulonglong),
                ("ullTotalVirtual", ctypes.c_ulonglong),
                ("ullAvailVirtual", ctypes.c_ulonglong),
                ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
            ]
        stat = MEMORYSTATUSEX()
        stat.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
        if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
            tot = stat.ullTotalPhys / (1024**3)
            avail = stat.ullAvailPhys / (1024**3)
            return f"{avail:.2f} GiB free / {tot:.2f} GiB total"
    elif Path("/proc/meminfo").is_file():
        info = Path("/proc/meminfo").read_text(encoding="utf-8")
        for line in info.splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return f"{kb / (1024**2):.2f} GiB total"
    return "Unavailable"


def main() -> None:
    parser = argparse.ArgumentParser(description="Check training environment and GPU readiness.")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size for smoke test.")
    parser.add_argument("--crop-size", type=int, default=256, help="Spatial size for smoke test.")
    args = parser.parse_args()

    print("========================================")
    print("DeLTA Training Environment Check")
    print("========================================")
    print(f"Python version       : {sys.version.split()[0]}")
    print(f"OS / Platform        : {platform.platform()}")
    print(f"CPU count            : {os.cpu_count()}")
    print(f"System RAM           : {_get_system_ram_gb()}")
    print(f"PyTorch version      : {torch.__version__}")

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA available       : {cuda_ok}")
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        print(f"CUDA version         : {torch.version.cuda}")
        print(f"GPU model            : {props.name}")
        print(f"GPU memory           : {props.total_memory / (1024**3):.2f} GiB")
        device = torch.device("cuda")
    else:
        print("CUDA guidance        : No GPU detected. Local CPU is suitable for smoke tests only; use Colab/Kaggle GPU for 100-epoch training.")
        device = torch.device("cpu")

    print("\n--- Optional Dependencies ---")
    for pkg in ("PIL", "numpy", "matplotlib", "scipy", "streamlit", "onnx", "skimage", "lpips"):
        try:
            m = importlib.import_module(pkg)
            print(f"  {pkg:12s}: {getattr(m, '__version__', 'installed')}")
        except ImportError:
            print(f"  {pkg:12s}: MISSING")

    reside_root = resolve_dataset_root(
        "RESIDE-6K", "DELTA_RESIDE_ROOT", ("data/raw/RESIDE-6K", "/content/drive/MyDrive/DeLTA/RESIDE-6K", "/kaggle/input/reside-6k/RESIDE-6K")
    )
    haze1k_root = resolve_dataset_root(
        "data/raw/Haze1k", "DELTA_HAZE1K_ROOT", ("Haze1k", "/content/drive/MyDrive/DeLTA/Haze1k", "/kaggle/input/haze1k/Haze1k")
    )
    print("\n--- Dataset Accessibility ---")
    print(f"  RESIDE-6K ({reside_root}): {(reside_root / 'train' / 'hazy').is_dir() and (reside_root / 'test' / 'GT').is_dir()}")
    print(f"  Haze1k    ({haze1k_root}): {(haze1k_root / 'Haze1k_thin').is_dir()}")

    model = MCGA_Net().to(device)
    counts = get_model_parameter_counts(model)
    input_mb = (args.batch_size * 3 * args.crop_size * args.crop_size * 4) / (1024**2)
    print("\n--- Model Smoke Test ---")
    print(f"  MCGA_Net params      : {counts['trainable_params']:,}")
    print(f"  Input tensor         : ({args.batch_size}, 3, {args.crop_size}, {args.crop_size}) (~{input_mb:.2f} MiB FP32)")

    x = torch.rand(args.batch_size, 3, args.crop_size, args.crop_size, device=device)
    y = torch.rand_like(x)
    out = model(x)
    loss = torch.nn.functional.l1_loss(out, y)
    loss.backward()
    print(f"  Forward/Backward     : PASS (loss={loss.item():.5f}, device={device})")


if __name__ == "__main__":
    main()
