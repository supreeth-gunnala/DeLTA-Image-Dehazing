# Google Colab GPU Training Guide — DeLTA Image Dehazing

## 1. Open a GPU Runtime
In Google Colab: **Runtime -> Change runtime type -> Hardware accelerator -> T4 GPU** (or A100/L4).

## 2. Verify GPU Availability
```bash
!nvidia-smi
!python -c "import torch; print('CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```

## 3. Mount Google Drive & Obtain Repository
```python
from google.colab import drive
drive.mount('/content/drive')
```
```bash
%cd /content/drive/MyDrive/DeLTA
# Or clone/upload the DeLTA-Image-Dehazing repository into /content/drive/MyDrive/DeLTA/
```

## 4. Install Only Missing Dependencies (If Any)
Colab already includes PyTorch, torchvision, Pillow, numpy, matplotlib, and scipy. Check with:
```bash
!python scripts/check_training_environment.py
```

## 5. Configure Dataset Paths & Verify Datasets
Place `RESIDE-6K/` and `Haze1k/` under `/content/drive/MyDrive/DeLTA/` (or set `DELTA_RESIDE_ROOT` and `DELTA_HAZE1K_ROOT`):
```bash
!python scripts/prepare_cloud_dataset.py --reside-root /content/drive/MyDrive/DeLTA/RESIDE-6K --haze1k-root /content/drive/MyDrive/DeLTA/Haze1k
```

## 6. Run a Small Smoke Test First
```bash
!python scripts/run_experiment.py --config configs/cloud/debug_smoke.json --smoke-test
```

## 7. Start Full Training (Persistent Checkpoints on Google Drive)
```bash
!python scripts/run_experiment.py --config configs/cloud/colab.json --train
```

## 8. Resume Interrupted Training
If the Colab session disconnects, re-mount Drive and run:
```bash
!python scripts/run_experiment.py --config configs/cloud/colab.json --train --resume /content/drive/MyDrive/DeLTA/outputs/colab_mcga_net/checkpoints/latest_checkpoint.pth
```

## 9. Evaluate Best Checkpoint (RESIDE-6K & Haze1k)
```bash
!python scripts/evaluate.py --config configs/cloud/colab.json --checkpoint /content/drive/MyDrive/DeLTA/outputs/colab_mcga_net/checkpoints/best_model.pth --dataset reside
!python scripts/evaluate.py --config configs/cloud/colab.json --checkpoint /content/drive/MyDrive/DeLTA/outputs/colab_mcga_net/checkpoints/best_model.pth --dataset haze1k
```
Outputs (checkpoints, CSV logs, graphs, predictions, reports) are saved directly on Google Drive under `/content/drive/MyDrive/DeLTA/outputs/colab_mcga_net/`.
