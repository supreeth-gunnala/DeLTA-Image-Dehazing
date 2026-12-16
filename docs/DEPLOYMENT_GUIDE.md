# Deployment & Export Guide — DeLTA Image Dehazing

`scripts/export_model.py` exports trained checkpoints to `outputs/exported_models/` and verifies numerical consistency against the PyTorch reference:
- `state_dict`: Always supported (`*_state_dict.pt`).
- `torchscript`: Always supported (`*_torchscript.pt` via `torch.jit.trace`).
- `onnx`: Supported when `onnx` is installed; otherwise cleanly reported as unavailable.

Example:
```powershell
python scripts/export_model.py --checkpoint outputs/checkpoints/best_model.pth --formats state_dict torchscript
```
