# Robustness Protocol — DeLTA Image Dehazing

Controlled corruptions (`src/robustness/corruptions.py`) are applied **only to hazy inputs** while preserving clean ground-truth targets:
1. Gaussian noise (`std=0.03`)
2. Gaussian blur (`5×5`, `sigma=1.0`)
3. Reduced/increased brightness (`0.75×`, `1.25×`)
4. Reduced/increased contrast (`0.70×`, `1.30×`)
5. Color temperature shift (`R×1.12, B×0.88`)
6. Resolution down-up (`0.5×` bilinear)
7. JPEG compression (`quality=50`)

Run `python scripts/evaluate_robustness.py --checkpoint <ckpt> --config <cfg>` (or `--smoke-test` on synthetic tensors).
