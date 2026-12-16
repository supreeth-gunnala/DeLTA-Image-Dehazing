# Inference Guide — DeLTA Image Dehazing

`src/inference/predictor.py` (`DehazingPredictor`) runs ground-truth-free inference with automatic RGB conversion and original-resolution output:
- **Single image**: `python scripts/dehaze_image.py --input hazy.png --checkpoint best_model.pth --output restored.png`
- **Directory**: `python scripts/dehaze_directory.py --input-dir hazy_dir --checkpoint best_model.pth --output-dir out_dir`
- **Large images (tiled)**: Pass `--tile-size 256 --tile-overlap 32` to blend overlapping tiles with a 2D Hann/cosine window and avoid visible seams.
