# Historical Photo Restorer

Batch process old family photos to remove yellowing, reduce noise, and upscale via Super-Resolution.

## Installation

1. Ensure you have **Conda** installed.
2. Create the environment:
   ```bash
   conda create -n restoration python=3.10
   conda activate restoration
   pip install opencv-python numpy torch torchvision pyyaml pillow
   # Optional (recommended for best SR quality):
   pip install spandrel
   ```

Notes:
- If you have a GPU and CUDA-capable PyTorch, Real-ESRGAN (loaded via `spandrel`) will run on the GPU for much faster inference and higher quality outputs. If not, the script falls back to a fast torch bicubic upsample method.
- For very large images (multi-megapixel), use tiled SR (default tile size 1024, overlap 32) to avoid memory or backend issues.

Real-ESRGAN compatibility note:
- Installing the `realesrgan` PyPI package pulls `basicsr` as a build-time dependency which can fail to build on newer Python versions (e.g., 3.14) or without required build tools (Visual C++ Build Tools, CMake). To avoid this, use `spandrel` to load Real-ESRGAN model weights (no `realesrgan` package required), or run in a supported Python environment (3.10/3.11) and ensure build toolchain is installed.

Compatibility note:
- The previous OpenCV DNN-based EDSR SR has been removed in favor of PyTorch-based SR.

## Usage
1. Basic Restoration (No Upscaling)
    ```bash
    python restore.py --input ./photos --denoise 12 --temp_shift -20
    ```
2. Full AI Restoration & Super-Resolution  
    Increases resolution by 4x and applies heavy de-yellowing.
    ```bash
    # Use Real-ESRGAN (recommended) with tiled SR defaults
    python restore.py --input ./photos --sr --sr-method realesrgan --method all_methods --sharpness 1.5

    # Real-ESRGAN denoising: use --sr-denoise 0.4 (example strength). This maps to the Real-ESRGAN "-dn" parameter when available.
    python restore.py --input ./photos --sr --sr-method realesrgan --sr-denoise 0.4 --method all_methods --sharpness 1.5

    # Force bicubic fallback (fast, reliable)
    python restore.py --input ./photos --sr --sr-method bicubic --method all_methods --sharpness 1.5

    # Adjust tile size / overlap for very large images
    python restore.py --input ./photos --sr --sr-method realesrgan --sr-tile-size 1536 --sr-overlap 48
    ```
3. Reproducibility  
   The script automatically saves a `processing_params.yaml` in the output folder. Check this file to see exactly which settings generated your favorite results.

## Tests

A lightweight smoke test is included to verify basic pipeline functionality (uses the fast `bicubic` SR backend to avoid heavy dependencies).

Run the test locally with:
```bash
python -m pip install pytest
python -m pytest -q
```

Progress UI

- The script shows a spinner for long steps (model download & load) and `tqdm` progress bars for images and SR tiles. If `yaspin` or `tqdm` are not installed, the script uses lightweight fallbacks so it still runs non-interactively.
- Tune `--sr-tile-size` and `--sr-overlap` to balance speed vs memory and to reduce seam artifacts when processing large images.