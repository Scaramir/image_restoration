import cv2
import numpy as np
import argparse
import yaml
import torch
import urllib.request
from pathlib import Path
from typing import List, Optional

# Optional progress & spinner UI
try:
    from tqdm import tqdm as _tqdm # type: ignore
    _HAS_TQDM = True
except Exception:
    _HAS_TQDM = False
    class _tqdm:
        """Fallback tqdm-compatible minimal wrapper."""
        def __init__(self, iterable=None, **kwargs):
            self.iterable = iterable
        def __iter__(self):
            return iter(self.iterable) if self.iterable is not None else iter(())
        def __enter__(self):
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def update(self, n=1):
            return
        def close(self):
            return

try:
    from yaspin import yaspin as _yaspin # type: ignore
    _HAS_YASPIN = True
except Exception:
    _HAS_YASPIN = False
    class _yaspin:
        """Fallback spinner context manager with ok/fail methods."""
        def __init__(self, text: str = ""):
            self.text = text
        def __enter__(self):
            print(self.text)
            return self
        def __exit__(self, exc_type, exc, tb):
            return False
        def ok(self, msg: str = ""):
            if msg:
                print(msg)
        def fail(self, msg: str = ""):
            if msg:
                print(msg)

def download_model(url: str, dest: Path):
    """Downloads model weights if not present, with a spinner during download."""
    if not dest.exists():
        with _yaspin(text=f"Downloading model to {dest}...") as sp:
            try:
                urllib.request.urlretrieve(url, dest)
                sp.ok("[+] Download complete.")
            except Exception as e:
                sp.fail(f"[!] Download failed: {e}")
                raise

class TorchBicubicSR:
    """A simple PyTorch bicubic upscaler used as a robust fallback.

    This avoids any OpenCV DNN/CUDA backend issues and works on CPU or GPU
    depending on available torch device.
    """
    def __init__(self, scale: int = 4, device: Optional[torch.device] = None):
        self.scale = scale
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))

    def _single_pass(self, img_bgr: np.ndarray) -> np.ndarray:
        # Convert to tensor, interpolate, and return uint8 BGR
        import torch.nn.functional as F

        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        out = F.interpolate(t, scale_factor=self.scale, mode="bicubic", align_corners=False)
        out = out.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        out = (out * 255.0).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def upscale(self, img_bgr: np.ndarray, tile_size: int = 1024, overlap: int = 32) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        max_int = 2**31 - 1
        conservative_channels = 3  # tensor channels for bicubic
        if h * w * conservative_channels <= max_int and max(h, w) <= 3000:
            return self._single_pass(img_bgr)

        print(f"[!] Image is large ({w}x{h}); using tiled bicubic SR (tile={tile_size}, overlap={overlap})")
        out_h, out_w = h * self.scale, w * self.scale
        out = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight = np.zeros((out_h, out_w), dtype=np.float32)

        step = tile_size - overlap
        if step <= 0:
            step = tile_size

        for y in range(0, h, step):
            y0 = y
            y1 = min(y + tile_size, h)
            for x in range(0, w, step):
                x0 = x
                x1 = min(x + tile_size, w)
                tile = img_bgr[y0:y1, x0:x1]
                sr_tile = self._single_pass(tile)

                th, tw = sr_tile.shape[:2]
                oy0, oy1 = y0 * self.scale, y1 * self.scale
                ox0, ox1 = x0 * self.scale, x1 * self.scale

                wy = np.hanning(th) if th > 1 else np.ones((th,), dtype=np.float32)
                wx = np.hanning(tw) if tw > 1 else np.ones((tw,), dtype=np.float32)
                w2d = np.outer(wy, wx).astype(np.float32)
                if w2d.max() <= 0:
                    w2d = np.ones_like(w2d, dtype=np.float32)

                out[oy0:oy1, ox0:ox1, :] += sr_tile.astype(np.float32) * w2d[:, :, None]
                weight[oy0:oy1, ox0:ox1] += w2d

        weight_mask = weight == 0
        if weight_mask.any():
            weight[weight_mask] = 1.0

        out = out / weight[:, :, None]
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out


class RealESRGANSR:
    """Real-ESRGAN wrapper that prefers `spandrel` ModelLoader (if installed).

    Falls back to a helpful error message directing the user to install
    Real-ESRGAN or use the bicubic fallback.
    """
    def __init__(self, scale: int = 4, model_name: str = "RealESRGAN_x4plus", model_path: Optional[Path] = None, device: Optional[torch.device] = None, denoise: float = 0.0):
        self.scale = scale
        self.model_name = model_name
        self.device = device or (torch.device("cuda") if torch.cuda.is_available() else torch.device("cpu"))
        self.model_path = model_path or Path(f"{model_name}.pth")
        self.denoise = float(denoise)

        url = f"https://github.com/xinntao/Real-ESRGAN/releases/download/v0.1.0/{self.model_path.name}"
        download_model(url, self.model_path)

        # Try to load via spandrel if available
        try:
            from spandrel import ModelLoader, ImageModelDescriptor  # type: ignore
            loader = ModelLoader()
            model = loader.load_from_file(str(self.model_path))
            if not isinstance(model, ImageModelDescriptor):
                raise ValueError("The loaded model is not an image-to-image model.")
            self.model = model.to(self.device)
            self.model.eval()
            self._callable = self._from_spandrel
            print(f"[*] Learned SR (Real-ESRGAN) loaded via spandrel on: {self.device}")
        except Exception as e:
            # If spandrel not usable, raise a helpful error; the caller should
            # catch this and fall back to bicubic SR.
            raise ImportError(
                f"Failed to load Real-ESRGAN via spandrel: {e}. Install 'spandrel' or use '--sr-method bicubic'."
            )

    @torch.no_grad()
    def _from_spandrel(self, img_bgr: np.ndarray, denoise: float = 0.0) -> np.ndarray:
        """Run inference on an HxWx3 BGR uint8 image using the spandrel model.

        Tries to pass the denoise parameter to the underlying model if supported.
        """
        img_rgb = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)
        t = torch.from_numpy(img_rgb).permute(2, 0, 1).float().div(255.0).unsqueeze(0).to(self.device)
        # Try a few common kwarg names used by Real-ESRGAN interfaces
        # Real-ESRGAN's CLI uses -dn for denoising; prefer 'dn' kwarg first
        for kw in ("dn", "denoise", "strength", "sr_denoise"):
            try:
                out_t = self.model(t, **{kw: float(denoise)})
                break
            except TypeError:
                out_t = None
        if out_t is None:
            # Fall back to calling the model without denoise kwarg
            out_t = self.model(t)
        out = out_t.squeeze(0).permute(1, 2, 0).clamp(0, 1).cpu().numpy()
        out = (out * 255.0).astype(np.uint8)
        return cv2.cvtColor(out, cv2.COLOR_RGB2BGR)

    def upscale(self, img_bgr: np.ndarray, tile_size: int = 1024, overlap: int = 32, denoise: float = 0.0) -> np.ndarray:
        h, w = img_bgr.shape[:2]
        max_int = 2**31 - 1
        conservative_channels = 256
        if h * w * conservative_channels <= max_int and max(h, w) <= 3000:
            return self._callable(img_bgr, denoise=float(denoise or self.denoise))

        print(f"[!] Image is large ({w}x{h}); using tiled Real-ESRGAN (tile={tile_size}, overlap={overlap})")
        out_h, out_w = h * self.scale, w * self.scale
        out = np.zeros((out_h, out_w, 3), dtype=np.float32)
        weight = np.zeros((out_h, out_w), dtype=np.float32)

        step = tile_size - overlap
        if step <= 0:
            step = tile_size

        tiles_y = (h + step - 1) // step
        tiles_x = (w + step - 1) // step
        tiles_total = tiles_y * tiles_x

        with _tqdm(total=tiles_total, desc="Tiles", unit="tile") as pbar:
            for y in range(0, h, step):
                y0 = y
                y1 = min(y + tile_size, h)
                for x in range(0, w, step):
                    x0 = x
                    x1 = min(x + tile_size, w)
                    tile = img_bgr[y0:y1, x0:x1]
                    sr_tile = self._callable(tile, denoise=float(denoise or self.denoise))

                    th, tw = sr_tile.shape[:2]
                    oy0, oy1 = y0 * self.scale, y1 * self.scale
                    ox0, ox1 = x0 * self.scale, x1 * self.scale

                    wy = np.hanning(th) if th > 1 else np.ones((th,), dtype=np.float32)
                    wx = np.hanning(tw) if tw > 1 else np.ones((tw,), dtype=np.float32)
                    w2d = np.outer(wy, wx).astype(np.float32)
                    if w2d.max() <= 0:
                        w2d = np.ones_like(w2d, dtype=np.float32)

                    out[oy0:oy1, ox0:ox1, :] += sr_tile.astype(np.float32) * w2d[:, :, None]
                    weight[oy0:oy1, ox0:ox1] += w2d
                    pbar.update(1)

        weight_mask = weight == 0
        if weight_mask.any():
            weight[weight_mask] = 1.0

        out = out / weight[:, :, None]
        out = np.clip(out, 0, 255).astype(np.uint8)
        return out

def adjust_white_balance_lab(image: np.ndarray, shift: int = -15) -> np.ndarray:
    """Cools down yellowing by shifting the b-channel in LAB space."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    # Robust shift using numpy to avoid OpenCV C++ overload ambiguity
    b_shifted = np.clip(b.astype(np.int16) + shift, 0, 255).astype(np.uint8)
    return cv2.cvtColor(cv2.merge((l, a, b_shifted)), cv2.COLOR_LAB2BGR)

def apply_clahe(image: np.ndarray, clip_limit: float = 2.0) -> np.ndarray:
    """Applies Adaptive Histogram Equalization for local contrast enhancement."""
    lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB)
    l, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=(8, 8))
    l_final = clahe.apply(l)
    return cv2.cvtColor(cv2.merge((l_final, a, b)), cv2.COLOR_LAB2BGR)

def denoise_image(image: np.ndarray, strength: float = 10.0) -> np.ndarray:
    """Classical Fast Non-Local Means denoising."""
    return cv2.fastNlMeansDenoisingColored(image, None, strength, strength, 7, 21)

def sharpen_unsharp_mask(image: np.ndarray, amount: float = 1.2) -> np.ndarray:
    """Enhances edges via Gaussian high-pass filtering."""
    blurred = cv2.GaussianBlur(image, (0, 0), 1.0)
    return cv2.addWeighted(image, 1.0 + amount, blurred, -amount, 0)

def run_pipeline(method: str, images: List[Path], out_base: Path, args: argparse.Namespace, sr_tool: Optional[object]): # type: ignore
    """Executes the specific restoration pipeline for a set of images."""
    method_dir = out_base / method
    method_dir.mkdir(parents=True, exist_ok=True)

    print("")
    for img_path in _tqdm(images, desc=f"Images ({method})", unit="img"):
        with _yaspin(text=f"Processing: {img_path.name}") as sp:
            img = cv2.imread(str(img_path))
            if img is None:
                sp.fail("[!] Failed to read image")
                continue

            # 1. Denoise (Pre-processing)
            # If using Real-ESRGAN with its own denoise option, skip naive denoising here
            use_realesrgan_denoise = (args.sr and args.sr_method == "realesrgan" and getattr(args, "sr_denoise", 0.0) > 0.0)
            if use_realesrgan_denoise:
                processed = img
            else:
                processed = denoise_image(img, args.denoise) if args.denoise > 0 else img

            # 2. Method Selection
            if method == "lab_shift":
                processed = adjust_white_balance_lab(processed, args.temp_shift)
            elif method == "clahe_adaptive":
                processed = apply_clahe(processed, args.clahe_clip)
                # Optionally apply temperature shift after CLAHE
                if getattr(args, "apply_temp_to_clahe", True):
                    processed = adjust_white_balance_lab(processed, args.temp_shift)

            # 3. Super Resolution
            if args.sr and sr_tool:
                # Pass denoise parameter through to SR backend when available
                if hasattr(sr_tool, "upscale"):
                    try:
                        processed = sr_tool.upscale(processed, tile_size=args.sr_tile_size, overlap=args.sr_overlap, denoise=getattr(args, "sr_denoise", 0.0))
                    except TypeError:
                        # Old signature: denoise not supported
                        processed = sr_tool.upscale(processed, tile_size=args.sr_tile_size, overlap=args.sr_overlap)
                else:
                    processed = sr_tool.upscale(processed, tile_size=args.sr_tile_size, overlap=args.sr_overlap)

            # 4. Final Sharpen
            final = sharpen_unsharp_mask(processed, args.sharpness)

            cv2.imwrite(str(method_dir / img_path.name), final)
            sp.ok("[OK] Processed")

def main():
    parser = argparse.ArgumentParser(description="Professional Historical Photo Restoration Tool")
    
    # Paths
    parser.add_argument("--input", type=str, required=True, help="Input directory of images")
    parser.add_argument("--output", type=str, default="processed", help="Output directory name")
    
    # Logic Switches
    parser.add_argument("--method", type=str, default="all_methods", 
                        choices=["lab_shift", "clahe_adaptive", "all_methods"],
                        help="Choose specific correction method or run all")
    parser.add_argument("--sr", action="store_true", help="Enable 4x Super-Resolution (learned or bicubic)")
    parser.add_argument("--sr-method", type=str, default="realesrgan", choices=["realesrgan", "bicubic"],
                        help="Which SR backend to use: 'realesrgan' or 'bicubic' (default: realesrgan)")
    parser.add_argument("--sr-denoise", type=float, default=0.0, help="Denoise strength when using Real-ESRGAN (0 to disable)")
    parser.add_argument("--sr-tile-size", type=int, default=1024, help="Tile size for tiled SR (default: 1024)")
    parser.add_argument("--sr-overlap", type=int, default=32, help="Overlap in pixels for tiled SR (default: 32)")
    # Apply temp_shift after CLAHE by default; provide --no-apply-temp-to-clahe to disable
    parser.add_argument("--no-apply-temp-to-clahe", dest="apply_temp_to_clahe", action="store_false",
                        help="Do not apply temperature (temp_shift) after CLAHE step")

    # Parameters (Recommended Defaults)
    parser.add_argument("--denoise", type=float, default=8.0, help="NLM Denoise strength (default: 8)")
    parser.add_argument("--sharpness", type=float, default=1.2, help="Unsharp mask weight (default: 1.2)")
    parser.add_argument("--temp_shift", type=int, default=-10, help="Yellow removal strength (default: -10)")
    parser.add_argument("--clahe_clip", type=float, default=2.0, help="CLAHE contrast limit (default: 2.0)")
    
    args = parser.parse_args()
    input_path = Path(args.input)
    output_base = input_path / args.output
    output_base.mkdir(exist_ok=True)
    
    # Log configuration for reproducibility
    with open(output_base / "processing_params.yaml", 'w') as f:
        yaml.dump(vars(args), f, default_flow_style=False)
    
    # Initialization
    sr_tool = None
    if args.sr:
        if args.sr_method == "realesrgan":
            try:
                sr_tool = RealESRGANSR(scale=4, denoise=args.sr_denoise)
            except Exception as e:
                print(f"[!] Real-ESRGAN failed to initialize ({e}). Falling back to bicubic SR.")
                sr_tool = TorchBicubicSR(scale=4)
        else:
            sr_tool = TorchBicubicSR(scale=4)

    valid_exts = ('.jpg', '.jpeg', '.png', '.tiff')
    images = [f for f in input_path.iterdir() if f.suffix.lower() in valid_exts]
    
    methods_to_run = ["lab_shift", "clahe_adaptive"] if args.method == "all_methods" else [args.method]
    
    for m in methods_to_run:
        run_pipeline(m, images, output_base, args, sr_tool)

    print(f"\n[OK] All tasks complete. Results in: {output_base}")

if __name__ == "__main__":
    main()